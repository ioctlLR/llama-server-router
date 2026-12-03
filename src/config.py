"""
One typed loader for the router's config: router.toml plus one file per model

router.toml holds the [router] settings and the engines ([engines.<name>], an
object keyed by name). Each model lives in models/<id>.toml, the id being the
file stem: its engine, GPUs and instance count, its llama.cpp preset keys
([args]) and its /v1/models overlay ([openai]). A Strata model names its
engine's own JSON (config = "<path>") instead of carrying [args]; that file is
the engine's, read here only to check it serves the model and to find its log
and GGUF.

Everything the router owns is a frozen Pydantic model with extra="forbid", so a
misspelled key is a startup error that names the key and the file. [args] is
llama.cpp's passthrough: the loader types only the keys the router reads (see
PRESET_KEYS) and hands every key to llama-server in the preset INI it
generates per replica: the engine defaults as [*], the model's [args] as its
own section (replicas.preset_ini), so llama.cpp merges them by option itself. TOML is read with the standard library's
tomllib.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tomllib
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import (BaseModel, ConfigDict, Field, NonNegativeFloat, NonNegativeInt, PositiveFloat, PositiveInt, StrictBool,
                      StrictFloat, StrictInt, StrictStr, ValidationError, field_validator, model_validator)

# Kept in step with api_addon.STANDARD_EFFORTS / DISABLE_KEYWORDS, which report them.
Effort = Literal["minimal", "low", "medium", "high", "xhigh", "max"]
DisableKeyword = Literal["none", "lowest", "qwen"]
GpuSpec = int | str
# One INI value: the generated preset is flat, so [args] and defaults hold scalars only.
Scalar = StrictBool | StrictInt | StrictFloat | StrictStr


class ConfigError(Exception):
    """A config file failed to load; the message names the file and every bad key."""


class RestartRequired(ConfigError):
    """A reload changed a [router] key that only a restart applies (RESTART_ONLY_KEYS)."""


class _Strict(BaseModel):
    """Base for router-owned config: unknown keys rejected, values immutable."""
    model_config = ConfigDict(extra="forbid", frozen=True)


# ---------------------------------------------------------------------------
# router.toml
# ---------------------------------------------------------------------------


DEFAULT_UI_TITLE = "LLaMa Router"


class RouterSettings(_Strict):
    """router.toml's [router] table: ports and the scheduler tunables; only llm_base_port is required."""
    api_port: int = 8000 # the router's own API port
    llm_base_port: int # the first port a replica may take
    HEALTH_CHECK_INTERVAL: NonNegativeFloat = 0.1 # seconds between health polls
    HEALTH_CHECK_TIMEOUT: NonNegativeFloat = 30.0 # max seconds to wait for /health
    UNLOAD_POLL_INTERVAL: NonNegativeFloat = 0.5 # seconds between polls waiting for unload to finish
    UNLOAD_POLL_TIMEOUT: NonNegativeFloat = 60.0 # max seconds to wait for all models to unload
    LOAD_POLL_INTERVAL: NonNegativeFloat = 0.1 # seconds between polls waiting for model to load
    LOAD_POLL_TIMEOUT: NonNegativeFloat = 120.0 # max seconds to wait for a model to finish loading
    START_RETRIES: PositiveInt = 3 # attempts per instance on start()
    GRACEFUL_KILL_TIMEOUT: NonNegativeFloat = 5.0 # seconds to wait after SIGTERM before SIGKILL
    UPSTREAM_READ_TIMEOUT: PositiveFloat = 3600.0 # seconds a non-streamed reply may take: the engine sends nothing until it is done
    UPSTREAM_STREAM_READ_TIMEOUT: PositiveFloat = 600.0 # seconds a stream may go without a chunk: the first comes only after prefill
    MAX_MODELS_PER_GPU: PositiveInt = 1 # resident-model cap PER GPU (not global)
    EVICTION_POLICY: Literal["lru", "fifo"] = "lru" # "lru" (last request) or "fifo" (load time)
    EVICTION_COOLDOWN: NonNegativeFloat = 120.0 # longest a load waits on one protected model, and a swapped-out model's window to come back protected (P2.9; 0 disables; default from the 2026-10-19 thrash test)
    EVICTION_GRACE: NonNegativeFloat = 5.0 # seconds a resident stays protected after its demand last went to zero (P2.9; 0 = only while it has demand; default from the thrash test)
    QUEUE_FORCE_LOAD_TIMEOUT: NonNegativeFloat = 300.0 # seconds a queued request may starve before its model is force-loaded
    QUEUE_HEAD_GRACE: NonNegativeFloat = 0.0 # seconds a blocked head tolerates cache hits jumping it (0 = arrival order is absolute)
    NUM_GPUS: PositiveInt | None = None # override for GPU detection
    STRICT_OPENAI_MODELS: bool = False # public /v1/models rows carry only OpenAI Model fields
    api_keys_file: str | None = None # the clients' keys (KeysFile), relative to router.toml; unset = no auth
    ui_title: str = Field(default=DEFAULT_UI_TITLE, min_length=1) # the name the web UIs show, navbar and tab title

    @field_validator("EVICTION_POLICY", mode="before")
    @classmethod
    def _lower_policy(cls, v: Any) -> Any:
        return v.lower() if isinstance(v, str) else v


class LlamaCppEngine(_Strict):
    """
    A llama-server build: its binary, the preset keys every model on it gets, and its Vulkan map

    vulkan_devices maps router GPU i to the Vulkan device index, which Vulkan
    numbers its own way (on the dev box Vulkan0 is the iGPU); absent, the
    replicas inherit GGML_VK_VISIBLE_DEVICES. A ROCm or CUDA build has none.
    env is set on every process spawned for the engine, over the router's own
    environment; the per-replica masks are applied after it (mask_keys).
    """
    type: Literal["llama.cpp"]
    binary: str
    defaults: dict[str, Scalar] = Field(default_factory=dict) # what the presets INI's [*] was
    vulkan_devices: list[NonNegativeInt] | None = None
    env: dict[str, StrictStr] = Field(default_factory=dict)

    def mask_keys(self) -> tuple[str, ...]:
        """The variables the router sets per replica, which env may not carry."""
        return (*MASK_KEYS, "GGML_VK_VISIBLE_DEVICES") if self.vulkan_devices is not None else MASK_KEYS


class StrataEngine(_Strict):
    """
    Strata's serve/server.py under a venv's python; server defaults to <venv>/../serve/server.py

    env reaches serve/server.py and through it the engine child; the Strata
    JSON's own env stays the engine's.
    """
    type: Literal["strata"]
    venv: str
    server: str | None = None
    env: dict[str, StrictStr] = Field(default_factory=dict)

    def mask_keys(self) -> tuple[str, ...]:
        return MASK_KEYS


# Set on every replica from its model's gpus (replicas.Placement.replica_env), so an engine's env
# may not carry them: the router's mask always wins, and a silent override would hide the conflict.
MASK_KEYS = ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES")
# The engines' API key, set on every replica from the key the router draws at start
# (Scheduler.replica_env): only the router may talk to a replica, so env may not carry them either.
API_KEY_VARS = ("LLAMA_API_KEY", "STRATA_API_KEY")


Engine = Annotated[LlamaCppEngine | StrataEngine, Field(discriminator="type")]


class RouterFile(_Strict):
    """router.toml: the router settings and the engines, keyed by name."""
    router: RouterSettings
    engines: Annotated[dict[str, Engine], Field(min_length=1)]


# ---------------------------------------------------------------------------
# The API keys file (P2.8-3)
# ---------------------------------------------------------------------------

KeyScope = Literal["client", "admin"]
_KEY_NAME = re.compile(r"[A-Za-z0-9_.-]+")
_SHA256_HEX = re.compile(r"[0-9a-f]{64}")


class ApiKeyEntry(_Strict):
    """
    One named client key: its scope and the SHA-256 of the key, never the key

    client: inference, model discovery, every read and the lease API. admin:
    also the routes that change what runs (reload, start/stop, load/unload,
    the history reset). Holding only the hash means a reader of the file, an
    agent running as the same user included, learns nothing it can present.
    """
    scope: KeyScope
    sha256: StrictStr

    @field_validator("sha256")
    @classmethod
    def _hex_digest(cls, v: str) -> str:
        if not _SHA256_HEX.fullmatch(v):
            raise ValueError("must be the key's SHA-256 as 64 lowercase hex digits (scripts/router-key.py writes it)")
        return v


class KeysFile(_Strict):
    """The keys file: [keys.<name>] tables, the name being what history rows, load rows and leases record."""
    keys: dict[str, ApiKeyEntry] = Field(default_factory=dict)


@dataclass(frozen=True)
class ApiKeys:
    """The loaded keys, looked up by the presented key's hash (by_hash: sha256 -> (name, scope))."""
    path: str
    by_hash: dict[str, tuple[str, KeyScope]]

    def lookup(self, presented: str) -> tuple[str, KeyScope] | None:
        """The (name, scope) a presented key belongs to, or None."""
        return self.by_hash.get(hash_api_key(presented))


def hash_api_key(key: str) -> str:
    """The SHA-256 hex digest the keys file stores for key."""
    return hashlib.sha256(key.encode()).hexdigest()


def keys_path_for(router_path: str, api_keys_file: str) -> str:
    """api_keys_file resolved against router.toml's directory (an absolute path stays as it is)."""
    return os.path.join(os.path.dirname(os.path.abspath(router_path)), os.path.expanduser(api_keys_file))


def load_api_keys(path: str) -> ApiKeys:
    """
    Loads and validates the keys file

    Raises:
        ConfigError: If the file is unreadable, readable by group or other, malformed, names a key
            badly, or lists one hash under two names
    """
    try:
        mode = os.stat(path).st_mode
    except OSError as exc:
        raise ConfigError(f"{path}: cannot be read: {exc}") from exc
    if mode & 0o077:
        raise ConfigError(f"{path}: the keys file is readable or writable by group or other "
                          f"(mode {mode & 0o777:o}); chmod 600 it")
    try:
        kf = KeysFile.model_validate(_read_toml(path))
    except ValidationError as exc:
        raise ConfigError(_format_errors(path, exc)) from exc
    errors: list[str] = []
    by_hash: dict[str, tuple[str, KeyScope]] = {}
    for name, entry in kf.keys.items():
        if not _KEY_NAME.fullmatch(name):
            errors.append(f"  keys.{name}: a key name may hold only letters, digits, '_', '.' and '-'")
        elif entry.sha256 in by_hash:
            errors.append(f"  keys.{name}: the same key as keys.{by_hash[entry.sha256][0]}; give each client its own")
        else:
            by_hash[entry.sha256] = (name, entry.scope)
    if errors:
        raise ConfigError("\n".join([f"{path}: invalid keys file", *errors]))
    return ApiKeys(path=path, by_hash=by_hash)


# ---------------------------------------------------------------------------
# models/<id>.toml
# ---------------------------------------------------------------------------


class Architecture(_Strict):
    """OpenRouter's architecture block, overlaid onto the row the router derives."""
    modality: str | None = None
    input_modalities: list[str] | None = None
    output_modalities: list[str] | None = None
    tokenizer: str | None = None
    instruct_type: str | None = None


class ReasoningEffort(_Strict):
    """The effort levels a model accepts, its default, and how a client turns thinking off."""
    options: Annotated[list[Effort], Field(min_length=1)]
    default: Effort | None = None
    disable: DisableKeyword | Literal[False] | None = None

    @model_validator(mode="after")
    def _default_is_an_option(self) -> ReasoningEffort:
        if self.default is not None and self.default not in self.options:
            raise ValueError(f"default {self.default!r} is not one of options {self.options}")
        return self


class Pricing(_Strict):
    """Prices in $ per 1M tokens; emitted as OpenRouter per-token decimal strings."""
    input: NonNegativeFloat = 0
    output: NonNegativeFloat = 0
    cached_input: NonNegativeFloat = 0
    cache_write: NonNegativeFloat = 0


class ModelAddon(_Strict):
    """A model's [openai] table: the fields the router adds to its /v1/models row."""
    architecture: Architecture | None = None
    context_length: PositiveInt | None = None
    max_output_tokens: PositiveInt | None = None
    reasoning_effort: ReasoningEffort | None = None
    pricing: Pricing | None = None
    parameters: list[str] | None = None
    param_tags: list[str] | None = None


class ModelFile(_Strict):
    """One models/<id>.toml as written; resolved against its engine into a ModelCfg."""
    engine: str
    gpus: GpuSpec | list[GpuSpec] | None = None # None -> [0]; -1 / "all" / "*" -> every GPU
    instances: PositiveInt = 1
    args: dict[str, Scalar] | None = None # llama.cpp preset keys (llama.cpp engines only)
    config: str | None = None # the engine's own JSON (strata engines only)
    openai: ModelAddon = Field(default_factory=ModelAddon)

    @field_validator("gpus")
    @classmethod
    def _gpu_ids(cls, v: GpuSpec | list[GpuSpec] | None) -> GpuSpec | list[GpuSpec] | None:
        # Range checks need the detected GPU count, so they stay in replicas.resolve_gpus.
        for item in v if isinstance(v, list) else [v]:
            if isinstance(item, str) and item.strip().lower() not in ("all", "*"):
                raise ValueError(f"gpu id {item!r} is not an int, -1, 'all' or '*'")
            if isinstance(item, int) and item < -1:
                raise ValueError(f"gpu id {item} is negative (only -1, meaning all, is allowed)")
        return v


# ---------------------------------------------------------------------------
# [args]: llama.cpp's passthrough, typed only where the router reads it
# ---------------------------------------------------------------------------


# The keys the router reads, by every spelling llama.cpp accepts in a preset (an option's
# args without their dashes, common/preset.cpp get_map_key_opt).
PRESET_KEYS: dict[str, tuple[str, ...]] = {
    "model": ("m", "model"),
    "ctx_size": ("c", "ctx-size"),
    "parallel": ("np", "parallel"),
    "cram": ("cram", "cache-ram"),
    "ctk": ("ctk", "cache-type-k"),
    "ctv": ("ctv", "cache-type-v"),
    "mmproj": ("mm", "mmproj"),
    "kv_unified": ("kvu", "kv-unified"),
    "no_kv_unified": ("no-kvu", "no-kv-unified"),
    "kv_unified_per_slot": ("kv-unified-per-slot",),
    "n_predict": ("n", "predict", "n-predict"),
    "rope_scaling": ("rope-scaling",),
    "jinja": ("jinja",),
    "no_jinja": ("no-jinja",),
    "chat_template": ("chat-template",),
    "chat_template_file": ("chat-template-file",),
    # the footprint estimator's (P3-4: footprint/estimate.py)
    "batch_size": ("b", "batch-size"),
    "ubatch_size": ("ub", "ubatch-size"),
    "n_cpu_moe": ("ncmoe", "n-cpu-moe"),
    "cpu_moe": ("cmoe", "cpu-moe"),
    "ctkd": ("ctkd", "cache-type-k-draft", "spec-draft-type-k"),
    "ctvd": ("ctvd", "cache-type-v-draft", "spec-draft-type-v"),
    "spec_type": ("spec-type",),
    "model_draft": ("md", "model-draft", "spec-draft-model"),
    "mmproj_offload": ("mmproj-offload",),
    "no_mmproj_offload": ("no-mmproj-offload",),
    "swa_full": ("swa-full",),
    "load_mode": ("lm", "load-mode"),
}
_INT_KEYS = {"ctx_size", "parallel", "cram", "kv_unified_per_slot", "n_predict", "batch_size", "ubatch_size",
             "n_cpu_moe"}
_BOOL_KEYS = {"kv_unified", "no_kv_unified", "jinja", "no_jinja", "cpu_moe", "mmproj_offload", "no_mmproj_offload",
              "swa_full"}
_BOOLS = {"true": True, "false": False} # what ini_value writes for a TOML bool
# Strata's own default when its JSON passes no --max-context (serve/server.py)
STRATA_DEFAULT_MAX_CONTEXT = 4096
STRATA_DEFAULT_RESERVE_MIB = 700 # generate.cpp's vram_reserve_mib without --vram-reserve-mib
STRATA_PARALLEL_MAX = 8 # serve/server.py PARALLEL_MAX: the engine's batch window (kVerifyMaxT)
_SPELLING = {spelling: name for name, spellings in PRESET_KEYS.items() for spelling in spellings}
# llama.cpp's preset grammar (common/preset.cpp): ident ::= [a-zA-Z_] [a-zA-Z0-9_.-]*, and any
# ';' or '#' in a value starts a comment, so neither can be written into the generated INI.
_INI_KEY = re.compile(r"[a-zA-Z_][a-zA-Z0-9_.-]*")
# A model id (the file stem) is the preset's section name and the name POSTed to /models/load:
# llama.cpp canonicalises a ':tag' in a section name, and ']' or '#' break the section line.
_MODEL_ID = re.compile(r"[A-Za-z0-9_.-]+")


@dataclass(frozen=True)
class PresetFacts:
    """The preset keys the router reads for one model, after the engine defaults merge."""
    model: str | None = None
    ctx_size: int | None = None # "c" / "ctx-size"
    parallel: int | None = None # "np" / "parallel"
    cram: int | None = None # "cram" / "cache-ram", MiB
    ctk: str | None = None # "ctk" / "cache-type-k"
    ctv: str | None = None # "ctv" / "cache-type-v"
    mmproj: str | None = None # multimodal projector file; blank is "not set"
    kv_unified: bool | None = None # "kvu" / "kv-unified"
    no_kv_unified: bool | None = None # "no-kvu" / "no-kv-unified"
    kv_unified_per_slot: int | None = None # the per-slot window under --kv-unified
    n_predict: int | None = None # "n" / "predict" / "n-predict": the generation cap
    rope_scaling: str | None = None # "rope-scaling": yarn stretches the model past n_ctx_train
    jinja: bool | None = None # llama-server's default is on; jinja = false or no-jinja turns it off
    no_jinja: bool | None = None
    chat_template: str | None = None # a builtin template's name: the router cannot render it
    chat_template_file: str | None = None # replaces the GGUF's tokenizer.chat_template
    batch_size: int | None = None # "b" / "batch-size" (llama.cpp default 2048)
    ubatch_size: int | None = None # "ub" / "ubatch-size" (llama.cpp default 512, at most b)
    n_cpu_moe: int | None = None # "ncmoe" / "n-cpu-moe": the routed experts of the first N blocks stay on the host
    cpu_moe: bool | None = None # "cmoe" / "cpu-moe": every block's routed experts stay on the host
    ctkd: str | None = None # the draft context's K cache type (default f16)
    ctvd: str | None = None # the draft context's V cache type (default f16)
    spec_type: str | None = None # comma-separated speculative types; draft-mtp loads the GGUF's nextn blocks
    model_draft: str | None = None # "md": a separate draft model file
    mmproj_offload: bool | None = None # llama-server's default is on; false or no-mmproj-offload keeps it on the host
    no_mmproj_offload: bool | None = None
    swa_full: bool | None = None # a sliding-window layer gets the full context's cache
    load_mode: str | None = None # "lm" / "load-mode": auto and mmap map the host-side weights, none reads them in

    @property
    def auto_slots(self) -> bool:
        """np unset or -1: llama-server picks the slot count itself."""
        return self.parallel is None or self.parallel < 0

    @property
    def unified(self) -> bool:
        """Whether llama-server shares one KV pool across the slots (its default when the slot count is auto)."""
        if self.no_kv_unified:
            return False
        if self.kv_unified is not None:
            return self.kv_unified
        return self.auto_slots

    def context_window(self, n_ctx_train: int | None = None) -> int | None:
        """
        The per-request context, capped at the model's training context

        kv-unified-per-slot when set: llama-server sizes the unified pool as
        parallel * per-slot and caps each slot at it. Otherwise llama.cpp splits
        -c evenly across the --parallel slots; a unified pool without a per-slot
        cap is refused at load unless there is one slot. -c unset or 0 is the
        training context (llama.cpp loads it from the model). The cap is skipped
        under rope-scaling = yarn, which runs the model past it on purpose.

        Args:
            n_ctx_train (int | None): The weights' <arch>.context_length (None: unread)

        Returns:
            The per-slot window, or None when neither -c nor the training context is known
        """
        ctx = self.ctx_size if self.ctx_size and self.ctx_size > 0 else n_ctx_train
        slots = 1 if self.auto_slots else max(self.parallel or 1, 1)
        if self.kv_unified_per_slot:
            window: int | None = self.kv_unified_per_slot
            if self.ctx_size and self.ctx_size > 0:
                window = min(window, self.ctx_size if self.unified else self.ctx_size // slots)
        elif ctx is None:
            return None
        else:
            window = ctx if self.unified else ctx // slots
        if n_ctx_train and (self.rope_scaling or "").lower() != "yarn":
            window = min(window, n_ctx_train)
        return window


def ini_value(value: bool | int | float | str) -> str:
    """A TOML scalar as llama.cpp's INI reads it: bools as true/false, numbers by str()."""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _check_ini_table(path: str, where: str, table: dict[str, Scalar]) -> list[str]:
    """The lines of complaint about keys or values llama.cpp's INI grammar cannot carry."""
    errors: list[str] = []
    for key, value in table.items():
        if not _INI_KEY.fullmatch(key):
            errors.append(f"  {where}.{key}: not a llama.cpp option name")
        text = ini_value(value)
        if any(c in text for c in ";#\r\n"):
            errors.append(f"  {where}.{key}: value {text!r} holds ';', '#' or a newline, which the preset INI cannot carry")
        name = _SPELLING.get(key)
        if name in _INT_KEYS:
            try:
                int(text)
            except ValueError:
                errors.append(f"  {where}.{key}: {text!r} is not an integer")
        if name in _BOOL_KEYS and text.strip().lower() not in _BOOLS:
            errors.append(f"  {where}.{key}: {text!r} is not true or false")
        twins = [k for k in table if k != key and name is not None and _SPELLING.get(k) == name]
        if twins and key < twins[0]:
            errors.append(f"  {where}: {key} and {twins[0]} are the same llama.cpp option, set once")
    return errors


def merge_args(defaults: dict[str, Scalar], args: dict[str, Scalar]) -> dict[str, Scalar]:
    """
    The router's view of the engine's defaults merged under the model's [args]

    llama-server is never handed this merge: it gets the defaults as [*] and
    [args] as the model's section and cascades them by option itself. This is
    what the router reads its own keys from (preset_facts), merged the same
    way for the options it knows by every spelling (PRESET_KEYS): a model's
    spelling drops the defaults' other spellings. An alias pair it does not
    know (ngl / n-gpu-layers) both survive here, which is harmless because the
    router reads neither.
    """
    overridden = {_SPELLING[k] for k in args if k in _SPELLING}
    merged = {k: v for k, v in defaults.items() if k not in args and _SPELLING.get(k) not in overridden}
    merged.update(args)
    return merged


def preset_facts(merged: dict[str, Scalar]) -> PresetFacts:
    """Reads the typed keys out of a merged preset section (checked as ints at load)."""
    found: dict[str, Any] = {}
    for key, value in merged.items():
        name = _SPELLING.get(key)
        if name is None:
            continue
        text = ini_value(value).strip()
        if name in _INT_KEYS:
            found[name] = int(text)
        elif name in _BOOL_KEYS:
            found[name] = _BOOLS[text.lower()]
        elif text:
            found[name] = text
    return PresetFacts(**found)


# ---------------------------------------------------------------------------
# Strata: by reference
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StrataRef:
    """
    What the router reads out of a Strata model's engine JSON

    The file is the engine's and is handed to Strata as it is (strata_command
    overrides its port and gpu on the command line); sha256 is its hash at
    load, so a later edit to it is visible.
    """
    config: str
    log: str | None = None
    native: str | None = None # the --native GGUF: the model's metadata source
    vision: bool = False
    max_context: int = STRATA_DEFAULT_MAX_CONTEXT # --max-context: the per-request window
    template: str | None = None # <tokenizer>/chat_template.jinja: the pack template Strata renders
    parallel: int | None = None # the JSON's parallel as written (None: unset); slots is what the engine runs
    args: tuple[str, ...] = ()
    sha256: str = ""
    # the engine args the footprint estimator reads (strata_arg: the engine's own parse)
    kv: str | None = None # --kv: fp16 (the engine's default), int8, q4_0 / q4, k8v4
    expert_cache: int = 0 # --expert-cache in the engine's encoding: < 0 auto, 0 off (absent), N slots
    vram_reserve_mib: int | None = None # --vram-reserve-mib as given (the engine's default otherwise)
    mtp: str | None = None # --mtp: the draft head's directory
    resident_experts: bool = False # --resident-experts: uncached experts copied into RAM
    batch: int | None = None # --batch / --slots in the args, which the JSON's parallel then does not override
    batch_mtp: bool = False # --batch-mtp, or STRATA_BATCH_MTP in the JSON's env: the slot cap lifted

    @property
    def slots(self) -> int:
        """
        The requests the engine decodes together, by its own rule

        serve/server.py parallel_args passes the JSON's parallel as --batch
        unless the args carry --batch / --slots, ignoring a value below 2 or
        not a whole number; the engine turns a batch below 2 off and caps one
        above STRATA_PARALLEL_MAX unless --batch-mtp (generate.cpp:3881-3892).
        """
        n = self.batch if self.batch is not None else self.parallel
        if n is None or n < 2:
            return 1
        return n if self.batch_mtp else min(n, STRATA_PARALLEL_MAX)

    @property
    def reserve_mib(self) -> int:
        """--vram-reserve-mib, or the engine's default (generate.cpp's vram_reserve_mib = 700)."""
        return self.vram_reserve_mib if self.vram_reserve_mib is not None else STRATA_DEFAULT_RESERVE_MIB


def c_atoi(text: str) -> int:
    """C's atoi, which Strata's parser reads numbers with: leading spaces, a sign, digits; 0 when none."""
    m = re.match(r"\s*([+-]?\d+)", text)
    return int(m.group(1)) if m else 0


def strata_arg(args: tuple[str, ...] | list[str], *flags: str) -> str | None:
    """
    The value Strata's engine reads for a flag: the argument after its last occurrence

    generate.cpp's parser assigns each occurrence in turn, so the last wins,
    and its next() takes whatever follows, another flag included. Several
    flags name one option (--batch and --slots).
    """
    value = None
    for i, a in enumerate(args[:-1]):
        if a in flags:
            value = args[i + 1]
    return value


def _strata_ref(model_id: str, model_path: str, config: str) -> StrataRef:
    """
    Reads and checks a Strata model's engine JSON

    Raises:
        ConfigError: If the JSON is unreadable, or its model_name is not the model id
    """
    path = config if os.path.isabs(config) else os.path.join(os.path.dirname(model_path), config)
    try:
        raw = Path(path).read_bytes()
        data = json.loads(raw)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ConfigError(f"{model_path}: config {path!r} cannot be read as JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{model_path}: config {path!r} is not a JSON object")
    if data.get("model_name") != model_id:
        raise ConfigError(f"{model_path}: config {path!r} serves model_name {data.get('model_name')!r}, "
                          f"not {model_id!r} (Strata has no flag for the name, so the file must match)")
    args = data.get("args") if isinstance(data.get("args"), list) else []
    args = tuple(str(a) for a in args)
    native = strata_arg(args, "--native")
    max_context = strata_arg(args, "--max-context")
    if max_context is not None and not (max_context.isdigit() and int(max_context) > 0):
        raise ConfigError(f"{model_path}: config {path!r} passes --max-context {max_context!r}, not a positive integer")
    log = data.get("log") if isinstance(data.get("log"), str) else None
    tokenizer = data.get("tokenizer") if isinstance(data.get("tokenizer"), str) else None
    parallel = data.get("parallel")
    parallel = parallel if isinstance(parallel, int) and not isinstance(parallel, bool) and parallel > 0 else None
    return StrataRef(config=path, log=log, native=native, vision=bool(data.get("vision")), parallel=parallel,
                     template=os.path.join(tokenizer, "chat_template.jinja") if tokenizer else None,
                     max_context=int(max_context) if max_context is not None else STRATA_DEFAULT_MAX_CONTEXT,
                     args=args, sha256=hashlib.sha256(raw).hexdigest(), **_strata_engine_args(args, data))


def _strata_engine_args(args: tuple[str, ...], data: dict[str, Any]) -> dict[str, Any]:
    """The StrataRef fields read from the engine args (generate.cpp's parse, through strata_arg)."""
    cache = strata_arg(args, "--expert-cache")
    reserve = strata_arg(args, "--vram-reserve-mib")
    batch = strata_arg(args, "--batch", "--slots")
    env = data.get("env") if isinstance(data.get("env"), dict) else {}
    batch_mtp_env = str(env.get("STRATA_BATCH_MTP", ""))
    return {"kv": strata_arg(args, "--kv"),
            "expert_cache": 0 if cache is None else -1 if cache == "auto" else c_atoi(cache),
            "vram_reserve_mib": c_atoi(reserve) if reserve is not None else None,
            "mtp": strata_arg(args, "--mtp"),
            "resident_experts": "--resident-experts" in args,
            "batch": c_atoi(batch) if batch is not None else None,
            "batch_mtp": "--batch-mtp" in args or batch_mtp_env not in ("", "0")}


# ---------------------------------------------------------------------------
# Resolved config
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelCfg:
    """
    One configured model, resolved against its engine

    args is the model's own [args] exactly as written, handed to llama-server
    as the model's preset section under the engine defaults' [*]
    (replicas.preset_ini); facts are the typed keys read from the router's
    merged view of the two (merge_args).
    """
    id: str
    path: str # the models/<id>.toml it came from
    engine: str
    engine_cfg: LlamaCppEngine | StrataEngine
    gpus: GpuSpec | list[GpuSpec] | None = None
    instances: int = 1
    args: dict[str, Scalar] = field(default_factory=dict)
    facts: PresetFacts = field(default_factory=PresetFacts)
    openai: ModelAddon = field(default_factory=ModelAddon)
    strata: StrataRef | None = None

    @property
    def is_strata(self) -> bool:
        return isinstance(self.engine_cfg, StrataEngine)

    def defaults(self) -> dict[str, Scalar]:
        """The engine's defaults, the preset's [*] (empty for Strata)."""
        return dict(self.engine_cfg.defaults) if isinstance(self.engine_cfg, LlamaCppEngine) else {}

    def merged_args(self) -> dict[str, Scalar]:
        """The router's merged view: engine defaults under [args] (empty for Strata; see merge_args)."""
        if not isinstance(self.engine_cfg, LlamaCppEngine):
            return {}
        return merge_args(self.engine_cfg.defaults, self.args)

    def context_window(self, n_ctx_train: int | None = None) -> int | None:
        """
        The per-request context the engine gives this model, capped at its training context

        Args:
            n_ctx_train (int | None): The weights' <arch>.context_length (None: unread)

        Returns:
            Strata's --max-context, or the preset's window (PresetFacts.context_window); None when unknown
        """
        if self.strata is not None:
            return min(self.strata.max_context, n_ctx_train) if n_ctx_train else self.strata.max_context
        return self.facts.context_window(n_ctx_train)

    @property
    def jinja(self) -> bool:
        """Whether the engine renders the model's chat template (llama-server: on unless turned off; Strata: always)."""
        if self.strata is not None:
            return True
        return not self.facts.no_jinja and self.facts.jinja is not False

    def template_source(self) -> tuple[str, str | None] | None:
        """
        Where the chat template the engine renders comes from

        Returns:
            ("file", path) for a chat-template-file or a Strata pack template,
            ("header", None) for the weights' tokenizer.chat_template, or None
            when the router cannot render it (jinja off, a builtin chat-template)
        """
        if not self.jinja:
            return None
        if self.strata is not None:
            if self.strata.template and os.path.isfile(self.strata.template):
                return ("file", self.strata.template)
            return ("header", None)
        if self.facts.chat_template_file:
            return ("file", self.facts.chat_template_file)
        if self.facts.chat_template:
            return None
        return ("header", None)


@dataclass(frozen=True)
class LoadedConfig:
    """Everything the router reads from router.toml and models/, validated once at startup."""
    router: RouterSettings
    engines: dict[str, LlamaCppEngine | StrataEngine]
    models: dict[str, ModelCfg] # by id, in file-name order
    router_path: str = ""
    models_dir: str = ""
    api_keys: ApiKeys | None = None # None: no api_keys_file, every route is open

    @property
    def warnings(self) -> list[str]:
        """The log lines for [openai] keys the report ignores (overlay_warnings), every model in order."""
        return [line for m in self.models.values() for line in overlay_warnings(m)]

    def models_dict(self) -> dict[str, dict[str, Any]]:
        """
        Every model's [openai] table as plain dicts, exactly the keys the file set

        The report builders (api_addon, ollama_compat) take dicts; dumping with
        exclude_unset hands them the file's own shape, now known to be valid.

        Returns:
            A {model_id: entry} map with an entry for every configured model
        """
        return {mid: m.openai.model_dump(exclude_unset=True) for mid, m in self.models.items()}


# [router] keys a reload refuses to change: the listener's port, the replicas' port range and the GPU
# count every lock and placement is sized by. Every other [router] key is a live tunable.
RESTART_ONLY_KEYS = ("api_port", "llm_base_port", "NUM_GPUS")


@dataclass(frozen=True)
class ConfigDiff:
    """
    What a reload changes, model by model (diff_configs)

    affected are the configured models whose spawn changed (their own file
    outside [openai], their engine's entry, a Strata JSON's bytes), removed
    included: their replicas must go before the new config applies.
    openai_only changed [openai] alone and apply with no unload.
    """
    affected: frozenset[str]
    removed: frozenset[str]
    added: frozenset[str]
    openai_only: frozenset[str]
    engines_changed: frozenset[str]


def _spawn_shape(cfg: ModelCfg) -> ModelCfg:
    """Everything of cfg that shapes its replicas' spawn: all but the [openai] overlay."""
    return replace(cfg, openai=ModelAddon())


def diff_configs(old: LoadedConfig, new: LoadedConfig) -> ConfigDiff:
    """
    Compares two loaded configs for a reload

    Raises:
        RestartRequired: If a restart-only [router] key changed, naming it
    """
    changed = [k for k in RESTART_ONLY_KEYS if getattr(old.router, k) != getattr(new.router, k)]
    if changed:
        raise RestartRequired(f"{new.router_path}: [router] " + ", ".join(
            f"{k} {getattr(old.router, k)!r} -> {getattr(new.router, k)!r}" for k in changed)
            + " only applies at a restart; the running config stays")
    removed = frozenset(old.models) - frozenset(new.models)
    added = frozenset(new.models) - frozenset(old.models)
    kept = [m for m in old.models if m in new.models]
    affected = removed | {m for m in kept if _spawn_shape(old.models[m]) != _spawn_shape(new.models[m])}
    openai_only = frozenset(m for m in kept if m not in affected and old.models[m].openai != new.models[m].openai)
    engines = frozenset(old.engines) | frozenset(new.engines)
    return ConfigDiff(affected=frozenset(affected), removed=removed, added=added, openai_only=openai_only,
                      engines_changed=frozenset(e for e in engines if old.engines.get(e) != new.engines.get(e)))


def _format_errors(path: str, exc: ValidationError) -> str:
    """
    Renders a ValidationError as one line per bad key, prefixed by the file

    Args:
        path (str)              : The file that failed
        exc (ValidationError)   : The error to render

    Returns:
        The message for ConfigError
    """
    lines = [f"{path}: invalid config"]
    seen: set[str] = set()
    for err in exc.errors():
        # A union's arms show up in the location: the engine type after engines.<name>, and one
        # error per scalar type under a preset table's key. Drop them; keep the first per key.
        parts = [str(p) for p in err["loc"]]
        if len(parts) >= 3 and parts[0] == "engines" and parts[2] in ("llama.cpp", "strata"):
            del parts[2]
        if len(parts) >= 3 and parts[-3] in ("args", "defaults") and parts[-1] in ("bool", "int", "float", "str"):
            del parts[-1]
        loc = ".".join(parts)
        if loc in seen:
            continue
        seen.add(loc)
        if err["type"] == "extra_forbidden":
            lines.append(f"  {loc}: unknown key")
        elif err["type"] == "missing":
            lines.append(f"  {loc}: required key missing")
        else:
            lines.append(f"  {loc}: {err['msg']} (got {err.get('input')!r})")
    return "\n".join(lines)


def _read_toml(path: str) -> dict[str, Any]:
    try:
        with open(path, "rb") as f:
            return tomllib.load(f)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"{path}: not valid TOML: {exc}") from exc
    except OSError as exc:
        raise ConfigError(f"{path}: cannot be read: {exc}") from exc


def models_dir_for(router_path: str) -> str:
    """
    Where the model files are looked for: MODELS_DIR, else models/ beside router.toml

    Args:
        router_path (str): The router.toml path

    Returns:
        The models directory (it may not exist)
    """
    return os.environ.get("MODELS_DIR") or os.path.join(os.path.dirname(os.path.abspath(router_path)), "models")


def _load_model(path: Path, engines: dict[str, LlamaCppEngine | StrataEngine]) -> ModelCfg:
    """
    Loads and resolves one models/<id>.toml

    Raises:
        ConfigError: If the file is malformed, names an unknown engine, or mixes the engines' keys
    """
    mid, where = path.stem, str(path)
    if not _MODEL_ID.fullmatch(mid):
        raise ConfigError(f"{where}: model id {mid!r} (the file name) may hold only letters, digits, '_', '.' and '-'")
    try:
        mf = ModelFile.model_validate(_read_toml(where))
    except ValidationError as exc:
        raise ConfigError(_format_errors(where, exc)) from exc
    engine = engines.get(mf.engine)
    if engine is None:
        raise ConfigError(f"{where}: engine {mf.engine!r} is not in router.toml's engines {sorted(engines)}")
    if isinstance(engine, StrataEngine):
        if mf.args is not None:
            raise ConfigError(f"{where}: [args] is for llama.cpp engines; a Strata model names its JSON with config")
        if not mf.config:
            raise ConfigError(f"{where}: engine {mf.engine!r} is Strata, which requires config = \"<engine JSON>\"")
        return ModelCfg(id=mid, path=where, engine=mf.engine, engine_cfg=engine, gpus=mf.gpus,
                        instances=mf.instances, openai=mf.openai, strata=_strata_ref(mid, where, mf.config))
    if mf.config is not None:
        raise ConfigError(f"{where}: config is for Strata engines; a llama.cpp model carries [args]")
    args = dict(mf.args or {})
    errors = _check_ini_table(where, "args", args)
    if errors:
        raise ConfigError("\n".join([f"{where}: invalid config", *errors]))
    facts = preset_facts(merge_args(engine.defaults, args))
    if facts.kv_unified_per_slot is None and (facts.auto_slots or (facts.unified and facts.parallel != 1)):
        if facts.auto_slots:
            why, fix = "np is unset, so llama-server picks the slot count and shares one KV pool across them", "np"
        else:
            why, fix = (f"kv-unified shares one KV pool across the {facts.parallel} slots",
                        "np = 1, or no-kv-unified = true")
        raise ConfigError(f"{where}: [args] {why}, which leaves no per-request window to report; "
                          f"set kv-unified-per-slot, or {fix}")
    return ModelCfg(id=mid, path=where, engine=mf.engine, engine_cfg=engine, gpus=mf.gpus,
                    instances=mf.instances, args=args, facts=facts, openai=mf.openai)


def overlay_warnings(cfg: ModelCfg) -> list[str]:
    """
    The [openai] keys this model sets that /v1/models ignores, because the engine and files decide them

    Context comes from the preset (or Strata's --max-context) capped at the
    weights' training context, the modalities from the weights and mmproj
    headers, max_output_tokens from n-predict when it is set, the supported
    parameters from the engine and the chat template. The [openai]
    value is only a fallback for when nothing can be derived (an unreadable
    weights file, a chat template the router cannot render). tokenizer stays an
    override and is not listed.

    Returns:
        One "[ROUTER] ..." line per ignored key
    """
    oa = cfg.openai
    ignored: list[tuple[str, str]] = []
    if oa.context_length is not None:
        source = "Strata's --max-context" if cfg.strata is not None else "the preset's c, np, kv-unified-per-slot"
        ignored.append((f"context_length = {oa.context_length}",
                        f"the window comes from {source}, capped at the weights' n_ctx_train"))
    if oa.max_output_tokens is not None and cfg.facts.n_predict is not None and cfg.facts.n_predict > 0:
        ignored.append((f"max_output_tokens = {oa.max_output_tokens}", f"n-predict = {cfg.facts.n_predict} wins"))
    # a template the router cannot render (a builtin chat-template) leaves [openai].parameters in use
    if oa.parameters is not None and (not cfg.jinja or cfg.template_source() is not None):
        ignored.append(("parameters", "derived from the engine and the chat template"))
    if oa.architecture is not None:
        for key in ("modality", "input_modalities", "output_modalities"):
            if key in oa.architecture.model_fields_set:
                ignored.append((f"architecture.{key}", "read from the weights' and mmproj headers"))
    return [f"[ROUTER] {cfg.path}: [openai].{what} is ignored ({why}); remove it" for what, why in ignored]


def load_config(router_path: str, models_dir: str | None = None) -> LoadedConfig:
    """
    Loads and validates router.toml and every models/<id>.toml

    Args:
        router_path (str)          : router.toml
        models_dir (str | None)    : the model files' directory, defaulting to models_dir_for(router_path)

    Returns:
        The validated config

    Raises:
        ConfigError: If a file is malformed, carries an unknown key, or references something that does not exist
    """
    try:
        rf = RouterFile.model_validate(_read_toml(router_path))
    except ValidationError as exc:
        raise ConfigError(_format_errors(router_path, exc)) from exc
    errors: list[str] = []
    for name, engine in rf.engines.items():
        if isinstance(engine, LlamaCppEngine):
            errors += _check_ini_table(router_path, f"engines.{name}.defaults", engine.defaults)
        for key in engine.env:
            if key in engine.mask_keys():
                errors.append(f"  engines.{name}.env.{key}: the router sets this per replica from the model's gpus"
                              f"{' and the engine vulkan_devices' if key.startswith('GGML_VK') else ''}; remove it")
            elif key in API_KEY_VARS:
                errors.append(f"  engines.{name}.env.{key}: the router sets the engines' API key itself, "
                              f"so only it can reach a replica; remove it")
    if errors:
        raise ConfigError("\n".join([f"{router_path}: invalid config", *errors]))

    models_dir = models_dir or models_dir_for(router_path)
    if not os.path.isdir(models_dir):
        raise ConfigError(f"{models_dir}: the models directory does not exist")
    models: dict[str, ModelCfg] = {}
    for path in sorted(Path(models_dir).glob("*.toml")):
        cfg = _load_model(path, rf.engines)
        models[cfg.id] = cfg
    if not models:
        raise ConfigError(f"{models_dir}: no models/<id>.toml files")
    # Each engine's vulkan_devices is checked against its models' resolved GPUs in
    # replicas.Placement.from_config, which knows the GPU count.
    api_keys = None
    if rf.router.api_keys_file is not None:
        api_keys = load_api_keys(keys_path_for(router_path, rf.router.api_keys_file))
    return LoadedConfig(router=rf.router, engines=dict(rf.engines), models=models,
                        router_path=router_path, models_dir=models_dir, api_keys=api_keys)
