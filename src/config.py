"""
One typed loader for the router's three config files

config.json (router + per-model placement) and models.json (the /v1/models
addon layer) are owned by the router, so they are validated strictly: frozen
Pydantic models with extra="forbid", so a misspelled key is a startup error that
names the key and the file instead of a silent no-op. The presets INI is
llama.cpp's format and is handed to llama-server by path; the loader only parses
the keys the router itself reads and leaves every other key to llama.cpp.
"""

from __future__ import annotations

import configparser
import json
import os
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, NonNegativeFloat, NonNegativeInt, PositiveInt, ValidationError, field_validator, model_validator

# Kept in step with api_addon.STANDARD_EFFORTS / DISABLE_KEYWORDS, which report them.
Effort = Literal["minimal", "low", "medium", "high", "xhigh", "max"]
DisableKeyword = Literal["none", "lowest", "qwen"]
GpuSpec = int | str


class ConfigError(Exception):
    """A config file failed to load; the message names the file and every bad key."""


class _Strict(BaseModel):
    """Base for router-owned config: unknown keys rejected, values immutable."""
    model_config = ConfigDict(extra="forbid", frozen=True)


# ---------------------------------------------------------------------------
# config.json
# ---------------------------------------------------------------------------


class RouterSettings(_Strict):
    """Scheduler tunables from config.json's ROUTER section; every key optional."""
    HEALTH_CHECK_INTERVAL: NonNegativeFloat = 1.0 # seconds between health polls
    HEALTH_CHECK_TIMEOUT: NonNegativeFloat = 30.0 # max seconds to wait for /health
    UNLOAD_POLL_INTERVAL: NonNegativeFloat = 0.5 # seconds between polls waiting for unload to finish
    UNLOAD_POLL_TIMEOUT: NonNegativeFloat = 60.0 # max seconds to wait for all models to unload
    LOAD_POLL_INTERVAL: NonNegativeFloat = 1.0 # seconds between polls waiting for model to load
    LOAD_POLL_TIMEOUT: NonNegativeFloat = 120.0 # max seconds to wait for a model to finish loading
    START_RETRIES: PositiveInt = 3 # attempts per instance on start()
    GRACEFUL_KILL_TIMEOUT: NonNegativeFloat = 5.0 # seconds to wait after SIGTERM before SIGKILL
    MAX_MODELS_PER_GPU: PositiveInt = 1 # resident-model cap PER GPU (not global)
    EVICTION_POLICY: Literal["lru", "fifo"] = "lru" # "lru" (last request) or "fifo" (load time)
    EVICTION_COOLDOWN: NonNegativeFloat = 0.0 # seconds a freshly loaded model is protected from eviction (0 disables); read from P4 on
    QUEUE_FORCE_LOAD_TIMEOUT: NonNegativeFloat = 300.0 # seconds a queued request may starve before its model is force-loaded
    QUEUE_HEAD_GRACE: NonNegativeFloat = 0.0 # seconds a blocked head tolerates cache hits jumping it (0 = arrival order is absolute)
    NUM_GPUS: PositiveInt | None = None # override for GPU detection
    STRICT_OPENAI_MODELS: bool = False # public /v1/models rows carry only OpenAI Model fields
    VULKAN_DEVICES: list[NonNegativeInt] | None = None # router GPU i -> Vulkan device index; None leaves GGML_VK_VISIBLE_DEVICES inherited

    @field_validator("EVICTION_POLICY", mode="before")
    @classmethod
    def _lower_policy(cls, v: Any) -> Any:
        return v.lower() if isinstance(v, str) else v


class ModelCfg(_Strict):
    """
    One model's entry in config.json's LLM section

    The optional executable overrides the global one, so a model can run a
    different llama.cpp build. engine "strata" runs Strata's serve/server.py
    under the venv's python instead of llama-server; strata-server defaults to
    <venv>/../serve/server.py.
    """
    num_instance: PositiveInt = 1
    gpus: GpuSpec | list[GpuSpec] | None = None # None -> [0]; -1 / "all" / "*" -> every GPU
    llama_server_executable: str | None = Field(None, alias="llama-server-executable")
    engine: Literal["llama.cpp", "strata"] = "llama.cpp"
    venv: str | None = None
    strata_server: str | None = Field(None, alias="strata-server")
    strata_config: str | None = Field(None, alias="strata-config")

    @field_validator("gpus")
    @classmethod
    def _gpu_ids(cls, v: GpuSpec | list[GpuSpec] | None) -> GpuSpec | list[GpuSpec] | None:
        # Range checks need the detected GPU count, so they stay in LLMRouter._resolve_gpus.
        for item in v if isinstance(v, list) else [v]:
            if isinstance(item, str) and item.strip().lower() not in ("all", "*"):
                raise ValueError(f"gpu id {item!r} is not an int, -1, 'all' or '*'")
            if isinstance(item, int) and item < -1:
                raise ValueError(f"gpu id {item} is negative (only -1, meaning all, is allowed)")
        return v

    @model_validator(mode="after")
    def _strata_has_config(self) -> ModelCfg:
        if self.is_strata and not self.strata_config:
            raise ValueError("engine 'strata' requires strata-config")
        return self

    @property
    def is_strata(self) -> bool:
        return self.engine == "strata"


class RouterConfig(_Strict):
    """config.json: the models the router may load, where, and the scheduler's knobs."""
    LLM: dict[str, ModelCfg]
    api_port: int = Field(8000, alias="API-port")
    llm_base_port: int = Field(alias="LLM-base-port")
    llama_server_executable: str = Field(alias="llama-server-executable")
    router: RouterSettings = Field(default_factory=RouterSettings, alias="ROUTER")


# ---------------------------------------------------------------------------
# models.json
# ---------------------------------------------------------------------------


class Architecture(_Strict):
    """OpenRouter's architecture block, overlaid onto the upstream row."""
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
    """One model's models.json entry: the fields the router adds to /v1/models."""
    architecture: Architecture | None = None
    context_length: PositiveInt | None = None
    max_output_tokens: PositiveInt | None = None
    reasoning_effort: ReasoningEffort | None = None
    pricing: Pricing | None = None
    parameters: list[str] | None = None
    param_tags: list[str] | None = None


class ModelsFile(_Strict):
    """models.json: model id -> addon entry."""
    models: dict[str, ModelAddon]


# ---------------------------------------------------------------------------
# presets INI (llama.cpp passthrough)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PresetFacts:
    """The preset keys the router reads for one model, after [*] fallback."""
    model: str | None = None
    ctx_size: int | None = None # "c" / "ctx-size"
    parallel: int | None = None # "np" / "parallel"
    cram: int | None = None # "cram" / "cache-ram", MiB
    mmproj: str | None = None # multimodal projector file; blank is "not set"

    @property
    def context_window(self) -> int | None:
        """
        The per-request context: llama.cpp splits -c evenly across --parallel slots

        Returns:
            floor(ctx_size / parallel), parallel defaulting to 1, or None without a ctx-size
        """
        if self.ctx_size is None:
            return None
        return self.ctx_size // max(self.parallel or 1, 1)


_PRESET_KEYS: dict[str, tuple[str, ...]] = {
    "model": ("model", "m"),
    "ctx_size": ("c", "ctx-size"),
    "parallel": ("np", "parallel"),
    "cram": ("cram", "cache-ram"),
    "mmproj": ("mmproj",),
}


def load_presets(path: str, model_ids: list[str]) -> dict[str, PresetFacts]:
    """
    Parses the keys the router reads out of the presets INI

    Each model's section overrides the [*] global, and either spelling of a key
    is accepted. Every other key is llama.cpp's and is not read here. A missing
    or unparseable file, or an unparseable value, is logged and treated as
    unset, as llama-server reports it on its own when it reads the file.

    Args:
        path (str)              : The presets INI path
        model_ids (list[str])   : The configured models to resolve facts for

    Returns:
        A {model_id: PresetFacts} map with an entry for every configured model
    """
    parser = configparser.ConfigParser(inline_comment_prefixes=("#", ";"), strict=False)
    try:
        read = parser.read(path)
    except configparser.Error as exc:
        print(f"[ROUTER] could not parse presets {path!r}: {exc}", flush=True)
        read = []
    if not read:
        return {mid: PresetFacts() for mid in model_ids}

    def value(model_id: str, keys: tuple[str, ...], raw: bool = False) -> str | None:
        for section in (model_id, "*"):
            for key in keys:
                if parser.has_option(section, key):
                    return parser.get(section, key, raw=raw)
        return None

    facts: dict[str, PresetFacts] = {}
    for mid in model_ids:
        found: dict[str, Any] = {}
        for name, keys in _PRESET_KEYS.items():
            # A path may hold a literal "%", which interpolation would reject.
            raw = value(mid, keys, raw=(name == "mmproj"))
            if raw is None:
                continue
            if name == "model":
                found[name] = raw
                continue
            if name == "mmproj":
                if raw.strip():
                    found[name] = raw.strip()
                continue
            try:
                found[name] = int(raw)
            except ValueError:
                print(f"[ROUTER] presets {path!r} [{mid}]: {keys[0]} = {raw!r} is not an int, ignoring", flush=True)
        facts[mid] = PresetFacts(**found)
    return facts


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LoadedConfig:
    """Everything the router reads from its config files, validated once at startup."""
    router: RouterConfig
    models: dict[str, ModelAddon] = field(default_factory=dict)
    presets: dict[str, PresetFacts] = field(default_factory=dict)
    models_path: str | None = None # the models.json actually read, if any

    def models_dict(self) -> dict[str, dict[str, Any]]:
        """
        The models.json content as plain dicts, exactly the keys the file set

        The report builders (api_addon, ollama_compat) take dicts; dumping with
        exclude_unset hands them the file's own shape, now known to be valid.

        Returns:
            A {model_id: entry} map
        """
        return {mid: m.model_dump(exclude_unset=True) for mid, m in self.models.items()}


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
    for err in exc.errors():
        loc = ".".join(str(p) for p in err["loc"])
        if err["type"] == "extra_forbidden":
            lines.append(f"  {loc}: unknown key")
        elif err["type"] == "missing":
            lines.append(f"  {loc}: required key missing")
        else:
            lines.append(f"  {loc}: {err['msg']} (got {err.get('input')!r})")
    return "\n".join(lines)


def _read_json(path: str) -> Any:
    try:
        with open(path, "r") as f:
            return json.load(f)
    except json.JSONDecodeError as exc:
        raise ConfigError(f"{path}: not valid JSON: {exc}") from exc
    except (OSError, UnicodeDecodeError) as exc:
        raise ConfigError(f"{path}: cannot be read: {exc}") from exc


def models_path_for(router_config_path: str) -> str:
    """
    Where models.json is looked for: MODELS_CONFIG_PATH, else beside config.json

    Args:
        router_config_path (str): The config.json path

    Returns:
        The models.json path (it may not exist)
    """
    return os.environ.get("MODELS_CONFIG_PATH") or os.path.join(os.path.dirname(router_config_path), "models.json")


def load_config(router_config_path: str, presets_path: str, models_path: str | None = None) -> LoadedConfig:
    """
    Loads and validates config.json, models.json and the presets INI

    models.json is optional: a missing file means no addon layer. A present one
    that fails to parse or validate is a startup error, like config.json.

    Args:
        router_config_path (str)    : config.json
        presets_path (str)          : the presets INI handed to llama-server
        models_path (str | None)    : models.json, defaulting to models_path_for(router_config_path)

    Returns:
        The validated config

    Raises:
        ConfigError: If config.json or models.json is malformed or carries an unknown key
    """
    try:
        router = RouterConfig.model_validate(_read_json(router_config_path))
    except ValidationError as exc:
        raise ConfigError(_format_errors(router_config_path, exc)) from exc

    models: dict[str, ModelAddon] = {}
    models_path = models_path or models_path_for(router_config_path)
    read_models: str | None = None
    if os.path.exists(models_path):
        raw = _read_json(models_path)
        try:
            models = ModelsFile.model_validate({"models": raw}).models
        except ValidationError as exc:
            # Drop the wrapper key so locations read as they do in the file.
            raise ConfigError(_format_errors(models_path, exc).replace("  models.", "  ")) from exc
        read_models = models_path
        unknown = sorted(set(models) - set(router.LLM))
        if unknown:
            print(f"[ROUTER] {models_path}: entries for models not in config.json LLM, unused: {unknown}", flush=True)

    presets = load_presets(presets_path, list(router.LLM))
    return LoadedConfig(router=router, models=models, presets=presets, models_path=read_models)
