"""
P3-4 footprint estimator: ``estimate(model_id, config) -> Estimate``.

Advisory only: nothing here changes a decision, and nothing asks a process.
The projection is a sum of terms, one per row of ``docs/scheduler-budgets.md``'s
table, per tier, each carrying the rule that produced it and the numbers it
read, so P3-7's diff against llama.cpp's fit oracle can say which term is
wrong. The GGUF facts come from P3-3's reader (``footprint.gguf_meta``); the
weights are tensor bytes, never param x quant arithmetic. Preset values come
from ``ModelCfg.facts``; a Strata model's from its engine JSON's args.

Tiers: ``vram`` (the device), ``host`` (anonymous RAM: RssAnon + Swap, what
P3-2 gates hard) and ``mapped`` (file-backed pages, page cache, reclaimable:
tracked, never gated). A term's ``mib`` is ``None`` when it is not estimated
here: read from the engine (Strata's expert cache, P3-5) or measured, not
derived (misc). ``Estimate.total(tier)`` sums the known terms only;
``unknown(tier)`` lists the rest.

**llama.cpp** (full offload assumed: the router's presets set ``ngl = 99``):

- ``dense_weights``: every tensor that is not a routed expert (``*_exps``)
  and not in the trailing ``nextn_predict_layers`` blocks. ``token_embd.weight``
  (and a ``per_layer_token_embd.weight``) stays on the host, the rest is
  ``vram``. Host-side weights are ``mapped`` under ``load-mode`` auto / mmap /
  mmap+mlock (llama.cpp's default is auto: mmap), else ``host``.
- ``experts``: the ``*_exps`` tensors outside the MTP blocks; those of blocks
  ``< n-cpu-moe`` (every block under ``cpu-moe``) on the host tier, the rest
  ``vram``.
- ``mtp``: the trailing ``nextn_predict_layers`` blocks, loaded (``vram``) only
  when ``spec-type`` names ``draft-mtp``, as its own draft context (it shares
  the main model's ``token_embd``); plus a separate draft model's (``md``)
  tensor bytes, its ``token_embd`` on the host tier like the main model's.
  0 otherwise; the host-tier ``mtp`` term is always there (0 without ``md``).
- ``mmproj``: the mmproj file's tensor bytes, ``vram`` unless
  ``mmproj-offload = false`` / ``no-mmproj-offload``, then ``host``.
- KV, per layer, from the attention pattern (only blocks outside the MTP ones):
  cells: ``n_ctx = pad256(c)`` (``c`` unset: ``np x kv-unified-per-slot``
  when that is set, else the training context); unified (``kv-unified``, or
  ``np`` auto, which llama-server makes 4 slots and unified) keeps one stream
  of ``n_ctx`` cells, otherwise ``np`` streams of ``pad256(n_ctx // np)``
  (``src/llama-context.cpp:377-392``).
  - ``kv_full``: Σ over the full-attention layers of
    ``n_head_kv[i] x (key_length x bytes(ctk) + value_length x bytes(ctv)) x cells``.
  - ``kv_swa``: the same over the sliding-window layers, with each stream capped
    at ``pad256(min(stream, n_swa x (np if unified else 1) + n_ubatch))``
    (``src/llama-kv-cache-iswa.cpp:73``); ``swa-full`` gives them the full size.
    A file with a window but no pattern counts its layers as full (an
    overestimate, noted).
  - ``kv_recurrent``: Σ over the recurrent layers of
    ``np x (n_embd_r + n_embd_s) x 4`` (f32 state), ``n_embd_r = (conv_kernel - 1)
    x (inner_size + 2 x group_count x state_size)``, ``n_embd_s = state_size x
    inner_size`` (``src/llama-hparams.cpp:208-250``): fixed, independent of context.
  - ``kv_draft``: the draft context's KV (the MTP blocks', or a draft model's
    attention layers and recurrent state) at ``ctkd`` / ``ctvd`` (default f16),
    over the main context's cells and slots (``common_base_params_to_speculative``
    copies ``n_ctx``, ``np`` and ``kv-unified``).
- ``compute``: ``vram`` by a stated crude rule, the f32 logits of one ubatch
  (``n_ubatch x n_vocab x 4``, ``n_ubatch = min(ub, b)``, defaults 512 and
  2048); llama.cpp sizes the real buffer from the graph, so P3-7 shows the
  error. The ``host`` compute buffer is not estimated (``None``).
- ``misc``: ``vram``, ``None``: runtime context, allocator slack; measured, not derived.

Bytes per cache element: f32 4, f16 2, bf16 2, q8_0 34/32, q4_0 18/32,
q4_1 20/32, q5_0 22/32, q5_1 24/32, iq4_nl 18/32.

**Strata** (its own engine, not llama.cpp's allocator): the fixed terms plus
the residual its reserve implies (phased-plan, P3 scope), from the engine
JSON's args and its ``--native`` GGUF (a model with none is a ValueError).
``parallel`` is the JSON's (default 1), the cells ``--max-context``.

- ``dense_weights``: ``vram``, every dense tensor but the n-gram table,
  ``token_embd`` included (where Strata keeps it is not read here: noted).
- ``ngram_table``: ``mapped``, ``per_layer_token_embd.weight`` (``--ple-gguf``):
  never VRAM.
- ``experts``: ``vram`` is engine-reported (``mib`` None, source
  ``engine (P3-5)``) whenever ``--expert-cache`` is on: ``auto`` takes what is
  free once the weights and KV are in, less ``--vram-reserve-mib`` (default
  700), the prompt path's buffers and the draft head
  (``src/program/generate.cpp:4337-4347``), so it is the residual
  ``Estimate.expert_residual_mib(free)`` gives, and ``vram_reserve_mib`` is set;
  a slot count N is N blobs of a size the engine knows. Off (the default):
  0. The table itself (the ``*_exps`` tensors) is ``mapped`` (read from the
  files), or ``host`` with ``mib`` None under ``--resident-experts`` (the
  experts the VRAM cache does not hold, copied into RAM); its size is in
  ``inputs["expert_table_mib"]``.
- ``mtp``: ``vram``, engine-reported (None) with ``--mtp`` (the sizing line's
  ``+N MiB for the draft head``), 0 without.
- ``kv_full``: the full-attention layers' ``n_head_kv x (key_length +
  value_length) x bytes(--kv) x max_context x parallel``; ``--kv`` fp16 2,
  int8 1 + 2/64 (an fp16 scale per 64 values: Strata's 1,056 B per cell for
  2 x 512 values), q4_0 (or q4) 18/32, k8v4 int8 K + q4_0 V
  (``generate.cpp:668-673``). Whether compressed attention
  (``attention.compress_ratios``) and the indexer shrink it is Strata's and not
  read from the files: noted, never guessed.
- ``kv_recurrent``: llama.cpp's rule (f32 state x parallel), assumed: noted.
- ``compute``: ``vram``, the reserve: what the auto cache leaves for graphs,
  the hit scratch and the head.
- ``misc``: ``vram``, None.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Mapping

from config import LoadedConfig, ModelCfg
from footprint.gguf_meta import GGUFMeta, read_gguf_meta

MiB = 1 << 20

Tier = Literal["vram", "host", "mapped"]
TIERS: tuple[Tier, ...] = ("vram", "host", "mapped")

# One per row of scheduler-budgets.md's table (KV split by attention pattern),
# plus Strata's n-gram table. P3-6 and P3-7 key on these names: keep them stable.
TERM_NAMES = ("dense_weights", "experts", "mtp", "mmproj", "kv_full", "kv_swa", "kv_recurrent", "kv_draft",
              "compute", "misc", "ngram_table")

# bytes per element of a llama.cpp KV cache type (ggml's block size / block bytes)
CACHE_TYPE_BYTES: dict[str, float] = {
    "f32": 4.0, "f16": 2.0, "bf16": 2.0,
    "q8_0": 34 / 32, "q4_0": 18 / 32, "q4_1": 20 / 32, "q5_0": 22 / 32, "q5_1": 24 / 32, "iq4_nl": 18 / 32,
}

KV_PAD = 256 # llama.cpp pads n_ctx and each stream to 256 cells
DEFAULT_N_BATCH = 2048
DEFAULT_N_UBATCH = 512
AUTO_PARALLEL = 4 # llama-server's slot count for np auto (tools/server/server.cpp), unified

Reader = Callable[[str], GGUFMeta]


@dataclass(frozen=True)
class Term:
    """
    One budget term on one tier

    name is one of TERM_NAMES and (name, tier) is unique within an Estimate.
    mib is None when the term is not estimated here (engine-reported, or
    measured, not derived). rule is the rule with its inputs filled in, in
    words a reader can check; source names where the inputs came from
    ("gguf", "preset", "strata args", "engine (P3-5)", "measured", "rule");
    inputs are the numbers the rule used, for P3-7's diff.
    """
    name: str
    tier: Tier
    mib: float | None
    rule: str
    source: str
    inputs: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "tier": self.tier, "mib": self.mib, "rule": self.rule,
                "source": self.source, "inputs": dict(self.inputs)}


@dataclass(frozen=True)
class Estimate:
    """
    A model's projected footprint, term by term

    engine is "llama.cpp" or "strata". notes are what the estimate does not
    know and says so (a caveat per line). vram_reserve_mib is Strata's
    --vram-reserve-mib when its expert cache sizes itself (None otherwise).
    """
    model: str
    engine: str
    terms: tuple[Term, ...]
    notes: tuple[str, ...] = ()
    vram_reserve_mib: int | None = None

    def term(self, name: str, tier: Tier | None = None) -> Term:
        """The one term with this name (and tier, when the name is on several); KeyError when absent."""
        found = [t for t in self.terms if t.name == name and (tier is None or t.tier == tier)]
        if len(found) != 1:
            raise KeyError(f"{self.model}: {len(found)} terms named {name!r}" + (f" on {tier}" if tier else ""))
        return found[0]

    def total(self, tier: Tier) -> float:
        """The sum of the known terms on a tier, MiB."""
        return sum(t.mib for t in self.terms if t.tier == tier and t.mib is not None)

    def unknown(self, tier: Tier) -> tuple[Term, ...]:
        """The terms on a tier that are not estimated here."""
        return tuple(t for t in self.terms if t.tier == tier and t.mib is None)

    def expert_residual_mib(self, free_vram_mib: float) -> float | None:
        """
        Strata's expert cache as its reserve implies it: what is free at its
        start, less the reserve, less the known VRAM terms (never below 0).
        None when the model has no self-sizing expert cache.
        """
        if self.vram_reserve_mib is None:
            return None
        return max(free_vram_mib - self.vram_reserve_mib - self.total("vram"), 0.0)

    def to_dict(self) -> dict[str, Any]:
        return {"model": self.model, "engine": self.engine, "terms": [t.to_dict() for t in self.terms],
                "totals": {tier: self.total(tier) for tier in TIERS},
                "unknown": {tier: [t.name for t in self.unknown(tier)] for tier in TIERS},
                "notes": list(self.notes), "vram_reserve_mib": self.vram_reserve_mib}


def cache_type_bytes(name: str | None) -> float:
    """Bytes per element of a KV cache type (None: f16); ValueError for a type not in CACHE_TYPE_BYTES."""
    raise NotImplementedError


def pad(n: int, to: int = KV_PAD) -> int:
    """n rounded up to a multiple of to."""
    return -(-n // to) * to


def estimate(model_id: str, config: LoadedConfig, *, read: Reader = read_gguf_meta) -> Estimate:
    """
    The projected footprint of one configured model

    Args:
        model_id (str): A model in config.models
        config (LoadedConfig): The loaded config
        read (Reader): The GGUF reader (P3-6 passes a cached one)

    Returns:
        The Estimate

    Raises:
        KeyError: If the model is not configured
        ValueError: If the model names no weights file, or an unreadable / unknown cache type
        OSError: If a file it names cannot be read (read_gguf_meta's errors pass through)
    """
    cfg = config.models[model_id]
    if cfg.is_strata:
        return _estimate_strata(cfg, read)
    return _estimate_llama(cfg, read)


def _estimate_llama(cfg: ModelCfg, read: Reader) -> Estimate:
    raise NotImplementedError


def _estimate_strata(cfg: ModelCfg, read: Reader) -> Estimate:
    raise NotImplementedError
