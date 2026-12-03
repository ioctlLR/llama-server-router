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
  ``vram``; a file with no ``output.weight`` (tied embeddings) also puts
  ``token_embd``'s bytes on ``vram``, the output layer's copy. Host-side weights are ``mapped`` under ``load-mode`` auto / mmap /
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
    A file with a window but no pattern takes llama.cpp's per-arch default
    (``SWA_ARCH_PATTERN``), else counts its layers as full (an overestimate, noted).
  - ``kv_recurrent``: Σ over the recurrent layers of
    ``np x (n_embd_r + n_embd_s) x 4`` (f32 state), ``n_embd_r = (conv_kernel - 1)
    x (inner_size + 2 x group_count x state_size)``, ``n_embd_s = state_size x
    inner_size`` (``src/llama-hparams.cpp:208-250``): fixed, independent of context.
  - ``kv_draft``: the draft context's KV (the MTP blocks', or a draft model's
    attention layers and recurrent state) at ``ctkd`` / ``ctvd`` (default f16),
    over the main context's cells and slots (``common_base_params_to_speculative``
    copies ``n_ctx``, ``np`` and ``kv-unified``). 0 for a draft model whose arch
    shares the main model's KV (``KV_SHARING_DRAFT_ARCHS``: Gemma 4's MTP
    assistant reads the main model's last full and sliding-window layers'
    cache, ``src/llama-model.cpp:3241-3252``).
- ``compute``: ``vram`` by a stated crude rule, the f32 logits of one ubatch
  (``n_ubatch x n_vocab x 4``, ``n_ubatch = min(ub, b)``, defaults 512 and
  2048); llama.cpp sizes the real buffer from the graph, so P3-7 shows the
  error. The ``host`` compute buffer is not estimated (``None``).
- ``misc``: ``vram``, ``None``: runtime context, allocator slack; measured, not derived.

Bytes per cache element: f32 4, f16 2, bf16 2, q8_0 34/32, q4_0 18/32,
q4_1 20/32, q5_0 22/32, q5_1 24/32, iq4_nl 18/32.

**Strata** (its own engine, not llama.cpp's allocator): the fixed terms plus
the residual its reserve implies (phased-plan, P3 scope), from the engine
JSON's args (``config.StrataRef``'s typed fields, read the way the engine
parses them: ``config.strata_arg``) and its ``--native`` GGUF (a model with
none is a ValueError). The slots are ``StrataRef.slots`` (the engine's rule),
the cells ``--max-context``.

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
  a slot count N is N blobs of a size the engine knows. Off (absent, or a
  value atoi reads as 0: ``generate.cpp:1753-1755``): 0. The table itself (the ``*_exps`` tensors) is ``mapped`` (read from the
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
- ``compute``: ``vram``, under the auto cache the reserve (what it leaves for
  graphs, the hit scratch and the head); otherwise None, measured: the reserve
  shapes only the auto cache.
- ``misc``: ``vram``, None.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Mapping, NamedTuple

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

# llama.cpp's sliding-window pattern by GGUF architecture, for a file that sets a window but writes
# no attention.sliding_window_pattern: the n of load_swa_pattern(ml, n) in src/models/<arch>.cpp
# (a layer is SWA when i % n < n - 1). Only the archs whose pattern is not dense-first.
SWA_ARCH_PATTERN: dict[str, int] = {
    "gpt-oss": 2, "gemma2": 2, "gemma3": 6, "gemma3n": 5, "gemma-embedding": 6, "cohere2": 4, "llama4": 4,
    "exaone4": 4, "olmo2": 4, "afmoe": 4, "plamo3": 8,
}

# Draft-model archs whose every layer reads the main model's KV instead of its own (the
# layer_share_cb in src/llama-model.cpp's create_memory), so the draft context adds no KV
KV_SHARING_DRAFT_ARCHS = frozenset({"gemma4-assistant"})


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
        start less the known VRAM terms, the reserve among them (it is the
        compute term), never below 0. The engine-reported draft head is not
        known until P3-5, so this overstates the cache by it. None when the
        model has no self-sizing expert cache.
        """
        if self.vram_reserve_mib is None:
            return None
        return max(free_vram_mib - self.total("vram"), 0.0)

    def to_dict(self) -> dict[str, Any]:
        return {"model": self.model, "engine": self.engine, "terms": [t.to_dict() for t in self.terms],
                "totals": {tier: self.total(tier) for tier in TIERS},
                "unknown": {tier: [t.name for t in self.unknown(tier)] for tier in TIERS},
                "notes": list(self.notes), "vram_reserve_mib": self.vram_reserve_mib}


def cache_type_bytes(name: str | None) -> float:
    """Bytes per element of a KV cache type (None: f16); ValueError for a type not in CACHE_TYPE_BYTES."""
    key = "f16" if name is None else name.lower()
    try:
        return CACHE_TYPE_BYTES[key]
    except KeyError:
        raise ValueError(f"unknown KV cache type {name!r} (known: {', '.join(sorted(CACHE_TYPE_BYTES))})") from None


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


_BLOCK = re.compile(r"blk\.(\d+)\.")
_EMBD = ("token_embd.weight", "per_layer_token_embd.weight")


def _block_index(name: str) -> int | None:
    """The block a tensor belongs to (its blk.N), None for a tensor outside the blocks."""
    m = _BLOCK.match(name)
    return int(m.group(1)) if m else None


def _n_head_kv(meta: GGUFMeta, i: int) -> int:
    """The KV head count of layer i (an int, or the list's entry)."""
    kv = meta.n_head_kv
    if kv is None:
        return meta.n_head or 1 # llama.cpp's default: as many KV heads as heads
    if isinstance(kv, list):
        return kv[i] if i < len(kv) else kv[-1]
    return kv


def _layer_kv_bytes(meta: GGUFMeta, i: int, k: float, v: float) -> float:
    """The KV bytes of one attention layer per cell: n_head_kv x (key_length x k + value_length x v)."""
    return _n_head_kv(meta, i) * (meta.key_length * k + meta.value_length * v)


def _ssm_state_bytes(meta: GGUFMeta) -> int | None:
    """(n_embd_r + n_embd_s) x 4, the f32 recurrent state of one layer per slot; None without the ssm sizes."""
    if None in (meta.ssm_conv_kernel, meta.ssm_inner_size, meta.ssm_state_size):
        return None
    n_embd_r = (meta.ssm_conv_kernel - 1) * (meta.ssm_inner_size + 2 * (meta.ssm_group_count or 0) * meta.ssm_state_size)
    n_embd_s = meta.ssm_state_size * meta.ssm_inner_size
    return (n_embd_r + n_embd_s) * 4


def _estimate_llama(cfg: ModelCfg, read: Reader) -> Estimate:
    """The llama.cpp projection (the module docstring's llama.cpp list), one (name, tier) term each, zeros included."""
    facts = cfg.facts
    if not facts.model:
        raise ValueError(f"{cfg.id}: the preset names no weights file (model)")
    meta = read(facts.model)
    host_tier: Tier = "mapped" if facts.load_mode in (None, "auto", "mmap", "mmap+mlock") else "host"
    notes: list[str] = []

    # -- weights: tensor bytes, by block and kind
    mtp_start, n_layer, draft_mtp = _mtp_span(meta, facts.spec_type)
    dense_vram, dense_host, experts_vram, experts_host, mtp_vram, tied = _main_weights(cfg, meta, mtp_start, draft_mtp)
    draft_meta, draft_vram, mtp_host = _draft_weights(cfg, read)
    mtp_vram += draft_vram

    # -- mmproj
    mmproj_tier: Tier = "host" if (facts.mmproj_offload is False or facts.no_mmproj_offload) else "vram"
    mmproj_bytes = sum(read(facts.mmproj).tensor_bytes.values()) if facts.mmproj else 0

    # -- cells: the context over the slots
    n_ctx, np, unified, stream, streams, cells, n_batch, n_ubatch = _cells(cfg, meta)

    # -- the main model's layers, by attention kind (blocks outside the MTP ones)
    full_layers, swa_layers, rec_layers, window, layer_note = _main_layer_kinds(meta, mtp_start)
    if layer_note:
        notes.append(layer_note)

    # -- KV
    k = cache_type_bytes(facts.ctk)
    v = cache_type_bytes(facts.ctv)
    kv_full = _kv_full(meta, full_layers, cells, k, v)
    kv_swa, swa_cells = _kv_swa(meta, swa_layers, stream, streams, cells, n_ubatch, np, unified, window, facts.swa_full, k, v)
    kv_rec, state_bytes, rec_note = _kv_recurrent(meta, rec_layers, np)
    if rec_note:
        notes.append(rec_note)

    # -- the draft context's KV: the MTP blocks' attention, or a draft model's layers
    kd = cache_type_bytes(facts.ctkd)
    vd = cache_type_bytes(facts.ctvd)
    kv_draft, draft_layers, draft_note = _kv_draft(meta, draft_meta, draft_mtp, mtp_start, n_layer, cells, np, kd, vd)
    kv_shared = draft_meta is not None and draft_meta.architecture in KV_SHARING_DRAFT_ARCHS
    if draft_note:
        notes.append(draft_note)

    # -- compute
    if meta.n_tokens is None:
        compute_vram: float | None = None
    else:
        compute_vram = n_ubatch * meta.n_tokens * 4 / MiB

    host_side = "mmap'd (page cache, reclaimable)" if host_tier == "mapped" else "read in (anonymous)"
    terms = (
        Term("dense_weights", "vram", dense_vram / MiB,
             (f"the non-expert tensors outside the MTP blocks, {dense_vram} B of tensor bytes, fully offloaded"
              + (f", token_embd's {tied} B among them as the tied output layer (no output.weight)" if tied else "")),
             "gguf", {"bytes": dense_vram, "tied_output_bytes": tied}),
        Term("dense_weights", host_tier, dense_host / MiB,
             f"the token embeddings stay on the host ({host_side} under load-mode {facts.load_mode!r}), {dense_host} B", "gguf",
             {"bytes": dense_host, "load_mode": facts.load_mode}),
        Term("experts", "vram", experts_vram / MiB,
             f"the routed-expert tensors of the blocks >= n-cpu-moe ({facts.n_cpu_moe}), {experts_vram} B", "gguf",
             {"bytes": experts_vram, "n_cpu_moe": facts.n_cpu_moe, "cpu_moe": facts.cpu_moe}),
        Term("experts", host_tier, experts_host / MiB,
             f"the routed-expert tensors of the blocks < n-cpu-moe ({facts.n_cpu_moe}; every block under cpu-moe), {host_side}, {experts_host} B", "gguf",
             {"bytes": experts_host, "n_cpu_moe": facts.n_cpu_moe, "cpu_moe": facts.cpu_moe}),
        Term("mtp", "vram", mtp_vram / MiB,
             (f"the MTP blocks' tensors, {mtp_vram} B, loaded as the draft context (spec-type names draft-mtp)"
              if draft_mtp else "the MTP blocks are not loaded (spec-type does not name draft-mtp)"), "gguf",
             {"bytes": mtp_vram, "spec_type": facts.spec_type}),
        Term("mtp", host_tier, mtp_host / MiB,
             f"the draft model's token embeddings stay on the host ({host_side}), {mtp_host} B", "gguf",
             {"bytes": mtp_host, "model_draft": facts.model_draft}),
        Term("mmproj", mmproj_tier, mmproj_bytes / MiB,
             (f"the mmproj file's {mmproj_bytes} B of tensor bytes, on the {mmproj_tier}"
              + (" (offload is off)" if mmproj_tier == "host" else "")), "gguf", {"bytes": mmproj_bytes}),
        Term("kv_full", "vram", kv_full,
             f"{len(full_layers)} full-attention layers x n_head_kv x (key {k} B + value {v} B per head) x {cells} cells", "rule",
             {"layers": full_layers, "cells": cells, "ctk": facts.ctk, "ctv": facts.ctv}),
        Term("kv_swa", "vram", kv_swa,
             (f"{len(swa_layers)} sliding-window layers x n_head_kv x ({k} + {v} B per head) x {swa_cells} cells"
              + (" (swa-full: the full context)" if facts.swa_full else f" (each stream capped at the {window}-token window + a ubatch)")), "rule",
             {"layers": swa_layers, "cells": swa_cells, "sliding_window": window, "swa_full": facts.swa_full}),
        Term("kv_recurrent", "vram", kv_rec,
             (f"{len(rec_layers)} recurrent layers x {np} slots x {state_bytes} B of f32 state, independent of the context"
              if rec_layers else "no recurrent layers"), "rule",
             {"layers": rec_layers, "parallel": np, "state_bytes": state_bytes}),
        Term("kv_draft", "vram", kv_draft,
             (f"the draft model ({draft_meta.architecture}) reads the main model's KV, so its {len(draft_layers)} attention layers add none"
              if kv_shared else
              f"the draft context's KV, {len(draft_layers)} attention layers x n_head_kv x ({kd} + {vd} B per head) x {cells} cells"
              + (" + its recurrent state" if draft_meta is not None else "")
              if draft_layers else "no draft context (neither draft-mtp nor a draft model)"), "rule",
             {"layers": draft_layers, "cells": cells, "ctkd": facts.ctkd, "ctvd": facts.ctvd, "shared": kv_shared}),
        Term("compute", "vram", compute_vram,
             f"crude rule: the f32 logits of one ubatch, {n_ubatch} x {meta.n_tokens} x 4 B", "rule",
             {"n_ubatch": n_ubatch, "n_vocab": meta.n_tokens}),
        Term("compute", "host", None, "the host compute buffer is not estimated: llama.cpp sizes it from the graph", "rule", {}),
        Term("misc", "vram", None, "the runtime context and allocator slack: measured, not derived", "measured", {}),
    )
    return Estimate(model=cfg.id, engine="llama.cpp", terms=terms, notes=tuple(notes))


def _mtp_span(meta: GGUFMeta, spec_type: str | None) -> tuple[int, int, bool]:
    """The MTP blocks' span: (the first MTP block (n_layer when there is none), n_layer, spec-type names draft-mtp)."""
    nextn = meta.nextn_predict_layers
    n_layer = meta.n_layer if meta.n_layer is not None else len(meta.layer_kinds)
    return n_layer - nextn, n_layer, "draft-mtp" in [t.strip() for t in (spec_type or "").split(",")]


class Weights(NamedTuple):
    """The main model's tensor bytes, by term and tier."""
    dense_vram: float # tied_output included
    dense_host: float # token_embd (and a per_layer_token_embd)
    experts_vram: float
    experts_host: float # the blocks < n-cpu-moe, every block under cpu-moe
    mtp_vram: float # the MTP blocks, under draft-mtp
    tied_output: int # token_embd's bytes again when the file has no output.weight


def _main_weights(cfg: ModelCfg, meta: GGUFMeta, mtp_start: int, draft_mtp: bool) -> Weights:
    """The main model's tensor bytes, by term (Weights)."""
    facts = cfg.facts
    dense_vram = dense_host = experts_vram = experts_host = mtp_vram = 0.0
    for name, size in meta.tensor_bytes.items():
        if name in _EMBD:
            dense_host += size
        elif (block := _block_index(name)) is not None and block >= mtp_start:
            if draft_mtp:  # the MTP blocks load only as the draft context
                mtp_vram += size
        elif "_exps" in name:
            if facts.cpu_moe or (facts.n_cpu_moe and block is not None and block < facts.n_cpu_moe):
                experts_host += size
            else:
                experts_vram += size
        else:
            dense_vram += size
    tied = _tied_output_bytes(meta)
    return Weights(dense_vram + tied, dense_host, experts_vram, experts_host, mtp_vram, tied)


def _draft_weights(cfg: ModelCfg, read: Reader) -> tuple[GGUFMeta | None, float, float]:
    """The draft model's tensor bytes: (its meta for the KV, the vram bytes, the host token embeddings); (None, 0.0, 0.0) without one."""
    if not cfg.facts.model_draft:
        return None, 0.0, 0.0
    draft_meta = read(cfg.facts.model_draft)
    mtp_host = 0.0
    mtp_vram = 0.0
    for name, size in draft_meta.tensor_bytes.items():
        if name in _EMBD:
            mtp_host += size
        else:
            mtp_vram += size
    return draft_meta, mtp_vram + _tied_output_bytes(draft_meta), mtp_host


class Cells(NamedTuple):
    """The KV cells llama.cpp allocates per layer, and the batch sizes (src/llama-context.cpp:332-392)."""
    n_ctx: int # pad256 of the context
    np: int # the slots (n_seq_max)
    unified: bool
    stream: int # cells per stream
    streams: int # 1 unified, else np
    cells: int # stream x streams
    n_batch: int
    n_ubatch: int


def _cells(cfg: ModelCfg, meta: GGUFMeta) -> Cells:
    """The context over the slots (Cells); ValueError without a context size."""
    facts = cfg.facts
    np = AUTO_PARALLEL if facts.auto_slots else (facts.parallel or 1)
    unified = facts.unified
    if facts.ctx_size and facts.ctx_size > 0:
        n_ctx = facts.ctx_size
    elif facts.kv_unified_per_slot:
        n_ctx = np * facts.kv_unified_per_slot
    elif meta.context_length:
        n_ctx = meta.context_length
    else:
        raise ValueError(f"{cfg.id}: no context size (c unset, no kv-unified-per-slot, no training context in the file)")
    n_ctx = pad(n_ctx)
    if unified:
        stream = cells = n_ctx
        streams = 1
    else:
        stream = pad(n_ctx // np)
        streams = np
        cells = stream * np
    n_batch = min(n_ctx, facts.batch_size or DEFAULT_N_BATCH)
    n_ubatch = min(n_batch, facts.ubatch_size or DEFAULT_N_UBATCH)
    return Cells(n_ctx, np, unified, stream, streams, cells, n_batch, n_ubatch)


def _main_layer_kinds(meta: GGUFMeta, mtp_start: int) -> tuple[list[int], list[int], list[int], int | None, str | None]:
    """The main model's layers, by attention kind (blocks outside the MTP ones): full, swa, recurrent, the window, and a note when its pattern is unknown."""
    full_layers: list[int] = []
    swa_layers: list[int] = []
    rec_layers: list[int] = []
    window = meta.sliding_window
    pattern = meta.sliding_window_pattern
    if window and pattern is None:
        pattern = SWA_ARCH_PATTERN.get(meta.architecture or "")
    for i in range(mtp_start):
        kind = meta.layer_kinds[i] if i < len(meta.layer_kinds) else "attention"
        if kind == "recurrent":
            rec_layers.append(i)
        elif window and _is_swa(i, pattern):
            swa_layers.append(i)
        else:
            full_layers.append(i)
    note = None
    if window and pattern is None:
        note = ("a sliding window is set but neither the file nor SWA_ARCH_PATTERN gives its layer pattern, "
                "so its layers count as full attention (an overestimate)")
    return full_layers, swa_layers, rec_layers, window, note


def _kv_full(meta: GGUFMeta, layers: list[int], cells: int, k: float, v: float) -> float:
    """The full-attention layers' KV MiB: per-layer KV bytes x the cells."""
    return sum(_layer_kv_bytes(meta, i, k, v) for i in layers) * cells / MiB


def _kv_swa(meta: GGUFMeta, layers: list[int], stream: int, streams: int, cells: int, n_ubatch: int,
            np: int, unified: bool, window: int | None, swa_full: bool, k: float, v: float) -> tuple[float, int]:
    """The sliding-window layers' KV MiB and the cells it takes ((0.0, 0) without layers)."""
    if not layers:
        return 0.0, 0
    if swa_full:
        swa_cells = cells
    else:
        cap = pad(min(stream, window * (np if unified else 1) + n_ubatch))
        swa_cells = streams * cap
    return sum(_layer_kv_bytes(meta, i, k, v) for i in layers) * swa_cells / MiB, swa_cells


def _kv_recurrent(meta: GGUFMeta, layers: list[int], np: int) -> tuple[float | None, int | None, str | None]:
    """The recurrent layers' state KV MiB (0.0 without layers), its per-slot state bytes, and the note when the ssm sizes are missing."""
    if not layers:
        return 0.0, None, None
    state_bytes = _ssm_state_bytes(meta)
    if state_bytes is None:
        return None, None, "recurrent layers but no ssm sizes in the header, so kv_recurrent is not estimated"
    return len(layers) * np * state_bytes / MiB, state_bytes, None


def _kv_draft(meta: GGUFMeta, draft_meta: GGUFMeta | None, draft_mtp: bool, mtp_start: int, n_layer: int,
              cells: int, np: int, kd: float, vd: float) -> tuple[float, list[int], str | None]:
    """The draft context's KV MiB (a draft model's layers, or the MTP blocks' attention), its layers, and a note when the draft's ssm sizes are missing."""
    if draft_meta is not None:
        layers = [i for i, kind in enumerate(draft_meta.layer_kinds) if kind == "attention"]
        if draft_meta.architecture in KV_SHARING_DRAFT_ARCHS:
            return 0.0, layers, None
        kv = sum(_layer_kv_bytes(draft_meta, i, kd, vd) for i in layers) * cells / MiB
        note = None
        rec = [i for i, kind in enumerate(draft_meta.layer_kinds) if kind == "recurrent"]
        if rec:
            state = _ssm_state_bytes(draft_meta)
            if state is None:
                note = "the draft model has recurrent layers without ssm sizes, so its state is not counted in kv_draft"
            else:
                kv += len(rec) * np * state / MiB
        return kv, layers, note
    if not draft_mtp:
        return 0.0, [], None
    # a block the kinds do not cover counts as attention, as in the main loop (an MTP block is full attention)
    layers = [i for i in range(mtp_start, n_layer)
              if (meta.layer_kinds[i] if i < len(meta.layer_kinds) else "attention") == "attention"]
    return sum(_layer_kv_bytes(meta, i, kd, vd) for i in layers) * cells / MiB, layers, None


def _tied_output_bytes(meta: GGUFMeta) -> int:
    """
    token_embd's bytes again when the file has no output.weight: llama.cpp then
    creates the output layer from token_embd with TENSOR_DUPLICATED
    (src/models/qwen35.cpp:51-53, llama.cpp:45 and the other archs), and the
    loader allocates that copy in the output layer's buffer, the device's when
    it is offloaded, rather than reusing the host-side input tensor
    (src/llama-model-loader.cpp:1371-1386)
    """
    if "output.weight" in meta.tensor_bytes:
        return 0
    return meta.tensor_bytes.get("token_embd.weight", 0)


def _is_swa(i: int, pattern: int | list[bool] | None) -> bool:
    """Whether layer i is a sliding-window layer (a bool list: True = SWA; an int n: i % n < n - 1)."""
    if pattern is None:
        return False
    if isinstance(pattern, list):
        return bool(pattern[i]) if i < len(pattern) else False
    return i % pattern < pattern - 1


# Strata's KV types (generate.cpp:668-673): bytes per value; k8v4 splits K and V
STRATA_KV_BYTES: dict[str, tuple[float, float]] = {
    "fp16": (2.0, 2.0),
    "int8": (1.0 + 2.0 / 64, 1.0 + 2.0 / 64), # one fp16 scale per 64 values
    "q4_0": (18.0 / 32, 18.0 / 32),
    "q4": (18.0 / 32, 18.0 / 32),
    "k8v4": (1.0 + 2.0 / 64, 18.0 / 32),
}


def _nonzero(value: Any) -> bool:
    """Whether a value (or a list of them) holds a nonzero entry."""
    if isinstance(value, (list, tuple)):
        return any(_nonzero(v) for v in value)
    return value != 0


def _estimate_strata(cfg: ModelCfg, read: Reader) -> Estimate:
    """The Strata projection (the module docstring's Strata list), one (name, tier) term each."""
    ref = cfg.strata
    if not ref.native:
        raise ValueError(f"{cfg.id}: the Strata config names no --native GGUF")
    meta = read(ref.native)
    parallel = ref.slots # the engine's own rule (StrataRef.slots)
    cells = cfg.strata.max_context
    notes: list[str] = []

    # -- weights: tensor bytes; the n-gram table never VRAM, the experts the table, the rest dense on the card
    dense_bytes = ngram_bytes = expert_bytes = 0.0
    for name, size in meta.tensor_bytes.items():
        if name == "per_layer_token_embd.weight":
            ngram_bytes += size
        elif "_exps" in name:
            expert_bytes += size
        else:
            dense_bytes += size
    expert_table_mib = expert_bytes / MiB
    notes.append("where Strata keeps the token embeddings is not read here: they count in dense_weights on the card")

    # -- the expert cache: engine-reported whenever on; auto is the residual its reserve implies
    # --expert-cache in the engine's encoding (generate.cpp:1753-1755): auto (or any negative) sizes itself
    # (generate.cpp:4305), 0 (absent, "0", "off" or anything atoi reads as 0) is off, N is N slots
    cache = ref.expert_cache
    auto = cache < 0
    reserve = ref.reserve_mib
    if cache != 0:
        if auto:
            experts_vram_rule = ("engine-reported (P3-5): auto takes what is free at its start, less the fixed "
                                 f"terms, the {reserve} MiB reserve, the prompt path's buffers and the draft head: "
                                 "the residual Estimate.expert_residual_mib(free) gives")
        else:
            experts_vram_rule = f"engine-reported (P3-5): {cache} slots of a blob size only the engine knows"
        experts_vram_mib: float | None = None
        experts_vram_source = "engine (P3-5)"
    else:
        experts_vram_mib, experts_vram_source = 0.0, "strata args"
        experts_vram_rule = "the expert cache is off, so no experts on the card"
    vram_reserve_mib = reserve if auto else None

    # -- the expert table itself: mapped from the files, or copied into RAM under --resident-experts
    resident = ref.resident_experts
    if resident:
        expert_tier: Tier = "host"
        expert_mib: float | None = None
        expert_rule = (f"the experts the VRAM cache does not hold, copied into RAM (--resident-experts): "
                       f"{expert_table_mib:.2f} MiB of table, unknown here (P3-5)")
    else:
        expert_tier, expert_mib = "mapped", expert_table_mib
        expert_rule = f"the expert table read from the files, {expert_table_mib:.2f} MiB (page cache, reclaimable)"

    # -- the draft head
    mtp_on = ref.mtp is not None

    # -- KV: the full-attention layers, one stream of max_context cells per slot
    full_layers = [i for i, kind in enumerate(meta.layer_kinds) if kind == "attention"]
    kv = ref.kv or "fp16" # the engine's default; it refuses any other spelling (generate.cpp:2170-2171)
    if kv not in STRATA_KV_BYTES:
        raise ValueError(f"{cfg.id}: unknown Strata --kv {kv!r} (known: {', '.join(sorted(STRATA_KV_BYTES))})")
    kb, vb = STRATA_KV_BYTES[kv]
    kv_full = sum(_layer_kv_bytes(meta, i, kb, vb) for i in full_layers) * cells * parallel / MiB
    if any(_nonzero(v) for k, v in meta.arch_kv.items() if k.endswith("attention.compress_ratios")):
        notes.append("compressed attention (attention.compress_ratios) and the indexer may shrink kv_full: "
                     "that is Strata's, not read from the files")
    rec_layers = [i for i, kind in enumerate(meta.layer_kinds) if kind == "recurrent"]
    state_bytes = _ssm_state_bytes(meta) if rec_layers else None
    if rec_layers:
        notes.append("the f32 recurrent state is llama.cpp's rule, assumed for Strata")
        kv_rec: float | None = len(rec_layers) * parallel * state_bytes / MiB if state_bytes is not None else None
        if state_bytes is None:
            notes.append("recurrent layers but no ssm sizes in the header, so kv_recurrent is not estimated")
    else:
        kv_rec = 0.0

    terms = (
        Term("dense_weights", "vram", dense_bytes / MiB,
             f"every dense tensor but the n-gram table, {dense_bytes} B of tensor bytes, token_embd included", "gguf",
             {"bytes": dense_bytes}),
        Term("ngram_table", "mapped", ngram_bytes / MiB,
             f"the n-gram table (per_layer_token_embd.weight, --ple-gguf), {ngram_bytes} B, never VRAM", "gguf",
             {"bytes": ngram_bytes}),
        Term("experts", "vram", experts_vram_mib, experts_vram_rule, experts_vram_source,
             {"expert_cache": cache}),
        Term("experts", expert_tier, expert_mib, expert_rule, "gguf" if not resident else "strata args",
             {"expert_table_mib": expert_table_mib}),
        Term("mtp", "vram", None if mtp_on else 0.0,
             "the draft head, reported by the sizing line's +N MiB (--mtp)" if mtp_on
             else "no draft head (--mtp absent)",
             "engine (P3-5)" if mtp_on else "strata args", {"mtp": mtp_on}),
        Term("kv_full", "vram", kv_full,
             f"{len(full_layers)} full-attention layers x n_head_kv x (key_length x {kb} B + value_length x {vb} B) "
             f"x {cells} cells x {parallel} slots", "rule",
             {"layers": full_layers, "cells": cells, "parallel": parallel, "kv": kv}),
        Term("kv_recurrent", "vram", kv_rec,
             (f"{len(rec_layers)} recurrent layers x {parallel} slots x {state_bytes} B of f32 state, "
              "llama.cpp's rule assumed for Strata" if rec_layers else "no recurrent layers"), "rule",
             {"layers": rec_layers, "parallel": parallel, "state_bytes": state_bytes}),
        (Term("compute", "vram", float(reserve),
              f"the reserve: what the auto expert cache leaves for the graphs, the hit scratch and the head, {reserve} MiB",
              "strata args", {"vram_reserve_mib": reserve})
         if auto else
         Term("compute", "vram", None,
              "the graphs, the prompt path's buffers and the scratch: measured, not derived (--vram-reserve-mib "
              "shapes only the auto expert cache)", "measured", {"vram_reserve_mib": ref.vram_reserve_mib})),
        Term("misc", "vram", None, "the runtime context and allocator slack: measured, not derived", "measured", {}),
    )
    return Estimate(model=cfg.id, engine="strata", terms=terms, notes=tuple(notes), vram_reserve_mib=vram_reserve_mib)
