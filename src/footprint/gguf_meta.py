"""
P3-3 GGUF reader: ``read_gguf_meta(path) -> GGUFMeta``.

The GGUF header is parsed here, with no quant-type table: a tensor's bytes
are the gap from its data offset to the next tensor's in the same file (the
last: to the end of the file), alignment padding included. That keeps the
reader working on quant types no published ``gguf`` knows (Flash-Next's type
42, ``Q2_0``, which PyPI ``gguf`` 0.19.0's ``GGUFReader`` rejects); ``gguf``
is a test dependency only (``GGUFWriter`` builds the test files).

What the result carries (the budget terms P3-4 sums):

- the named arch keys: ``architecture``, ``n_layer``, ``n_head`` /
  ``n_head_kv`` (a per-layer list when the KV is an array), head dims
  (``attention.key_length`` / ``value_length``, falling back to
  ``embedding_length // n_head``), ``embedding_length``,
  ``feed_forward_length``, sliding window and its pattern (a bool array,
  or a uint32 interval when the arch writes it compactly),
  ``recurrent_layers`` / ``full_attention_interval``, the ``ssm.*`` state
  sizes, expert counts, ``nextn_predict_layers``;
- ``layer_kinds``: one ``"recurrent"`` / ``"attention"`` / ``"other"`` per
  block, **from the block's tensors** (any ``ssm_*`` tensor makes it
  recurrent; else any of ``attn_q`` / ``attn_k`` / ``attn_v`` /
  ``attn_qkv`` makes it attention). The arch keys are not enough: the
  trailing MTP block is full attention where the interval rule
  ``(i + 1) % interval == 0`` says recurrent;
- ``tensor_bytes`` (every tensor's bytes by name, over every shard) and
  ``tensor_bytes_by_category`` (``dense`` / ``expert`` / ``nextn``: every
  tensor of the last ``nextn_predict_layers`` blocks is ``nextn`` — whole
  blocks, not only the ``blk.N.nextn.*`` tensors; a name with ``_exps`` is
  ``expert``; ``_shexp``, ``ffn_gate_inp``, embeddings and the PLE n-gram
  table are ``dense``);
- ``arch_kv``: every ``<arch>.*`` KV pair as a plain Python value (int,
  float, bool, str, or a list of them), so P3-4 reads the keys P3-3 does not
  name (Flash-Next's ``attention.compress_ratios``, ``attention.indexer.*``,
  ``hyper_connection.*``, ``ple.*``). A multiarchitecture file (``general.architecture``
  as an **array of string**, one namespace per element) names the declared
  architecture with the most ``<arch>.*`` pairs (ties by declaration order) —
  the primary namespace carrying the model's shape keys — for the typed
  fields, and ``arch_kv`` keeps the pairs of every declared namespace;
  a file whose array names architectures but carries no keys under any of
  them raises ``ValueError`` rather than reading as an architecture-less one;
- the model-level facts ``/v1/models`` reports for every model, loaded or
  not (P2.5): ``file_type`` (``general.file_type``, llama.cpp's ftype enum),
  ``tokenizer_model`` (``tokenizer.ggml.model``), ``tokenizer_pre``
  (``tokenizer.ggml.pre``), ``chat_template`` (``tokenizer.chat_template``),
  ``n_tokens`` (the length of
  ``tokenizer.ggml.tokens``), ``context_length`` (``<arch>.context_length``)
  and ``n_params`` (every tensor's element count, summed over every shard);
- ``split_count`` and ``files``: a split model (``-NNNNN-of-MMMMM.gguf``) is
  read from its first shard; the split count comes from ``split.count``,
  falling back to the ``-NNNNN-of-MMMMM.gguf`` name when the key is absent
  or zero (``gguf-split`` writes a placeholder 0 into every shard and fixes
  the count only once all shards exist, so an interrupted split reads from
  the name); the KV pairs come from the first shard, the tensors from all
  of them. ``split.tensors.count`` is the whole model's tensor count, and a
  read that accounts for fewer tensors than it declares (a ``split.count``
  that contradicts the shard names) is refused with ``ValueError`` rather
  than reporting a silent fraction of the model.

A file that is not GGUF (a directory included), or one cut short (inside its
header, or before its tensor data starts — a zero-byte last tensor, whose
data starts exactly at the end of the file, is not a cut), raises
``ValueError`` (never ``struct.error``); a missing file or shard raises
``FileNotFoundError``.
"""

from __future__ import annotations

import re
import stat
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3

# GGUF value types (docs/gguf.md, "Value types"; the same table the
# published gguf-py writes and reads)
_V_U8 = 0
_V_I8 = 1
_V_U16 = 2
_V_I16 = 3
_V_U32 = 4
_V_I32 = 5
_V_F32 = 6
_V_BOOL = 7
_V_STRING = 8
_V_ARRAY = 9
_V_U64 = 10
_V_I64 = 11
_V_F64 = 12

# tensor names are blk.<i>.<name>[.<suffix>]; the first component of <name>
# names the kind (ssm_* is recurrent, attn_q/k/v/qkv is full attention)
_BLOCK_RE = re.compile(r"^blk\.(\d+)\.([^.]+)")
_ATTENTION_COMPONENTS = ("attn_q", "attn_k", "attn_v", "attn_qkv")

# the split-shard file name: <stem>-<num>-of-<count>.gguf
_SPLIT_RE = re.compile(r"^(?P<stem>.+)-(?P<num>\d+)-of-(?P<count>\d+)\.gguf$")


# scalar value type -> struct format (bool unpacks to a Python bool)
_SCALARS = {
    _V_U8: "<B", _V_I8: "<b", _V_U16: "<H", _V_I16: "<h",
    _V_U32: "<I", _V_I32: "<i", _V_F32: "<f",
    _V_BOOL: "<?", _V_U64: "<Q", _V_I64: "<q", _V_F64: "<d",
}


class _Header:
    """One GGUF file's header: the KV pairs, the tensor infos (name, offset)
    and the data section's start (the first aligned offset past the header).
    The tensor data itself is never read: the gap rule needs only the
    offsets and the file size."""

    def __init__(self, kv: dict[str, Any], tensors: list[tuple[str, int]],
                 data_start: int, n_elements: int = 0):
        self.kv = kv
        self.tensors = tensors  # (name, offset relative to data_start), in file order
        self.data_start = data_start
        self.n_elements = n_elements  # every tensor's element count, summed


class _Cutter:
    """Bounded reads off one open file: a request past the end is a cut-short
    file, a ``ValueError``, never a ``struct.error`` (and never a multi-
    terabyte allocation off a corrupt length field)."""

    def __init__(self, f, name: str, size: int):
        self.f = f
        self.name = name
        self.size = size

    def take(self, n: int) -> bytes:
        remaining = self.size - self.f.tell()
        if n > remaining:
            raise ValueError(
                f"{self.name}: truncated GGUF: {n} bytes requested at "
                f"offset {self.f.tell()}, only {remaining} left")
        return self.f.read(n)

    def u32(self) -> int:
        return struct.unpack("<I", self.take(4))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self.take(8))[0]

    def string(self) -> str:
        return self.take(self.u64()).decode("utf-8")

    def value(self) -> Any:
        """One typed KV value, as a plain Python value (int, float, bool,
        str, or a list of those)"""
        return self._element(self.u32())

    def _element(self, t: int) -> Any:
        if t == _V_STRING:
            return self.string()
        if t == _V_ARRAY:
            elem = self.u32()  # one element type for the whole array; the
            return [self._element(elem) for _ in range(self.u64())]  # elements carry no type of their own
        fmt = _SCALARS.get(t)
        if fmt is None:
            raise ValueError(f"{self.name}: unknown GGUF value type {t}")
        return struct.unpack(fmt, self.take(struct.calcsize(fmt)))[0]


def _read_header(f, name: str, size: int) -> _Header:
    """The header of one open GGUF file (of *size* bytes). Raises ValueError
    where the file is cut short or not GGUF at all."""
    c = _Cutter(f, name, size)
    if c.take(4) != GGUF_MAGIC:
        raise ValueError(f"{name}: not a GGUF file (bad magic)")
    if c.u32() != GGUF_VERSION:
        raise ValueError(f"{name}: unsupported GGUF version")
    n_tensors, n_kv = c.u64(), c.u64()
    kv: dict[str, Any] = {}
    for _ in range(n_kv):
        key = c.string()
        kv[key] = c.value()
    tensors: list[tuple[str, int]] = []
    n_elements = 0
    for _ in range(n_tensors):
        name_ = c.string()
        n_dims = c.u32()
        count = 1
        for _ in range(n_dims):
            count *= c.u64()
        n_elements += count
        c.u32()  # the ggml type: the gap rule needs no type table
        tensors.append((name_, c.u64()))
    # the data section starts at the first aligned offset past the header;
    # the tensor offsets are relative to it
    align = kv.get("general.alignment")
    if not isinstance(align, int) or align <= 0 or (align & (align - 1)) != 0:
        align = 32  # GGUF_DEFAULT_ALIGNMENT
    end = c.f.tell()
    data_start = end + ((align - end % align) % align)
    for name_, off in tensors:
        # an empty tensor's data starts exactly at the end of the file
        # (gguf-py pads each tensor to the alignment and pad(0) is 0); only
        # an offset past the end means the file was cut
        if data_start + off > size:
            raise ValueError(
                f"{name}: truncated GGUF: tensor {name_!r}'s data at offset "
                f"{data_start + off}, past the end of the file ({size} bytes)")
    return _Header(kv, tensors, data_start, n_elements)


def _gap_bytes(tensors: list[tuple[str, int]], data_start: int,
               size: int) -> dict[str, int]:
    """Each tensor's bytes: the gap from its data offset to the next
    tensor's in this file (the last: to the end of the file), padding
    included"""
    out: dict[str, int] = {}
    # stable sort on the offset alone: an empty tensor shares its data offset
    # with the tensor written after it, and the file order (not the name)
    # decides which of the two owns the shared gap
    ordered = sorted(((data_start + off, name) for name, off in tensors),
                     key=lambda pair: pair[0])
    for i, (off, name) in enumerate(ordered):
        end = ordered[i + 1][0] if i + 1 < len(ordered) else size
        out[name] = end - off
    return out


@dataclass
class GGUFMeta:
    architecture: str | None
    n_layer: int | None
    n_head: int | None
    n_head_kv: int | list[int] | None
    key_length: int | None
    value_length: int | None
    embedding_length: int | None
    feed_forward_length: int | None
    sliding_window: int | None
    sliding_window_pattern: int | list[bool] | None
    recurrent_layers: list[bool] | None
    full_attention_interval: int | None
    layer_kinds: list[str]
    ssm_conv_kernel: int | None
    ssm_state_size: int | None
    ssm_group_count: int | None
    ssm_time_step_rank: int | None
    ssm_inner_size: int | None
    expert_count: int | None
    expert_used_count: int | None
    nextn_predict_layers: int
    tensor_bytes: dict[str, int]
    tensor_bytes_by_category: dict[str, int]
    arch_kv: dict[str, Any]
    split_count: int
    files: list[Path] = field(default_factory=list)
    file_type: int | None = None
    tokenizer_model: str | None = None
    tokenizer_pre: str | None = None
    chat_template: str | None = None
    n_tokens: int | None = None
    context_length: int | None = None
    n_params: int = 0


def _block_and_component(name: str) -> tuple[int | None, str | None]:
    m = _BLOCK_RE.match(name)
    if m is None:
        return None, None
    return int(m.group(1)), m.group(2)


def read_gguf_meta(path: Path | str) -> GGUFMeta:
    """Read *path*'s GGUF header(s) — a split model from its first shard,
    its siblings named by the file name — and return the typed fields, the
    tensor bytes by name and by category, and the raw ``<arch>.*`` KV pairs"""
    path = Path(path)
    st = path.stat()  # FileNotFoundError if the file is absent
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"{path}: not a GGUF file (not a regular file)")
    with open(path, "rb") as f:
        first = _read_header(f, str(path), st.st_size)

    files = [path]
    # split.count is the count the splitter wrote; 0 is the placeholder
    # gguf-split leaves in every shard of an interrupted split, so a
    # non-positive value is unusable and the -NNNNN-of-MMMMM.gguf name is
    # the ground truth for how many shards the model has
    split_count = first.kv.get("split.count")
    if not isinstance(split_count, int) or split_count < 1:
        split_count = 0
    m = _SPLIT_RE.match(path.name)
    if m is not None and split_count < 1:
        split_count = int(m["count"])
    if split_count < 1:
        split_count = 1  # not a split model at all
    if split_count > 1:
        if m is None:
            raise ValueError(
                f"{path}: split model (split.count = {split_count}) but the "
                f"name carries no -NNNNN-of-MMMMM.gguf pattern")
        files = [path.with_name(f"{m['stem']}-{int(m['num']) + j:05d}-of-"
                                f"{split_count:05d}.gguf")
                 for j in range(split_count)]

    tensor_bytes: dict[str, int] = _gap_bytes(first.tensors, first.data_start,
                                             st.st_size)
    n_params = first.n_elements
    for shard in files[1:]:
        shard_st = shard.stat()  # FileNotFoundError if a shard is absent
        if not stat.S_ISREG(shard_st.st_mode):
            raise ValueError(f"{shard}: not a GGUF file (not a regular file)")
        shard_size = shard_st.st_size
        with open(shard, "rb") as f:
            head = _read_header(f, str(shard), shard_size)
            tensor_bytes.update(_gap_bytes(head.tensors, head.data_start,
                                           shard_size))
            n_params += head.n_elements

    # split.tensors.count is the whole model's tensor count, written by
    # gguf-split into every shard (tools/gguf-split/gguf-split.cpp:245). A
    # split.count that contradicts the shard names (a stale/copied count KV,
    # e.g. 1 in a file named -00001-of-00003.gguf) makes the read account for
    # a fraction of the model; that must not pass silently, so a read with
    # fewer tensors than the split declares is refused
    declared = first.kv.get("split.tensors.count")
    if isinstance(declared, int) and len(tensor_bytes) < declared:
        raise ValueError(
            f"{path}: split declares {declared} tensors "
            f"(split.tensors.count) but the read accounts for "
            f"{len(tensor_bytes)}")

    kv = first.kv
    # general.architecture is a string, or an array of strings in GGUF's
    # multiarchitecture form (one namespace per element). For an array, name
    # the declared architecture with the most <arch>.* pairs (ties by
    # declaration order) — the primary namespace carrying the model's shape
    # keys — for the typed fields, and keep every declared namespace's pairs
    # in arch_kv. A string with no keys under it still names the
    # architecture; an array that carries no keys under any of its
    # namespaces is broken, and is refused rather than read as an
    # architecture-less one
    arch = kv.get("general.architecture")
    arch_names: list[str] = []
    if isinstance(arch, str):
        arch_names = [arch]
    elif isinstance(arch, list) and arch and all(isinstance(a, str) for a in arch):
        arch_names = list(arch)
    if arch_names:
        def arch_key_count(a: str) -> int:
            return sum(1 for k in kv if k.startswith(a + "."))
        arch = max(arch_names,
                   key=lambda a: (arch_key_count(a), -arch_names.index(a)))
        if isinstance(kv.get("general.architecture"), list) \
                and arch_key_count(arch) == 0:
            raise ValueError(
                f"{path}: declares architectures {arch_names} but carries no "
                f"keys under any of them")
    else:
        arch = None

    def arch_key(key: str) -> Any:
        return kv.get(f"{arch}.{key}") if arch is not None else None

    n_layer = arch_key("block_count")
    embedding_length = arch_key("embedding_length")
    n_head = arch_key("attention.head_count")

    def head_dim(key: str) -> int | None:
        v = arch_key(f"attention.{key}")
        if v is None and isinstance(embedding_length, int) and isinstance(n_head, int) \
                and n_head:
            v = embedding_length // n_head
        return v

    n_layer = n_layer if isinstance(n_layer, int) else None
    nextn = arch_key("nextn_predict_layers")
    if not isinstance(nextn, int):
        nextn = 0
    if nextn and n_layer:
        nextn = min(nextn, n_layer)

    # layer kinds from the block's tensors, not the arch keys: the interval
    # rule misnames the trailing MTP block (full attention, where
    # (i + 1) % interval != 0)
    recurrent: set[int] = set()
    attention: set[int] = set()
    for name in tensor_bytes:
        i, comp = _block_and_component(name)
        if i is None or comp is None:
            continue
        if comp.startswith("ssm_"):
            recurrent.add(i)
        elif comp in _ATTENTION_COMPONENTS:
            attention.add(i)
    layer_kinds = (["recurrent" if i in recurrent
                    else "attention" if i in attention
                    else "other"
                    for i in range(n_layer)]
                   if n_layer else [])

    category = {"dense": 0, "expert": 0, "nextn": 0}
    for name, nbytes in tensor_bytes.items():
        i, _ = _block_and_component(name)
        if nextn and n_layer and i is not None and i >= n_layer - nextn:
            category["nextn"] += nbytes
        elif "_exps" in name:
            category["expert"] += nbytes
        else:
            category["dense"] += nbytes

    def arch_int(key: str) -> int | None:
        v = arch_key(key)
        return v if isinstance(v, int) else None

    def arch_bools(key: str) -> list[bool] | None:
        v = arch_key(key)
        if isinstance(v, list) and all(isinstance(x, bool) for x in v):
            return v
        return None

    # the sliding-window pattern ships as a bool array, or as a uint32
    # interval when the writer is handed an int (llama.cpp's own gguf-py
    # branches on the argument type; the plamo converter hands it the int
    # from the HF config) — both forms reach the field
    def sliding_window_pattern_value() -> int | list[bool] | None:
        v = arch_key("attention.sliding_window_pattern")
        if isinstance(v, list) and all(isinstance(x, bool) for x in v):
            return v
        if isinstance(v, int) and not isinstance(v, bool):
            return v
        return None

    return GGUFMeta(
        architecture=arch,
        n_layer=n_layer,
        n_head=n_head if isinstance(n_head, int) else None,
        n_head_kv=arch_key("attention.head_count_kv"),
        key_length=head_dim("key_length"),
        value_length=head_dim("value_length"),
        embedding_length=embedding_length if isinstance(embedding_length, int) else None,
        feed_forward_length=arch_int("feed_forward_length"),
        sliding_window=arch_int("attention.sliding_window"),
        sliding_window_pattern=sliding_window_pattern_value(),
        recurrent_layers=arch_bools("attention.recurrent_layers"),
        full_attention_interval=arch_int("full_attention_interval"),
        layer_kinds=layer_kinds,
        ssm_conv_kernel=arch_int("ssm.conv_kernel"),
        ssm_state_size=arch_int("ssm.state_size"),
        ssm_group_count=arch_int("ssm.group_count"),
        ssm_time_step_rank=arch_int("ssm.time_step_rank"),
        ssm_inner_size=arch_int("ssm.inner_size"),
        expert_count=arch_int("expert_count"),
        expert_used_count=arch_int("expert_used_count"),
        nextn_predict_layers=nextn,
        tensor_bytes=tensor_bytes,
        tensor_bytes_by_category=category,
        arch_kv={k: v for k, v in kv.items()
                 if any(k.startswith(a + ".") for a in arch_names)},
        split_count=split_count,
        files=files,
        file_type=_int_or_none(kv.get("general.file_type")),
        tokenizer_model=kv.get("tokenizer.ggml.model") if isinstance(kv.get("tokenizer.ggml.model"), str) else None,
        tokenizer_pre=kv.get("tokenizer.ggml.pre") if isinstance(kv.get("tokenizer.ggml.pre"), str) else None,
        chat_template=kv.get("tokenizer.chat_template") if isinstance(kv.get("tokenizer.chat_template"), str) else None,
        n_tokens=len(kv["tokenizer.ggml.tokens"]) if isinstance(kv.get("tokenizer.ggml.tokens"), list) else None,
        context_length=arch_int("context_length"),
        n_params=n_params,
    )


def _int_or_none(v: Any) -> int | None:
    return v if isinstance(v, int) and not isinstance(v, bool) else None
