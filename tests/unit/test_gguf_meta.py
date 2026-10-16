"""
P3-3 GGUF reader: ``src/footprint/gguf_meta.py``

``read_gguf_meta(path) -> GGUFMeta`` reads a model's GGUF header with its own
parser (GGUF v3: magic, version, tensor and KV counts, typed KV pairs, tensor
infos) and no quant-type table: a tensor's bytes are the gap from its data
offset to the next tensor's in the same file (the last: to the end of the
file), alignment padding included. PyPI ``gguf`` 0.19.0's ``GGUFReader``
raises on Flash-Next's type 42 (``Q2_0``), so ``gguf`` is a test dependency
only, for ``GGUFWriter``; the tests size tensors in multiples of the 32-byte
alignment so the bytes come out exact, except where padding is the point.

``GGUFMeta`` (a dataclass) fields these tests fix:

- ``architecture`` (``general.architecture``), ``n_layer`` (``<arch>.block_count``)
- ``n_head``, ``n_head_kv`` (``<arch>.attention.head_count[_kv]``; ``n_head_kv``
  an int, or a per-layer list when the key is an array)
- ``key_length`` / ``value_length``: ``<arch>.attention.key_length`` /
  ``value_length``, falling back to ``embedding_length // n_head`` (all four
  models here carry 256 where 5120 / 24 would give 213)
- ``embedding_length``, ``feed_forward_length``
- ``sliding_window`` (``<arch>.attention.sliding_window``),
  ``sliding_window_pattern`` (``<arch>.attention.sliding_window_pattern``)
- ``recurrent_layers`` (``<arch>.attention.recurrent_layers``),
  ``full_attention_interval`` (``<arch>.full_attention_interval``)
- ``layer_kinds``: one of ``"recurrent"`` / ``"attention"`` / ``"other"`` per
  block ``0 .. n_layer-1``, **from the block's tensors**: any ``ssm_*`` tensor
  makes it recurrent (DeltaNet blocks also carry ``attn_qkv``/``attn_gate``),
  else any of ``attn_q``/``attn_k``/``attn_v``/``attn_qkv`` makes it attention,
  else other. The keys are not enough: the trailing MTP block is attention
  where the interval rule says recurrent.
- ``ssm_conv_kernel``, ``ssm_state_size``, ``ssm_group_count``,
  ``ssm_time_step_rank``, ``ssm_inner_size`` (``<arch>.ssm.*``)
- ``expert_count``, ``expert_used_count`` (``<arch>.expert_[used_]count``)
- ``nextn_predict_layers`` (``<arch>.nextn_predict_layers``, 0 when absent): a count of
  whole trailing blocks **inside** ``block_count``, so a file declaring more MTP layers
  than it has blocks reports the blocks it has
- ``tensor_bytes``: every tensor's bytes by name, over every shard
- ``tensor_bytes_by_category``: always the three keys ``dense``, ``expert``,
  ``nextn``. Every tensor of the last ``nextn_predict_layers`` blocks is
  ``nextn`` (whole blocks, not only ``blk.N.nextn.*``); otherwise a name with
  ``_exps`` is ``expert``; the rest (``_shexp``, ``ffn_gate_inp``, the PLE
  n-gram table, embeddings) is ``dense``.
- ``arch_kv``: every ``<arch>.*`` KV pair as a plain Python value (int, float,
  bool, str, or a list of them), so P3-4 reads keys P3-3 does not name
  (Flash-Next's ``attention.compress_ratios``, ``attention.indexer.*``, ``ple.*``).
  ``<arch>.*``, not ``<arch>*``: a key that merely starts with the architecture's name
  (``qxa_legacy.note``) and every non-arch key are not in it. Every value type the writer
  can write decodes to that plain value, at the type's extremes, and every declared typed
  key reaches its own field as a plain value of the same type (an int key never reads as a
  float, a list of ints never as a list of numpy scalars). A file that declares
  ``general.architecture`` as an **array** (GGUF's multiarchitecture form) declares its
  architectures: naming the declared namespace with the most ``<arch>.*`` pairs (ties by
  declaration order) for the typed fields while keeping every namespace's pairs raw, or
  refusing the file, are both right; reading it as a file that declares nothing — every
  typed field ``None``, ``arch_kv`` empty, the result a keyless file gives — is not, and
  neither is that silent read for an array whose namespaces carry no keys at all.
- ``split_count`` (``split.count``; a key that is absent or zero falls back to the
  ``-NNNNN-of-MMMMM.gguf`` name, and a plain file reads 1) and ``files``: the paths
  read, in shard order. ``split.tensors.count`` is the whole model's tensor count:
  a read that accounts for fewer tensors than the split declares is a partial read,
  and must not pass silently — refusing the file is as right an answer as reading
  every shard

The contract is per file **opened**, not per file handed over: a shard that is cut short,
or one that is not a regular file, is the ``ValueError`` the contract names, and a split
whose names are not the zero-padded ones llama.cpp writes (``src/llama.cpp:552``) resolves
to the padded siblings and reads the whole model, or says it is missing — never shard 1's
weights as the model.

Absent scalar keys read as None unless stated. A split model is read from its
first shard: ``<stem>-00001-of-0000N.gguf`` names its siblings, KV pairs come
from the first, tensors from all. The count key, the name and the shards on disk are
three sources a producer can leave disagreeing (an interrupted split leaves the count
0, a merge leaves it 0 under a plain name, a copy can drop a shard, gguf-split writes
the count as u16/i32 rather than the writer's uint32): every such shape reads as the
whole model, as a loud refusal, or not at all — never as a silent fraction of it, and
each shard's bytes are measured by that shard's own alignment and its own end of file.
A file that is not GGUF, or one cut short (inside
its header, or before its tensor data starts), raises ``ValueError`` (never ``struct.error``); a missing file or shard raises
``FileNotFoundError``.
"""

from __future__ import annotations

import itertools
import re
import struct
from pathlib import Path

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

pytestmark = pytest.mark.unit

ALIGN = 32  # GGUF_DEFAULT_ALIGNMENT

# a fresh directory per Hypothesis example: @given runs the body many times in one
# test call, so the examples must not share one file name (function-scoped fixtures
# are not allowed on a @given test; tmp_path_factory is session-scoped and is)
_SHAPES = itertools.count()


@pytest.fixture(scope="module")
def gm():
    # Imported here so a missing module fails these tests one by one, not at collection.
    from footprint import gguf_meta
    return gguf_meta


def write_gguf(path: Path, arch: str = "qwen35", kv: dict | None = None,
               tensors: dict[str, np.ndarray] | None = None) -> Path:
    """A GGUF v3 file through gguf.GGUFWriter. KV values: bool, int (uint32), float
    (float32), str, or a non-empty list of one of those (the writer infers the type)."""
    from gguf import GGUFWriter

    w = GGUFWriter(str(path), arch)
    for key, val in (kv or {}).items():
        if isinstance(val, bool):          # before int: bool is an int subclass
            w.add_bool(key, val)
        elif isinstance(val, int):
            w.add_uint32(key, val)
        elif isinstance(val, float):
            w.add_float32(key, val)
        elif isinstance(val, str):
            w.add_string(key, val)
        else:
            w.add_array(key, list(val))
    for name, arr in (tensors or {}).items():
        w.add_tensor(name, arr)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


def f32(nbytes: int) -> np.ndarray:
    """A float32 tensor of exactly *nbytes* bytes"""
    return np.ones(nbytes // 4, dtype=np.float32)


# ---------------------------------------------------------------------------
# scalar keys
# ---------------------------------------------------------------------------


def test_reads_the_architecture_and_the_named_arch_keys(gm, tmp_path: Path):
    path = write_gguf(tmp_path / "m.gguf", "qwen35", kv={
        "qwen35.block_count": 4,
        "qwen35.embedding_length": 5120,
        "qwen35.feed_forward_length": 17408,
        "qwen35.attention.head_count": 24,
        "qwen35.attention.head_count_kv": 4,
        "qwen35.attention.key_length": 256,
        "qwen35.attention.value_length": 128,
        "qwen35.full_attention_interval": 4,
        "qwen35.ssm.conv_kernel": 4,
        "qwen35.ssm.state_size": 128,
        "qwen35.ssm.group_count": 16,
        "qwen35.ssm.time_step_rank": 48,
        "qwen35.ssm.inner_size": 6144,
        "qwen35.expert_count": 256,
        "qwen35.expert_used_count": 8,
        "qwen35.nextn_predict_layers": 1,
    })
    meta = gm.read_gguf_meta(path)
    assert meta.architecture == "qwen35"
    assert meta.n_layer == 4
    assert meta.embedding_length == 5120 and meta.feed_forward_length == 17408
    assert meta.n_head == 24 and meta.n_head_kv == 4
    assert meta.key_length == 256 and meta.value_length == 128
    assert meta.full_attention_interval == 4
    assert (meta.ssm_conv_kernel, meta.ssm_state_size, meta.ssm_group_count,
            meta.ssm_time_step_rank, meta.ssm_inner_size) == (4, 128, 16, 48, 6144)
    assert meta.expert_count == 256 and meta.expert_used_count == 8
    assert meta.nextn_predict_layers == 1


def test_absent_keys_read_as_none_or_their_stated_default(gm, tmp_path: Path):
    meta = gm.read_gguf_meta(write_gguf(tmp_path / "m.gguf", "llama", kv={"llama.block_count": 2}))
    assert meta.sliding_window is None and meta.sliding_window_pattern is None
    assert meta.recurrent_layers is None and meta.full_attention_interval is None
    assert meta.ssm_state_size is None and meta.expert_count is None
    assert meta.nextn_predict_layers == 0
    assert meta.split_count == 1


def test_head_dims_fall_back_to_embedding_over_heads(gm, tmp_path: Path):
    meta = gm.read_gguf_meta(write_gguf(tmp_path / "m.gguf", "llama", kv={
        "llama.embedding_length": 4096, "llama.attention.head_count": 32}))
    assert meta.key_length == 128 and meta.value_length == 128


def test_per_layer_kv_heads_read_as_a_list(gm, tmp_path: Path):
    meta = gm.read_gguf_meta(write_gguf(tmp_path / "m.gguf", "llama", kv={
        "llama.block_count": 4, "llama.attention.head_count_kv": [8, 8, 0, 8]}))
    assert meta.n_head_kv == [8, 8, 0, 8]


def test_sliding_window_and_its_pattern(gm, tmp_path: Path):
    meta = gm.read_gguf_meta(write_gguf(tmp_path / "m.gguf", "gemma3", kv={
        "gemma3.block_count": 4, "gemma3.attention.sliding_window": 1024,
        "gemma3.attention.sliding_window_pattern": [True, True, True, False]}))
    assert meta.sliding_window == 1024
    assert meta.sliding_window_pattern == [True, True, True, False]


def test_the_scalar_form_of_the_sliding_window_pattern_survives(gm, tmp_path: Path):
    """The pattern is a uint32, not a bool array, when the writer is handed an int:
    llama.cpp's own gguf-py branches on the argument type
    (gguf-py/gguf/gguf_writer.py:849-853, the same code in the PyPI wheel at
    gguf/gguf_writer.py:803-809) and the plamo converter hands it the int from the
    HF config (conversion/plamo.py:197), so ``plamo.attention.sliding_window_pattern
    = 4`` is a shape that ships. The card: the pattern comes from the arch's own
    key when present. Present must not read as absent."""
    from gguf import GGUFWriter

    path = tmp_path / "m.gguf"
    w = GGUFWriter(str(path), "plamo")
    w.add_uint32("plamo.block_count", 8)
    w.add_sliding_window_pattern(4)  # the writer's int branch: add_uint32
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

    meta = gm.read_gguf_meta(path)
    assert meta.arch_kv["plamo.attention.sliding_window_pattern"] == 4  # the key is there
    assert meta.sliding_window_pattern == 4  # ... and the interval itself reaches the field, not any non-None


def test_recurrent_layers_array_reads_as_bools(gm, tmp_path: Path):
    meta = gm.read_gguf_meta(write_gguf(tmp_path / "m.gguf", "qwen35", kv={
        "qwen35.block_count": 4, "qwen35.attention.recurrent_layers": [True, True, True, False]}))
    assert meta.recurrent_layers == [True, True, True, False]


def test_arch_kv_holds_every_arch_key_as_plain_values(gm, tmp_path: Path):
    """Flash-Next's keys P3-3 does not name reach P3-4 through arch_kv"""
    meta = gm.read_gguf_meta(write_gguf(tmp_path / "m.gguf", "qwen4exp", kv={
        "qwen4exp.block_count": 4,
        "qwen4exp.attention.compress_ratios": [0, 0, 0, 4],
        "qwen4exp.attention.indexer.top_k": 2048,
        "qwen4exp.rope.freq_base": 0.5,
        "qwen4exp.ple.layers": [1],
        "qwen4exp.note": "x",
        "general.name": "not an arch key",
        "tokenizer.ggml.model": "gpt2",
    }))
    kv = meta.arch_kv
    assert kv["qwen4exp.attention.compress_ratios"] == [0, 0, 0, 4]
    assert kv["qwen4exp.attention.indexer.top_k"] == 2048
    assert kv["qwen4exp.rope.freq_base"] == pytest.approx(0.5)
    assert kv["qwen4exp.ple.layers"] == [1]
    assert kv["qwen4exp.note"] == "x"
    assert all(k.startswith("qwen4exp.") for k in kv)


def test_a_multiarchitecture_file_names_the_namespace_with_the_most_keys(gm, tmp_path: Path):
    """Round 3's rule, pinned as a rule and not as its fixture: the reader names the
    declared architecture with the most ``<arch>.*`` pairs, ties by declaration order.
    The round-3 fixture declares the primary namespace FIRST, so a reader that named the
    *first* declared namespace reads exactly the same there. Here the namespace with the
    model's shape keys is declared second: naming the first would read ``n_layer`` and
    every head dim as absent (``bert`` carries no shape keys) while the file declares
    them, and ``arch_kv`` must keep both namespaces' pairs, since P3-4 reads the keys
    P3-3 does not name."""
    from gguf import GGUFWriter

    path = tmp_path / "multi.gguf"
    w = GGUFWriter(str(path), "qxa")
    w.add_array("general.architecture", ["bert", "qwen2"])
    w.add_uint32("bert.pooling_type", 1)
    w.add_uint32("qwen2.block_count", 6)
    w.add_uint32("qwen2.embedding_length", 1024)
    w.add_uint32("qwen2.attention.head_count", 8)
    w.add_uint32("qwen2.attention.key_length", 80)
    w.add_tensor("blk.0.attn_q.weight", f32(32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

    try:
        meta = gm.read_gguf_meta(path)
    except ValueError:
        return  # refusing a file whose architecture it cannot name is as right as picking one

    assert meta.architecture == "qwen2", \
        f"the namespace with the shape keys is the one with the most pairs: {meta.architecture!r}"
    assert meta.n_layer == 6 and meta.embedding_length == 1024
    assert meta.key_length == 80  # the declared dim, not the declared arch's 1024 // 8
    assert meta.arch_kv["bert.pooling_type"] == 1  # nothing dropped from the other namespace
    assert meta.arch_kv["qwen2.block_count"] == 6

    # a tie names the first declared namespace
    tie = tmp_path / "tie.gguf"
    w = GGUFWriter(str(tie), "qxa")
    w.add_array("general.architecture", ["bert", "qwen2"])
    w.add_uint32("bert.pooling_type", 1)
    w.add_uint32("qwen2.block_count", 6)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    try:
        assert gm.read_gguf_meta(tie).architecture == "bert"
    except ValueError:
        pass


def test_a_multiarchitecture_array_that_names_no_keys_is_refused(gm, tmp_path: Path):
    """The other half of round 3's rule, which no test reached: an array architecture
    whose namespaces carry no keys at all is a file that declares an architecture the
    reader cannot use, and must not read as a file that declares none. The round-3
    fixture declares keys under two namespaces, so it never executes the refusal, and a
    reader that kept the array's first element, returned ``architecture = None`` with the
    full ``tensor_bytes`` beside it, or dropped the typed fields, read this file exactly
    as it reads a keyless one — which is the outcome round 3 refused."""
    from gguf import GGUFWriter

    path = tmp_path / "empty-arch.gguf"
    w = GGUFWriter(str(path), "qxa")
    w.add_array("general.architecture", ["qwen2", "bert"])  # declared, and empty namespaces
    w.add_string("general.name", "no keys under either namespace")
    w.add_uint32("tokenizer.ggml.model", 0)
    w.add_tensor("blk.0.attn_q.weight", f32(32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

    with pytest.raises(ValueError):
        gm.read_gguf_meta(path)


def test_a_multiarchitecture_file_is_not_read_as_an_architecture_less_one(gm, tmp_path: Path):
    """``general.architecture`` is an **array of string** in GGUF's multiarchitecture
    form (a file that carries e.g. ``["qwen2", "bert"]`` and both namespaces' keys),
    and the test dependency writes that shape. Checked on this checkout:

        $ .venv/bin/python -c '... GGUFWriter(path, "qxa");
              w.add_array("general.architecture", ["qwen2", "bert"]); ...'
        Duplicated key name 'general.architecture', overwriting it with new value
        ['qwen2', 'bert'] of type ARRAY
        published reader: ['qwen2', 'bert']
        module:  architecture = None | n_layer = None | n_head = None | key_length = None
                 | arch_kv = {} | layer_kinds = []
        keyless file: architecture = qxa | n_layer = None | arch_kv = {}

    the published reader reads the same file's field back as a list of strings.

    The reader keys every typed field and ``arch_kv`` off that key being a *string*,
    so an array makes every one of them read as absent: ``architecture``, ``n_layer``,
    ``n_head``, ``key_length`` all ``None``, ``layer_kinds`` ``[]``, ``arch_kv``
    **empty** — the result the reader gives for a file that carries no arch keys at all
    (last line above). Nothing says "this file declared its arch keys under an
    architecture I did not name", and the card's split of labour is that the keys P3-3
    does not name reach P3-4 through ``arch_kv``: here they are dropped, and what is
    left is a complete, self-consistent-looking read of the whole model's bytes.

    Naming one of the declared architectures, or refusing the file, are both right
    answers; an empty read is not."""
    from gguf import GGUFWriter

    path = tmp_path / "multi.gguf"
    w = GGUFWriter(str(path), "qxa")
    w.add_array("general.architecture", ["qwen2", "bert"])  # GGUF's multiarchitecture form
    w.add_uint32("qwen2.block_count", 4)
    w.add_uint32("qwen2.embedding_length", 1024)
    w.add_uint32("qwen2.attention.head_count", 8)
    w.add_uint32("bert.pooling_type", 1)
    w.add_tensor("blk.0.attn_q.weight", f32(32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

    try:
        meta = gm.read_gguf_meta(path)
    except ValueError:
        return  # a reader that refuses a file whose architecture it cannot name is right

    assert meta.architecture in ("qwen2", "bert"), \
        f"the file declares its architectures, the reader names none: {meta.architecture!r}"
    assert meta.n_layer == 4 and meta.embedding_length == 1024
    assert meta.key_length == 128  # 1024 // 8, the declared arch's own fallback
    assert meta.arch_kv["qwen2.block_count"] == 4
    assert len(meta.tensor_bytes) == 1


def test_the_kv_decoder_returns_every_value_type_the_writer_can_write(gm, tmp_path: Path):
    """The reader's KV decoder, type by type, against what the writer wrote — the
    whole class of "a typed pair decodes to a wrong value / raises", not the handful
    of types the feature tests happen to use: every scalar type at its extremes
    (u64 = 2**64-1, i64 = -2**63, u32 = 2**32-1, i32 = -2**31, f64 = 1e300), a
    non-ASCII string, and arrays of u32 / i32 / str / bool / f64. ``arch_kv`` is the
    reader's KV output (every ``<arch>.*`` pair, plain Python values), so it is the
    thing asserted; a decoder that skips a type, signs it wrong, or dies on an
    extreme fails here."""
    from gguf import GGUFWriter

    path = tmp_path / "types.gguf"
    w = GGUFWriter(str(path), "qxa")
    want = {
        "qxa.k_u8": 255,
        "qxa.k_i8": -128,
        "qxa.k_u16": 65535,
        "qxa.k_i16": -32768,
        "qxa.k_u32": 2 ** 32 - 1,
        "qxa.k_i32": -2 ** 31,
        "qxa.k_u64": 2 ** 64 - 1,
        "qxa.k_i64": -2 ** 63,
        "qxa.k_f32": 0.5,
        "qxa.k_f64": 1e300,
        "qxa.k_true": True,
        "qxa.k_false": False,
        "qxa.k_str": "Qwen3.5-35B（混合）🧵",
        "qxa.a_u32": [0, 7, 1000],
        "qxa.a_i32": [-1, 0, 7],
        "qxa.a_str": ["a", "日本語", ""],
        "qxa.a_bool": [True, False, True],
        "qxa.a_f64": [0.0, -1.5, 2.5],  # the writer packs array floats as f32
    }
    for key, val in want.items():
        if isinstance(val, bool):
            w.add_bool(key, val)
        elif isinstance(val, int):
            {255: w.add_uint8, 65535: w.add_uint16, 2 ** 32 - 1: w.add_uint32,
             2 ** 64 - 1: w.add_uint64, -128: w.add_int8, -32768: w.add_int16,
             -2 ** 31: w.add_int32, -2 ** 63: w.add_int64}[val](key, val)
        elif isinstance(val, float):
            if key.endswith("f64"):
                w.add_float64(key, val)
            else:
                w.add_float32(key, val)
        elif isinstance(val, str):
            w.add_string(key, val)
        else:
            w.add_array(key, val)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

    got = gm.read_gguf_meta(path).arch_kv
    assert set(want) <= set(got), sorted(set(want) - set(got))
    for key, val in want.items():
        assert type(got[key]) is type(val), f"{key}: {got[key]!r} is a {type(got[key]).__name__}"
        assert got[key] == pytest.approx(val), f"{key}: {got[key]!r} != {val!r}"


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    n_layer=st.one_of(st.none(), st.integers(1, 12)),
    embed=st.one_of(st.none(), st.integers(1, 8192)),
    n_head=st.one_of(st.none(), st.integers(1, 64)),
    key_len=st.one_of(st.none(), st.integers(1, 512)),
    val_len=st.one_of(st.none(), st.integers(1, 512)),
    kv_heads=st.one_of(st.none(), st.integers(1, 16),
                       st.lists(st.integers(0, 16), min_size=1, max_size=12)),
    ffn=st.one_of(st.none(), st.integers(1, 65536)),
    win=st.one_of(st.none(), st.integers(1, 4096)),
    win_pat=st.one_of(st.none(), st.integers(1, 8),
                      st.lists(st.booleans(), min_size=1, max_size=12)),
    recurrent=st.one_of(st.none(), st.lists(st.booleans(), min_size=1, max_size=12)),
    interval=st.one_of(st.none(), st.integers(1, 8)),
    ssm=st.tuples(st.one_of(st.none(), st.integers(1, 8)), st.one_of(st.none(), st.integers(1, 512)),
                  st.one_of(st.none(), st.integers(1, 64)), st.one_of(st.none(), st.integers(1, 512)),
                  st.one_of(st.none(), st.integers(1, 8192))),
    experts=st.one_of(st.none(), st.integers(1, 512)),
    used=st.one_of(st.none(), st.integers(1, 64)),
    nextn=st.one_of(st.none(), st.integers(0, 4)),
)
def test_every_typed_field_is_what_the_file_declares(gm, tmp_path_factory, **fields):
    """The typed fields as a class: every declared key reaches its field with the value
    the file carries, in every combination of present/absent keys (each field's shape
    sweeps on its own, so a key that is dropped when an unrelated key is present, a
    prefix typo, a field that reads the neighbour's value, or the head-dim fallback that
    fires when the key IS present is caught here, not only in the one test that names
    that field). ``arch_kv`` is checked in the same pass: every pair written is there
    with the value written (the card's "keeps every ``<arch>.*`` KV pair raw"), so the
    typed read cannot consume a key and drop it from the raw layer.

    The expectations restate the documented rules only: absent → None (nextn → 0),
    key_length/value_length fall back to ``embedding_length // n_head`` only when the
    key is absent, and ``nextn_predict_layers`` counts whole trailing blocks inside
    ``block_count`` (so it is capped by it)."""
    conv, state, group, rank, inner = fields.pop("ssm")
    kv_all = {
        "qxa.block_count": fields["n_layer"],
        "qxa.embedding_length": fields["embed"],
        "qxa.attention.head_count": fields["n_head"],
        "qxa.attention.key_length": fields["key_len"],
        "qxa.attention.value_length": fields["val_len"],
        "qxa.attention.head_count_kv": fields["kv_heads"],
        "qxa.feed_forward_length": fields["ffn"],
        "qxa.attention.sliding_window": fields["win"],
        "qxa.attention.sliding_window_pattern": fields["win_pat"],
        "qxa.attention.recurrent_layers": fields["recurrent"],
        "qxa.full_attention_interval": fields["interval"],
        "qxa.ssm.conv_kernel": conv,
        "qxa.ssm.state_size": state,
        "qxa.ssm.group_count": group,
        "qxa.ssm.time_step_rank": rank,
        "qxa.ssm.inner_size": inner,
        "qxa.expert_count": fields["experts"],
        "qxa.expert_used_count": fields["used"],
        "qxa.nextn_predict_layers": fields["nextn"],
    }
    kv = {k: v for k, v in kv_all.items() if v is not None}
    path = tmp_path_factory.mktemp(f"fields{next(_SHAPES):04d}") / "m.gguf"
    # decoys: keys that are not under the architecture's namespace, one of which starts
    # with the architecture's name. arch_kv is ``<arch>.*``, not ``<arch>*``.
    decoys = {"qxa_legacy.note": "starts with the arch name, not under its namespace",
              "general.name": "not an arch key",
              "tokenizer.ggml.model": "gpt2"}
    write_gguf(path, "qxa", kv={**kv, **decoys})

    meta = gm.read_gguf_meta(path)
    got = {
        "qxa.block_count": meta.n_layer,
        "qxa.embedding_length": meta.embedding_length,
        "qxa.attention.head_count": meta.n_head,
        "qxa.attention.head_count_kv": meta.n_head_kv,
        "qxa.feed_forward_length": meta.feed_forward_length,
        "qxa.attention.sliding_window": meta.sliding_window,
        "qxa.attention.sliding_window_pattern": meta.sliding_window_pattern,
        "qxa.attention.recurrent_layers": meta.recurrent_layers,
        "qxa.full_attention_interval": meta.full_attention_interval,
        "qxa.ssm.conv_kernel": meta.ssm_conv_kernel,
        "qxa.ssm.state_size": meta.ssm_state_size,
        "qxa.ssm.group_count": meta.ssm_group_count,
        "qxa.ssm.time_step_rank": meta.ssm_time_step_rank,
        "qxa.ssm.inner_size": meta.ssm_inner_size,
        "qxa.expert_count": meta.expert_count,
        "qxa.expert_used_count": meta.expert_used_count,
    }
    dims = {"qxa.attention.key_length": meta.key_length,
            "qxa.attention.value_length": meta.value_length}
    for key, want in kv.items():
        if key == "qxa.nextn_predict_layers":
            continue  # the MTP depth is a whole-block count; asserted against n_layer below
        field = {**got, **dims}.get(key)
        assert field is not None, f"{key}: declared {want!r}, the reader has no field for it"
        assert field == want, f"{key}: declared {want!r}, field reads {field!r}"
        # and as the same kind of value: the typed fields feed P3-4's arithmetic, so an
        # int key that reads as a float, or a list of numpy scalars, is a defect there
        assert type(field) is type(want), \
            f"{key}: {field!r} is a {type(field).__name__}, not a {type(want).__name__}"
        if isinstance(want, list):
            assert all(type(x) is type(want[0]) for x in field), \
                f"{key}: mixed element types {sorted({type(x).__name__ for x in field})}"
    absent = {k: v for k, v in got.items() if k not in kv}
    assert all(v is None for v in absent.values()), \
        f"an undeclared key reads as present: {absent}"

    # the head-dim fallback is only for an ABSENT key: embedding_length // n_head
    fallback = (fields["embed"] // fields["n_head"]
                if fields["embed"] is not None and fields["n_head"] else None)
    for key, want in dims.items():
        declared = fields["key_len"] if key.endswith("key_length") else fields["val_len"]
        assert want == (declared if declared is not None else fallback), \
            f"{key}: field {want!r}, declared {declared!r}, fallback {fallback!r}"

    nextn = fields["nextn"] or 0
    assert meta.nextn_predict_layers == (min(nextn, fields["n_layer"]) if nextn and fields["n_layer"] else nextn)
    # the raw layer keeps every declared pair, with the value written, and nothing else
    assert meta.arch_kv == kv, sorted(set(kv) ^ set(meta.arch_kv))


# ---------------------------------------------------------------------------
# layer kinds from tensors
# ---------------------------------------------------------------------------


def hybrid_tensors(n_layer: int, attention_every: int = 4, mtp: int = 0) -> dict[str, np.ndarray]:
    """DeltaNet blocks (ssm_* plus the fused attn_qkv/attn_gate) with a full-attention
    block every *attention_every*; the last *mtp* blocks are attention MTP blocks"""
    t: dict[str, np.ndarray] = {"token_embd.weight": f32(64)}
    for i in range(n_layer):
        if i >= n_layer - mtp or (i + 1) % attention_every == 0:
            for name in ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_up"):
                t[f"blk.{i}.{name}.weight"] = f32(32)
        else:
            for name in ("attn_qkv", "attn_gate", "ssm_out", "ffn_up"):
                t[f"blk.{i}.{name}.weight"] = f32(32)
            t[f"blk.{i}.ssm_a"] = f32(32)
    return t


def test_layer_kinds_come_from_the_tensors(gm, tmp_path: Path):
    meta = gm.read_gguf_meta(write_gguf(tmp_path / "m.gguf", "qwen35",
                                        kv={"qwen35.block_count": 8},
                                        tensors=hybrid_tensors(8)))
    assert meta.layer_kinds == ["recurrent", "recurrent", "recurrent", "attention"] * 2


def test_the_trailing_mtp_block_is_attention_where_the_interval_says_recurrent(gm, tmp_path: Path):
    """The 35B-A3B case: no recurrent_layers array, interval 4, and block 8 (the
    nextn block, (8 + 1) % 4 != 0) carries attention tensors"""
    meta = gm.read_gguf_meta(write_gguf(
        tmp_path / "m.gguf", "qwen35moe",
        kv={"qwen35moe.block_count": 9, "qwen35moe.full_attention_interval": 4,
            "qwen35moe.nextn_predict_layers": 1},
        tensors=hybrid_tensors(9, mtp=1)))
    assert meta.layer_kinds[8] == "attention"
    assert meta.layer_kinds.count("attention") == 3


def test_fused_qkv_alone_is_attention_and_an_empty_block_is_other(gm, tmp_path: Path):
    meta = gm.read_gguf_meta(write_gguf(tmp_path / "m.gguf", "phi3", kv={"phi3.block_count": 3},
                                        tensors={"blk.0.attn_qkv.weight": f32(32),
                                                 "blk.1.attn_norm.weight": f32(32),
                                                 "blk.1.ffn_up.weight": f32(32)}))
    assert meta.layer_kinds == ["attention", "other", "other"]


# ---------------------------------------------------------------------------
# tensor bytes
# ---------------------------------------------------------------------------


def test_tensor_bytes_by_name(gm, tmp_path: Path):
    meta = gm.read_gguf_meta(write_gguf(tmp_path / "m.gguf", tensors={
        "token_embd.weight": f32(256), "blk.0.attn_q.weight": f32(64), "output.weight": f32(96)}))
    assert meta.tensor_bytes == {"token_embd.weight": 256, "blk.0.attn_q.weight": 64,
                                 "output.weight": 96}


def test_bytes_are_offset_gaps_padding_included(gm, tmp_path: Path):
    """A 4-byte tensor occupies 32 bytes of the file, wherever it sits"""
    meta = gm.read_gguf_meta(write_gguf(tmp_path / "m.gguf", tensors={
        "a.weight": f32(4), "b.weight": f32(64), "c.weight": f32(4)}))
    assert meta.tensor_bytes == {"a.weight": 32, "b.weight": 64, "c.weight": 32}


def pad(nbytes: int, align: int) -> int:
    """GGML_PAD: what a writer puts in the file for a tensor of *nbytes*"""
    return nbytes + ((align - nbytes % align) % align)


_NAMED_SHAPES = st.lists(st.sampled_from([0, 4, 32, 64, 100, 1000, 4100]), min_size=1, max_size=8)


def shape_files(sizes: list[int]) -> dict[str, np.ndarray]:
    """One tensor per size, on its own block, a third of them routed experts"""
    return {f"blk.{i}.{'ffn_up_exps' if i % 3 == 0 else 'attn_q'}.weight": f32(nbytes)
            for i, nbytes in enumerate(sizes)}


@settings(max_examples=30, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(sizes=_NAMED_SHAPES, align=st.sampled_from([8, 16, 32, 64, 128, 1024]))
def test_the_gap_rule_is_the_published_reader_on_every_shape(gm, sizes, align, tmp_path_factory):
    """The gap rule — the reader's whole load-bearing rule — against the published
    reader shape by shape, not case by case: every tensor's gap bytes equal
    ``pad(GGUFReader.n_bytes, alignment)``, for every set of sizes (0 included, so
    a 0-byte tensor at the end, at the front and beside a non-empty one is in the
    sweep: that is the class of "a whole file read as truncated" and of "bytes
    attributed by name instead of by position") and every alignment a writer can
    set. The category sums follow the card's rule (whole trailing block = nextn,
    ``_exps`` = expert, rest dense) on every shape too, so a tensor that moves
    category with the shape is caught."""
    from gguf import GGUFReader, GGUFWriter

    path = tmp_path_factory.mktemp(f"shapes{next(_SHAPES):04d}") / "m.gguf"
    w = GGUFWriter(str(path), "qxa")
    w.add_custom_alignment(align)
    w.add_uint32("qxa.block_count", len(sizes))
    w.add_uint32("qxa.nextn_predict_layers", 1)
    for name, arr in shape_files(sizes).items():
        w.add_tensor(name, arr)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

    oracle = {t.name: pad(t.n_bytes, align) for t in GGUFReader(str(path)).tensors}
    meta = gm.read_gguf_meta(path)
    assert meta.tensor_bytes == oracle

    n_layer = len(sizes)
    ref = {"dense": 0, "expert": 0, "nextn": 0}
    for name, nbytes in oracle.items():
        block = int(name.split(".")[1])
        key = ("nextn" if block >= n_layer - 1      # the whole trailing MTP block
               else "expert" if "_exps." in name   # the routed experts
               else "dense")
        ref[key] += nbytes
    assert meta.tensor_bytes_by_category == ref
    assert sum(meta.tensor_bytes_by_category.values()) == sum(oracle.values())


@settings(max_examples=20, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(shards=st.integers(1, 3), sizes=st.lists(st.sampled_from([0, 32, 128, 1000]), min_size=1, max_size=4))
def test_a_split_model_sums_every_shard_on_every_shape(gm, shards, sizes, tmp_path_factory):
    """The card: tensor bytes sum over every shard. A split model built with a
    truthful count key accounts, for every shape, for each shard's tensors at that
    shard's padded size, and reads as many tensors as ``split.tensors.count``
    declares (the key the card names beside ``split.count``, and the one llama.cpp
    fills with the whole model's tensor count)."""
    from gguf import GGUFReader

    at = tmp_path_factory.mktemp(f"splits{next(_SHAPES):04d}")
    first = None
    want: dict[str, int] = {}
    for i in range(1, shards + 1):
        path = at / f"m-{i:05d}-of-{shards:05d}.gguf"
        kv = {"split.no": i - 1, "split.count": shards, "split.tensors.count": shards * len(sizes)}
        if i == 1:
            kv["qxa.block_count"] = shards * len(sizes)
        tensors = {f"blk.{(i - 1) * len(sizes) + j}.ffn_up_exps.weight": f32(nbytes)
                   for j, nbytes in enumerate(sizes)}
        write_gguf(path, "qxa", kv=kv, tensors=tensors)
        want.update({t.name: pad(t.n_bytes, ALIGN) for t in GGUFReader(str(path)).tensors})
        if i == 1:
            first = path

    meta = gm.read_gguf_meta(first)
    assert meta.tensor_bytes == want
    assert len(meta.tensor_bytes) == read_kv_int(first, "split.tensors.count")
    assert meta.tensor_bytes_by_category["expert"] == sum(want.values())


_KIND_TENSORS = {"attention": ("attn_q", "attn_k", "attn_v", "attn_output"),
                 "recurrent": ("attn_qkv", "attn_gate", "ssm_a", "ssm_out"),
                 "other": ("ffn_up", "ffn_down")}


def kind_of(name: str) -> str:
    """The card's rule, restated: ssm_* -> recurrent, else attn_q/k/v/qkv -> attention,
    else other"""
    comp = name.split(".")[2]
    return ("recurrent" if comp.startswith("ssm_")
            else "attention" if comp in ("attn_q", "attn_k", "attn_v", "attn_qkv") else "other")


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(n_layer=st.integers(1, 8),
       kinds=st.lists(st.sampled_from(list(_KIND_TENSORS)), min_size=8, max_size=8),
       nextn=st.integers(0, 3),
       sizes=st.lists(st.sampled_from([0, 32, 96, 100, 1000]), min_size=1, max_size=6))
def test_the_layer_kinds_and_the_three_categories_follow_the_card_on_every_shape(
        gm, n_layer, kinds, nextn, sizes, tmp_path_factory):
    """The card's two tensor-derived rules, swept: ``layer_kinds`` is one entry per block
    from that block's tensors (``ssm_*`` → recurrent, else ``attn_q/k/v/qkv`` →
    attention, else other), and the categories are whole trailing MTP blocks (``i >=
    n_layer - nextn``, for any ``nextn`` the arch declares, not only 1) over ``_exps``
    (expert) over everything else (dense). The pinned fixtures cover one MTP depth (1)
    and one hybrid; the rules are quantified — so an off-by-one in the block boundary, a
    depth of 2 that classifies only the last block, ``_exps`` outranking the MTP block,
    a block whose kind moves with its neighbours, and the bytes that land in a category
    at a 0-byte tensor are all in the sweep. Tensor sizes are not multiples of the
    alignment (padding included) and the published reader is the oracle for the bytes."""
    from gguf import GGUFReader, GGUFWriter

    kinds = kinds[:n_layer]
    tensors: dict[str, np.ndarray] = {"token_embd.weight": f32(100),
                                      "per_layer_token_embd.weight": f32(96),
                                      "output.weight": f32(0)}
    for i, kind in enumerate(kinds):
        for comp in _KIND_TENSORS[kind]:
            tensors[f"blk.{i}.{comp}.weight"] = f32(sizes[i % len(sizes)])
        tensors[f"blk.{i}.ffn_up_exps.weight"] = f32(sizes[(i + 1) % len(sizes)])
        tensors[f"blk.{i}.ffn_gate_inp.weight"] = f32(32)
        tensors[f"blk.{i}.ffn_down_shexp.weight"] = f32(64)

    path = tmp_path_factory.mktemp(f"kinds{next(_SHAPES):04d}") / "m.gguf"
    w = GGUFWriter(str(path), "qxa")
    w.add_uint32("qxa.block_count", n_layer)
    if nextn:
        w.add_uint32("qxa.nextn_predict_layers", nextn)
    for name, arr in tensors.items():
        w.add_tensor(name, arr)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

    oracle = {t.name: pad(t.n_bytes, ALIGN) for t in GGUFReader(str(path)).tensors}
    meta = gm.read_gguf_meta(path)

    assert len(meta.layer_kinds) == n_layer
    assert meta.layer_kinds == kinds, f"{meta.layer_kinds} != {kinds}"

    mtp = set(range(n_layer - nextn, n_layer)) if nextn else set()
    want = {"dense": 0, "expert": 0, "nextn": 0}
    for name, nbytes in oracle.items():
        m = re.match(r"^blk\.(\d+)\.", name)
        block = int(m.group(1)) if m else None
        key = ("nextn" if block in mtp else          # the WHOLE trailing block, depth = nextn
               "expert" if "_exps" in name else     # the routed experts
               "dense")                             # shexp, the router, the n-gram table, embeddings
        want[key] += nbytes
    assert meta.tensor_bytes_by_category == want
    assert meta.tensor_bytes == oracle
    assert sum(meta.tensor_bytes_by_category.values()) == sum(oracle.values())


@settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(shards=st.integers(1, 3),
       aligns=st.lists(st.sampled_from([8, 16, 32, 64]), min_size=3, max_size=3),
       sizes=st.lists(st.sampled_from([0, 4, 100, 1000]), min_size=1, max_size=4),
       nextn=st.integers(0, 2),
       empty_first=st.booleans())
def test_a_whole_model_reads_the_same_as_its_shards_on_every_shape(
        gm, shards, aligns, sizes, nextn, empty_first, tmp_path_factory):
    """The reader's contract on a whole model, all the shapes at once: split over 1-3
    shards, each measured at its own ``general.alignment``, tensors of 0 / unaligned /
    aligned sizes, a quant type no published reader knows (42, patched in after the
    oracle is taken), any MTP depth, and the first shard carrying tensors or none (what
    ``--no-tensor-first-split`` leaves). Every field of the result is checked against the
    published reader over every shard and the card's rules: the bytes by name and by
    category, the block kinds, the shard list, the split count, and the declared tensor
    total. An interaction between the pieces (a shard's bytes measured at the wrong
    alignment once a second shard exists, the MTP boundary in a model whose tensors are
    spread over shards, a category that moves with the shard a tensor sits in) is a
    composite defect that no single-shape test sees."""
    from gguf import GGUFReader, GGUFWriter

    at = tmp_path_factory.mktemp(f"whole{next(_SHAPES):04d}")
    per_shard = [0 if (empty_first and i == 0) else len(sizes) for i in range(shards)]
    total = sum(per_shard)
    whole: dict[str, int] = {}
    kinds: dict[int, str] = {}
    first = at / f"m-00001-of-{shards:05d}.gguf"

    for i in range(shards):
        path = at / f"m-{i + 1:05d}-of-{shards:05d}.gguf"
        w = GGUFWriter(str(path), "qxa")
        w.add_custom_alignment(aligns[i])
        w.add_uint16("split.no", i)
        w.add_uint16("split.count", shards)
        w.add_int32("split.tensors.count", total)
        if i == 0:
            w.add_uint32("qxa.block_count", total)
            if nextn:
                w.add_uint32("qxa.nextn_predict_layers", nextn)
        comp = ["ffn_up_exps", "attn_q", "ssm_a", "ffn_down_shexp"]
        names = []
        for j in range(per_shard[i]):
            block = sum(per_shard[:i]) + j
            c = comp[block % len(comp)]
            names.append(f"blk.{block}.{c}.weight")
            w.add_tensor(names[-1], f32(sizes[j % len(sizes)]))
            kinds[block] = kind_of(names[-1])
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()
        # the oracle, taken before the type is patched: the published reader cannot read
        # type 42 (the card's fact), and patching the type changes no offset
        whole.update({t.name: pad(t.n_bytes, aligns[i]) for t in GGUFReader(str(path)).tensors})
        if names:
            patch_tensor_type(path, names[0], 42)  # Q2_0, unknown to PyPI gguf 0.19.0

    meta = gm.read_gguf_meta(first)
    assert meta.split_count == shards == len(meta.files)
    assert meta.tensor_bytes == whole
    assert len(meta.tensor_bytes) == total  # split.tensors.count, declared in every shard
    assert meta.layer_kinds == [kinds[b] for b in range(total)]
    mtp = set(range(total - nextn, total)) if nextn else set()
    want = {"dense": 0, "expert": 0, "nextn": 0}
    for name, nbytes in whole.items():
        block = int(re.match(r"^blk\.(\d+)\.", name).group(1))
        want["nextn" if block in mtp else "expert" if "_exps" in name else "dense"] += nbytes
    assert meta.tensor_bytes_by_category == want


def test_the_mtp_depth_is_a_count_of_whole_blocks_inside_block_count(gm, tmp_path: Path):
    """The card: ``nextn_predict_layers`` "counts **whole trailing blocks** inside
    ``block_count``". A file that declares more MTP layers than it has blocks (4 blocks,
    8 declared — what a copied MTP metadata block leaves behind) has no 5th block to
    count: the depth the result reports is a count of blocks the model has, and every
    tensor of a block that exists is MTP. Uncapped, the field reports 8 blocks for a
    4-block model and the block boundary is negative, so the answer differs by the
    reported depth."""
    tensors = {"token_embd.weight": f32(64),
               "blk.0.attn_q.weight": f32(64),
               "blk.0.ffn_up_exps.weight": f32(128),   # inside an MTP block: nextn, not expert
               "blk.1.ssm_a.weight": f32(32),
               "blk.2.attn_q.weight": f32(96),
               "blk.3.ffn_down.weight": f32(64)}
    meta = gm.read_gguf_meta(write_gguf(tmp_path / "m.gguf", "qwen35moe", kv={
        "qwen35moe.block_count": 4, "qwen35moe.nextn_predict_layers": 8}, tensors=tensors))
    assert meta.n_layer == 4
    assert meta.nextn_predict_layers == 4, \
        f"8 MTP layers declared in a 4-block model: {meta.nextn_predict_layers}"
    # every block that exists is trailing MTP (its _exps tensor with it); the embedding,
    # which is in no block, is not a trailing block's tensor
    assert meta.tensor_bytes_by_category == {"dense": 64, "expert": 0, "nextn": 64 + 128 + 32 + 96 + 64}


def test_categories_expert_shared_expert_router_and_mtp_blocks(gm, tmp_path: Path):
    tensors = {
        "token_embd.weight": f32(64),                     # dense
        "per_layer_token_embd.weight": f32(64),           # dense: Flash-Next's n-gram table
        "blk.0.ffn_gate_exps.weight": f32(1024),          # expert
        "blk.0.ffn_down_exps.weight": f32(1024),          # expert
        "blk.0.ffn_gate_shexp.weight": f32(96),           # dense: the shared expert
        "blk.0.ffn_gate_inp.weight": f32(32),             # dense: the router
        "blk.1.attn_q.weight": f32(32),                   # dense
        "blk.2.attn_q.weight": f32(128),                  # nextn: the whole trailing block
        "blk.2.ffn_up_exps.weight": f32(256),             # nextn, though it is named _exps
        "blk.2.nextn.eh_proj.weight": f32(32),            # nextn
    }
    meta = gm.read_gguf_meta(write_gguf(tmp_path / "m.gguf", "qwen35moe", kv={
        "qwen35moe.block_count": 3, "qwen35moe.nextn_predict_layers": 1}, tensors=tensors))
    assert meta.tensor_bytes_by_category == {"dense": 64 + 64 + 96 + 32 + 32,
                                             "expert": 2048,
                                             "nextn": 128 + 256 + 32}


def test_categories_always_carry_all_three_keys(gm, tmp_path: Path):
    meta = gm.read_gguf_meta(write_gguf(tmp_path / "m.gguf", tensors={"token_embd.weight": f32(64)}))
    assert meta.tensor_bytes_by_category == {"dense": 64, "expert": 0, "nextn": 0}


def patch_tensor_type(path: Path, name: str, ggml_type: int) -> None:
    """Rewrite one tensor's ggml type in place: tensor info is u64 name length, name,
    u32 n_dims, u64 dims[n_dims], u32 type, u64 offset"""
    data = bytearray(path.read_bytes())
    encoded = name.encode()
    at = data.index(struct.pack("<Q", len(encoded)) + encoded) + 8 + len(encoded)
    (n_dims,) = struct.unpack_from("<I", data, at)
    struct.pack_into("<I", data, at + 4 + 8 * n_dims, ggml_type)
    path.write_bytes(bytes(data))


def test_a_last_tensor_of_zero_bytes_is_not_a_truncated_file(gm, tmp_path: Path):
    """An empty tensor's data starts exactly at the end of the file, which is a
    whole file, not a cut one: gguf-py writes it (pad(0) == 0, so it adds no
    bytes) and gguf.GGUFReader reads it back as 0 bytes. Asserted below, so the
    reader's own failure is the only thing this test can fail on."""
    from gguf import GGUFReader

    path = write_gguf(tmp_path / "m.gguf", tensors={
        "blk.0.attn_q.weight": f32(64), "blk.1.attn_q.weight": f32(0)})
    assert {t.name: t.n_bytes for t in GGUFReader(str(path)).tensors} == {
        "blk.0.attn_q.weight": 64, "blk.1.attn_q.weight": 0}

    meta = gm.read_gguf_meta(path)
    assert meta.tensor_bytes == {"blk.0.attn_q.weight": 64, "blk.1.attn_q.weight": 0}
    assert meta.tensor_bytes_by_category == {"dense": 64, "expert": 0, "nextn": 0}


def test_a_zero_byte_tensor_does_not_take_the_next_tensor_s_bytes(gm, tmp_path: Path):
    """An empty tensor shares its data offset with the tensor written after it
    (gguf-py pads each tensor's data to the alignment and pad(0) is 0), so which
    one owns the bytes is decided by the order the gaps are computed in. Here the
    empty tensor is an expert's and the neighbour is dense, and the neighbour's
    name sorts first, so a tie-break on the name hands the dense tensor's 128
    bytes to the empty expert tensor: expert 128 / dense 0 where the file says
    dense 128 / expert 0 (gguf.GGUFReader, asserted below, sizes them 0 and 128)."""
    from gguf import GGUFReader

    path = write_gguf(tmp_path / "m.gguf", "qwen35moe",
                      kv={"qwen35moe.block_count": 2},
                      tensors={"blk.1.ffn_up_exps.weight": f32(0),   # written first
                               "blk.0.attn_q.weight": f32(128)})
    assert {t.name: t.n_bytes for t in GGUFReader(str(path)).tensors} == {
        "blk.1.ffn_up_exps.weight": 0, "blk.0.attn_q.weight": 128}

    meta = gm.read_gguf_meta(path)
    assert meta.tensor_bytes == {"blk.1.ffn_up_exps.weight": 0, "blk.0.attn_q.weight": 128}
    assert meta.tensor_bytes_by_category == {"dense": 128, "expert": 0, "nextn": 0}


def test_an_unknown_quant_type_still_reads(gm, tmp_path: Path):
    """Flash-Next's type 42 (Q2_0), unknown to PyPI gguf 0.19.0: the gap rule
    needs no type table"""
    path = write_gguf(tmp_path / "m.gguf", tensors={"a.weight": f32(128), "b.weight": f32(64)})
    patch_tensor_type(path, "a.weight", 42)
    patch_tensor_type(path, "b.weight", 9999)
    meta = gm.read_gguf_meta(path)
    assert meta.tensor_bytes == {"a.weight": 128, "b.weight": 64}


# ---------------------------------------------------------------------------
# split models
# ---------------------------------------------------------------------------


def write_split(tmp_path: Path, shards: int) -> Path:
    for i in range(1, shards + 1):
        kv = {"split.no": i - 1, "split.count": shards, "split.tensors.count": shards}
        if i == 1:
            kv |= {"qwen4exp.block_count": 2, "qwen4exp.expert_count": 512}
        write_gguf(tmp_path / f"m-{i:05d}-of-{shards:05d}.gguf", "qwen4exp", kv=kv,
                   tensors={f"blk.{i - 1}.ffn_up_exps.weight": f32(64 * i)})
    return tmp_path / f"m-00001-of-{shards:05d}.gguf"


def test_a_split_model_reads_every_shard_from_the_first(gm, tmp_path: Path):
    meta = gm.read_gguf_meta(write_split(tmp_path, 3))
    assert meta.split_count == 3
    assert [p.name for p in meta.files] == ["m-00001-of-00003.gguf", "m-00002-of-00003.gguf",
                                            "m-00003-of-00003.gguf"]
    assert meta.tensor_bytes == {"blk.0.ffn_up_exps.weight": 64, "blk.1.ffn_up_exps.weight": 128,
                                 "blk.2.ffn_up_exps.weight": 192}
    assert meta.tensor_bytes_by_category["expert"] == 384
    assert meta.expert_count == 512  # KV pairs from the first shard


def patch_split_count(path: Path, value: int) -> None:
    """Rewrite the first shard's ``split.count`` KV value.

    The KV value type is a **u32** in GGUF v3 (PyPI's writer packs it with
    ``self._pack("I", vtype)``, gguf_writer.py:1308), so the value sits four bytes
    past the type byte: writing at ``at + 1`` overwrites the type's upper bytes and
    corrupts the file for every value except 0 (checked here: patching this
    fixture's shard to 1 that way yields
    ``ValueError: ...: unknown GGUF value type 260``, because 260 is 0x104 = the
    type byte 04 followed by the 01 that was meant to be the value).

    0 is what llama.cpp's gguf-split has in every shard while it is splitting —
    it writes the count as a placeholder per shard (tools/gguf-split/gguf-split.cpp:244)
    and only fixes it once every shard exists (:277) — so it is what sits on disk
    when a split is interrupted. llama.cpp's own merge path refuses the same file
    ("input file does not contain a valid split count", :454-470)."""
    data = bytearray(path.read_bytes())
    key = struct.pack("<Q", len("split.count")) + b"split.count"
    at = data.index(key) + len(key)
    assert data[at] == 4 and data[at + 1:at + 4] == bytes(3)  # uint32, as write_split writes it
    struct.pack_into("<I", data, at + 4, value)
    path.write_bytes(bytes(data))


def zero_split_count(path: Path) -> None:
    patch_split_count(path, 0)


_KV_INT = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f",
           10: "<Q", 11: "<q", 12: "<d"}


def read_kv_pair(path: Path, key: str, chunk: int = 4 << 20, cap: int = 64 << 20) -> tuple[int, int]:
    """One integer KV pair off the raw file, as ``(value type id, value)``.

    The published reader cannot be the oracle for the split Flash-Next (its type 42
    tensor makes ``GGUFReader`` raise, the card's fact), and the reader under test
    exposes no KV accessor, so the split keys are read here: scan the KV section in
    chunks, read the u32 value type (GGUF v3) and decode the value by that type.

    Checked on this box's Flash-Next shard 1: ``split.no`` = u16 0,
    ``split.count`` = **u16** 2, ``split.tensors.count`` = **i32** 1224, sitting at
    offset 10946244 of a 10969824-byte header (the types gguf-split writes,
    tools/gguf-split/gguf-split.cpp:243-245, u16/i32 — not the uint32 the fixture's
    writer uses, and the reader parses both; pinned by the real-file test below)."""
    with open(path, "rb") as f:
        seen = b""
        needle = struct.pack("<Q", len(key)) + key.encode()
        while needle not in seen and len(seen) < cap:
            more = f.read(chunk)
            if not more:
                break
            seen += more
        at = seen.index(needle) + len(needle)
        (vtype,) = struct.unpack_from("<I", seen, at)
        (val,) = struct.unpack_from(_KV_INT[vtype], seen, at + 4)
    return int(vtype), int(val)


def read_kv_int(path: Path, key: str) -> int:
    return read_kv_pair(path, key)[1]


def test_a_split_model_reads_every_shard_when_its_count_key_cannot_be_trusted(gm, tmp_path: Path):
    """A split model's tensors are spread over every shard; reading the first shard
    must account for all of them (the card: tensor bytes sum over every shard).
    With the count key unusable the reader trusts it, sees one shard, and reports
    the model at a third of its weights without a word."""
    first = write_split(tmp_path, 3)
    zero_split_count(first)

    meta = gm.read_gguf_meta(first)
    assert set(meta.tensor_bytes) == {"blk.0.ffn_up_exps.weight", "blk.1.ffn_up_exps.weight",
                                      "blk.2.ffn_up_exps.weight"}
    assert meta.tensor_bytes_by_category["expert"] == 64 + 128 + 192


def test_a_split_model_never_reports_fewer_tensors_than_its_split_declares(gm, tmp_path: Path):
    """A shard's own file name and its ``split.tensors.count`` (the key the card
    names beside ``split.count``) both say how much model there is; a read that
    accounts for less is a partial read. ``split.count`` is the only key the reader
    consults, so a count key that contradicts them — 1 in a file named
    ``-00001-of-00003.gguf``, which is what a stale/copied count KV leaves behind —
    reads one shard and reports the model at a third of its weights, with nothing
    in the result saying so. Refusing the file is an equally right answer; a silent
    fraction is not.

    The declared total is read off the raw KV (``read_kv_int``), and the same check
    on this box's real split model holds: shard 1 declares 1224 and spreads 373 +
    851 tensors over its two shards."""
    first = write_split(tmp_path, 3)
    patch_split_count(first, 1)  # a usable-looking count that contradicts the name
    declared = read_kv_int(first, "split.tensors.count")
    assert declared == 3  # write_split's KV

    try:
        meta = gm.read_gguf_meta(first)
    except (ValueError, FileNotFoundError):
        return  # a reader that refuses a model whose metadata contradicts its name is right
    assert len(meta.tensor_bytes) == declared
    assert meta.tensor_bytes_by_category["expert"] == 64 + 128 + 192


def build_split(at: Path, *, shards: int = 3, name_count: int | None = None,
                plain: bool = False, key: str | None = "count", count: int | None = None,
                key_type: str = "u32", tensors_each: int | list[int] = 1, drop: int | None = None,
                read_shard: int = 1) -> tuple[Path, list[Path]]:
    """One split model, shaped scenario by scenario: the count key, the file name and
    the shards on disk are three sources that a producer (llama.cpp's gguf-split, an
    interrupted split, a merge, a copy that dropped a shard) can leave disagreeing.

    `key`: "count" writes ``split.count`` (value `count`, default `shards`) with
    `key_type` — "u32" (PyPI's writer) / "u16" / "i32" (the types gguf-split writes,
    seen on this box's Flash-Next shard 1: ``split.count`` u16 2, ``split.no`` u16 0,
    ``split.tensors.count`` i32 1224); "array" writes an array, which is no count at
    all; None omits the key. `name_count` is the count carried in the names (default
    `shards`); `plain` names the single file ``merged.gguf`` (no -NNNNN-of-MMMMM
    pattern); `drop` leaves a 1-based shard unwritten; `read_shard` picks the shard the
    reader is handed. Returns (the path handed to the reader, the files written).

    Every tensor is 64/96 bytes: not a multiple of the 32-byte alignment, so each
    shard's last tensor carries padding and a shard-measured byte count is checkable."""
    from gguf import GGUFWriter

    name_count = shards if name_count is None else name_count
    per_shard = ([tensors_each] * shards
                 if isinstance(tensors_each, int) else list(tensors_each))
    total_tensors = sum(per_shard)
    written: list[Path] = []
    for i in range(1, shards + 1):
        if i == drop:
            continue
        name = "merged.gguf" if plain else f"m-{i:05d}-of-{name_count:05d}.gguf"
        w = GGUFWriter(str(at / name), "qxa")
        w.add_uint16("split.no", i - 1)
        declared = shards if count is None else count
        if key == "count":
            {"u32": w.add_uint32, "u16": w.add_uint16, "i32": w.add_int32}[key_type](
                "split.count", declared)
            w.add_int32("split.tensors.count", total_tensors)
        elif key == "array":
            w.add_array("split.count", [declared, declared])
        if i == 1:
            w.add_uint32("qxa.block_count", total_tensors)
        for j in range(per_shard[i - 1]):
            w.add_tensor(f"blk.{sum(per_shard[:i - 1]) + j}.ffn_up_exps.weight",
                         f32(64 + 32 * ((i + j) % 3)))
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()
        written.append(at / name)
    handed = ("merged.gguf" if plain
              else f"m-{read_shard:05d}-of-{name_count:05d}.gguf")
    return at / handed, written


REFUSE_OK = "refuse-or-read-everything"

# scenario -> builder kwargs -> expected (files, whole-model tensors) / the exception /
# REFUSE_OK. A successful read always accounts for the WHOLE model: the tensors of
# every shard, each at that shard's padded size.
_SPLIT_SCENARIOS = [
    ("the count key agrees with the name", {}, (3, 3)),
    ("the count key is 0 — gguf-split's placeholder in every shard of an interrupted split",
     {"count": 0}, (3, 3)),
    ("the count key is absent", {"key": None}, (3, 3)),
    ("the count key is an array, not a count", {"key": "array"}, (3, 3)),
    ("the count key is u16 — the type gguf-split writes", {"key_type": "u16"}, (3, 3)),
    ("the count key is i32 — the type gguf-split writes", {"key_type": "i32"}, (3, 3)),
    ("the count key is 1 and the name says 3", {"count": 1}, REFUSE_OK),
    ("the count key is 2 and the name says 3: the siblings it names do not exist",
     {"count": 2}, FileNotFoundError),
    ("a first shard carrying no tensors — gguf-split's no_tensor_first_split",
     {"tensors_each": [0, 1, 1]}, (3, 2)),
    ("a shard was deleted", {"drop": 2}, FileNotFoundError),
    ("reading a later shard of a two-shard split", {"shards": 2, "read_shard": 2},
     FileNotFoundError),
    ("llama.cpp's merged output: count 0, plain name, whole model in one file",
     {"plain": True, "shards": 1, "count": 0, "tensors_each": 3}, (1, 3)),
    ("count > 1 under a plain name: there are no siblings to read",
     {"plain": True, "shards": 1, "count": 3, "tensors_each": 3}, ValueError),
    ("a plain file: no split keys, no pattern in the name",
     {"plain": True, "shards": 1, "key": None, "tensors_each": 3}, (1, 3)),
]


@pytest.mark.parametrize("scenario,kwargs,want", _SPLIT_SCENARIOS,
                         ids=[s for s, *_ in _SPLIT_SCENARIOS])
def test_a_split_model_is_read_from_the_first_shard_on_every_shape_a_producer_leaves_on_disk(
        gm, tmp_path: Path, scenario, kwargs, want):
    """Split discovery as a class. The card: the KV pairs are in the first shard and
    the tensors spread over all of them, so tensor bytes sum over every shard. Each
    shape the producers leave on disk reads as the whole model, as a loud refusal, or
    not at all — never as a silent fraction of it with a self-consistent-looking
    ``split_count`` beside it (that is the round-2 finding, kept in the sweep)."""
    from gguf import GGUFReader

    handed, written = build_split(tmp_path, **kwargs)
    whole = {t.name: pad(t.n_bytes, ALIGN)
             for p in written for t in GGUFReader(str(p)).tensors}

    if isinstance(want, type) and issubclass(want, Exception):
        with pytest.raises(want):
            gm.read_gguf_meta(handed)
        return

    try:
        meta = gm.read_gguf_meta(handed)
    except (ValueError, FileNotFoundError):
        if want is REFUSE_OK:
            return                       # refusing a model whose metadata contradicts its name is right
        raise
    if want is REFUSE_OK:
        assert meta.tensor_bytes == whole  # ... and so is reading every shard the name names
        return

    files, tensors = want
    assert len(meta.files) == files
    assert len(meta.tensor_bytes) == tensors
    assert meta.tensor_bytes == whole
    assert meta.tensor_bytes_by_category["expert"] == sum(whole.values())


def test_each_shard_is_measured_by_its_own_alignment(gm, tmp_path: Path):
    """A split's shards need not agree on ``general.alignment``: this box's real
    Flash-Next shards carry no alignment key at all (both pad at the default 32), and
    the card puts the KV pairs in the first shard, so a later shard may never see the
    key. A tensor's bytes come from *its own* file — the data section starts at that
    file's first aligned offset past its header, and its last tensor's bytes run to
    that file's end — so the same 72-byte tensor is 72 bytes in a shard aligned at 8
    and 96 in one aligned at 32. A reader that took the first shard's alignment for
    every shard, or measured a shard against the wrong file, mixes the two."""
    from gguf import GGUFReader, GGUFWriter

    want: dict[str, int] = {}
    for i, align in ((1, 8), (2, 32)):
        path = tmp_path / f"m-{i:05d}-of-00002.gguf"
        w = GGUFWriter(str(path), "qxa")
        if i == 1:
            w.add_custom_alignment(align)
            w.add_uint32("qxa.block_count", 2)
            w.add_uint32("split.count", 2)
            w.add_int32("split.tensors.count", 2)
        w.add_tensor(f"blk.{i - 1}.attn_q.weight", f32(72))  # 8 pads to 72, 32 pads to 96
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()
        want.update({t.name: pad(t.n_bytes, align) for t in GGUFReader(str(path)).tensors})

    meta = gm.read_gguf_meta(tmp_path / "m-00001-of-00002.gguf")
    assert meta.tensor_bytes == want
    assert meta.tensor_bytes["blk.0.attn_q.weight"] == 72
    assert meta.tensor_bytes["blk.1.attn_q.weight"] == 96


def test_a_cut_shard_raises_value_error(gm, tmp_path: Path):
    """Every shard's header is parsed, so a shard cut short is a cut model: the reader
    names ValueError for a file that is cut short, and that must hold for a shard it
    reaches past the first — a reader that parsed only shard 1's header, or that measured
    the last shard against shard 1's size, reads the model short by that shard's weights
    and reports a self-consistent split_count beside it."""
    for cut in (12, 40, 64):
        first = write_split(tmp_path, 2)
        data = (tmp_path / "m-00002-of-00002.gguf").read_bytes()
        assert len(data) > 64  # the cut is inside the shard, not past it
        (tmp_path / "m-00002-of-00002.gguf").write_bytes(data[:cut])
        with pytest.raises(ValueError):
            gm.read_gguf_meta(first)


def test_a_shard_that_is_not_a_regular_file_raises_value_error(gm, tmp_path: Path):
    """The reader checks every shard it opens is a regular file, not just the one handed
    to it: a directory sitting at a shard's path is the shape a partially created split
    leaves (a mkdir'd prefix, an editor's temp dir), and its ``stat`` succeeds, so a
    reader that checked only the first file reaches ``open`` (``IsADirectoryError``, a
    subclass of neither ``ValueError`` nor ``FileNotFoundError``) on a path it never
    validated."""
    first = write_split(tmp_path, 2)
    (tmp_path / "m-00002-of-00002.gguf").unlink()
    (tmp_path / "m-00002-of-00002.gguf").mkdir()
    with pytest.raises(ValueError):
        gm.read_gguf_meta(first)


def test_a_cut_in_the_middle_of_the_data_section_is_a_cut_file(gm, tmp_path: Path):
    """The cut that an interrupted write actually leaves: the header and the first
    tensors whole, the tail of the data section missing. The reader checks every
    tensor's data offset against the file's end, so the tensors whose data is gone are a
    ``ValueError``; a reader that checked only the first tensor (or the header's size)
    reads such a file as a whole model and reports the last tensor's bytes short."""
    path = write_gguf(tmp_path / "m.gguf", tensors={"a.weight": f32(64),
                                                   "b.weight": f32(64), "c.weight": f32(64)})
    data = path.read_bytes()
    assert len(data) == 384  # 192 of header, then 64 + 64 + 64 of tensors
    for drop in (100, 160, 200):  # a.weight's data intact, c.weight (and b) past the end
        path.write_bytes(data[:len(data) - drop])
        with pytest.raises(ValueError):
            gm.read_gguf_meta(path)


def test_a_split_named_without_zero_padding_is_never_read_as_a_smaller_model(gm, tmp_path: Path):
    """The shard names llama.cpp writes are zero padded: ``llama_split_path`` formats
    ``"%s-%05d-of-%05d.gguf"`` (checked on this checkout:

        $ grep -n 'SPLIT_PATH_FORMAT = ' ../llama.cpp/src/llama.cpp
        552:    static const char * const SPLIT_PATH_FORMAT = "%s-%05d-of-%05d.gguf";

    and gguf-split builds every shard name with it, tools/gguf-split/gguf-split.cpp:321),
    and the reader builds its siblings the same way. A split whose name is not padded (a
    hand-renamed shard, the shape a copy tool leaves) therefore resolves to the padded
    siblings and reads the whole model; when the siblings are padded-named and present
    nowhere, the read is loud — the sibling is missing, and ``split.tensors.count`` says
    the read fell short — never the first shard's weights reported as the whole model."""
    first = write_split(tmp_path, 2)
    renamed = tmp_path / "m-1-of-2.gguf"
    first.rename(renamed)

    # the padded siblings still exist: the read is the whole model, not shard 1's weights
    meta = gm.read_gguf_meta(renamed)
    assert meta.split_count == 2 == len(meta.files)
    assert meta.tensor_bytes == {"blk.0.ffn_up_exps.weight": 64, "blk.1.ffn_up_exps.weight": 128}
    assert meta.tensor_bytes_by_category["expert"] == 192

    # every shard renamed: the siblings the name names are gone, and the read says so
    (tmp_path / "m-00002-of-00002.gguf").rename(tmp_path / "m-2-of-2.gguf")
    with pytest.raises((FileNotFoundError, ValueError)):
        gm.read_gguf_meta(renamed)


def test_a_missing_shard_raises_file_not_found(gm, tmp_path: Path):
    first = write_split(tmp_path, 2)
    (tmp_path / "m-00002-of-00002.gguf").unlink()
    with pytest.raises(FileNotFoundError):
        gm.read_gguf_meta(first)


def test_the_path_may_be_a_str(gm, tmp_path: Path):
    meta = gm.read_gguf_meta(str(write_gguf(tmp_path / "m.gguf", tensors={"a.weight": f32(32)})))
    assert meta.files == [tmp_path / "m.gguf"]


# ---------------------------------------------------------------------------
# bad files
# ---------------------------------------------------------------------------


def test_a_file_that_is_not_gguf_raises_value_error(gm, tmp_path: Path):
    path = tmp_path / "m.gguf"
    path.write_bytes(b"not a gguf at all, just bytes" * 4)
    with pytest.raises(ValueError):
        gm.read_gguf_meta(path)


@pytest.mark.parametrize("drop", [253, 244, 216, 100, 65])
def test_a_file_cut_short_raises_value_error(gm, tmp_path: Path, drop: int):
    """Cut inside the header, or after it but before the tensor data starts: this
    file is 256 bytes, its one 64-byte tensor at 192, so dropping 65 leaves the
    header whole and the data section's first byte missing. (A cut inside the
    last tensor's data is invisible to the gap rule, which has no type table to
    say how long that tensor should be.)"""
    path = write_gguf(tmp_path / "m.gguf", "qwen35", kv={"qwen35.block_count": 4,
                                                        "qwen35.note": "a string value"},
                      tensors={"a.weight": f32(64)})
    data = path.read_bytes()
    assert len(data) == 256
    path.write_bytes(data[:-drop])
    with pytest.raises(ValueError):
        gm.read_gguf_meta(path)


def test_a_missing_file_raises_file_not_found(gm, tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        gm.read_gguf_meta(tmp_path / "absent.gguf")


@settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 2 ** 32 - 1))
def test_no_mutation_of_a_file_escapes_as_anything_but_value_error(gm, seed, tmp_path_factory):
    """The reader's own contract, swept: it names two outcomes — ``ValueError`` for
    a file that is not GGUF or is cut short (never ``struct.error``), and
    ``FileNotFoundError`` for a path that is absent. Nothing a mutation of a valid
    file can produce is allowed to be a third: a truncated header, a truncated KV
    value, a corrupt KV type, an array length of 2**63 (no preallocation, the
    bounded ``_Cutter.take`` refuses it), a string that is not UTF-8 (its
    ``UnicodeDecodeError`` is a ``ValueError``) all land on ``ValueError``. Any other
    exception type escapes the contract, and a caller that catches the documented
    pair would be taken by surprise."""
    import random

    from gguf import GGUFWriter

    path = tmp_path_factory.mktemp(f"mut{next(_SHAPES):04d}") / "m.gguf"
    w = GGUFWriter(str(path), "qxa")
    w.add_uint32("qxa.block_count", 4)
    w.add_string("qxa.note", "a string value")
    w.add_array("qxa.recurrent_layers", [True, False, True, False])
    w.add_float32("qxa.rope.freq_base", 0.5)
    for name, nbytes in (("blk.0.attn_q.weight", 64), ("blk.1.ffn_up_exps.weight", 128),
                         ("blk.2.ssm_a.weight", 4)):
        w.add_tensor(name, f32(nbytes))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    data = path.read_bytes()

    rng = random.Random(seed)
    if rng.random() < 0.5:                       # cut the file short, anywhere
        data = data[:rng.randrange(len(data))]
    else:                                        # flip 1-4 bytes
        data = bytearray(data)
        for _ in range(rng.randrange(1, 5)):
            data[rng.randrange(len(data))] = rng.randrange(256)
        data = bytes(data)
    path.write_bytes(data)

    try:
        gm.read_gguf_meta(path)
    except ValueError:                            # the documented outcome (UnicodeDecodeError included)
        pass


def test_a_directory_is_not_a_gguf_file(gm, tmp_path: Path):
    """A model directory is a path a caller will hand over (Strata loads its MTP
    head from a directory, and a config path one level too high is a directory).
    The reader's contract names two outcomes: ValueError for a file that is not
    GGUF, FileNotFoundError for one that is absent. A directory is neither, and
    escapes as IsADirectoryError: stat() succeeds on a directory (its size is the
    directory entry's), so the size check passes and open() raises. Verified on
    this checkout:

        $ .venv/bin/python -c "from pathlib import Path; print(Path('.').stat().st_size)"
        660
        $ .venv/bin/python -c "open('.','rb')"
        IsADirectoryError: [Errno 21] Is a directory: '.'

    and IsADirectoryError subclasses neither FileNotFoundError nor ValueError.
    """
    with pytest.raises((ValueError, FileNotFoundError)):
        gm.read_gguf_meta(tmp_path)


# ---------------------------------------------------------------------------
# the real files on this box (skipped where absent; header reads only, no GPU)
# ---------------------------------------------------------------------------
# Expected values: llama.cpp's own gguf-py (../llama.cpp/gguf-py at 2f729cfa4, which
# knows type 42; header reads only) over the same files, 2026-10-16: the quants the
# deployed router serves. Its per-tensor n_bytes excludes padding, so the gap rule's
# totals may exceed them by < 32 bytes per tensor; n_params is its n_elements summed.

MODELS = Path("/srv/ai/models")
DENSE_27B = MODELS / "ukisai/Swift-1.5-Qwen3.8-27B-GGUF/Swift-1.5-Qwen3.8-27B-Q5_K_M.gguf"
MOE_35B = MODELS / "unsloth/Qwen3.6-35B-A3B-MTP-GGUF/Qwen3.6-35B-A3B-UD-Q4_K_S.gguf"
FLASH = MODELS / ("ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF/"
                  "Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf")


def close(got: int, oracle: int, tensors: int) -> bool:
    return oracle <= got < oracle + ALIGN * tensors


@pytest.mark.skipif(not DENSE_27B.exists(), reason="27B GGUF not on this box")
def test_real_27b(gm):
    meta = gm.read_gguf_meta(DENSE_27B)
    assert meta.architecture == "qwen35" and meta.n_layer == 65
    assert meta.n_head_kv == 4 and meta.key_length == 256 and meta.value_length == 256
    assert meta.nextn_predict_layers == 1
    assert len(meta.recurrent_layers) == 65
    assert meta.layer_kinds[:4] == ["recurrent", "recurrent", "recurrent", "attention"]
    assert meta.layer_kinds[64] == "attention"
    assert meta.layer_kinds.count("attention") == 17 and meta.layer_kinds.count("recurrent") == 48
    assert len(meta.tensor_bytes) == 866
    cat = meta.tensor_bytes_by_category
    assert cat["expert"] == 0
    assert close(cat["nextn"], 238983168, 866) and close(cat["dense"], 20673898496, 866)
    # the model-level facts /v1/models reports (P2.5)
    assert (meta.file_type, meta.tokenizer_model, meta.n_tokens) == (17, "gpt2", 248320)
    assert (meta.context_length, meta.embedding_length, meta.n_params) == (262144, 5120, 27320697856)


@pytest.mark.skipif(not DENSE_27B.exists(), reason="27B GGUF not on this box")
def test_real_27b_keeps_every_arch_key_the_published_reader_has(gm):
    """The card: besides the typed fields the result keeps every ``<arch>.*`` KV pair
    raw, because P3-4 reads the keys P3-3 does not name ("P3-3 must not drop"). The
    published reader is the oracle on this file — its tensor types are all known to
    PyPI ``gguf``, unlike Flash-Next's type 42, which is why the split file cannot be
    checked this way — so the key sets are compared, then every value: a decoder that
    drops a pair, decodes it to a numpy scalar, or reads the wrong number fails here.

    Checked on this box (2026-10-10): the 27B declares 20 ``qwen35.*`` pairs, the
    reader's ``arch_kv`` carries exactly those 20, and each value is equal and of the
    same plain Python type (ints, floats, and the two lists — ``rope.dimension_sections``
    and the 65-long ``attention.recurrent_layers``)."""
    from gguf import GGUFReader

    fields = {name: f.contents()
              for name, f in GGUFReader(str(DENSE_27B)).fields.items()}
    meta = gm.read_gguf_meta(DENSE_27B)
    arch = meta.architecture
    assert arch == "qwen35"
    want = {k: v for k, v in fields.items() if k.startswith(arch + ".")}
    assert len(want) == 20
    assert set(meta.arch_kv) == set(want)
    for key, val in want.items():
        got = meta.arch_kv[key]
        assert not isinstance(got, np.generic), f"{key}: a numpy {type(got).__name__}, not a plain value"
        assert got == pytest.approx(val), f"{key}: {got!r} != {val!r}"


@pytest.mark.skipif(not MOE_35B.exists(), reason="35B-A3B GGUF not on this box")
def test_real_35b_a3b(gm):
    meta = gm.read_gguf_meta(MOE_35B)
    assert meta.architecture == "qwen35moe" and meta.n_layer == 41
    assert meta.n_head_kv == 2 and meta.key_length == 256 and meta.nextn_predict_layers == 1
    assert meta.recurrent_layers is None and meta.full_attention_interval == 4
    assert meta.layer_kinds[40] == "attention"   # the MTP block the interval would call recurrent
    assert meta.layer_kinds.count("attention") == 11
    assert meta.expert_count == 256 and meta.expert_used_count == 8
    cat = meta.tensor_bytes_by_category
    assert close(cat["expert"], 18327011328, 753) and close(cat["nextn"], 495302656, 753)
    assert close(cat["dense"], 2555013632, 753)
    assert len(meta.tensor_bytes) == 753 and meta.layer_kinds.count("recurrent") == 30
    assert (meta.file_type, meta.tokenizer_model, meta.n_tokens) == (14, "gpt2", 248320)
    assert (meta.context_length, meta.embedding_length, meta.n_params) == (262144, 2048, 35505251456)


@pytest.mark.skipif(not FLASH.exists(), reason="Flash-Next GGUF not on this box")
def test_real_flash_next_split_with_an_unknown_quant_type(gm):
    meta = gm.read_gguf_meta(FLASH)
    assert meta.architecture == "qwen4exp" and meta.n_layer == 48
    assert meta.split_count == 2 and len(meta.files) == 2
    assert len(meta.tensor_bytes) == 1224
    assert meta.layer_kinds.count("attention") == 12 and meta.layer_kinds.count("recurrent") == 36
    assert meta.arch_kv["qwen4exp.attention.compress_ratios"] == [0, 0, 0, 4] * 12
    assert meta.arch_kv["qwen4exp.attention.indexer.top_k"] == 2048
    cat = meta.tensor_bytes_by_category
    assert cat["nextn"] == 0
    assert close(cat["expert"], 50292326400, 1224) and close(cat["dense"], 33440386560, 1224)
    assert meta.expert_count == 512 and meta.expert_used_count == 10
    # the model-level facts, over both shards (n_params sums every tensor of every shard)
    assert (meta.file_type, meta.tokenizer_model, meta.n_tokens) == (26, "gpt2", 248320)
    assert (meta.context_length, meta.embedding_length, meta.n_params) == (262144, 2560, 176943899520)


@pytest.mark.skipif(not FLASH.exists(), reason="Flash-Next split GGUF not on this box")
def test_real_flash_next_split_accounts_for_every_tensor_its_shard_declares(gm):
    """The card's split fact, pinned on the file it was read from: shard 1 declares
    the whole model's tensor count (1224, an i32 KV pair) and carries 373 of those
    tensors, shard 2 the other 851, and the reader's ``tensor_bytes`` cover the
    declared total over the declared number of files. A reader that trusted one
    count key and read fewer shards fails here."""
    meta = gm.read_gguf_meta(FLASH)
    assert read_kv_int(FLASH, "split.tensors.count") == 1224
    assert len(meta.tensor_bytes) == 1224
    assert len(meta.files) == read_kv_int(FLASH, "split.count") == 2
    # the types gguf-split writes, pinned: u16 (2) and i32 (5), not the uint32 (4)
    # the test writer uses — which is why the scenario sweep covers all three
    assert read_kv_pair(FLASH, "split.count")[0] == 2
    assert read_kv_pair(FLASH, "split.no")[0] == 2
    assert read_kv_pair(FLASH, "split.tensors.count")[0] == 5
