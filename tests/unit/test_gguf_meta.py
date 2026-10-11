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
- ``nextn_predict_layers`` (``<arch>.nextn_predict_layers``, 0 when absent)
- ``tensor_bytes``: every tensor's bytes by name, over every shard
- ``tensor_bytes_by_category``: always the three keys ``dense``, ``expert``,
  ``nextn``. Every tensor of the last ``nextn_predict_layers`` blocks is
  ``nextn`` (whole blocks, not only ``blk.N.nextn.*``); otherwise a name with
  ``_exps`` is ``expert``; the rest (``_shexp``, ``ffn_gate_inp``, the PLE
  n-gram table, embeddings) is ``dense``.
- ``arch_kv``: every ``<arch>.*`` KV pair as a plain Python value (int, float,
  bool, str, or a list of them), so P3-4 reads keys P3-3 does not name
  (Flash-Next's ``attention.compress_ratios``, ``attention.indexer.*``, ``ple.*``)
- ``split_count`` (``split.count``, 1 when absent) and ``files``: the paths read,
  in shard order

Absent scalar keys read as None unless stated. A split model is read from its
first shard: ``<stem>-00001-of-0000N.gguf`` names its siblings, KV pairs come
from the first, tensors from all. A file that is not GGUF, or one cut short (inside
its header, or before its tensor data starts), raises ``ValueError`` (never ``struct.error``); a missing file or shard raises
``FileNotFoundError``.
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.unit

ALIGN = 32  # GGUF_DEFAULT_ALIGNMENT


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


# ---------------------------------------------------------------------------
# the real files on this box (skipped where absent; header reads only, no GPU)
# ---------------------------------------------------------------------------
# Expected values: llama.cpp's own gguf-py (which knows type 42) over the same
# files, 2026-10-10. Its per-tensor n_bytes excludes padding, so the gap rule's
# totals may exceed them by < 32 bytes per tensor.

MODELS = Path("/srv/ai/models")
DENSE_27B = MODELS / "ukisai/Swift-1.5-Qwen3.8-27B-GSQ-RCO-GGUF/Swift-1.5-Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf"
MOE_35B = MODELS / "peculiar-ragdoll/Nail-Qwen3.6-35B-A3B-GGUF-MTP/Nail-Qwen3.6-35B-A3B-MTP-UD-Q4_K_S.gguf"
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
    assert close(cat["nextn"], 348469248, 866) and close(cat["dense"], 11760551936, 866)


@pytest.mark.skipif(not MOE_35B.exists(), reason="35B-A3B GGUF not on this box")
def test_real_35b_a3b(gm):
    meta = gm.read_gguf_meta(MOE_35B)
    assert meta.architecture == "qwen35moe" and meta.n_layer == 41
    assert meta.recurrent_layers is None and meta.full_attention_interval == 4
    assert meta.layer_kinds[40] == "attention"   # the MTP block the interval would call recurrent
    assert meta.layer_kinds.count("attention") == 11
    assert meta.expert_count == 256 and meta.expert_used_count == 8
    cat = meta.tensor_bytes_by_category
    assert close(cat["expert"], 18327011328, 753) and close(cat["nextn"], 495302656, 753)
    assert close(cat["dense"], 2555013632, 753)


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
