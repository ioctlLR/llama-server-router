**Interface** (design pass, 2026-10-11; the tests fix these names):
- `src/footprint/gguf_meta.py`: `read_gguf_meta(path: Path | str) -> GGUFMeta`,
  a dataclass. Tests import the module in a module-scoped fixture, as
  `test_measure.py` does, so a missing module fails test by test:
  `from footprint import gguf_meta`, then `gguf_meta.read_gguf_meta(path)`.
- `GGUFMeta` fields, `None` when the key is absent unless stated:
  `architecture: str`, `n_layer: int`, `n_head: int`,
  `n_head_kv: int | list[int]`, `key_length`, `value_length`,
  `embedding_length`, `feed_forward_length`, `sliding_window: int`,
  `sliding_window_pattern: int | list[bool]`, `recurrent_layers: list[bool]`,
  `full_attention_interval`, `ssm_conv_kernel`, `ssm_state_size`,
  `ssm_group_count`, `ssm_time_step_rank`, `ssm_inner_size`, `expert_count`,
  `expert_used_count` (ints); `nextn_predict_layers: int` (0 when absent);
  `layer_kinds: list[str]`, one `"recurrent"` / `"attention"` / `"other"` per
  block (`[]` without `block_count`); `tensor_bytes: dict[str, int]` (every
  tensor by name, over every shard); `tensor_bytes_by_category: dict[str, int]`
  (always exactly `"dense"`, `"expert"`, `"nextn"`); `arch_kv: dict[str, Any]`
  (full key -> plain int / float / bool / str / list, never numpy);
  `split_count: int` (1 for a plain file); `files: list[Path]` (files read, in
  shard order; `[path]` for a plain file).
- **Read the header only, incrementally** (open the file, read and parse field by field, stop at the
  end of the tensor-info table; the data section's size comes from the file size via `os.stat` or
  `seek`). Never `read_bytes()` / `read()` a whole file: the real files are 10–80 GB, and the tests
  build sparse files that declare real-sized tensors over a hole, so a whole-file read takes gigabytes
  of memory. The test run is capped at 6 GB and is killed beyond it.
- Errors: missing file or shard -> `FileNotFoundError`; not GGUF (bad magic, a
  directory), not version 3, or cut short (inside the header, or a tensor's
  data offset past the end of the file) -> `ValueError`, never `struct.error`.

**Facts** (read 2026-10-11 from this box's files with llama.cpp's gguf-py
`GGUFReader`, which knows type 42; header reads only):
- Keys are full names; `<arch>` is the value of `general.architecture`.
  `n_layer` <- `<arch>.block_count`; `n_head` / `n_head_kv` <-
  `<arch>.attention.head_count` / `<arch>.attention.head_count_kv`;
  `key_length` / `value_length` <- `<arch>.attention.key_length` /
  `.value_length`, else `embedding_length // n_head`;
  `<arch>.embedding_length`, `<arch>.feed_forward_length`,
  `<arch>.attention.sliding_window`, `<arch>.attention.sliding_window_pattern`,
  `<arch>.attention.recurrent_layers`, `<arch>.full_attention_interval`,
  `<arch>.ssm.{conv_kernel,state_size,group_count,time_step_rank,inner_size}`,
  `<arch>.expert_count`, `<arch>.expert_used_count`,
  `<arch>.nextn_predict_layers`; `split.count`, `split.no`,
  `split.tensors.count`; `general.alignment` (absent in every file here: 32).
  No file has an `n_layer`, `head_dim`, `general.block_count`, or a bare
  `block_count` / `attention.*` / `ssm.*` key. `arch_kv` holds the keys starting `<arch>.` (dot included), nothing
  from `general.*`, `tokenizer.*`, `split.*`.
- Tensor offsets are relative to the data section (first alignment multiple
  past the header); each tensor's data is padded to the alignment, so its gap
  is its bytes rounded up to 32; the last one's runs to the end of its file.
- Layer kinds from tensor names `blk.<i>.<component>...`: any `ssm_*` ->
  recurrent (DeltaNet blocks also carry `attn_qkv`, `attn_gate`), else
  `attn_q`/`attn_k`/`attn_v`/`attn_qkv` -> attention, else other.
- Categories: every tensor of the last `nextn_predict_layers` blocks (index >=
  `block_count - nextn`) is `nextn`, `_exps` and attention included; else a
  name with `_exps` (`ffn_{up,gate,down}_exps`) is `expert`; the rest is
  `dense`: `ffn_*_shexp`, `ffn_gate_inp`, `ffn_gate_inp_shexp`, `token_embd`,
  `output`, Flash-Next's PLE table `per_layer_token_embd.weight`. Every tensor
  in the four files is a multiple of 32 bytes, so the totals below are exact.
- **On this box now (2026-11-05) the 27B and 35B-A3B files below are gone**; Coder-Next and
  both Flash-Next shards are present. A real-file test checks that its file exists first and
  calls `pytest.skip("<model> GGUF not on this box")` when it does not, so it stays green
  wherever the file is absent. The numbers below still hold for those files.
- 27B: `/srv/ai/models/ukisai/Swift-1.5-Qwen3.8-27B-GSQ-RCO-GGUF/Swift-1.5-Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf`
  (not the `mtp-*.gguf` sidecar). `qwen35`, block_count 65, head_count 24,
  head_count_kv 4 (scalar), key/value_length 256, embedding 5120 (5120 // 24
  = 213), feed_forward_length 17408, interval 4 **and** recurrent_layers (65
  bools, False at 3, 7, .., 63 and 64), nextn 1, ssm 4 / 128 / 16 / 48 /
  6144, no experts, 20 `qwen35.*` keys. 866 tensors; 48 recurrent, 17
  attention (3, 7, .., 63, 64); dense 11760551936, expert 0, nextn 348469248
  (all of `blk.64`; its 4 `blk.64.nextn.*` tensors are only 43069440).
- 35B-A3B: `/srv/ai/models/peculiar-ragdoll/Nail-Qwen3.6-35B-A3B-GGUF-MTP/Nail-Qwen3.6-35B-A3B-MTP-UD-Q4_K_S.gguf`.
  `qwen35moe`, 41 blocks, 16 / 2 heads, 256, embedding 2048, no
  feed_forward_length (`expert_feed_forward_length` 512), interval 4, no
  recurrent_layers, nextn 1, experts 256 / 8, ssm 4 / 128 / 16 / 32 / 4096,
  22 keys. 753 tensors; 30 recurrent, 11 attention (3, 7, .., 39 and 40, which
  the interval calls recurrent); dense 2555013632, expert 18327011328, nextn
  495302656.
- Coder-Next: `/srv/ai/models/unsloth/Qwen3-Coder-Next-GGUF/Qwen3-Coder-Next-UD-IQ4_XS.gguf`.
  `qwen3next`, 48 blocks, interval 4 only, experts 512 / 10, no nextn; 843
  tensors, 36 recurrent / 12 attention; dense 2587149312, expert 35836133376.
- Flash-Next: `/srv/ai/models/ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF/Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf`
  and its `-00002-of-00002.gguf` (`<stem>-%05d-of-%05d.gguf`, llama.cpp
  `src/llama.cpp:552`). Shard 1: 75 KV pairs, 373 tensors; shard 2 only
  `split.no` (u16) 1, `split.count` (u16) 2, `split.tensors.count` (i32) 1224,
  and 851 tensors. `qwen4exp`, 48 blocks, 24 / 2 heads, 256, embedding 2560,
  no feed_forward_length, experts 512 / 10, recurrent_layers `[T, T, T, F] *
  12`, interval 4, no nextn, ssm 4 / 128 / 16 / 48 / 6144;
  `attention.compress_ratios` INT32 `[0, 0, 0, 4] * 12`,
  `attention.indexer.{head_count 4, key_length 128, top_k 2048}`,
  `hyper_connection.{count 4, low_rank 320}`, `ple.*` (u32, INT32 and UINT64
  arrays), `embedding_length_per_layer_input` 160: 38 keys. 1224 tensors; 36
  recurrent, 12 attention; dense 33440386560, expert 50292326400, nextn 0.
  Nine `ffn_down_exps` are type 42 (blk 1, 8, 10, 12, 13 in shard 1; 20, 21,
  30, 36 in shard 2), so PyPI `GGUFReader` raises on either shard. `blk.14`
  straddles the shards (`attn_qkv` in 1, `ssm_*` in 2): recurrent only when
  kinds are taken over every shard.

**Fixture helpers**: `tests/unit/gguf_build.py` (given; not a test module).
`from gguf_build import ALIGN, Q2_0, Tensor, Typed, data_offset, padded,
write_gguf, write_split` (bare name: pytest puts `tests/unit` on the path).
- `write_gguf(tmp_path / "m.gguf", arch, arch_kv={...}, kv={...},
  tensors={...}, alignment=None) -> Path`: v3, little-endian, via
  `GGUFWriter`. `arch_kv` keys get the `<arch>.` prefix (pass `"block_count"`;
  a prefixed key raises), `kv` keys are verbatim (`general.*`, `split.*`).
  bool -> BOOL, int -> UINT32, float -> FLOAT32 (use exact ones like 0.5),
  str, list -> array (bools BOOL, ints INT32); `Typed(v, GGUFValueType.X,
  sub_type)` forces a type.
- `tensors`: name -> int (that many F32 bytes, a multiple of 4), `Tensor(nbytes,
  ggml_type, shape)` (`Tensor(64, Q2_0)` is type 42) or an ndarray. The reader
  must report `padded(nbytes)` (`padded(4)` is 32).
- `write_split(tmp_path / "m.gguf", [shard1_tensors, shard2_tensors, ...],
  arch, arch_kv, kv) -> [paths]`: `m-00001-of-0000N.gguf` ..; KV in shard 1,
  the three `split.*` keys in each; at least one tensor per shard. Delete one
  for a missing shard.
- `data_offset(path)`: where tensor data starts (not on type-42 files). Cut a
  file with `p.write_bytes(p.read_bytes()[:n])`; not GGUF: any other bytes.

**Cases to cover**:
- architecture and every named field from its `<arch>.` key; absent keys ->
  None, nextn 0, `split_count` 1, still all three categories.
- head dims from `key_length`/`value_length` (256, not 213); the
  `embedding_length // n_head` fallback without them.
- `n_head_kv` scalar -> int, array -> list; `recurrent_layers` -> real bools;
  sliding window scalar and its pattern (bool array, or int).
- `arch_kv` keeps every `<arch>.*` pair with its value (array, int, float,
  bool, str, nested like `attention.indexer.top_k`, `ple.*`), no
  `general.*` / `tokenizer.*`.
- layer kinds from tensors: ssm block with `attn_qkv` recurrent; `attn_qkv`
  alone attention; neither other; the trailing MTP block attention where
  interval 4 (no recurrent_layers) says recurrent.
- `tensor_bytes` exact per name; padding counted (4 -> 32); last tensor to
  EOF; an unknown ggml type (42) still reads, sized by the gap.
- `_exps` expert; `_shexp`, `ffn_gate_inp`, embeddings, PLE table dense; every
  tensor of the last nextn blocks nextn, `_exps` there included.
- split: read from shard 1; `split_count`, `files` in order, KV from shard 1,
  bytes summed over shards; a missing shard -> FileNotFoundError.
- a `str` path; not GGUF, cut in the header, cut before tensor data ->
  ValueError; missing file -> FileNotFoundError.
- each real file above, skipped when absent: fields, kind counts, tensor
  counts, exact category bytes, Flash-Next's split and type 42.
