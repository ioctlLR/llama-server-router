# P3-3 mutants (GGUF reader)

Reference implementation: `src/footprint/gguf_meta.py` at `fdba18c`. Reference
tests: `tests/unit/test_gguf_meta.py` at `f125804`. Card: `### P3-3` of
`docs/p3-local-build.md` at `6d18bc5`, Facts block included. Each patch is a
`git diff` against the fdba18c tree that touches `src/footprint/gguf_meta.py` only.
Each one breaks one card fact or spec case, leaves the module importable, and
shows up through `read_gguf_meta(path)` on a tiny `GGUFWriter` file. Failure-mode
numbers refer to "Why the drafts failed" in `PLAN.md`.

| id | card fact / spec case | failure mode | what the patch changes |
|---|---|---|---|
| 01-head-dim-from-embedding | head dims come from `attention.key_length` / `value_length` (256 on every file here, where 5120/24 = 213); `embedding/heads` is only the fallback | 3 (priors over facts) | `head_dim()` returns `embedding_length // n_head` whenever both are present, and reads the key only as a fallback |
| 02-layer-kinds-by-interval | layer kinds come from the block's tensors; the trailing MTP block is attention where the interval rule `(i + 1) % 4 == 0` says recurrent | 3 (and 2: the trailing MTP block missed) | when `full_attention_interval` is set, `layer_kinds` is rebuilt from the interval rule, overriding the tensor-based kinds |
| 03-reject-unknown-quant-type | no quant-type table: type 42 (`Q2_0`) and any other unknown type still read, sized by the gap | 2 (type 42 named, never tested) | adds a known-ggml-type set (0..39) and raises `ValueError` on any tensor whose type is not in it |
| 04-last-tensor-dropped | a tensor's bytes are the gap to the next offset, and **the last tensor's runs to the end of the file** | 2 | `_gap_bytes` pairs each tensor with the next (`zip(ordered, ordered[1:])`), so the last tensor in each file gets no entry |
| 05-split-first-shard-only | split model: KV pairs from the first shard, tensors from **every** shard, bytes summed | 2 | deletes the loop over `files[1:]`: only the first shard's tensors are read (`files` and `split_count` stay right; the `split.tensors.count` check then raises) |
| 06-nextn-only-named-tensors | `nextn_predict_layers` counts whole trailing blocks; every tensor of those blocks is MTP, not only `blk.N.nextn.*` | 2 (the trailing MTP block) | the nextn category test becomes `".nextn." in name`, so the MTP block's `attn_*`/`ffn_*`/`*_exps` tensors fall into dense/expert |
| 07-shared-expert-and-router-as-expert | `*_exps` is the routed experts; `*_shexp` (shared expert) and `ffn_gate_inp` (router) are dense | 3 (the `.exps`/`_exps` slip, "all MoE FFN is expert") | the expert test becomes `"exp" in name or "ffn_gate_inp" in name` |
| 08-n-head-kv-collapsed-to-scalar | `n_head_kv` is a scalar **or a per-layer array**, kept as a list | 3 | an array `head_count_kv` is collapsed to `max(...)` before it reaches the result |
| 09-bool-read-as-int | typed KV pairs: `recurrent_layers` (and a bool `sliding_window_pattern`) are bool per layer | 4 (bool checked after int) | value type 7 (BOOL) unpacks with `<B` instead of `<?`, so bools arrive as 0/1 ints and the bool-array fields read as `None` |
| 10-arch-kv-drops-arrays | the result keeps **every** `<arch>.*` KV pair raw (Flash-Next's `attention.compress_ratios` is an array P3-4 needs) | 2 | `arch_kv` skips list values, keeping scalars only |

The PLAN.md seeds are 01, 02 and 03. The other seven cover the rest of the
brief: gap and last-to-EOF bytes (04), split shards summed (05), whole nextn
blocks (06), `_exps` against `_shexp`/`ffn_gate_inp` (07), per-layer
`n_head_kv` (08), bools read as bools (09) and raw `<arch>.*` KVs kept (10).

Every mutant is killed by at least one synthetic (tmp_path) reference test, not
only by the real-file tests. Here are the synthetic killers (validate's counts
also include the real-file tests, which skip when the model files are absent):

- 01: `test_reads_the_architecture_and_the_named_arch_keys`
- 02: `test_the_trailing_mtp_block_is_attention_where_the_interval_says_recurrent`
- 03: `test_an_unknown_quant_type_still_reads`
- 04: `test_tensor_bytes_by_name`, `test_bytes_are_offset_gaps_padding_included`, both category tests, `test_an_unknown_quant_type_still_reads`, `test_a_split_model_reads_every_shard_from_the_first`
- 05: `test_a_split_model_reads_every_shard_from_the_first`, `test_a_missing_shard_raises_file_not_found`
- 06: `test_categories_expert_shared_expert_router_and_mtp_blocks`
- 07: `test_categories_expert_shared_expert_router_and_mtp_blocks`
- 08: `test_per_layer_kv_heads_read_as_a_list`
- 09: `test_sliding_window_and_its_pattern`, `test_recurrent_layers_array_reads_as_bools`
- 10: `test_arch_kv_holds_every_arch_key_as_plain_values`

Scoring notes:

- 04 is broad: any test that checks one file's exact `tensor_bytes` kills it.
- 05 makes a split read raise `ValueError` when the shard sets
  `split.tensors.count`. That count is a reference hardening the card does not
  name. A draft whose split files omit the count sees the first shard's bytes
  instead. Either way, a draft test that checks the split's bytes kills it.
- 09: a draft that checks `recurrent_layers == [True, ...]` kills it, because
  the field reads as `None` (ints are not accepted as bools).

## Validation

`python3 eval/runner.py validate P3-3` (2026-10-11):

```
P3-3: reference tests on the reference: 28/28 pass (exit 0)
  01-head-dim-from-embedding: killed (2 tests)
  02-layer-kinds-by-interval: killed (3 tests)
  03-reject-unknown-quant-type: killed (2 tests)
  04-last-tensor-dropped: killed (9 tests)
  05-split-first-shard-only: killed (3 tests)
  06-nextn-only-named-tensors: killed (3 tests)
  07-shared-expert-and-router-as-expert: killed (3 tests)
  08-n-head-kv-collapsed-to-scalar: killed (1 tests)
  09-bool-read-as-int: killed (3 tests)
  10-arch-kv-drops-arrays: killed (2 tests)
P3-3: VALID (10 mutants)
```
