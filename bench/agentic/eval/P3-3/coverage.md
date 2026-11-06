# P3-3 coverage checklist (GGUF reader)

The card's spec cases and facts (`### P3-3` of `docs/p3-local-build.md` at
`6d18bc5`), as the reference tests (`tests/unit/test_gguf_meta.py` at `f125804`)
pin them. A draft is checked off item by item; the mutant column says which
mutant in `mutants/` probes the item.

| id | spec case / fact | mutant |
|---|---|---|
| C1 | `architecture` from `general.architecture`, `n_layer` from `<arch>.block_count` | no mutant |
| C2 | the named scalar arch keys: `embedding_length`, `feed_forward_length`, `n_head`, `full_attention_interval`, `expert_count`/`expert_used_count`, `nextn_predict_layers`, the five `ssm.*` state sizes | no mutant |
| C3 | head dims come from `attention.key_length` / `value_length` when present (256, not `embedding/heads` = 213) | 01 |
| C4 | head dims fall back to `embedding_length // n_head` when the keys are absent | no mutant |
| C5 | `n_head_kv` is an int, or a per-layer list when the KV is an array | 08 |
| C6 | absent keys read as `None`; `nextn_predict_layers` defaults to 0, `split_count` to 1 | no mutant |
| C7 | `sliding_window` scalar and `sliding_window_pattern` read (field exists though no file here has one) | 09 (bool pattern) |
| C8 | `recurrent_layers` is a list of bools (bool KVs read as bool, not 0/1) | 09 |
| C9 | `arch_kv` keeps every `<arch>.*` pair raw: arrays (`compress_ratios`), ints (`indexer.top_k`), floats, strings, nested keys (`ple.*`) | 10 |
| C10 | `arch_kv` holds only `<arch>.*` keys (no `general.*`, `tokenizer.*`) | no mutant |
| C11 | `layer_kinds` from the block's tensors: `ssm_*` → recurrent (even with `attn_qkv`), `attn_q/k/v/qkv` → attention | 02 |
| C12 | the trailing MTP block is attention where the interval rule says recurrent (35B-A3B case: interval 4, no array) | 02 |
| C13 | fused `attn_qkv` alone is attention; a block with no attention or ssm tensor is `other` | no mutant |
| C14 | `tensor_bytes`: every tensor's bytes by name | 04 |
| C15 | bytes are the offset gap, alignment padding included (a 4-byte tensor counts 32) | 04 (via the last tensor; no padding-only mutant) |
| C16 | the last tensor's bytes run to the end of its file | 04 |
| C17 | `*_exps` → expert | 07 |
| C18 | `*_shexp` (shared expert), `ffn_gate_inp` (router), embeddings and the PLE n-gram table → dense | 07 |
| C19 | every tensor of the last `nextn_predict_layers` blocks → nextn, including `attn_*` and `*_exps` there, not only `blk.N.nextn.*` | 06 |
| C20 | `tensor_bytes_by_category` always carries `dense`, `expert`, `nextn` | no mutant |
| C21 | an unknown quant type (42, or any) still reads, sized by the gap: no type table | 03 |
| C22 | split model read from its first shard: `split_count`, `files` in shard order, KV pairs from the first shard | 05 (`files`/`split_count` stay right) |
| C23 | split tensor bytes come from every shard, summed | 05 |
| C24 | a missing shard raises `FileNotFoundError` | 05 |
| C25 | the path may be a `str` | no mutant |
| C26 | a file that is not GGUF raises `ValueError` | no mutant |
| C27 | a file cut short (inside the header, or before its tensor data) raises `ValueError`, never `struct.error` | no mutant |
| C28 | a missing file raises `FileNotFoundError` | no mutant |
| C29 | optional real-file tests (27B, 35B-A3B, Flash-Next split), skipped when absent: arch, `n_layer`, head dims, layer-kind counts, MTP block 64/40 attention, tensor counts, category totals within padding | 01, 02, 03, 04, 05, 06, 07, 09, 10 (on this box; the card asks only for the 27B one) |
