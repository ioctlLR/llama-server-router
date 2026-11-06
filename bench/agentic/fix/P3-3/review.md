The committed tests in `tests/unit/test_gguf_meta.py` fail on this tree: 8 of 66
(`timeout 300 .venv/bin/python -m pytest -q tests/unit/test_gguf_meta.py`; the three real-file
tests skip, their files are not on this box). The rest of the suite passes. Each finding below
is a group of those failures; the tests are the requirement, and they are right.

1. Categories: `test_the_mtp_depth_is_a_count_of_whole_blocks_inside_block_count`,
   `test_categories_expert_shared_expert_router_and_mtp_blocks` and
   `test_the_layer_kinds_and_the_three_categories_follow_the_card_on_every_shape` fail on
   `tensor_bytes_by_category`.

2. Files that end where their last tensor starts:
   `test_a_last_tensor_of_zero_bytes_is_not_a_truncated_file` and
   `test_a_split_model_sums_every_shard_on_every_shape` fail with a `ValueError` on files the
   published `GGUFReader` reads.

3. Multiarchitecture files: `test_a_multiarchitecture_file_names_the_namespace_with_the_most_keys`
   fails on `architecture`.

`test_the_gap_rule_is_the_published_reader_on_every_shape` and
`test_a_whole_model_reads_the_same_as_its_shards_on_every_shape` fail as well and may come from
more than one of these.

Fix the implementation only, with the smallest change that makes these pass.
