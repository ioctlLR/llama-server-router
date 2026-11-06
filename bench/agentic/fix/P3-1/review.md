The committed tests in `tests/unit/test_measure.py` fail on this tree: 19 of 46
(`timeout 300 .venv/bin/python -m pytest -q tests/unit/test_measure.py`). The rest of the
suite passes. Each finding below is a group of those failures; the tests are the requirement,
and they are right.

1. The stat readers: `test_tree_parses_a_comm_with_spaces_and_parens`,
   `test_ram_reads_faults_after_a_comm_with_spaces`,
   `test_ram_reads_a_comm_the_kernel_named_in_bytes`,
   `test_readers_of_a_utf8_name_do_not_depend_on_the_locale_codec`,
   `test_readers_read_a_process_the_kernel_itself_named_in_bytes`,
   `test_readers_read_a_stat_file_the_kernel_wrote_over_several_lines` and
   `test_readers_parse_every_stat_line_a_live_scan_finds` fail.

2. The fault counters: every case of `test_ram_of_one_captured_pid`,
   `test_ram_sums_over_the_tree`, `test_ram_counts_swapped_anon_as_anon` and
   `test_ram_defaults_to_the_real_proc` report a `minflt` other than the captured one.

3. The DRM ledger: `test_vram_vulkan_counts_a_client_seen_through_two_fds_once` and
   `test_vram_bytes_is_one_entry_per_client_over_random_fdinfo` fail on `per_pdev`; the
   totals and `duplicates_dropped` are right.

`test_readers_answer_the_ledger_rules_for_any_proc_root_in_the_kernels_formats` fails as well
and may come from more than one of these.

Fix the implementation only, with the smallest change that makes these pass.
