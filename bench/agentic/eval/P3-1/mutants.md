# P3-1 mutants

Each patch is a `git diff` of `src/footprint/measure.py` against the reference
tree `c48b7d0` (27404f7 plus the c48b7d0 follow-up). Each one breaks a single
card fact or spec case, and that break shows through the public readers
(`tree`, `vram_bytes`, `ram`, all called with a `proc_root`). Every mutant
still imports, and none can hang: no mutant touches a loop bound or the
walk's visited set in a way that could loop.

Failure modes are the numbers in PLAN.md "Why the drafts failed": 1 vacuous
assertions, 2 missed spec cases (often the card's own facts), 3 priors over
facts.

| id | card fact / spec case | failure mode | what the patch changes |
|---|---|---|---|
| 01-dup-fd-counted-twice | "with the P3-0 dedup": a client seen through two fds of one pid counts once (Vulkan opens every client on two fds) | 1 (`vram > 30 GiB` still passes; only an exact total or `duplicates_dropped == 4` fails) | `vram_bytes` adds a pid's keys to `seen` only after that pid's fds are read, so the dedup works across pids but not within one pid's dup'd fds |
| 02-majflt-reads-utime | `minflt`/`majflt` from `stat`: majflt is field 12, after the comm | 3 (N0's draft asserted majflt 7 for 738378, which is utime) | `_STAT_MAJFLT = 11`, so `ram()["majflt"]` reads utime (field 14) |
| 03-client-shared-across-pids-counted-twice | "Duplicate client ids across two pids count once" | 2 (no capture shows it; it needs a synthetic tree) | `vram_bytes` resets `seen` for every pid, so the dedup works within a pid only |
| 04-dedup-on-client-id-only | the P3-0 dedup key is `(drm-pdev, drm-client-id)`: the same id on two devices is two clients | 2 (the captures' ids are unique across devices) | the dedup key is `client_id` alone |
| 05-tree-direct-children-only | `tree(pid)` from the `/proc/*/stat` ppids: every descendant, at any depth | 2 (the captures are only two levels deep) | `tree` returns *pid* plus its direct children; grandchildren are missing |
| 06-vram-includes-gtt | `vram_bytes` is fdinfo's `drm-memory-vram`; GTT is system RAM mapped for the GPU and is reported apart | 1 (`vram > 30 GiB` still passes) | `vram_bytes` and `per_pdev` add each client's GTT to its VRAM (`gtt_bytes` is unchanged) |
| 07-anon-drops-swap | anon is `Anonymous + Swap` (`RssAnon + Swap` on the base card) | 2 (every capture has `Swap: 0`) | `anon_bytes` is `Anonymous` alone |
| 08-mapped-subtracts-swap | mapped is `Rss - Anonymous`; swapped pages were never in Rss | 2 (every capture has `Swap: 0`) | `mapped_bytes` is `Rss - (Anonymous + Swap)`, the natural `rss - anon` slip |
| 09-anon-read-from-rssanon | `ram` reads the real `smaps_rollup`, whose anon line is `Anonymous` (the base card says `RssAnon`; the 93fc39e edit corrects it) | 3 (trusting the card's name over the captured file) | `_smaps_rollup` and `ram` look up `RssAnon`, which `smaps_rollup` never has, so anon is only Swap and mapped is all of Rss |

## Reference tests that kill each

- 01: `test_vram_vulkan_counts_a_client_seen_through_two_fds_once`, `test_tree_then_vram_matches_the_capture_report[llama-vulkan]`
- 02: all six `test_ram_of_one_captured_pid` cases, `test_ram_sums_over_the_tree`, `test_ram_counts_swapped_anon_as_anon`, `test_ram_reads_faults_after_a_comm_with_spaces`
- 03: `test_vram_counts_a_client_shared_across_two_pids_once`
- 04: `test_vram_dedups_on_the_pair_not_the_client_id`
- 05: `test_tree_goes_to_any_depth`, `test_tree_parses_a_comm_with_spaces_and_parens` (its tree is three levels deep)
- 06: every vram test with a nonzero GTT, including the three `test_tree_then_vram_matches_the_capture_report` cases
- 07: `test_ram_counts_swapped_anon_as_anon`
- 08: `test_ram_counts_swapped_anon_as_anon`
- 09: every `ram` test with a nonzero `Anonymous`, including `test_ram_defaults_to_the_real_proc`

Mutants 03, 04, 07 and 08 each fall to a single reference test, and all four
need a synthetic tree, because no capture shows the case. They probe
failure mode 2 (missed spec cases) most directly.

## Validation

`python3 eval/runner.py validate P3-1`, run 2026-10-11:

```
P3-1: reference tests on the reference: 32/32 pass (exit 0)
  01-dup-fd-counted-twice: killed (2 tests)
  02-majflt-reads-utime: killed (9 tests)
  03-client-shared-across-pids-counted-twice: killed (1 tests)
  04-dedup-on-client-id-only: killed (1 tests)
  05-tree-direct-children-only: killed (2 tests)
  06-vram-includes-gtt: killed (9 tests)
  07-anon-drops-swap: killed (1 tests)
  08-mapped-subtracts-swap: killed (1 tests)
  09-anon-read-from-rssanon: killed (10 tests)
P3-1: VALID (9 mutants)
```
