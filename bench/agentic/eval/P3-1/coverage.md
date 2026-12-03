# P3-1 coverage checklist

The spec cases and facts of card P3-1 (the `### P3-1` section of
`docs/p3-local-build.md` at the base `195bb55`, plus the P3-0 dedup rule it
cites), each taken from the card text and the reference tests
(`tests/unit/test_measure.py` at `93fc39e`). Mutant ids are in
`mutants/`. "Incidental" means the mutant also fails that case but was not
written to probe it.

The base card names no return shapes and says `RssAnon` for the anon line.
The tests commit edited the card to `Anonymous` and to "the committed tests
pin the return shapes". A draft has to read the shapes and the real key from
the captured files and the P3-0 probe, not from the card.

## tree(pid)

- [ ] **C1** `tree(pid)` lists *pid* first, then its descendants, from the `/proc/*/stat` ppids (each capture: supervisor → worker, Strata wrapper → engine). No mutant.
- [ ] **C2** The tree of a leaf is the leaf alone. No mutant.
- [ ] **C3** Sibling trees are excluded: three replicas under one router (the merged root) each get only their own pids. No mutant.
- [ ] **C4** Descendants at any depth: grandchildren and deeper, which no capture shows. **05**
- [ ] **C5** The ppid is the field after the *last* `") "`, so a comm with spaces and parens parses. No mutant (05 incidental).
- [ ] **C6** The tree of a vanished pid is `[]`. No mutant (not on the card).
- [ ] **C7** `proc_root` defaults to the real `/proc`. No mutant.

## vram_bytes(pids)

- [ ] **C8** The P3-0 dedup: a client seen through two fds of one pid counts once (Vulkan: four dup'd fds, `duplicates_dropped == 4`, else the worker reads 61 GB). **01**
- [ ] **C9** Exact totals from the captures: `vram_bytes`, `gtt_bytes`, `per_pdev` (GPU and iGPU) for ROCm, Vulkan and Strata. **06** (01 incidental for Vulkan)
- [ ] **C10** The Strata serve wrapper holds no DRM client; the engine holds the model. No mutant (06 incidental).
- [ ] **C11** A client id shared across two pids counts once (the card's last sentence). **03**
- [ ] **C12** The dedup key is the pair `(drm-pdev, drm-client-id)`: the same id on two devices is two clients. **04**
- [ ] **C13** VRAM and GTT are separate: `vram_bytes` is `drm-memory-vram` only. **06**
- [ ] **C14** fdinfo memory units: bare bytes, `KiB` or `MiB`. No mutant (not on the card; 06 incidental).
- [ ] **C15** An fd with no `drm-client-id` is not a client. No mutant.
- [ ] **C16** A vanished pid contributes 0 and raises nothing. No mutant (06 incidental).
- [ ] **C17** No pids give all zeros and an empty `per_pdev`. No mutant.

## ram(pids)

- [ ] **C18** Per captured pid: anon and mapped come from `smaps_rollup`'s real `Anonymous` line (the base card's `RssAnon` is `/proc/<pid>/status`'s name). **09**
- [ ] **C19** `majflt` is stat field 12 and `minflt` is field 10, counted after the comm, not utime (14). **02**
- [ ] **C20** `ram` sums over *pids*. No mutant (02 and 09 incidental).
- [ ] **C21** anon = `Anonymous + Swap`: a swapped anonymous page is still anon. No capture has swap. **07**
- [ ] **C22** mapped = `Rss - Anonymous`: Swap is not subtracted. No capture has swap. **08**
- [ ] **C23** The fault counts parse after a comm with spaces and parens. No mutant (02 incidental).
- [ ] **C24** A vanished pid contributes 0 and raises nothing. No mutant (09 incidental).
- [ ] **C25** No pids give all zeros. No mutant.
- [ ] **C26** `proc_root` defaults to the real `/proc`. No mutant (09 incidental).

## Together

- [ ] **C27** `tree()` then `vram_bytes()` on the merged root gives each replica the total the P3-0 probe reported for it (`tests/fixtures/proc/<engine>.report.txt`). No mutant of its own (01 and 06 incidental).
