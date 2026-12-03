# P3-6 the footprint, served — reviews

## Round 2

Reviewed `151b54b..a19e633` (`ea3bcf3` test, `a19e633` fix) the same way as
round 1, with the coordinator's rulings to settle. All three round-1 tests
pass. Three defects remain, each pinned by a failing test. Suite:
`.venv/bin/python -m pytest tests -m "not gpu"` → **3 failed, 706
passed, 6 deselected**; the three failures are this round's tests.

**Round 1, settled:**

1. *Per-replica correction:* fixed for the correction. The point now carries
   `replicas` and `footprint_sample` divides by it. `/status` was not fixed
   (finding 1 below).
2. *Engine-reported join:* fixed. `_join_reported` fills the Strata
   `experts`/`vram` term, when its `mib` is None, with the mean of the ready
   replicas' `expert_cache_mib`. It does so in the report, `/status`,
   `/metrics` and the hook. `refresh_engine_reported` runs before each
   sample in `main.py`'s loop and in `footprint_report`. It reads through
   `StatsReader`, never `add_request` or `GpuLocks`. `/status` and
   `/metrics` join the stored copy and ask no replica, so `?stats=0` still
   holds.
3. *Forget at the swap:* fixed for the window. `Scheduler._swap_config` calls
   `on_swap` after the kills and under the lease, on both the forward swap
   and a rollback. It drops the window, the EWMA and the engine numbers, and
   it stamps a cutoff that refuses a point from a sample that started before
   the swap. The hook path is still open (finding 3 below).
   `ea3bcf3`'s replacement assertion (A's q8_0 VRAM total is below B's f16)
   now tests what it says.

**Rulings asked for:**

- *Round 1 nitpick 3 (a measured 0 is folded in): a defect* (finding 2).
  This is reachable without NVIDIA. P3-2 models the case
  (`fakeproc.worker_exits`): llama-server's worker exits and its supervisor
  stays up. The replica stays ready and alive to the scheduler, since
  `_reap_dead` only sees the supervisor, so every 5 s sample measures 0 and
  folds in a ratio of 0. After a minute the correction has fallen to about
  7 % of its value.
- *Round 1 nitpick 7 (a broken GGUF re-parsed on every poll): stays a
  nitpick.* The cost is real: one header parse per `/status`, `/metrics` and
  report call, which is every 2 s from `/dash`. But it runs inside
  `asyncio.to_thread` (`_footprint_rows`), never on the event loop. A
  missing file fails at `os.stat` before any parse. The correction never
  sees it either, because a model with no projection is skipped. The only
  effect on the loop is GIL contention from a pure-Python parse in a worker
  thread. A negative cache entry keyed by the file version would still be
  cheap to add.
- *Round 1 nitpick 4 (`api.footprint_sampler`): safe to remove.* Nothing in
  `src/` reads it; `main.py` sets it next to `router.footprint_sampler`,
  which is the handle every reader uses. The P3-2 tests that pin it are
  wrong now. They pinned P3-2's forecast that "P3-6 serves `report()` from"
  the api global, and P3-6 did not do that.
  `test_main_samples_the_window_off_the_loop_at_the_cadence` and
  `test_the_published_sampler_global_declares_a_type_that_resolves` should
  move to `router.footprint_sampler` (the annotation check carries over to
  the attribute's annotation), not be deleted. The `sampler.py` module
  docstring still names the api global.

**Probed and cleared:**

- The engine-numbers snapshot has its own small race.
  `refresh_engine_reported` takes `ready_replicas()` before it awaits the
  reads. If one Strata model's swap lands while another replica's read is
  still in flight, the old numbers are stored after `on_swap` popped them.
  The hook can never use them: a Strata load takes 15-28 s, and the next
  loop iteration refreshes before it samples. `/status` can show them for at
  most 5 s. Nitpick.
- The cutoff compares the sampler's wall clock with itself. A backwards
  clock step during a reload could keep a stale point in, the same exposure
  as `_prune`'s horizon. Nitpick.

### Defects

1. **`/status` still compares a multi-replica model's sum with one replica's
   projection.** `src/router.py`, `status_report`'s `footprint` block. The
   round-1 fix divided the correction by `replicas`. `measured_vram_p95_mib`
   is still the p95 of the replicas' sum, printed next to one replica's
   `projected_vram_mib`. Two replicas each measuring 40 MiB read 80 against
   47.95 there, while the correction says 0.83. The dashboard (P3-8) is
   meant to draw exactly these two numbers. Test:
   `test_status_footprint_compares_a_two_replica_model_like_with_like`.

2. **A ready replica holding no VRAM folds a 0 into the correction.**
   `src/router.py` `footprint_sample` (or `Correction.update`). See the
   ruling above. A measurement of 0 against a positive projection says the
   replica holds nothing, not that the estimate is wrong. It should be
   skipped, the way a 0 projection already is. Test:
   `test_a_ready_replica_holding_no_vram_does_not_fold_a_zero` (0.834 drops
   to 0.667 after one sample).

3. **The cutoff guards the window but not the hook.**
   `src/footprint/sampler.py` `sample`. The cutoff is checked while the point
   is appended, under the lock. The hooks run after the lock is released,
   one model after another, and each one runs `estimate()`, which can mean a
   GGUF parse on a cache miss. A swap that lands between the append and a
   model's hook has already popped that model's window and EWMA. The stale
   point still reaches `footprint_sample`, and its old-shape bytes over the
   new projection become the first value of the new correction. This is
   reachable now that the forget fires the moment the kills end, not after
   a whole reload. The sampler's docstring promises that "a sample read
   before the forget but delivered to the hook after it ... gives that model
   no point". Re-checking the cutoff before each hook call keeps that
   promise. Test (unit):
   `test_a_forget_between_the_points_and_the_hook_keeps_the_stale_point_out`.

### Nitpicks (no tests)

1. Round 1's nitpicks 5 (a rollback forgets), 6 (`GGUFCache` keeps
   unconfigured paths) and 8 (P3-8 wants `unattributed` on `/status`) still
   stand.
2. `/status`'s projected VRAM for a Strata model changes when it loads and
   unloads, because the join exists only while a replica reports. Say so
   where P3-8 draws it.
3. The two races in "Probed and cleared": the engine-numbers snapshot and
   the wall-clock cutoff.
