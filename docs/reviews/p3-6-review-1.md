# P3-6 the footprint, served — reviews

## Round 1

Reviewed `37bc313..fb2a6b5` on `p3-6-footprint-served` (`df51209`, `2f30256`
test, `fb2a6b5` feat) against the card (`docs/p3-local-build.md`, "P3-6 the
footprint, served"), P3-5's card (which hands the engine-reported terms to
"P3-6's join") and CLAUDE.md. Three defects, each pinned by a failing test
appended to `tests/stateful/test_footprint_served_inproc.py`. Suite:
`.venv/bin/python -m pytest tests -m "not gpu"` → **3 failed, 702 passed,
6 deselected**; the three failures are this round's tests.

**What was probed and cleared**, so the next round starts from here:

- *Nothing config-derived outlives a reload.* `estimate()` runs per read
  (`_footprint_rows`, `footprint_sample`) against the config read at call
  time; the only cache is `GGUFCache`, keyed by path and `(size, mtime_ns)`.
  A stat/read race (the file replaced between the two) stores the new meta
  under the old version, and the next read's stat misses and re-reads: it
  heals. The Strata projection reads no log (`strata_log.sizing` is not
  called here), so no uncached file IO per poll.
- *Cost of a poll.* `/status` (every 2 s from `/dash`), `/metrics` and
  `/router/footprint` run every model's `estimate()` through
  `asyncio.to_thread`: one `os.stat` per weights file and the per-layer
  arithmetic, no GGUF parse while the files are unchanged, nothing on the
  event loop but `sampler.report()` (P3-2's, under its lock). `?stats=0` still
  computes the footprint block, but asks no replica: the README's promise
  holds. `engine_reported` goes through `StatsReader` (1 s cache, never
  `add_request` or `GpuLocks`), and only for Strata replicas.
- *Scope.* `/router/footprint` is `client` in `ROUTE_AUTH`, registered before
  the catch-all (the contract test gets a 200 from it).
- *`device` / `unattributed` under `FOOTPRINT_SYSFS_ROOT`.* The fake
  replicas hold no DRM fds, so every tree's `per_pdev` is empty and
  `unattributed` is the fixture card's used bytes: deterministic.
- *The EWMA arithmetic.* α = 0.2, first ratio is the value, a `None` or 0
  projection is skipped, `forget` drops only the named models, both pieces
  are locked against the sampler's thread.
- *The driver's flag (a sample read before a reload calling `on_sample`
  after `forget()`).* Real in the code's ordering — nothing ties a point to
  the config it was measured under — but unreachable as written: the old
  replica's tree must be read while it is alive, and `forget` runs only once
  the reload has killed it *and* loaded every affected resident model again,
  while the thread's remaining work between the reads and the append is
  microseconds. The reachable form of the same problem is finding 3 (the
  forget comes too late, not too early). Its fix should still close the
  flag: once forget moves to the swap, the gap is the old replica's kill,
  which a sample reading several trees can straddle. A per-model cutoff
  (`forget` records the clock; a point stamped before it — the sampler
  stamps `now` before its reads — is neither appended nor handed to
  `on_sample`) closes both.
- *`api.footprint_sampler`.* Dead in production: nothing in `src/` reads it
  since `router.footprint_sampler` replaced it as the handle. It survives
  because P3-2's tests pin it
  (`test_main_samples_the_window_off_the_loop_at_the_cadence` asserts it is
  published, and
  `test_the_published_sampler_global_declares_a_type_that_resolves`). Nitpick
  4 below.

### Defects

1. **A model with `instances` > 1 reads a correction `instances` times too
   high** — `src/router.py` `footprint_sample`. The sampler's point is the sum
   of every ready replica's tree (P3-2: the window is per model), and
   `estimate()` projects one replica (it never reads `instances`). Two
   replicas measuring exactly the projection read a correction of 2.0; one
   replica dying of two halves it. The point carries no replica count, so
   the hook cannot normalize: either the point gains `replicas` (and the
   ratio is per replica) or the projection is multiplied by the ready
   replicas sampled. The same mismatch is on `/status`
   (`projected_vram_mib` one replica, `measured_vram_p95_mib` the sum) and
   `/router/footprint`. Test:
   `test_correction_of_a_two_replica_model_is_per_replica` (1.668 vs 0.834).

2. **The engine-reported terms are served beside the projection, never
   joined into it** — `src/router.py` `footprint_report` /
   `_footprint_rows`. P3-5's card: "The engine-reported terms (`mib` None,
   source `engine (P3-5)`) are filled in by P3-6's join, not by the
   estimator." Here a Strata model's `experts`/`vram` term stays `None`
   while its replica reports `expert_cache_mib`, so the projected VRAM total,
   `/status`'s `projected_vram_mib`, the `projected_mib` gauge and the
   correction's denominator all omit a cache the measured VRAM includes (GBs
   on the deployed Swift): the Strata correction measures the missing term,
   not the estimate's error. Test:
   `test_strata_engine_reported_experts_join_the_projection` (the term is
   `None`, the fake reports 512 MiB). The join belongs in both the report and
   `footprint_sample`; with several replicas it follows finding 1's rule.
   `mtp`/`vram` (the draft head, P3-5's log sizing) is the other
   engine-reported term left `None`; it is not in the HTTP stats, so it is
   noted, not tested.

3. **A reload forgets too late: the new config's samples are mixed into the
   old EWMA, then dropped** — `src/router.py` `reload()`. `forget` runs
   after `Scheduler.reload()` returns, which is after `_reload_models` has
   loaded every affected resident model again, one at a time. From the
   config swap (`_swap_config`, after the kills) to that return, a reloaded
   model's new replica is sampled: its points join the old window and its
   ratios (over the new projection) fold into the old EWMA — the "compare
   like with like" the card asks for is broken for as long as the other
   models take to load, and `/router/footprint`, `/status` and `/metrics`
   serve the mix. Then `forget` drops the valid new samples with the stale
   ones. A request-triggered load of an affected model during the reload
   (the docstring's case) does the same. Forgetting at the swap (a hook from
   `_swap_config`, or the cutoff above) fixes both. Test:
   `test_a_reload_starts_the_correction_at_the_swap` (mid-reload
   `{'vram': 1.03, 'samples': 2}` where `{'vram': 1.81, 'samples': 1}` is
   due).

### Nitpicks (no tests)

1. `test_reload_forgets_only_the_affected_models`' last projection check,
   `report["models"]["A"]["projected"] != report["models"]["B"]["projected"]`,
   passes by accident: `Estimate.to_dict()` carries `"model"`, so A's and B's
   rows always differ. The equality with `estimate("A", h.router.config)`
   just before it is what pins the new config; compare the two `totals`
   instead, or drop the line.
2. No test drives the real hook path with nonzero VRAM: the contract test's
   fake holds no DRM fds, so `measured.vram` and `correction` are 0.0 there
   and any ratio of 0 passes, and the stateful reload test only asserts the
   correction `is not None` after `s.sample(...)`. One stateful assertion of
   the value through `FootprintSampler(on_sample=router.footprint_sample)`
   would pin the wiring's direction (measured over projected).
3. A measured 0 (no DRM fds: an NVIDIA card, a process the fdinfo walk
   cannot read) folds a ratio of 0 into the EWMA. 0 there means "not
   measured", not "the estimate is 100 % high"; skipping a 0 measurement as
   a 0 projection is skipped would keep the correction honest.
4. `api.footprint_sampler` is kept only for P3-2's tests; retarget those to
   `router.footprint_sampler` and drop the global. `sampler.py`'s module
   docstring still says "P3-6 serves `report()` from" `api.footprint_sampler`.
5. A rolled-back reload also forgets its models, though their replicas run
   the previous config again and the old window was still like with like.
   Harmless (they refill), worth a line in the docstring.
6. `GGUFCache` never drops a path no longer configured; bounded by the files
   ever configured, so only a note.
7. A weights file that exists but fails to parse is re-read on every
   `/status` poll, `/metrics` scrape and report (errors are not cached); a
   negative entry keyed by the same version would stop that.
8. P3-8's card shows `unattributed` on the dashboard "from `/status`", which
   this card's `/status` block does not carry; P3-8 will need it added or
   to read `/router/footprint`.
