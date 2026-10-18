# P3-6 the footprint, served — reviews

## Round 4 (last)

Reviewed `769e4e8..40c56c9` (`40c56c9`, the hand-written fix), then made a
last pass over `37bc313..40c56c9` for anything that would mislead P3-8. The
round-3 test passes. One defect remains, pinned by a failing test. Suite:
`.venv/bin/python -m pytest tests -m "not gpu"` → **1 failed, 710 passed,
6 deselected**. The one failure is this round's test.

**Round 3, settled:** fixed. `_per_replica` is the one place that gives
`/status`'s `measured_vram_p95_mib` and the `/metrics` measured VRAM gauge,
both from the window's `vram_per_replica`. For a two-replica model,
measured / projected is now the correction on both surfaces.

**Ruling on the host / mapped split: wrong.** Each tier is wrong for its own
reason, and the defect is that one gauge family uses two units:

- *host (anon):* each replica's anonymous memory is its own. The sum is
  correct as "the model's total", but `projected_mib{tier="host"}` is one
  replica's, so the two families sit side by side at a ratio of `instances`.
- *mapped:* this is `Rss - Anonymous` per process (`measure.ram`). Two
  replicas mapping the same weights file each count the same page-cache
  pages, so the sum is not even the model's total: it reports twice the
  page cache that exists. Per replica (the sum divided by the replica count)
  is the one-file figure the projection's `mapped` terms describe.

A label or a HELP line on a mixed family would document the confusion, not
remove it. Every tier of `llama_router_footprint_measured_mib` should be per
replica, like `projected_mib`. Anyone who needs the model's host total
multiplies by the replica count, which `/router/footprint` and
`/status` (`ports`) both carry.

### Defect

1. **`llama_router_footprint_measured_mib` is per replica for `vram` and a
   sum for `host` and `mapped`, beside a per-replica `projected_mib` on every
   tier.** Test:
   `test_metrics_measured_host_and_mapped_are_per_replica_like_the_projection`.
   For two replicas, the host gauge reads 6.64 MiB where one replica holds
   3.32 MiB.

   **The exact fix:**
   - `src/footprint/sampler.py` `report()`: next to
     `"vram_per_replica_bytes"`, add
     `"anon_per_replica_bytes": _summary([p[2] / p[4] for p in rec.points])`
     and
     `"mapped_per_replica_bytes": _summary([p[3] / p[4] for p in rec.points])`.
   - `src/router.py` `_footprint_rows`: next to `"vram_per_replica"`, add
     `"host_per_replica"` and `"mapped_per_replica"` from those keys, with
     the same `/ MiB` conversion.
   - `src/router.py` `_per_replica`: `return measured[f"{tier}_per_replica"]`
     for every tier. Update its docstring.
   - The `measured_mib` HELP text becomes "... per tier and stat, per
     replica, like the projection."
   - README, the footprint paragraph: say that `projected_vram_mib`,
     `measured_vram_p95_mib` and the gauges are per replica, the correction
     is per replica, and the `/router/footprint` `measured` block carries
     both the sums and `*_per_replica`.

   `/status`'s block has no host or mapped fields, so it is unchanged.

**Last pass, for P3-8 (no defects; the dashboard card should know these):**

- `projected_vram_mib` is a sum of the *known* terms only. llama.cpp's
  `misc` is always unknown. A Strata model's expert cache is known only
  while a replica reports it (the round-1 join). Its `compute` is unknown
  unless the cache is `auto`, and its `mtp` is unknown whenever `--mtp` is
  set. So an
  unloaded Strata model with the cache on shows a projection GBs short, and
  it jumps when the model loads. The block carries no "partial" mark;
  `/router/footprint`'s `projected.unknown` has the list. Either P3-8 reads
  that list, or the block gains an `unknown` count. The second is a P3-8
  decision, not a defect here.
- `measured_vram_p95_mib` outlives the replica by up to the 2 h window, and
  `correction` outlives it indefinitely. An `unloaded` row still shows both.
  The dashboard should mark them as history, not live.
- A model whose replicas measure 0 VRAM (the fake, or a worker gone under
  its supervisor) shows `measured_vram_p95_mib = 0` and
  `correction = null`. That is not a contradiction: the 0 is skipped, not
  folded.
- `projected_vram_mib` is `null` when the estimate fails, and the reason is
  only in `/router/footprint`'s `projected_error`.
- `unattributed` is not in `/status` (round 1, nitpick 8). P3-8's card
  expects it there, so P3-8 adds it or reads `/router/footprint`.

### Nitpicks (no tests)

1. The README fix above, if it is not folded into the defect's fix.
2. Still standing from earlier rounds: round 1's 5 (a rollback forgets), 6
   (`GGUFCache` never prunes) and 7 (a broken GGUF re-parsed off-loop);
   round 2's engine-numbers snapshot race and wall-clock cutoff; round 3's
   epoch/cutoff gap and unpruned `_epochs`.
