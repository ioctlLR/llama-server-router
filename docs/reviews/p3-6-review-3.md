# P3-6 the footprint, served — reviews

## Round 3

Reviewed `3bb9ba2..a987daa`: `65d6ea0` and `67ff894` (test), and `a987daa`
(fix). All three round-2 tests now pass. One defect remains, pinned by a
failing test. Suite: `.venv/bin/python -m pytest tests -m "not gpu"` →
**1 failed, 709 passed, 6 deselected**. The one failure is this round's test.

**Round 2, settled:**

1. *`/status` per replica:* fixed. Each window point now carries its replica
   count `n`. `report()` adds `vram_per_replica_bytes` (each point's VRAM
   divided by `n`, never 0, since a model gets a point only when it has
   trees), and `/status` serves that value's p95. `/metrics` was not fixed
   (finding 1 below).
2. *No ratio of 0:* fixed. `Correction.update` skips a measurement of 0 or
   less, the same way it already skips a projection of 0.
3. *Cutoff at the hook:* fixed. The sampler checks the cutoff again under
   its lock before each hook call.

**`65d6ea0`, moving P3-2's two tests to `router.footprint_sampler`:**
correct. The main.py test now requires `router.footprint_sampler` and
forbids the api global. The annotation test now finds
`self.footprint_sampler: ...` in `router.py` with `ast` and evaluates it in
router's namespace, since an annotated `self.` attribute is never stored.
It still catches the string-forward-reference failure it was written for.
`api.footprint_sampler` and its import are gone, and nothing referenced
them.

**`67ff894`, the HTTP contract:** the change is right. The fake holds no
GPU memory, so after round 2 no correction exists, and asserting `None` and
a missing gauge is the truthful wire shape. With a replica up, the contract
still proves the `measured_mib` gauges (9 samples) and the `projected_mib`
gauges.

It no longer proves `llama_router_footprint_correction` exists anywhere.
The only test that checked it was this one, and it now checks the gauge is
absent. Giving the fake VRAM is the wrong remedy. `main.py` reads the real
`/proc` (only the sysfs root is injectable), so the fake would need a real
DRM client holding memory, which needs a GPU. The fake tier must not need
one. The gauge's presence and value belong in the stateful tier, where the
fakeproc world holds VRAM. This round's test does that as a side effect: it
reads the correction gauge for a model with VRAM. A fix that keeps that
test should keep the gauge assertion.

**The unrequested change, the correction's epoch:** correct for what it
claims. `footprint_sample` reads the model's epoch before `estimate()`,
`Correction.forget` bumps the epoch, and `update(epoch=)` compares under the
lock. A forget that lands during the estimate, including on a GGUF cache
miss, therefore voids the update. That also covers the config captured
before the swap.

The two guards leave a gap between them. The sampler re-checks its cutoff,
releases its lock, and calls `footprint_sample`, which then reads
`self.config`, checks membership, and only then reads the epoch. A forget
landing in those few bytecodes passes the cutoff check and is taken in under
the new epoch. The window is a GIL switch's worth, so this is a nitpick, not
a test.

The two mechanisms can be made into one. Pass the point's `t` and give
`Correction` a forget timestamp from the sampler's clock, the way the
cutoff works. A point stamped before the forget is then refused wherever it
is in flight.

### Defects

1. **`/metrics` still sets the replicas' summed VRAM beside one replica's
   projection.** `src/router.py`, in `metrics_text`'s footprint loop.
   `llama_router_footprint_measured_mib{tier="vram"}` is the window's sum
   over replicas. `projected_mib` and `correction` are per replica, and no
   gauge carries the replica count. For a two-replica model, a Grafana panel
   of measured / projected therefore reads twice the correction gauge
   (80 MiB against 47.95 MiB here). This is the third surface of round 1's
   finding 1: `/router/footprint` has `vram_per_replica`, `/status` serves
   it, and `/metrics` does not. Test:
   `test_metrics_footprint_compares_a_two_replica_model_like_with_like`.
   The `host` and `mapped` measured gauges are sums beside per-replica
   projections too. The test pins only `vram`, as `/status` does. Whatever
   rule is chosen for the other two tiers, the gauge's HELP text should say
   it.

### Nitpicks (no tests)

1. The epoch/cutoff gap above.
2. `measured.vram_per_replica` is new in the `/router/footprint` shape that
   `2f30256` fixed. The README paragraph names only `vram` / `host` /
   `mapped`.
3. `Correction._epochs` is never pruned. It is bounded by the models ever
   configured, so this is only a note.
4. Round 1's nitpicks 5, 6 and 8 and round 2's nitpicks 2 and 3 still
   stand.
