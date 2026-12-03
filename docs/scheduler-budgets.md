# VRAM/RAM budget scheduling

Status: design agreed, ledger/reserve/cooldown decided 2026-10-08. Built so
far, all advisory (nothing below changes a decision yet):
- the P2 invariants (see "Invariants to make unrepresentable");
- the footprint ledger and sampler (`footprint/measure.py`, `sampler.py`);
- the GGUF reader and the estimator (`footprint/gguf_meta.py`, `estimate.py`);
- the reload-cost recorders (`pagecache.py`, the `loads` table).

P2.9's protections (eviction grace 5 s and cooldown 120 s, the first piece
here that changes a decision) are deployed and on since 2026-10-19.
P4 (budget eviction) and P5 (placement) are not started. Phase order and
status are in `phased-plan.md`.

References re-checked 2026-10-18. The scheduler moved out of `src/router.py` in
P2, and the code references below point at where things live now. Strata line
numbers are from the 2026-10-08 tree unless marked; the current checkout is
0.1.45 (`/opt` runs 0.1.41), and the map at the end of "Answers" gives the
0.1.45 lines.

## Why

The scheduler has no idea how much memory anything uses.

`Scheduler._plan_evictions()` (`src/scheduler.py`) decides by **counting residents**:

```python
overflow = len(residents) - (self.settings.MAX_MODELS_PER_GPU - 1)
```

so an 8B dense model and a 180B MoE are interchangeable, and `MAX_MODELS_PER_GPU`
(`[router]`, default 1) is the only thing between a load and an OOM. The OOM is
then discovered after the fact: `LlamaCppReplica.load` (`src/replicas.py`) polls
until the worker exits or marks the model `failed`, and the load fails with the
worker's own last stderr line (P2; it used to guess *"likely CUDA OOM"*). The
router still never predicts it.

The telemetry is already there and purely decorative: `src/monitor.py` samples
`used_mb` / `total_vram_mb` per GPU every second (on AMD, `AMDGPUMonitor` reads
the sysfs `mem_info_vram_used`), the P3-2 sampler reads each replica's tree
every 5 s, and no scheduling decision reads either.

Goal: replace the count cap with a byte budget, and turn *"the worker died,
probably OOM"* into a pre-flight answer — *needs 31 GiB, 24 GiB free, evicting X
and Y frees 18 GiB, still short* — before any process is spawned.

## A footprint is a sum of parts

For most models every term is calculable from GGUF metadata plus the serving
config, so the **decomposition is the primary path**, not a single
`n_params x bytes_per_param`:

| Term | Derived from | Scales with |
|---|---|---|
| Dense weights | quant block size x param count | fixed |
| Expert weights | experts per layer x layers x expert size | fixed — but *residency* is an engine policy, not a model property |
| MTP / draft head | head params x quant | fixed, small |
| KV cache | **per-layer**, from the attention pattern: full-attention layers x `n_kv_head` x head dim x quant x `n_ctx` x batch | context and batch, on the layers that carry one |
| Batch / activation buffers | `n_ctx` x `n_embd` x batch x quant | context and batch |
| Misc | CUDA context, graph capture, allocator slack | measured, not derived |

KV cache and batch buffers are the two terms a param-count estimate misses
entirely. Both scale with context length and batch size, and they are the
difference between *"the weights fit"* and *"the model fits"*.

**The KV term is per-layer, and the pattern is per-architecture.** There is no
single ratio to hardcode. At least three families matter in practice:

| Attention pattern | Per-layer KV |
|---|---|
| Full attention (most models) | grows with `n_ctx` x batch |
| Sliding-window attention | capped by the window, not by `n_ctx` |
| Linear / recurrent (Gated DeltaNet, Mamba-style) | fixed-size state, independent of context |

A model mixes them, and the mix is **metadata, not a constant**. Qwen3.8-
Flash-Next happens to be 3:1 Gated DeltaNet to full attention, so 12 of its 48
layers carry a context-proportional cache and 36 carry a fixed-size state;
another hybrid model will mix them differently. Applying the uniform
`n_layer x n_kv_head x ...` formula to that model overestimates KV by roughly
4x — and applying *its* ratio to a dense model would underestimate by the same
factor. The estimator has to read the per-layer pattern from the GGUF metadata.

The estimator (P3-4) now reads the pattern per layer from the GGUF header
(`footprint/gguf_meta.py`), with llama.cpp's cell rounding.

## The outlier: Qwen3.8-Flash-Next

The decomposition holds for most models. This one adds terms whose residency is
not a model property at all:

| Part | Scale | Residency |
|---|---|---|
| Per-layer weights (attention, shared + routed experts; 48 layers x 512 experts) | 125B params | must be *addressable*; whether they are VRAM-resident or expert-cached is an **engine policy** |
| n-gram table | 51B params | **never VRAM**; may be paged -> host RAM / page cache / disk |
| MTP head | 4B params | fixed |
| KV cache | 12 of the 48 layers carry one (this model is 3:1 DeltaNet; other hybrids differ) | context and batch, at ~25% of layers |

125 + 51 + 4 = 180B, so `n_params x bytes_per_param` overstates the
VRAM-resident weights by ~1.4x here (180B total, 51B of it never resident) and
says nothing about **which tier** the bytes land in.

Not a memory term: the 6B activated per token, and 11 of 512 experts read per
layer per token, are **bandwidth** figures. They govern decode speed, not
residency, and belong to the serving-speed question rather than the budget.

## Engines claim VRAM; the router owns ordering

This is what a naive byte budget gets wrong, and it is why the design is
*ordering + headroom + admission control* rather than *arithmetic*.

- **Strata sizes itself at its own startup against whatever is free at that
  moment** — but only for the part of its footprint that is a pool rather than a
  model property. With the expert tier on (`--expert-cache auto`), the tier is
  *exactly* the leftover: another model already resident means it takes the
  remainder, and starting first means it takes **everything** and the next model
  does not fit. With the tier off — the default — the expert table never enters
  VRAM at all and the hazard shrinks to the fixed terms. Either way, the same set
  of models in a different order is a different feasibility problem.
- **Strata can be told to leave room.** `--vram-reserve-mib N` leaves N MiB
  unallocated when it sizes itself; with `vram_elastic: true` in its config the
  boundary moves at runtime through `POST /v1/vram {"reserve_mib": N}`. So
  "claim everything free" is the default, not the only behavior. See Answers.
  Neither knob is passed today: the spawn (`replicas.strata_command`) is
  `--engine/--config/--host/--port/--gpu` and nothing else.
- **llama.cpp does the same thing with explicit knobs**: `--fit-ctx`,
  `--fit-prompt`, `--fit-extra` reserve headroom in the multi-model supervisor.

Consequences:

1. The router must not try to out-compute the engines. It owns **load order**,
   **headroom reservation**, and the **admission decision** (does this fit, in
   this order, right now).
2. **Eviction can degrade a placement that was fine.** Evicting A and reloading
   it *after* B can produce a split in which neither fits. A plan must carry
   reload **order**, not just an eviction set.
3. A self-sizing engine may be first on a GPU that has to host others **only with
   a reservation carried into its own startup**. For Strata that is
   `--vram-reserve-mib` in the config JSON the router points at with `--config`
   (`replicas.strata_command`), sized from the headroom the scheduler wants for the rest
   of the resident set — and it has to be explicit, because the engine lowers its
   own default on a tight card. For llama.cpp it is the `--fit-*` family.
   Uncapped, the ordering rule stands: a Strata-first GPU is unusable for a second
   model.

## Measure to calibrate, not to derive

The decomposition is the primary path. Measurement exists to keep it honest and
to cover the terms whose residency is an engine policy rather than a model
property. Per tier, per process group.

| Tier | Source | Gate |
|---|---|---|
| VRAM | DRM fdinfo `drm-memory-vram` (NVML process list on NVIDIA), **summed over the process tree** — see Ledger | hard |
| Anonymous RAM | `/proc/<pid>/smaps_rollup` -> `Anonymous` + `Swap` (`RssAnon` is `/proc/<pid>/status`'s name for the same pages) | hard |
| Mapped / paged | `smaps_rollup` mapped-file RSS, tracked separately | soft |
| Page-fault rate | `minflt` / `majflt` deltas | signal, not a gate |

- **Process tree, not pid.** A Strata replica holds its VRAM in a *child* the
  router never spawned (its process group is `SignalMode.SESSION_GROUP`,
  `procs.py`), and a llama.cpp replica in its worker, a grandchild. Per-pid
  attribution reads 0 bytes for every model on the box (P3-0).
- **Anon, not RSS.** A 51B-param paged n-gram table appears as tens of GB of
  "usage" that is reclaimable page cache. Budgeting RSS fights the kernel and
  loses.
- **Footprint is a distribution, not a constant.** With expert offloading,
  resident bytes drift with the request mix. Budget the p95 of a rolling window
  plus a margin, not a one-shot post-load delta.
- **A model can fit and still page.** VRAM gates hard, RAM gates soft, and fault
  rate is the thing byte budgets cannot see.

Calibration: **estimate for the decision, measure for the truth.** Keep a
per-model correction factor (EWMA of measured / estimated) so the estimate
improves and its errors stay visible.

### Ledger (decided)

Four ledgers exist on this box and they disagree by hundreds of MiB, so the
scheduler uses two, both driver-side, and never subtracts across them:

| Ledger | Role | Why |
|---|---|---|
| Device-wide (amdgpu sysfs `mem_info_vram_used`/`_total`; NVML on NVIDIA) | **Admission gate**: free minus margin | The only figure that counts VRAM the router does not own — desktop, orphans, other users |
| Per-process-tree DRM fdinfo (`/proc/<pid>/fdinfo/*` → `drm-memory-vram`, dedup by `drm-client-id`) | **Footprint measurement**: calibrates the estimator, ranks eviction victims | Driver-side, so consistent with sysfs; sees Vulkan and ROCm clients alike (P3-0: within 0.5% of sysfs on all three engines); a process with an empty GPU mask correctly reads ~0 |
| Device used − Σ trees | Reported as `unattributed` | Makes the ~127 MiB that belongs to no process visible instead of silently absorbed into someone's footprint |
| Engine allocator (Strata `INFO vram_free_mib` / `expert_cache_mib`, `LOW`; llama.cpp `llama_params_fit:` lines) | Read only for engine-only facts: expert-cache size, recommended reserve, fit deficit | Allocator view — compared against the driver ledger, never interchanged with it |

Rejected as primary: `rocm-smi --showpids` (KFD only — a Vulkan `llama-server`
probably never appears, so llama.cpp models would read 0), and fd presence
(holding a render node is not holding VRAM). Verified at P3-0 (2026-10-10):
fdinfo reports the Vulkan `llama-server`, the ROCm one and Strata on this
kernel/driver; each HIP process leaves ~147 MiB that fdinfo does not see, which
`unattributed` shows.

## Reload cost is what eviction actually optimizes

Two models with identical footprints are not the same eviction. Measured on this
box:

| Unit of eviction | Reload cost | Notes |
|---|---|---|
| Strata full restart | 15-28 s (`loads` table, 2026-10-18; ~35 s was the early figure) | process startup + load; no incremental path exists (`StrataReplica` has no `load`) |
| llama.cpp Coder-Next (80B, `lm = none`) | 12-36 s | about as fast as the Strata restart on average, not slower |
| llama.cpp 27B, 35B-A3B | 4-12 s | a fresh supervisor plus `/models/load` |
| warm page cache | lower | the 27B loads in 4 s fully cached; for Strata and `lm = none` the residency reads ~0 and predicts nothing |

So the cheaper eviction is often the **bigger** model. Page-cache residency for
the model file is an input to the decision, read at decision time — not an
observation logged after it.

Note the unit differs per engine, and it is not bytes:

- **llama.cpp**: spawn a supervisor naming the one model, `/models/load` into
  it; eviction kills the replica (unloading inside a live supervisor was
  dropped 2026-10-16: llama.cpp loads in a worker subprocess anyway, and it
  would break one model per replica). A trial load is possible in principle
  (`llama-fit-params`), not through the router.
- **Strata**: loads before it listens, one model per process group, no
  `/models/load` at all, kill to unload, and an early process exit *is* the OOM
  signal (the fatal early-exit path in `Scheduler._start_replica`). No dry run,
  no incremental unload.

The budget therefore needs **bytes + unit + cost**, per engine.

## Eviction policy

Today (`Scheduler._plan_evictions`): residents sorted by `(m in pinned, m in
queued, age)` — leased models last (P2.7: evicting one is a lease conflict, not
a choice), then a boolean queued guard, then pure recency.

Target, keeping the greedy shape (do not solve knapsack):

1. **Reuse value** per model: recency-decayed frequency, an EWMA of request rate.
   `model_last_used` and `model_loaded_at` already exist; this adds one float and
   one timestamp.
2. **Evict lowest reuse value first**, until projected free >= projected need.
3. **Reload cost breaks ties and sets escalation order.**
4. **Escalation is an explicit tier.** If evicting every cold resident still does
   not fit, walk up the ranking into hot models — and say so:
   `evicted X (reuse 0.81, hot): no cold subset freed 31 GiB`.
5. **The requester is about-to-be-hit by definition.** Keep the existing queued
   guard as the top tier.

A model hit regularly should survive ahead of a model hit once a while back even
if it is larger; evicting a hot model is a last resort, and must be labeled as
one when it happens.

**Do not use hits-per-byte (Least Hit Density) as the score.** A pure ratio
evicts exactly what the rule above protects: a large hot model routinely has
lower hits/byte than a small cold one. Rank by reuse value; use cost as the
tiebreaker, not the denominator.

**Thrash is the failure mode to design for.** Two large models used in
alternation will oscillate under a byte budget — evict, reload, evict.
`QUEUE_HEAD_GRACE` orders requests; nothing orders swaps. Add an eviction
cooldown and grace, decided 2026-10-18 and refined 2026-10-19 (`phased-plan.md`,
P2.9, which has the full rule). Thrash is measured as wasted GPU time: load,
kill, the prompt cache an eviction throws away (20-150 s of re-prefill for an
agent's conversation here, far more than the 2-15 s reload) and time held
idle. Every resident is protected while it has demand and for
`EVICTION_GRACE` seconds after, so an agent between tool calls keeps its
model; a model swapped out and back within `EVICTION_COOLDOWN` is protected
the same way from when it is ready. No load waits on one protection longer
than `EVICTION_COOLDOWN`, a lease ending ends the grace, and a protected
model is the last eviction candidate, winning over arrival order. An explicit
unload, an admin `force` and `QUEUE_FORCE_LOAD_TIMEOUT` override it. It ships
before the byte budget.

## Every decision is a typed plan

The eviction plan is a value: what was evicted, why, projected free vs projected
need, and the reload order. Surface it in `GET /status` (what the dashboard
and the fleet poll), the load rows (`evicted` is there already) and `/metrics`.
`LoadPlan` (`scheduler.py`) is the value to extend.

Explainability is a correctness property of a scheduler, not polish. A count cap
is trivially explainable (*you pinned it, cap is N*); a byte budget is not, and
the plan is the only reason a user will ever be able to tell why their 80B was
unloaded.

## Invariants to make unrepresentable

Ranked by how bad the bug is. **All five done in P2** (2026-10-08); the
references below are to the pre-P2 code. Where each lives now:
1. `procs.ProcessGroup`, built only with a `SignalMode`;
2. `replicas.Replica = LlamaCppReplica | StrataReplica`, with `load()` only on
   the llama.cpp arm (`ModelCfg.is_strata` remains for config-side checks);
3. still a docstring on `replicas.strata_command`, not a type;
4. `replicas.SchedulerState`;
5. `rwlock.Lease`.

1. **`_group_pids` <=> `start_new_session=True`.** Maintained by hand at three
   sites: added `src/router.py:818`, discarded `:590` and `:978`. Miss one and
   `_signal()` (`:861`) signals only the group leader, orphaning the engine
   **with its model in VRAM permanently** — the comment at `:589` states this
   consequence. Make it a `ProcessGroup` value that owns `killpg` and cannot be
   constructed without declaring its signalling mode.
2. **`_is_strata()` re-derived from config at five call sites** (`:787`, `:941`,
   `:1278`, plus `_signal`'s implicit knowledge). Replace with
   `LlamaCppReplica | StrataReplica`, where the incremental-load operation does
   not exist on the Strata arm. Today it is a runtime `if` someone can forget.
3. **Placement mask semantics are engine-specific.** The router sets
   `CUDA_VISIBLE_DEVICES` / `HIP_VISIBLE_DEVICES` as its source of truth, but
   Strata re-sets the mask itself from `--gpu` (`:795`). That belongs in the
   engine type, not a comment.
4. **Eight structures that must agree** — `processes`, `_group_pids`,
   `_idle_proc`, `port_model`, `inflight`, `model_gpus`, `model_loaded_at`,
   `model_last_used` — with the agreement rules written in prose
   (`CLAUDE.md:70`). Collapse to one state value owned by a single task.
5. **`acquire_shared` / `release_shared` (`:118`) are unpaired.** Nothing
   prevents releasing a lock that was never held, or holding one twice. Make
   acquire return a lease token that is the only thing able to release it.

## Answers

**Strata accepts a VRAM cap.** Two mechanisms, one static, one live:

| Knob | When | Effect |
|---|---|---|
| `--vram-reserve-mib N` | at spawn | keeps N MiB free while Strata sizes itself; the engine default is 700 (`src/program/generate.cpp:494`) |
| `vram_elastic: true` (+ `vram_segment_mib`, engine default 512) in Strata's config, then `POST /v1/vram {"reserve_mib": N}` | while running | moves the boundary **between requests** — a running request finishes first (`serve/server.py:2376-2400`) |

Provenance: read out of Strata's own source at `../Strata` (a sibling checkout,
not vendored here). What *is* verified in this tree is that the router uses
neither knob (`replicas.strata_command`).

Three details that change how the router has to use them:

- **An explicit reserve is honored verbatim; an implicit one is not.** With the
  default, a card that the 700 MiB reserve leaves too few expert slots for gets
  the reserve lowered by the engine itself, to as little as 300 MiB
  (`generate.cpp:3854-3871`). Only a value given on the command line is kept as
  given (`vram_reserve_given`, `generate.cpp:495`). A router that wants a
  predictable GPU must always pass the number.
- **The knobs live in Strata's config file, not on its command line.** The router
  spawns `serve/server.py --config <path>` (`replicas.strata_command`), so the
  reservation goes into that JSON's `args` list — `runconfig.py:37` treats
  `vram_reserve_mib` as an `("arg", "--vram-reserve-mib")` key — next to
  `"vram_elastic": true`, which the serve layer turns into `--vram-elastic`
  (`server.py:1862-1866`).
- **Elastic is opt-in and silently conditional.** `--vram-elastic` switches
  itself off, with a reason on stderr, for a non-`--serve` run, a layer split,
  helper caches on other GPUs, a segment under 64 MiB, and on HIP/AMD
  ("NVIDIA-only for now") (`generate.cpp:3943-3957`); the `VRAM` command also
  refuses under the resident low-RAM complement mode and with `--peer-device`
  (`generate.cpp:7284-7288`). So the router reads `vram.elastic` back from
  `GET /v1/status` (`server.py:2668-2669`) instead of assuming its config took
  effect.

What this changes:

- The Strata-first ordering rule becomes a budget input instead of a prohibition.
  Spawn with `--vram-reserve-mib` equal to the headroom the scheduler intends to
  hold for the rest of the resident set, and the GPU is placeable.
- The reservation is Strata's headroom mechanism — the same role `--fit-ctx` /
  `--fit-prompt` / `--fit-extra` play for llama.cpp. One headroom concept, two
  spellings, both belonging on the engine arm of the replica type.
- **The elastic path is not synchronous.** The boundary moves once the replica's
  current request drains, so a plan that *shrinks* a reservation has to drain
  first: stop routing to the replica, POST the new reserve, wait for idle plus a
  reported-applied boundary, and only then count the freed bytes as available.
  Treating the POST as an instant eviction is how the budget starts lying.
- `vram_segment_mib` (512) is the granularity the boundary moves in, so a
  reservation is only expressible to that resolution — the budget rounds up.
- Neither knob is a trial load. A cap bounds what Strata may claim; it does not
  confirm the model fits inside it.
- **A running replica cannot give everything back.** A shrink stops at
  `floor_slots = min(full_slots, 128 + the prompt path's 256-token loan)` —
  "the cache keeps its smallest size: the prompt path's buffers"
  (`generate.cpp:7302-7312`). That floor is the smallest *running* footprint;
  only a fresh spawn goes below it, so a plan that needs the bytes must restart
  the replica, not just shrink it.
- Setting the reserve **before** the load is the synchronous case; changing it
  after is not. `POST /v1/vram` takes the service FIFO for up to 300 s and
  answers `ModelBusy` if a request is still running (`server.py:2374-2390`),
  while an unloaded engine replies `{"status": "not loaded", "note": "applied
  when the model loads"}` (`server.py:2392-2395`).

**Strata's expert VRAM is bounded: the tier is a fixed pool, and it is the
residual.** The claim that it can offload *all* experts, at the cost of RAM and
speed, describes what the default already does — `--expert-cache` is **off by
default** (`generate.cpp:433-441`), and with it off the whole expert table lives
in host RAM and streams over PCIe, so a replica's VRAM carries *no* expert term
at all. When the tier is on, its size is decided once, at startup
(`generate.cpp:3836-3840`):

```
slots   = (device_free - reserve) / max_blob     # capped by the profile's length
reserve = (vram_reserve_mib + prefill_mib) + draft-head bind + pipe_first
```

Three consequences:

- The tier is **exactly the leftover**, so it is not a model property — it is
  whatever the card had free when that replica started, minus the reserve. Two
  Strata models on one GPU in different orders get different caches. The reserve
  is therefore not only headroom for others: it is the only thing that makes a
  Strata footprint predictable in the first place.
- The ceiling is the profile — one that ranks every (layer, expert) pair lifts it
  to the whole table (`generate.cpp:3932-3939`), which is the all-in-VRAM case.
  The floor is zero: if the reserve leaves no slot, the engine prints what is
  short and what would make room (`generate.cpp:3885-3892`) and runs with no VRAM
  tier — slow, not dead. A `cudaMalloc` that genuinely fails exits 1
  (`generate.cpp:4025`).
- The reserve is **enforced, not requested**: with `auto`, the slots are opened,
  zeroed so they are actually resident, free is re-read, and while it falls short
  of the reserve the cache is closed and reopened smaller, up to six times
  (`generate.cpp:3982-4035`). Under WDDM the pre-allocation free figure runs
  ~0.7 GiB high, which is why that loop exists at all.

What changes under sustained load is **which** experts are resident, not how
many: the adaptive tier swaps the most-routed missing experts in for the
least-routed resident ones every `--adapt-every` rounds on a decayed count
(`generate.cpp:552-555`, `7330-7350`). The pool's size moves only on an explicit
`VRAM` command, and "it never resizes on its own" (`server.py:2379`). So the
question the earlier draft left open has an answer: **no, it does not creep
toward the whole expert table.**

Two opt-in vectors that *do* grow, and neither is experts:

- `--kv-grow` (off by default, `generate.cpp:379`): the K/V reserves its address
  range for the whole `--max-context` and maps VRAM only for the cells requests
  reach, so VRAM rises with reached context — bounded by that arena.
- `--kv-resident N`: keeps N cells of each QSA layer in VRAM, puts the whole K/V
  in pinned RAM, and hands the freed VRAM to expert slots
  (`generate.cpp:665-667`).

And the expert term is **reported, not guessed**, and (corrected 2026-10-18)
it *is* on the HTTP surface. At serve startup the engine prints a
machine-readable line — `INFO context=… expert_slots=… expert_cache_mib=…
vram_free_mib=… arena_mib=… vram_elastic=0|1 …` (0.1.45: `INFO logit_bias=1
context=…`) — on its stdout, which `serve` parses into `engine.info` and serves
in `GET /metrics`'s `engine` block (0.1.41 `server.py:667`, `:3098`). The router
already reads that block for every ready Strata replica
(`engine_stats.strata_stats`; `/status` shows it under
`replicas[].stats.extras.engine`). What stays log-only is the engine's
**stderr**, which `serve` redirects to the config's `log` file: the
`expert cache auto: … -> N slots` sizing line, the `expert cache N slots, X GiB`
line after it, and the `LOW` line naming the `--vram-reserve-mib` it would
recommend. The router pipes `serve`'s own stderr (P2), not the engine's, so
neither reaches the router's log. `serve`'s stdout is inherited, so its
`[strata] note: … MiB of VRAM free` print does land in the router's log; it is
conditional (HIP with a display) and repeats `engine.info["vram_free_mib"]`.

`GET /v1/status` is thinner than its shape suggests (`server.py:2668-2676`):

- `vram` is `engine.info["vram"]`, and that key is written **only** by a `VRAM`
  command (`server.py:830`). On a replica that never received one it is `{}` and
  the sole field is `elastic`. The startup figures land flat in `engine.info`
  (`expert_cache_mib`, `vram_free_mib`, `arena_mib`) and are not in this
  payload; they are in `/metrics`'s `engine` block (above).
- `machine.gpu.used_mib/total_mib` is **device-wide** — NVML, or the amdgpu sysfs
  `mem_info_vram_used` (`telemetry.py:171-172`) — so it counts every process on
  the card, desktop included. It is summed over only the devices telemetry
  enumerates: on this box the second (2 GiB) render node never appears in the
  figures, and the reported pair matched GPU0 exactly.
- `machine.ram.used_gib` is `MemTotal − MemAvailable` (`telemetry.py:335`):
  reclaimable page cache is not counted as used.

**What this box runs today** (`/opt/strata/strata-swift-iq3_s.json` since
2026-10-18 checked; it was `../Strata/strata-iq3_s.json`, same settings: the
tier on, reserve 620, `--resident-experts`, no `vram_elastic`) settles the value
question: the tier is **on** — `--expert-cache auto` with `--expert-profile` —
and the reserve is already explicit at `--vram-reserve-mib 620`, below the 700
default. So the expert term *is* the residual here, and the number that decides
it is hardcoded in a config file the router only points at: P5's job is to own
that number, not to discover it. Two consequences of the same file:

- `vram_elastic` is absent **and** `--resident-experts` is set, and the `VRAM`
  command refuses under the resident low-RAM mode ("the cache holds experts RAM
  does not", `generate.cpp:7284-7287`). Live resize is therefore unavailable on
  this config for two independent reasons: P5 must plan on spawn-time
  reservations here and treat `/v1/vram` as a capability to be switched on, not a
  default.
- `--resident-experts` expands to `--mmap-experts --resident-cpu-experts`
  (`generate.cpp:852`, `1804`; 0.1.45 also sets `resident_pin`, `resident_soft`
  and a 4 GiB RAM headroom, `:2602-2611`): the expert table arrives through the OS file
  cache and only the CPU-resident complement is held. That is the
  page-cache-versus-anonymous split showing up in an engine's own flags — the
  same distinction the n-gram table question turns on.

**…except that the resident complement is anonymous, not cached.** The running
engine (`--resident-experts`, `STRATA_RESIDENT_PIN=0` in the config's `env`)
reads `RssAnon` 33.5 GiB, `RssFile` 227 MiB, `VmSwap` 0: the experts the GPU does
not hold are copied into private anonymous pages, so they are **not reclaimable**
even with pinning off. That is what `ram: 48.8/59.2` is measuring, and
`MemTotal − MemAvailable` counts it correctly. So the engine's own resident mode
does not lean on the page cache — protecting the n-gram table's residency would
be a separate decision, not something already handled.

**There are two VRAM ledgers on this card, and they disagree by ~290 MiB.** The
engine's figures — `vram_free_mib`, the 256 MiB `LOW` line, the reserve itself —
are `device_free_bytes()`, the allocator's view. `/v1/status machine.gpu` is the
amdgpu sysfs counter (`telemetry.py:171-172`), the driver's view of the whole
device. `rocm-smi --showpids` adds a third: per-process VRAM. Right now the
engine alone holds 32276 MiB while the device reports 32403 used of 32624, so
~127 MiB of the device's "used" belongs to no process at all; and the engine's
own post-load reading was 512 MiB free where sysfs now says 221. Some of that is
growth after the cache opened — the engine enforces the reserve only while the
cache is being opened (`generate.cpp:4030-4036`), and the prompt path's chunk
buffers, the draft bind and the batch slots land later — and some of it is the
two ledgers counting different things. Either way, subtracting a reserve stated
in allocator terms from a free figure stated in driver terms is off by a few
hundred MiB on this card, in whichever direction the day goes.

**A llama.cpp process with an empty GPU mask holds no VRAM** (historical: the
supervisor below was removed in P2.5, the lesson stands). The extra
`llama-server` on this box was the router's own
**idle metadata supervisor** (`src/router.py:1177-1206`): port
`LLM-base-port − 1` — 29999, one below the Strata replica's 30000 — started with
`CUDA_VISIBLE_DEVICES=""` and `HIP_VISIBLE_DEVICES=""` so it "loads no weights and
holds no VRAM" while still serving `/v1/models` and `/props` for the whole
preset, and killed by `_reconcile_idle_supervisor` the moment a real model loads.
It held file descriptors on both render nodes and used none of the card: when it
went away, GPU0's used figure moved by 12 KiB. So holding a render node is not
holding VRAM, and fd inspection is not an accounting method — `rocm-smi
--showpids` is. The empty mask is also a usable tool: it keeps a llama.cpp
process off the card entirely, which is what the router wanted.

**The Vulkan mask is now tested (2026-10-08), and the hazard was real, just not
the one expected.** A Vulkan `llama-server` ignores `CUDA_VISIBLE_DEVICES` /
`HIP_VISIBLE_DEVICES` and honors `GGML_VK_VISIBLE_DEVICES` as a true partition
(`""` hides every device; `1` loaded the 27B entirely onto the R9700). But Vulkan
enumerates the iGPU as device 0 and the R9700 as device 1, while ROCm — with
`ROCR_VISIBLE_DEVICES` hiding the iGPU — calls the R9700 device 0. One `gpus`
index therefore names different cards in different engines. Unmasked, llama.cpp
skips the iGPU on its own when a discrete GPU exists, which is why `main` works
today. Placement needs a router-index → per-backend-index map: decided
2026-10-08 (`phased-plan.md`, "Where we are"), now the per-engine
`vulkan_devices` key.

**The reserve value is derivable, not a guess.** The `LOW` line's recommendation
is arithmetic: `reserve + 512 − free` (`generate.cpp:7157-7159`). This box's log
is that loop, run by hand: reserve 700 → 590 MiB free; reserve 256 → 148 MiB free
and `LOW: … add --vram-reserve-mib 620` (256 + 512 − 148 = 620); reserve 620 →
512 MiB free, 7356 slots. The router can run the same step itself: pick a
reserve, read `vram_free_mib` back from the start, raise it by the shortfall to a
512 MiB target. One iteration, from the engine's own figures — which is also the
answer to the open policy question below.

**llama.cpp has a fit oracle, but not a fit endpoint.** Upstream
`llama_params_fit` (llama.cpp PR #16653, merged) projects memory per device
*before* allocating — `projected memory use with initial parameters [MiB]: …
16304 total, 39959 used, 24341 deficit` — then shrinks context and pushes
routed experts to host RAM until the deficit clears. `llama-server` reaches it
through `--fit-ctx` / `--fit-prompt` / `--fit-extra` / `--fit-target`; the same
code runs standalone as `llama-fit-params` (and as `-fitc` in `llama-bench`).

So "query instead of predicting" is only partly true:

- The oracle answers *given this much free VRAM, what parameters fit*, and its
  deficit line is the overfit answer. It does not answer *will the model I want
  fit at the parameters I want* — that stays the router's arithmetic, unless the
  router feeds it exactly those parameters and reads the deficit back.
- It is a library/CLI thing, not an HTTP endpoint. The router gets the answer by
  running `llama-fit-params` against the GGUF as a subprocess, or by parsing the
  `llama_params_fit:` lines out of a supervisor's startup log.
- It fits against **whatever is free when it runs** — the same ordering hazard as
  the engines. Using it as an oracle means passing the router's own free-bytes
  figure, never letting it read the device.
- P3 action: run it for the same model/config the estimator predicts and diff.
  If they agree within tolerance, the estimator drops to a fallback for the terms
  `llama_params_fit` does not model — per-layer KV patterns, the n-gram table —
  instead of being the primary path.

**Strata line map** (2026-10-18): where the behavior cited above with the
2026-10-08 line numbers sits in the 0.1.45 checkout.

| Behavior | Cited | 0.1.45 |
|---|---|---|
| reserve default 700 / `vram_reserve_given` | `generate.cpp:494` / `:495` | `:598` / `:599` (set `:2426`) |
| implicit reserve lowered (to 300) | `3854-3871` | `5772-5790` |
| `--vram-elastic` switches itself off | `3943-3957` | `5890-5907` |
| `VRAM` command refusals | `7284-7288` | `10596-10605` (adds "a prompt's loan is still out") |
| live-shrink floor | `7302-7312` | `10618-10627` |
| `--expert-cache` off by default | `433-441` | `:545` (parse `:2413`) |
| slots formula / profile ceiling / shortfall message | `3836-3840` / `3932-3939` / `3885-3892` | `5734-5737` / `5885-5886` / `5792-5813` |
| reserve enforced while the cache opens | `3982-4035`, `4030-4036` | `5955-6017`, `6000-6016` (6 rounds) |
| `cudaMalloc` failure exits 1 | `:4025` | `:5998`, after up to 8 retries at 3/4 size under `auto` (`:5986`) |
| `--adapt-every` / `--kv-grow` / `--kv-resident` | `552-555` / `:379` / `665-667` | `:677` / `:477` / `:476` |
| `INFO` line / `LOW` line | `7182-7199` / `7147-7159` | `10459-10470` / `10399-10403` (a `reserve_adapted` card prints `WARNING`, not `LOW`) |
| `--resident-experts` expansion | `852`, `1804` | `1036`, `2602` |
| `server.py` `Service.vram` / `v1_status` / INFO parse | `2376-2400` / `2668-2676` / `612-615` | `3495-3520` / `3828-3870` / `843`, `862-865` |

## Still open

- Should the n-gram table's page-cache residency be *protected* (`mlock`,
  `vmtouch`) rather than left to the kernel under pressure? Strata already draws
  this line for its experts — `--resident-experts` "locks part of them for the
  GPU", while `--mmap-experts` leaves them to the OS file cache
  (`serve/server.py:373-391`) — a precedent worth copying rather than inventing.
  The live box sharpens it: with `--resident-experts` the complement is
  *anonymous* RAM (33.5 GiB `RssAnon`, 227 MiB `RssFile`), so the 11 GiB of page
  cache is the only reclaimable region on a machine at 49/59 GiB used. An
  unprotected n-gram table is the first thing the kernel gives up there, and the
  engine's own mode offers no precedent for protecting it.
- How to choose the cooldown (P2.9's thrash test set `EVICTION_COOLDOWN` 120 s
  and `EVICTION_GRACE` 5 s; the cooldown is a fairness choice, see
  `phased-plan.md`'s P2.9), and whether reuse value is per model or per
  model-per-GPU.
- ~~Where does the per-layer attention pattern come from?~~ Answered by P3-3 and
  P3-4: GGUF keys the router parses itself, with llama.cpp's per-arch window
  defaults and its cell rounding reproduced (`kv-unified`, per-stream padding);
  checked against `llama-fit-params` for three models.

## Decided

- **Ledger:** device-wide free gates admission, per-process-tree fdinfo measures
  footprints, engine allocator figures only for engine-only facts (see Ledger).
- **Reserve policy:** the engine's own one-iteration rule, `reserve + 512 − free`,
  always passed explicitly; short of 512 MiB to give, admission fails with the
  shortfall named.
- **Live resize:** not available on this box (`--vram-elastic` is NVIDIA-only), so
  P5 uses spawn-time reservations; the resident-vs-elastic question is moot here.
- **Eviction cooldown and grace:** `[router]` knobs, `EVICTION_COOLDOWN` seconds (0 disables) and `EVICTION_GRACE` seconds; the rule is `phased-plan.md`'s P2.9.
- **Log parsers:** Strata and llama.cpp each get their own, pinned by fixture
  lines — Strata shares ggml's quant layouts, not llama.cpp's log formats.
- `--tensor-split` is out of scope for v1. Keep whole-model-on-one-GPU and
  whole-model-on-all-GPUs — the two shapes config already expresses — and make
  tensor-split an explicit config field, not a solver output.

## Known gaps to accept

- The decomposition is exact for dense weights, MTP, KV and batch buffers —
  *provided* the KV term is computed per layer from each model's attention
  pattern, which is architecture metadata rather than a constant. Expert
  residency is engine policy, but a *reported* one: the pool is fixed at startup
  and printed (`INFO expert_cache_mib=`), so after the load it is a measurement.
  Before the load it is still arithmetic — free bytes minus the reserve the
  router itself picked — which is precisely why the router has to own the
  reserve. The paged n-gram table stays a prior.
- RAM is budgeted as anonymous memory plus `cram`. Page cache is an eviction
  ordering signal, not a cap — capping it means fighting the kernel.
- v1 placement is whole-model-on-one-GPU or whole-model-on-all-GPUs.
- A Strata replica cannot be trial-loaded, so for Strata the budget is a
  prediction with no verification step short of starting the process. The
  reservation knobs bound what it may *claim*; they do not confirm the model fits
  inside the reservation, and an early process exit remains the only OOM signal
  (the fatal early-exit path in `Scheduler._start_replica`). It is at least a legible one: the engine names the
  shortfall and the knob that would clear it (`generate.cpp:3885-3892`), and the
  `LOW` warning names the reserve it recommends (`generate.cpp:7147-7159`) —
  worth capturing in the load-failure reason instead of dropping it with the log.


