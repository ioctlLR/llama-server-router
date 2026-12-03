# Phased plan: spec-first hardening, then budget scheduling

Status (2026-10-19): everything through P2.9 and P3-8 is deployed; the next
steps before P4 are listed under **Before P4** below. The history:
P0, P1 and P2 done and merged into `amd-monitoring-param-tags`
(2026-10-08), deployed to `/opt` and soak-exercised (see "Rollout from P2").
P3 + P3.5 next (`p3-local-build.md`); P3-0 to P3-3 done, on what is now the
integration branch (see Sequencing, Branching). Decided 2026-10-16: P2.5 (one model,
one file) and P2.6 (config hot reload) come before P3-4. P2.5 merged 2026-10-16
(`40325e7`), not deployed: `/opt` needs its configs converted first. P2.6
merged 2026-10-16 (`55828f2`). **P2.5, P2.6 and P2.6a deployed to `/opt`
2026-10-16** (`7428712`, backup `~/backups/llama-server-router-opt-2026-10-16.tar.gz`):
`/opt`'s configs converted by `convert-config.py --check` (all four models OK)
into `configs/router.toml` + `configs/models/`, the old files left beside them,
no new dependencies. `soak-exercise.py --card card0` passed 20/20 (the R9700 is
`card0` since a reboot, no longer `card1`), and a no-change `POST /router/reload`
answered with nothing affected. **P2.7 (model leases) merged 2026-10-16**
(`899182e`). **P3-4 (the estimator) merged 2026-10-16** (`4b05e65`,
reviewed twice, 7 findings fixed; see "P3-4 estimator" under P3); P3-5 is next.
**`/opt` updated to `dd11b31` 2026-10-16** (P2.7 leases with `revoked_by`,
P3-4), backup `~/backups/llama-server-router-opt-2026-10-16b.tar.gz`: the
router was stopped by SIGHUP (terminal: clean shutdown, VRAM back to the
57 MiB floor), no new dependencies, all five model files load. Soak on the
deployed code: `soak-exercise.py --card card0` passed 21/21 with Andrew's
untee'd start, then 22/22 with `--log router.log` after a restart under
`run.sh | tee` (worker stderr reaches the log). **First live lease, 2026-10-16:**
a `claude -p` session drove external-subagents' MCP (`list_models`,
`router_status`, `list_profiles`, `delegate` research job with `on_busy:
queue`, `job_status`) in a scratch repo. The job (`j-4c2c18`, on the resident
Flash-Next, nothing evicted) took a lease granted at once, kept it renewed by
its `X-Router-Lease` traffic for ~16 s, released it, and `/router/leases` was
empty again. The router was then stopped (Ctrl-C in its tab), nothing left
running. Design rationale for the scheduling half is in `scheduler-budgets.md`;
Ollama endpoints are in `ollama-compat.md`.

**Since then (2026-10-17/18):** the route table (`61c8043`), replicas on
loopback behind a per-start key (`8cc8317`), P2.8-1 (`/status`, `/metrics`, the
router's own chat UI, `341417a`) and P2.8-2 (`/instance` retired, `20eec36`)
merged and **deployed to `/opt` 2026-10-17** (soak 31/31, GPU tier 6/6; see
P2.8). The dashboard's live model rows (`8bf735b`) followed 2026-10-18.
P2.8-3 (router API keys) and P3-5 to P3-8 (the engine-reported terms, the
footprint served, the fit diff script, the dashboard's footprint) were built,
deployed (`/opt` at `ffe8689`) and P3-7's hardware run done 2026-10-18; the
router's own user was tried and reverted the same night (it runs as the operator's user,
keys on). P3.5's four gaps and `benchmark-load-cost.py` were deployed
(`db0bdad`) and the cost table measured 2026-10-18. The remaining phases were
re-checked against the code on 2026-10-18 and their sections rewritten where
the recent work moved their assumptions; each says what changed.

**Now (2026-10-19).** P2.9 (eviction cooldown and grace, see P2.9) was refined,
built, deployed, and its thrash test run on the box: defaults
`EVICTION_GRACE` 5 s and `EVICTION_COOLDOWN` 120 s, on by default, merged as
`5794a72` and **deployed to `/opt` 2026-10-19**, router restarted on it.
Everything before P4 is built and deployed.

**Before P4 (the list to work from, 2026-10-19):**

1. **P3's exit checks on live traffic** (P3, Exit criteria), the gate P4
   needs: projected vs measured VRAM within a stated tolerance for the
   llama.cpp models over a load count per model (`GET /router/footprint`
   has both; tolerance is still to be stated); the fdinfo total-VRAM check
   for a 3:1 hybrid (27B or 35B-A3B) and gpt-oss-20b's sliding window; for
   Strata, the n-gram table as mapped, the expert term against the engine's
   `expert_cache_mib`, and the sizing line's meanings. Start read-only: what
   the traffic `/opt` has served since P3-6 went live (2026-10-18) already
   answers, and which models still need loads (a scripted run takes the
   GPU).
   **Blocked on persistence (found 2026-11-15):** the projected and measured
   VRAM and the correction live only in the sampler's in-memory window, so
   every router restart (systemd's included) erases them; on 2026-11-15 the
   window held only that day's 27B and Heretic loads. First persist them:
   per replica, at its kill, the projected VRAM, the measured p95 per tier
   and the correction, as columns on its `unloads` row (or a `footprint`
   table keyed by the load's row id), so the check reads SQL across
   restarts. Then let traffic accumulate, and state the tolerance (Andrew).
   **Built 2026-11-15 and deployed to `/opt` (with the GPU release toggle):** a `footprint`
   table in the history DB, one row per model at its `unloads` row and per
   resident model at a stop (trigger `stop`), with the window's per-replica
   p95/max MiB, the projection, the correction, `load_id`/`unload_id` and
   both blocks as JSON. A crash writes none (its window carries on into the
   reload's next row); the window is the sampler's 2 h, so a long residency
   is measured over its last 2 h.
2. **P3.5's two open items** (P3.5, Exit criteria): separate offload from
   engine (a VRAM-fitting model on the ROCm engine, or Coder-Next with
   `lm = mmap`, warm and cold), and enough Coder-Next cycles to tell its
   noise from its residency. Both are `benchmark-load-cost.py` runs on the
   box.
3. **P2.9 on live traffic** (not blocking): its protections now run on every
   swap. The `[ROUTER] protection:` log lines and `/metrics`'
   `llama_router_protection_held_idle_seconds_total` are the data for
   choosing the cooldown later (P2.9, "What it showed"; Open questions).
4. Then **P4** (budget eviction), whose acceptance test is the thrash case;
   `scripts/thrash-test.py` is the harness to extend for it.

The thrash test's own traffic is in `/opt`'s tables: history rows with
`key_name = 'thrash'` (2026-10-19, about 14:57 to 18:20 UTC) are synthetic, and
the `loads`/`unloads` rows of that window are its swaps. Leave them out of any
analysis of real usage (gaps, rates, the cost table's organic rows);
`thrash-test.py` already leaves its own key out of its gap source.

## Where we are (2026-10-08)

Branches: `amd-monitoring-param-tags` has upstream `origin/main` merged (OpenRouter
pricing field names, with our fix for float-repr strings), these docs, and P0 + P1
(fast-forwarded from `p0-contract-tests` → `p1-typed-config`).
`p2-state-collapse` branches from it.

P0 on `p0-contract-tests`, done:

- `pytest tests` ran 35 tests with no GPU at the end of P0 (`tests/unit`: pricing, spec drift;
  `tests/contract`: the real router booted over `tests/fake/llama_server.py`).
  Test deps in `tests/requirements.txt`. This box has no nix: run with the
  repo's own `.venv` (runtime + test deps, created 2026-10-08),
  `.venv/bin/python -m pytest tests -m "not gpu"`. Not `/opt`'s venv: that is
  production's, and new dependencies are installed there only at deploy.
- One `/v1/models` builder (`api_addon.build_models_report`) for all three
  paths; every row carries `id`/`object`/`created`/`owned_by`, and a row with no
  id raises instead of going out blank.
- `GET /v1/models/{model}` with OpenAI's 404 body; `STRICT_OPENAI_MODELS`
  projection, with `/api/show` and the dashboard still reading the full report.
- `specs/openai-models.yaml` vendored (openai-openapi `234829e`), mirrored by
  `src/openai_spec.py`, drift-checked by `tests/unit/test_openai_spec.py`.
- README / CLAUDE.md / `examples/config.json` updated.

P0 Vulkan mask: as first committed (`09a81de`), `GGML_VK_VISIBLE_DEVICES` was a
regression on this box. Measured with the Vulkan `llama-server`
(`llama.cpp/build-vulkan`) and the 27B at `-c 4096`:

| `GGML_VK_VISIBLE_DEVICES` | Vulkan devices visible | Where the model lands |
|---|---|---|
| unset (what `main` does today) | Vulkan0 = iGPU (Ryzen 9950X3D, RADV RAPHAEL), Vulkan1 = R9700 | R9700 only, +11.8 GiB on card1. llama.cpp skips an iGPU when a discrete GPU exists |
| `1` | R9700 | R9700 only, +11.8 GiB on card1, iGPU unchanged |
| `0` (what the branch sets for `gpus: [0]`) | iGPU only | the iGPU / system RAM (inferred from enumeration; not loaded) |
| `""` (idle supervisor) | none | no GPU at all, as intended |

So the mask is honored and does partition, but **the router's GPU index is not
Vulkan's**. `gpus: [0]` means the R9700 to ROCm (`ROCR_VISIBLE_DEVICES` hides the
iGPU), to Strata's `--gpu`, and to the monitor; to Vulkan, index 0 is the iGPU.
The deployed router (`/opt`, on `main`) is unaffected because it never sets the
Vulkan mask. Merging the branch as-is would move `Qwen3.8-27B` and
`Qwen3-Coder-Next` onto the iGPU.

**Decided (2026-10-08): explicit map.** `ROUTER.VULKAN_DEVICES` lists router GPU
index → Vulkan index (`[1]` on this box). The router sets `GGML_VK_VISIBLE_DEVICES`
only when the map is present; absent, the variable is inherited (today's `main`
behavior: llama.cpp picks the dGPU). A map missing a pinned GPU is a startup error.
At startup the router logs `llama-server --list-devices` and each GPU's mapping —
checked against the real Vulkan binary: `GPU 0 -> Vulkan1 (AMD Radeon AI PRO R9700)`.
The idle supervisor always gets `""`. Becomes a typed field in P1; derived
automatically from PCI bus ids in P5 (robust to two identical cards).

**P0 exit criterion met on hardware (2026-10-08).** The branch router, booted with
the deployed 27B config plus `VULKAN_DEVICES: [1]`, loaded `Qwen3.8-27B` on
request: card1 (R9700) went 57 MiB → 30.6 GiB, card2 (iGPU) stayed at 1.6 GiB
(display), and the replica and its worker both carried
`CUDA/HIP_VISIBLE_DEVICES=0`, `GGML_VK_VISIBLE_DEVICES=1`. Unload returned card1
to 57 MiB.

**Deploying this code to `/opt` takes two edits, together** (both done at the
P2 deploy, 2026-10-08; `dev = Vulkan1` is commented out rather than deleted):

1. `"VULKAN_DEVICES": [1]` in `config.json`'s `ROUTER` section. Without it,
   behavior is unchanged from `main`. The map needs entries only for GPUs some
   model pins, so `[1]` is enough despite `NUM_GPUS: 2`.
2. Delete `dev = Vulkan1` (and its comment) from `presets.ini`'s
   `[Qwen3.8-27B]` section. Under the mask the R9700 renumbers to `Vulkan0`, so
   the stale key fails the load — measured: `invalid device: Vulkan1`, 502 in
   7 s, GPU back to `idle` (the fast-fail path works). This is the "no `device`
   key in presets" rule from CLAUDE.md, now enforced by the mask.

Known wart, for P2 (it rewrites the load path): every failed load is reported
as "likely CUDA OOM / insufficient VRAM", including that bad-`--device` case.
The worker's own stderr line says what happened; the router should surface it
instead of guessing.

P1 on `p1-typed-config`, done (2026-10-08):

- `src/config.py` `load_config()` loads `config.json` + `models.json` + the
  presets INI once at startup. The first two are frozen Pydantic models with
  `extra="forbid"`; a bad or unknown key raises `ConfigError` naming the file and
  every bad key, and `main.py` exits 2. The INI loader reads `model`,
  `c`/`ctx-size`, `np`/`parallel`, `cram` and ignores the rest (llama.cpp's).
- `ModelCfg` is a model; `engine` is `Literal["llama.cpp", "strata"]`, and a
  Strata model without `strata-config` is rejected (it used to `KeyError` at
  spawn). `EVICTION_POLICY` is a `Literal` too: an unknown one used to fall back
  to `lru` and is now an error.
- `VULKAN_DEVICES` and `EVICTION_COOLDOWN` (default 0, unread until P4) are typed
  fields. Pricing stays `pricing` in `models.json` (`$/1M`, emitted as
  per-token decimal strings, pinned by the addon-path contract test).
- models.json values that `api_addon` used to warn about and drop (non-standard
  effort level, default not in options, negative price) now fail startup.
- Tests: `tests/unit/test_config.py` (examples round-trip, unknown keys, bad
  values, preset passthrough, unreadable file), `tests/contract/test_config_startup.py`.
  57 pass.
- The deployed `/opt` config and models.json validate unchanged.
- An unreadable config file is a `ConfigError` too (review finding), not a traceback.

P2 on `p2-state-collapse`, done (2026-10-08), four commits, one per step:

- Characterization first (`9f6e294`): `tests/core/inproc.py` runs the real
  `LLMRouter` in one process with spawning and llama-server HTTP faked;
  `tests/stateful/test_scheduler_invariants.py` is the Hypothesis state machine
  over requests, cancels, loads, unloads, crashes, held loads/generations and
  failed loads. It passed against the old scheduler unchanged (40 examples ×
  25 steps, evictions and crashes reached), so the invariants it checks were
  already true at `MAX_MODELS_PER_GPU = 1`.
- The scheduler core is now `src/scheduler.py` + `replicas.py` + `procs.py` +
  `rwlock.py` behind the same `LLMRouter` interface; `router.py` keeps config,
  history, the Vulkan log and the report builder. Old code deleted, no flag.
  `/router`'s `ports`/`instances` and `instance_proxy` read the new accessors.
- 87 tests pass with no GPU (`python -m pytest tests -m "not gpu"`, ~30 s): the
  57 from P1 unchanged, plus unit tests for the lock, `ProcessGroup` and the
  state value, two state machines (one and two residents per GPU), the
  scheduler driven directly, and a subprocess contract test for the error line.

Exit criteria: all P0/P1 contract tests pass unchanged; the stateful invariants
hold (no lease without a lock, idle supervisor never a replica, no ports without
a lease, no GPU left swapping); `load_model`'s re-derive loop is a `LoadPlan`
precondition check bounded by `PLAN_RETRIES`.

**Live bug found by P2 (fixed by construction, not backported):** the old
forwarders took the shared GPU lock *outside* their `try`, so a client that
cancelled while its forward was waiting for a writer (a load holding the GPU
while the request's model stayed resident) skipped the `finally` and never
decremented `inflight[port]`. The GPU then read `serving` forever and every
later load on it was deferred until `QUEUE_FORCE_LOAD_TIMEOUT` (300 s). It
needs `MAX_MODELS_PER_GPU >= 2` (at 1 the load evicts the model whose port holds
the count, which pops it), so the deployed `/opt` config is unaffected at the
default. Reproduced on the old code with the seam; pinned by
`test_cancel_while_waiting_for_the_gpu_lock_frees_the_slot` and the
two-per-GPU state machine. No backport: `/opt` now runs P2 itself.

Behavior that changed on purpose, none of it a scheduling decision:

- Load failures report the worker's own last stderr line (`failed to load
  (exit_code 1): srv load_model: error: invalid device: Vulkan1`) instead of
  "likely CUDA OOM". To do that every child's stderr is now **piped through the
  router** and echoed to the router's stderr (journald/docker still get every
  line); stdout stays inherited. A missing executable is "could not be spawned:
  ...", not "no replica became healthy".
- `terminate()` returns as soon as the child exits instead of always sleeping
  the full `GRACEFUL_KILL_TIMEOUT`; a process's exit is noticed at once during
  a health or load wait, not at the next poll tick.
- `stop()` cancels a load or unload in flight (the caller gets "Router is
  stopping") and awaits the forwards it cancelled, instead of leaving them
  running beside the reset; the idle supervisor is not re-spawned while
  stopping. `main.py` runs the shutdown whenever the router is not already
  inactive, so an idle supervisor with nothing loaded is no longer left behind
  when uvicorn exits without a signal.
- A cancelled multi-GPU lease acquisition gives back the GPUs it already took.
- **Hardware check passed (2026-10-08):** the GPU tier (6 cases, 10.5 min) on
  the R9700 with the Vulkan `llama-server` (`llama.cpp/build-vulkan`), against
  `gemma-4-26B-A4B-it-QAT-Q4_0` and `Qwen3.6-35B-A3B-Q4_K_M` (the models
  `tests/configs.toml` used to name are not on this box). Request order held in
  both sequences, the dropped client freed its slot, and the concurrency stages
  measured speedups of 1.61 (4 users / 2 slots), 1.61 (8 / 2) and 2.24 (8 / 4)
  against bars of 1.35 / 1.35 / 1.55, with overlap at the slot count. Five
  swaps ran through the new spawn/kill path, every worker log line reached the
  router log through the stderr pipe, and the card was back at its 57 MiB
  baseline with no process left afterwards. The GPU preflight now reads free
  VRAM from the amdgpu sysfs (first discrete card) when `nvidia-smi` is absent.

```bash
./run_tests.sh   # or: python -m pytest tests -m gpu -s
```

**Review of the branch (2026-10-08), findings and what was done.** Each one is
either fixed with a test that pins it, or recorded here as decided so it is
not reopened without new evidence.

| # | Finding | Outcome |
|---|---|---|
| 1 | Concurrent loads on disjoint GPUs could be handed the same replica port: `alloc_ports` reserved nothing and the port was claimed only after the spawn's awaits | **Fixed.** `SchedulerState.reserved` is filled by `alloc_ports` and released when the replica registers or its spawn ends. The fake spawner now yields before registering, so the race is reachable; pinned by `test_concurrent_loads_on_disjoint_gpus_get_distinct_ports` and the fake world's one-live-child-per-port assertion. |
| 2 | A load on an inactive or stopping router ran inline, outside the owner, and `main.py`'s shutdown guard then skipped its replicas | **Fixed.** `_submit` starts the owner on an inactive router and refuses while STOPPING; `main.py` shuts down whenever anything is tracked (`has_children()`) or the status is not inactive. Pinned by `test_a_load_on_an_inactive_router_starts_the_owner` and `test_requests_and_loads_during_stop_are_refused_not_lost`. |
| 3 | `_release_port` decremented by port number, so a late forward on a reused port could hit the replica that holds it now | **Fixed.** `Pending.replica` is the object the slot was taken on; `_release_slot` decrements that object. No test: the window needs a crash, reap, reload and ready on one port before a failed forward's `finally` runs, which no real load is fast enough for. |
| 4 | asyncio's `Process.wait()` resolves only when every pipe has closed, so a descendant holding the piped stderr (a Strata engine) would hide its parent's exit from `await_probe` and hang `terminate()` | **Fixed, and it was real:** `base_subprocess._call_connection_lost` is the only waker (Python 3.14.4). `asyncio_spawner` now uses `loop.subprocess_exec` with a protocol whose `process_exited` sets an event, and `AsyncioChild.wait()` waits on that. Pinned by `test_wait_returns_on_exit_even_while_a_grandchild_holds_stderr` (fails on the old `wait()`). |
| 5 | `stop()` left some request futures pending: a forward cancelled by the group, the entry popped for the inline load, requests appended during the kill awaits | **Fixed.** A forward cancelled by stop answers "Router is stopping" (a client that left via `cancel_request` is left alone, so no unretrieved-exception noise); the loop rejects its inline-load entry on cancel; `add_request` fails a request at once while STOPPING; the queue is rejected right before it is cleared. Pinned by `test_requests_and_loads_during_stop_are_refused_not_lost` and `..._abandoned_one_stays_quiet`. |
| 6 | `_submit`'s runner cancelled before its first step never settled the waiter | **Fixed** with a done callback that cancels the outcome and closes the never-started coroutine; `create_task` on a closing group is "Router is stopping". Pinned by `test_submit_then_stop_in_the_same_iteration_does_not_hang`. |
| 7 | Child stderr echoed with a blocking write per line on the event loop; a failing echo stopped the drain and would block the child | **Mitigated, remainder accepted.** The reader drains in 64 KiB chunks (one write per chunk, not per line) and keeps draining if the echo fails. The write itself stays synchronous on the loop: it goes to the same fd the children wrote to directly before P2, and it blocks only when journald or docker blocks that fd, which stalled the children's own logging before. Moving it off the loop is not worth a thread per router until a stall is measured. |
| 8 | `start()`'s idle-supervisor spawn raced `stop()`: the supervisor could be spawned after the kill, or untracked | **Fixed.** The reconcile runs as a task of the owner (so stop's cancellation reaches it), the spawn is discarded if the router began stopping meanwhile, and `stop()` takes `_idle_lock` around the kill. A second race found by the test, a stop cancelling the owner before its first step and leaving `start()` waiting on the ready event forever, is fixed too (`start()` waits on the owner's end as well). Pinned by `test_stop_right_after_start_leaves_no_idle_supervisor`. |
| 9 | The loop's inline `_load` skipped the unknown-model guard, so an unconfigured model would plan (and evict) on GPU 0 | **Fixed.** The guard is in `_load` itself. Pinned by `test_unknown_model_request_fails_without_evicting`. |
| 10 | Two copies of the "worker's own words" fallback with different wording | **Fixed.** `replicas.worker_said` is the one. |
| — | `_start_replica` had no cleanup if cancelled mid-probe (a sibling spawn failing, or stop) | **Fixed.** `_discard` kills and untracks on any exception. |
| — | `idle_command` sliced `llama_command`'s list | **Fixed**, built explicitly. |
| — | `LlamaCppReplica.load` docstring overstated the timeout | **Fixed**, docstring says the POST and the poll each get it. |
| — | `router.py` called `scheduler._reap_dead` / `_client` | **Fixed**, both public. |

Hardware check repeated after these fixes, since the real spawn path changed
(`loop.subprocess_exec` with the exit-aware protocol): 6 of 6 GPU cases passed
again on the R9700 (10.4 min), speedups 1.60 / 1.62 / 2.25, card back at
baseline with no process left. 95 no-GPU tests pass.

Working pattern so far: the local 180B MoE (~75 tok/s) did P0
in ~31 min from a tightly scoped prompt; reviewing its output found duplicated
fixtures, a mislabeled test dir and this hardware regression — so every phase
gets a review pass and, where it touches placement, a real-hardware check.

## Rollout from P2 (decided 2026-10-08)

Soak is gated on events, not days: this project is finished with Claude, so the
local models see little organic traffic and a calendar week would prove nothing.

1. **Deploy P2 to `/opt`. Done 2026-10-08.** Backup:
   `~/backups/llama-server-router-opt-2026-10-08.tar.gz` (tree minus `.venv`,
   with `configs/` and `webui/history.db`). `/opt`'s uncommitted `src/` edits
   all matched commits already in `amd-monitoring-param-tags`, so nothing
   existed only there. `/opt` is now a git checkout of
   `amd-monitoring-param-tags` tracking the remote `dev` (this repo), with the
   two config edits from "Where we are". `configs/` and `webui/` are gitignored,
   so checkouts never touch them. The router is started by hand with `run.sh`
   (no systemd unit). **Deploying** from now on: merge into
   `amd-monitoring-param-tags` here, `git -C /opt/llama-server-router pull`,
   install any new dependency into `/opt`'s venv, restart, run
   `scripts/soak-exercise.py`. Rollback: `git checkout` the previous commit in
   `/opt`, or the tarball.
2. **Synthetic exercise: passed 2026-10-08**, now `scripts/soak-exercise.py`.
   Every check passed:

   | Path | Result |
   |---|---|
   | Swaps 27B → Coder-Next → Flash-Next → 27B | 200 each; one model resident, idle supervisor gone while one is. Request time including load: 27B 8-9 s (Vulkan), Coder-Next 19-20 s (ROCm), Flash-Next 18-23 s (Strata). Warm page cache, first data points for P3.5 |
   | Client drops mid-stream | GPU `idle` within 0.02 s; llama.cpp logged the slot released at `n_tokens = 88` (20 chunks read), not after the 3000 asked for. It notices on its next write, so a `/slots` read the same instant can still say processing |
   | Unload under 4 pollers on `/instance/{port}/props` | 1.2 s over 322 polls; idle supervisor back |
   | `kill -9` llama.cpp leader (Coder-Next) | its worker died with it, VRAM back to 57 MiB at once; next request reloaded in 20.5 s |
   | `kill -9` Strata leader (Flash-Next) | the engine child died too (no orphan holding VRAM); reloaded in 17.8 s |
   | SIGTERM | exited in 2.8 s, no engine process, card at 57 MiB; 347 worker log lines in the router's output |

   **Found by it: SIGTERM exited 1** (`RuntimeError: Event loop stopped before
   Future completed`, stop run three times). Also on upstream `main`: uvicorn
   re-raises the signal after `serve()` returns, and `main.py`'s handler ran a
   second shutdown beside the `finally`'s, then `loop.stop()`. Cleanup still
   finished, so only the exit status showed it. Fixed in `fc54a22`, pinned by
   `tests/contract/test_shutdown.py`.

   **Found by the first P3 session's test run (2026-10-08): a model-less request
   leased GPUs it was not using.** A request naming no model went to any tracked
   replica, a loading one included, and for a replica not yet ready took a shared
   lease on every GPU: a reader on GPU 0 with nothing in flight there (the
   documented invariant), waiting on GPU 1's load, so loads and unloads on GPU 0
   waited out an unrelated load, and the request itself went to a replica that
   was not listening. Pre-P2 behavior carried over; Hypothesis reached it on the
   two-per-GPU machine once, then replayed it from its example database on every
   run. Now a model-less request goes only to a ready replica and leases that
   replica's GPUs, or fails with "specify a model". Pinned by the two
   `test_modelless_request_*` cases in `tests/stateful/test_scheduler_ops.py`.
3. **P3 and P3.5 are built by the local models** (Hermes on `/opt`) while this
   project is otherwise finished with Claude. That is the real traffic for the
   P2 soak, and the review pass on their output stays as in P0 ("Working
   pattern so far"). Work breakdown, model roles, guardrails and the session
   launcher: `p3-local-build.md`.
4. **Deploy in steps as the build reaches them** (`p3-local-build.md`, Order):
   the recorders first, so the rest of the build's swaps are data; then the
   ledger and sampler; then the rest. Each deploy only while P2 has shown no
   GPU stuck in `serving`/`swapping` and no stray process, and each followed by
   `scripts/soak-exercise.py`. Run the one-shot hardware exit
   criteria first (Strata nonzero VRAM, KV dense + hybrid, n-gram as mapped,
   Strata sizing line parses), then collect.

   **Recorders deployed 2026-10-10** (P3.5-1 + P3.5-2, `/opt` at `452b6d7`,
   backup `~/backups/llama-server-router-opt-2026-10-10.tar.gz`). The same
   deploy carried the models-discovery fixes (`max_model_len`/`meta.n_ctx`,
   `?model=` routing, `--no-models-autoload` on replicas) and the shutdown fix
   (a signal mid-generation stopped the models only after uvicorn drained the
   stream, 56 s measured on Strata, orphaning Strata's engine if the router was
   killed in that window; now they stop at the signal). `soak-exercise.py`
   passed 18/19; the one failure was its process filter matching a `tee` of the
   router log as an orphan (the 27B worker was gone, VRAM back to 57 MiB; filter
   fixed in `452b6d7`, not re-run), and `/router/loads` held all ten of its loads with the right triggers.
   **Caveat for P3.5:** the page-cache pair is not predictive for Strata: its
   files total 97.5 GB (pack + first GGUF shard) but ~75 MB is resident even
   right after a load, so the engine does not leave its weights in the page
   cache and its reload stays ~17 s either way. The llama.cpp rows are
   meaningful (27B: 4 s fully cached, Coder-Next: 26 s cold).

   **Footprint sampler deployed 2026-10-10** (P3-0 probe, P3-1 ledger, P3-2
   sampler; `/opt` at `0664e96`, backup
   `~/backups/llama-server-router-opt-2026-10-10-p3.tar.gz`; no new
   dependencies). SIGINT stopped the router in 3 s with Strata loaded, no
   orphan, card1 back to 57 MiB. Before the deploy the sampler, run by hand
   against the live Flash-Next replica, read its tree at 31.5 GiB VRAM and
   204 MiB `unattributed` on the dGPU (P3-0's HIP figure), one sample in
   0.18 s. The window is in memory only until P3-6 serves it. The router now
   runs detached (`setsid sh -c './run.sh 2>&1 | tee -i -a router.log'`), not
   in a terminal.
5. **Collection is a sample count, not a week**: each model loaded repeatedly at
   varied context fill (`scripts/benchmark-prompt-cache.py` drives this), warm
   and forced-cold reloads for P3.5, plus whatever the local-model work adds.
6. Document projected vs measured and the reload table, then P4.

## Decisions

| Decision | Why |
|---|---|
| **Python, in place. Not a rewrite.** | The robustness gap is untyped boundaries and zero default tests, not the language. A rewrite loses scheduling behavior that currently exists only as tests against real weights. |
| **Specs are the source of truth for API shapes** | Vendored contracts + generated models make `cost` vs `pricing` class errors structurally impossible. |
| **The router owns ordering; the engines own arithmetic** | Strata and llama.cpp both size themselves against what is free at their own startup. Out-computing them is a losing game; ordering them is the actual lever. Both also accept a headroom instruction — `--vram-reserve-mib` / `/v1/vram` for Strata, `--fit-*` for llama.cpp — so the router orders *and* reserves. It still never out-computes them. |
| **Advisory before authoritative** | Ship the measurement, watch it be wrong in production for a week, *then* let it drive eviction. |
| **Unrepresentable over documented** | An invariant in a comment is a bug with a due date. |
| **Fork in place, no new project** | This is our fork now (Strata backend, Ollama compat); upstream `origin/main` is merged when it moves, `origin/beta` is not tracked (its `cancel_stream` is superseded by `cancel_request`). P2 rewrites the scheduler core behind the `LLMRouter` interface, not the project. |
| **Nix is out of scope** | The NixOS module is not maintained on this fork. Nix-only defects are listed for the record and not fixed by this plan. |
| **Soak is gated on events, not days** | With the project otherwise finished on Claude the local models see little organic traffic, so a calendar week proves nothing; P3's "week of real traffic" is read as a load count per model (see "Rollout from P2"). |
| **The local models build P3 and P3.5** | Their sessions are the soak traffic and, once the recorders land, the first data. Every card is test → implement → review → fix across different models (`p3-local-build.md`); deploys and hardware steps stay with Andrew or Claude. |
| **Target box is AMD + Vulkan llama.cpp** | Every measurement and placement mechanism must work on amdgpu with a Vulkan `llama-server` and a HIP Strata. NVML is the fallback for NVIDIA, not the primary path. |

## Defects this plan exists to fix

| Defect | Evidence |
|---|---|
| NixOS `cost` never reaches `pricing` (**out of scope**, Nix not maintained) | `module.nix:32` writes `cost`; `src/api_addon.py` reads `cfg.get("pricing")`; `module.nix:254-255` documents the opposite of what the code does |
| GPU placement is probably unenforced on Vulkan | the router masks with `CUDA_VISIBLE_DEVICES` / `HIP_VISIBLE_DEVICES` only; a Vulkan `llama-server` selects devices by `GGML_VK_VISIBLE_DEVICES`, so every replica may see every card |
| Default test run collects **zero** tests | `tests/pytest.ini` has `addopts = -ra -m "not gpu"`, and every test function carries `@pytest.mark.gpu` |
| `/v1/models` is path-dependent | three report paths: `src/router.py:1305` (addon), `:1311` (filter), `:1317` (synthesize). The `:1311` path emits `{"id", "object"}` with no `created` / `owned_by` for a configured model that has no upstream row |
| No `GET /v1/models/{model}` | required by the OpenAI surface |
| Three config files, three loaders | `config.json`, `models.json`, presets INI — unknown keys are silently ignored |
| Invariants live in prose (**fixed in P2**: `SchedulerState`, `IdleSupervisor` as its own type, `ProcessGroup` with a declared `SignalMode`, lease tokens; checked by `tests/stateful/`) | was `CLAUDE.md:70` ("deliberately **out of** `self.processes`"), `src/router.py:589` |
| Poll loops stand in for timeouts (**fixed in P2**: `procs.await_probe` under `asyncio.timeout`, racing the process's exit) | were `_load_into()` `:868`, `_spawn_replica()` `:923` |

## P0 — Specs in, contract tests out

No behavior change. Everything after this is tested through here.

**Scope**

- Vendor only the schema slices the router owns — OpenAI's `Model` and
  `ListModelsResponse` (and the error body) from `openai/openai-openapi`, pinned
  by commit — into `specs/`. Ollama publishes no OpenAPI document; its contract is
  `docs/api.md` upstream, so the Ollama shapes are hand-written Pydantic models
  with that file's commit cited.
- Hand-write the Pydantic v2 models for those slices; a test loads the vendored
  YAML and fails if a required field or type in it is not in the model. No
  `datamodel-code-generator` and no `schemathesis` in v1 — the router proxies
  everything else, so there is little owned surface to fuzz.
- Every new dependency goes into `docker/requirements.txt` and the flake dev
  shell (`flake.nix`), or a fresh checkout cannot run the tests.
- Build a **fake `llama-server`**: `/health`, `/v1/models`, `/models/load`,
  `/models/unload`, `/v1/chat/completions`, `/metrics`. Reuse `write_configs()`
  and `RouterProcess` from `tests/core/harness.py`; seed response shapes from
  `frontend-demo/mock_data.py`.
- One report builder for all three `/v1/models` paths, with `response_model` on
  the route. `GET /v1/models/{model}` with OpenAI's 404 body.
- The builder produces one internal report; the public `/v1/models` body is a
  projection of it, with a strict OpenAI-only mode that drops the extras.
  Internal consumers (`ollama_compat`, the dashboard) read the report, never the
  public body.

- Placement mask fix: set `GGML_VK_VISIBLE_DEVICES` alongside the CUDA/HIP
  variables in `_start_instance` (and empty it for the idle supervisor), then
  confirm on the box that a Vulkan replica masked to one GPU allocates only there.
  This is the one behavior change in P0, and it goes first because every later
  phase assumes the mask is a partition.

**Exit criteria**

- `pytest` runs and passes something without a GPU.
- A Vulkan replica masked to GPU *n* shows VRAM only on GPU *n*.
- The `:1311` path cannot emit a row missing `created` / `owned_by`.
- A spec change to the `Model` object fails CI.
- With strict mode on, `/v1/models` validates against the vendored `Model` schema
  with no extra keys, and `/api/show` still reports a context length — proof the
  extras were projected out of the public body, not out of the system.

## P1 — One typed config loader

**Scope**

- One loader for `config.json` + `models.json` + the presets INI.
- Pydantic v2, `extra="forbid"`, frozen — for `config.json` and `models.json`
  only. The presets INI is llama.cpp's passthrough format: the loader parses what
  the router reads from it (`c`/`ctx-size`, `np`/`parallel`, `cram`, `model`) and
  passes every other key through untouched.
- `ModelCfg`'s `TypedDict` (`src/router.py:34-41`) becomes a model; `engine`
  becomes a `Literal`.
- One name for pricing: `pricing` in `models.json`, emitted as OpenRouter-style
  per-token decimal strings (`prompt`, `completion`, `input_cache_read`,
  `cache_write`), as upstream now does.
- `EVICTION_COOLDOWN` (seconds, `ROUTER` section, 0 disables) is declared here so
  P4 has a typed knob to read.

**Exit criteria**

- An unknown key in `config.json` or `models.json` is a startup error that names
  the key and file, not a silent no-op. An unknown preset key is still passed to
  llama.cpp.
- `examples/` round-trips through the loader, and `pricing` appears in
  `/v1/models` as decimal strings (never scientific notation).
- Breaking change noted in the README: a deployment with stray keys stops
  starting.

## P2 — Collapse the parallel state

Pure refactor. No scheduling decision changes.

**Scope**

- One state value, one owner task. Replaces `processes`, `_group_pids`,
  `_idle_proc`, `port_model`, `inflight`, `model_gpus`, `model_loaded_at`,
  `model_last_used`.
- `ProcessGroup` owns `killpg` and cannot be built without declaring its
  signalling mode — kills the `_group_pids` <=> `start_new_session` drift.
- `LlamaCppReplica | StrataReplica`; the incremental-load operation does not
  exist on the Strata arm.
- Lease tokens from the per-GPU RWLock; acquire returns the only thing that can
  release.
- `asyncio.TaskGroup` / `asyncio.timeout` (3.11+, no `async_timeout` dependency)
  in place of `create_task` + sleep-poll.
- Hypothesis stateful tests over load / evict / crash / cancel sequences,
  including a client that cancels while its model is loading (the case
  `origin/beta`'s skip-if-`future.done()` check was written for).
- Built as a new scheduler module behind the existing `LLMRouter` interface and
  swapped in once the P0 tests pass against it; the old code is deleted in the
  same branch, not left behind a flag.

**Exit criteria**

- All P0 contract tests pass unchanged.
- Stateful invariants hold: no lease without a lock, the idle supervisor is never
  a replica, no model has ports without a lease.
- The re-derive-and-retry loop in `load_model()` (`src/router.py:1091-1099`)
  becomes a plan precondition check, not a `while True`.

## P2.5 — One model, one file (decided 2026-10-16)

Comes before P3-4 (the estimator reads preset facts, so it is written once
against the new loader instead of ported), then P2.6, then P3-4 onward.

**Why.** A model's details live in up to four files: its `LLM` entry in
`config.json`, its `models.json` row, its `presets.ini` section and, for
Strata, the engine JSON. They drift: on 2026-10-16 the live router served the
27B at `context_length` 200000 while `/opt`'s `models.json` said 100000 (the
file was edited after startup, and nothing reloads it), and the 35B-A3B at
200000 against the file's 50000.

**Layout**

- `router.toml`: the `[router]` settings and `[engines.<name>]`, an object keyed
  by engine name. A `llama.cpp` engine has `binary`, `defaults` (what `[*]` was)
  and, for a Vulkan build, `vulkan_devices` (moved off `ROUTER.VULKAN_DEVICES`:
  the map belongs to the engine, and a ROCm engine on the same box has none). A
  `strata` engine has `venv` (and optional `server`).
- `models/<id>.toml`, the id being the file stem: `engine`, `gpus`, `instances`,
  then `[args]` (llama.cpp preset keys, passed through as the INI passes them
  today) and `[openai]` (today's `models.json` row, the same typed model). A
  Strata model has `config = "<path to its engine JSON>"` in place of `[args]`.
- TOML, not JSON: the presets carry tuning notes that must survive beside their
  values, and `tomllib` is in the standard library (read-only is all the router
  needs). `extra="forbid"` everywhere except `[args]`, which is typed only for
  the keys the router reads (`model`, `c`/`ctx-size`, `np`/`parallel`,
  `cram`/`cache-ram`, `ctk`/`ctv`, `mmproj`, and `kv-unified-per-slot`, which the
  `c / np` context rule does not understand today).
- Env: `ROUTER_CONFIG_PATH` names `router.toml`; `MODELS_DIR` defaults to
  `models/` beside it. `LLAMA_PRESETS_PATH` and `MODELS_CONFIG_PATH` go.

**Why the router's files and not the engines'.** Discovering models from each
engine's own files would put `gpus`, `instances` and pricing into them, and
llama-server rejects them: under `--models-preset` an unknown key is fatal
(`common/preset.cpp:330`, "option '%s' not recognized in preset"; the
ignore-unknown flag is set only for the user-level config file, `arg.cpp:755`).
The INI is flat besides, and `pricing` / `reasoning_effort` are not.

**What llama-server gets.** Each replica is spawned with a generated INI holding
one section: the engine's `defaults` merged under the model's `[args]`. It is
written to a temp directory per router process, removed at exit (no new knob).
A replica that knows only its own model cannot be made to load another by a
`?model=` probe, whatever the autoload flag says. The fake server reads
`fake-fail` / `fake-stream-s` from the preset it is given, so passing `[args]`
through unchanged is what keeps the contract tier working.

**Strata: by reference, not generated.** `strata_command` already overrides
`--host`, `--port` and `--gpu` on the command line, so the JSON's `port` and
`gpu` are dead keys and the file works as it is. Strata has no flag for the
model name, so the loader checks the JSON's `model_name` equals the model id
(`ConfigError` otherwise), and reads `log` (for P3-5) and the `--native` GGUF
path (for metadata, below) out of it. Generation starts in P5, where the
router's reservation has to replace the `--vram-reserve-mib` hardcoded in the
JSON's `args`: a derived copy, base file plus that one overlay.

**The idle metadata supervisor goes.** `/v1/models` metadata comes from the
files instead of a `llama-server` with nothing loaded. Today only the loaded
model gets llama.cpp's rich `meta` (`vocab_type`, `n_vocab`, `n_ctx_train`,
`n_embd`, `n_params`, `size`, `ftype`); every other row carries `n_ctx` alone.
From the GGUF header (P3-3's reader) every model gets them all the time,
Strata's included, via its `--native` file. The reader keeps `<arch>.*` raw
today; it must also keep `general.file_type` and `tokenizer.ggml.model` and
count `tokenizer.ggml.tokens`. Input modalities: an `mmproj` file's own header
says vision or audio encoder (not hardcoded to image); Strata's `vision` key
says image. Context: `[openai].context_length`, else `kv-unified-per-slot`, else
`c / np`. The report stops proxying any process, live replicas included: one
path. Removed with it: `IdleSupervisor`, `_reconcile_idle_supervisor`,
`_idle_lock`, the reserved port `LLM-base-port - 1`, their stateful invariants,
and the idle-env contract case. `test_models_report_paths.py`'s three paths
collapse to one. Behavior change: a request naming no model while nothing is
loaded answers "specify a model" instead of the supervisor's reply.

**Old format dropped.** `scripts/convert-config.py` is a one-shot conversion of
`config.json` + `models.json` + `presets.ini` into `router.toml` +
`models/*.toml`, copying each INI section's comment lines across (best effort,
checked by diff); Strata models reference their existing JSON. `run.sh`
sets the new env vars. Merges of config changes from upstream `origin/main`
get harder; accepted.

**Docker and Nix packaging removed** (decided 2026-10-16): `docker/`,
`docker-compose.yml`, `docker-compose.override.yml.example`, `flake.nix`,
`flake.lock`, `module.nix`, `package.nix`, and their README / CLAUDE.md
sections. Neither would match the new format, and neither is used: `/opt` runs
from a git checkout with `run.sh`. `docker/requirements.txt` is the runtime
dependency list, so it moves to a top-level `requirements.txt` (beside
`tests/requirements.txt`) rather than going; `run_tests.sh` drops its
`nix develop` re-exec and runs from the repo `.venv`. The "Nix is out of scope"
decision and the Nix-only defect row become moot.

**Who builds it** (2026-10-16): Qwen3.8-27B (Q5_K_M) is the workhorse
implementer, tests and code. Qwen3.8-Flash-Next does scaffolding, research and
extraction (good, but its quant is noisy, 6B active is light for real coding,
and it has one KV slot). The rest is Haiku / Sonnet / Opus, each advised by the
next tier up.

**Exit criteria**

- `/opt`'s configs convert, the converted set loads, each model's generated INI
  gives llama-server the same effective options as its old section plus `[*]`,
  and `/v1/models` matches today's apart from the listed changes (rich `meta`
  for every row; the stale values above).
- No model id appears in more than one file the router reads (a Strata JSON is
  the engine's, named by reference).
- With nothing loaded, no `llama-server` is running.

## P2.6 — Config hot reload (decided 2026-10-16)

**Scope**

- `POST /router/reload` reads and validates every file first. A failure is a 4xx
  carrying the `ConfigError` text, and the running config stays. **SIGHUP** runs
  the same reload (decided 2026-10-16), so a systemd unit's
  `ExecReload=/bin/kill -HUP $MAINPID` works; `run.sh` already `exec`s python,
  so the signal reaches the router. uvicorn captures only SIGINT/SIGTERM
  (`HANDLED_SIGNALS`), so SIGHUP is free for `loop.add_signal_handler` in
  `main.py`; a reload failure from the signal is logged, since there is no
  caller to answer. **Built (merged `55828f2`):** SIGHUP reloads only when
  stdin is not a terminal. A router started from a terminal tab (as `/opt`'s is)
  treats SIGHUP as the tab's hangup and shuts down like SIGTERM, with stdout and
  stderr pointed at `/dev/null` first so the kills complete after `tee` is gone.
- **A failed reload rolls back** (decided 2026-10-16, after review): if an
  affected model that was loaded fails to come back, its new config is the
  likeliest cause, so the previous config and placement are swapped back and
  those models reloaded on them. The answer is 422 `reload_failed`, carrying the
  worker's error line. A reload therefore applies fully or leaves the running
  config, as every other refusal does. Only affected models that were loaded
  are tested this way.
- **Affected models are unloaded, the rest stay loaded.** A model is affected
  when anything that shapes its spawn changed: its own file outside `[openai]`,
  its engine's entry (`binary`, `defaults`, `vulkan_devices`, `env`: one engine
  edit affects every model on it), or, for Strata, the referenced JSON (hashed at
  load, so an edit to that file counts). An `[openai]`-only change applies
  without an unload.
- `[router]` keys split into live tunables and restart-only ones (`api_port`,
  the base port, `NUM_GPUS`); a reload that changes a restart-only key is refused,
  naming it.
- Order, as one owner operation through `_submit`: validate all, unload the
  affected (the normal exclusive lease, waiting out in-flight work, not a kill),
  swap the frozen config, reload the affected models still configured (trigger
  `reload` in `/router/loads`). A removed model stays unloaded and its queued
  requests fail as unknown; a new one loads on first request or `/models/load`.
- **`env` per engine** (added 2026-10-16): `[engines.<name>.env]`, string values,
  set on every process spawned for that engine, over the router's own
  environment. It is for settings with no command-line equivalent; the example
  that prompted it is a llama.cpp Vulkan regression, in builds newer than the one
  deployed, that needs an env var to hide the iGPU (what keeps `/opt` on the
  older build). The router's per-replica masks are applied after it and always
  win: `CUDA_VISIBLE_DEVICES` and `HIP_VISIBLE_DEVICES` (and
  `GGML_VK_VISIBLE_DEVICES` on an engine with `vulkan_devices`) in `env` are a
  `ConfigError` naming the key, not silently overridden. The `--list-devices`
  startup log runs with the engine's `env`, so it shows what the replicas see.
  A Strata engine's `env` reaches `serve/server.py` and through it the engine
  child; the Strata JSON's own `env` stays the engine's. `ROCR_VISIBLE_DEVICES`
  (today required from `/etc/environment` by `run.sh`) can move into the ROCm
  engine's `env`.

**Exit criteria**

- Reload is a rule in the Hypothesis machine, with the invariant: every live
  replica's command and mask match the current config.
- An `[openai]`-only edit reloads with no load event; an edit to one model's
  `[args]` unloads and reloads that model only; a bad file changes nothing.
- A contract test shows an engine `env` key reaching the replica's environment,
  the router's mask winning, and a mask key in `env` refused at load.

## P2.6a — The default reasoning effort is applied, not only advertised (decided 2026-10-16)

`[openai].reasoning_effort.default` was only reported in `/v1/models`. A request
that names no effort got the chat template's default, whatever the row said.
Now the router fills it in before forwarding. One mechanism serves both engines
and reads the config per request, so an `[openai]` edit applies on reload with
no unload.

- **Where:** the catch-all in `api.py`, before `add_request`, through
  `request_defaults.fill_reasoning_effort`. A rewritten body drops the client's
  `Content-Length` header, so httpx sizes the new one.
- **Chat Completions** (`/v1/chat/completions`, `/chat/completions`): the
  router sets `reasoning_effort` unless the request names any effort or thinking
  switch of its own: `reasoning_effort`, `reasoning`, or
  `chat_template_kwargs.enable_thinking` / `.reasoning_effort`. That is
  Strata's rule for its own shared default (`serve/server.py`), so the
  translate route's `enable_thinking: false` is left alone.
- **Responses** (`/v1/responses`, `/responses`): sets `reasoning.effort` unless
  the request's `reasoning` already has an `effort`. llama.cpp maps it to
  `reasoning_effort` (`server-chat.cpp`).
- **Not covered:** Anthropic `/v1/messages` (its `thinking` is a budget, not an
  effort level) and any body that isn't a JSON object. Those reach the engine
  untouched.
- **Rejected alternative:** llama-server's `--reasoning-effort` in the generated
  preset is engine-native and covers every endpoint, but Strata has no preset,
  and an `[openai]` edit would then change the spawn and unload the model on
  reload.
- **Not planned:** a session-level default (e.g. carried by a P2.7 lease). The
  OpenAI shape is per request; a client that wants an effort sends it.

## P2.7 — Model leases (placed 2026-10-16)

**Merged 2026-10-16** (`899182e`, branch `claude/p2-7-model-leases-a51dee`,
deleted). Reviewed with `/code-review high`: 9 findings, all fixed on the
branch (long-poll and in-flight renewal, a grant during its model's eviction,
stale lease loads, the sweeper's lost poke, an abandoned poll's renew,
read-only status views, the eviction and loading marks moved into
`SchedulerState`, one 409 builder). Trial merge: 490 passed, 2 skipped (tmpfs).
Not deployed. One full run during the build, with only the clock seam in,
had a single failure that was never identified; every run since was clean.

The contract is external-subagents' `docs/router-lease-api.md`
(`~/src/external-subagents`); its v0.1 is built and waits on this. A lease on M
keeps M resident (no eviction, no load that would evict it) for a renewable
TTL; leases on one model are shared; two leases conflict when loading one
would evict the other. Endpoints `POST/GET/DELETE /router/leases[/{id}]`,
`POST …/renew` (returns `wanted_by`), a long-poll `GET …/{id}?wait=`, implicit
renewal by an `X-Router-Lease` header, and per-model `inflight` / `slots` /
`queued` / `idle_s` / `leases` plus a top-level `lease_queue` on `/router`.

**Why here.** It is a scheduling-semantics change on top of P2's scheduler and
P2.5's typed config. It must interlock with P2.6's reload (below), and P4's
byte planner must take leases as an input rather than have them retrofitted.
P3-4 onward is advisory and does not touch it. If external-subagents is more
pressing than reload, P2.7 can go before P2.6; then P2.6 writes the revoke rule
from the start.

**The router's decisions** (the contract leaves them open):

- **Pinned set.** Live granted leases are a pinned set passed into
  `_plan_evictions`. A conflict means the plan would evict a pinned model, so
  there is one conflict rule, and P4's planner inherits it as an input.
- **Non-holder requests.** A request whose model's load would evict a leased
  model fails with 409 `model_leased` (OpenAI-shaped body, the contract's
  `conflicts` list) when the scheduler would plan that load. That is not at
  admission, since residency can change while the request queues. Failing it
  means it never becomes the queue head that holds everything else under
  `QUEUE_HEAD_GRACE = 0`. No `X-Router-On-Lease: wait` in v1; added if a
  client asks.
- **Force-load.** `QUEUE_FORCE_LOAD_TIMEOUT` never evicts a pinned model; the
  starving request gets the 409 instead.
- **Explicit operations.** `/models/load` of a conflicting model and
  `/models/unload` of a leased one answer 409. With `force: true` they revoke
  the conflicting leases (state `revoked`, seen by the holder's long-poll or
  renew).
- **P2.6 reload** of an affected leased model revokes its leases, like
  `force`: a config change is the operator's. Waiting instead could block a
  reload forever, since leases renew.
- **Grant with `load`** is `_submit(_load(m, "lease"))`, recorded in
  `/router/loads` with trigger `lease`.
- **Lease queue.** FIFO. A queued lease is granted once nothing granted
  conflicts with it. One that is neither polled nor renewed within its TTL is
  dropped. Expiry is a task of the owner group, so `stop()` ends it.
- **Clock seam.** The scheduler reads `time.time()` directly (about 12 call
  sites). Leases need an injectable clock, used by `tests/core/inproc.py`,
  before TTLs can be tested without sleeping.
- **`/router` additions** come from one per-model snapshot (`slots` from
  `facts.parallel`, or the Strata JSON's `parallel`). That snapshot also serves
  the open `GET /status` question below, so the two are built once. Leases are
  in memory only: after a restart, renew answers 404.
- **This box.** With one card and `MAX_MODELS_PER_GPU = 1`, a granted lease on
  any model makes every other model a 409 for every client, interactive ones
  included, until it is released or expires. That is the contract's intent;
  `wanted_by` and the TTL are what bound it.

**Decided (2026-10-16): the router stays TCP only.** The contract mentions a
Unix socket listener because fleetd's sandbox design assumed one. The
external-subagents MCP already proxies sandboxed agents through its own socket,
so fleetd is not expected to need one.

**Decided in the build (2026-10-16)**, where the contract and the decisions
above left a choice open:

- **A lease reserves its model's place.** `lease_conflicts` counts the pinned
  models as resident whether they are loaded or not, so a lease taken with
  `load: false`, or on a model that crashed, still keeps the room, and the
  rule does not depend on residency at the moment. A model already resident
  evicts nothing, so it never conflicts.
- **Who asks does not matter.** The pinned set is the same for every client;
  a holder's own request for another model that would evict its leased one is
  a 409 too. No exemption by `X-Router-Lease`.
- **"Nothing conflicts" for the queue** means no granted lease and no lease
  queued ahead of it (FIFO fairness, as in external-subagents' fake router). A
  lease on other GPUs passes a blocked one. A new acquire is judged the same
  way: a second lease on a granted model is queued (or 409) while a conflicting
  lease waits ahead of it.
- **Defaults and bounds.** `ttl_s` defaults to 120 (1 to 86400), `load` and
  `queue` to false, `wait` is capped at 120 s. With `load: false` on a model
  not loaded, `model_state` is `unloaded` (the contract lists `ready` and
  `loading` only).
- **Renewal.** A poll renews (granted and queued alike: it is a sign of
  life) as it starts, at least every half TTL while it is open, and as it
  returns; a poll whose client hangs up is cancelled and renews nothing more.
  A request carrying the header keeps its lease alive while it is in flight
  (a per-lease count `live()` respects, so a stream longer than the TTL does
  not outlive its lease) and restarts the TTL when its reply ends; the header
  is not forwarded to the replica. `idle_s` counts from the last
  request that carried the header (renewing is not using); `age_s` from the
  grant, or from the request while queued.
- **Ended leases** answer for 5 minutes: a renew or poll returns 200 with the
  terminal state (and `reason` when revoked) instead of renewing. DELETE ends
  a lease and forgets its id, so a second DELETE is a 404.
- **`force` revokes every lease on the models in the way**, queued ones
  included: otherwise the queue would grant them straight back into the place
  being forced.
- **`/router/stop` revokes every lease** before it kills the replicas (an
  operator's action, like `force`).
- **Reload.** The leases on `diff.affected` are revoked at the seam and again
  under the GPUs' lock (catching any granted while the reload waited). Until
  the reload ends the lease queue does not grant into the places of the models
  it brings back (`_reload_holds`; an acquire that conflicts only with those
  gets a 409 whose conflict reads `holder: "config reload"`), or a revoked
  lease's waiter would take the place the reload reloads into (the Hypothesis
  machine found this). A model a live lease still keeps from coming back is
  `ReloadResult.leased` (in the reply as `leased`), stays unloaded and causes
  no rollback. A `[router]` edit that makes two granted leases conflict (a
  lowered `MAX_MODELS_PER_GPU`) revokes the later one.
- **A revoke says what did it** (added 2026-10-16, after merge): beside the
  prose `reason`, a revoked lease carries `revoked_by` = `force` | `reload` |
  `stop` | `conflict`, so a holder can back off after an operator's force but
  take its lease straight back after a reload (external-subagents first keyed
  a 300 s back-off on `revoked` alone, which also delayed it after a reload).
  Not in the contract doc yet; that is external-subagents' file to update.
- **Evictions pass one gate.** `_clear_to_evict` runs synchronously before
  any eviction's kills (a load's, an unload's, a reload's). A lease granted
  on a model while its eviction is already under way reserves its place, and
  the model loads back on the holder's next request (or at once with `load`:
  a model in `state.evicting` is not ready). A grant's load re-checks under
  the GPUs' lease that a live granted lease still pins its model; one whose
  lease ended while it waited plans nothing and records no row.
- **Reads are read-only.** `GET /router`, the listing, a lease's view and
  every renewal read the leases on the clock; only acquire, release, revoke
  and the sweeper grant or mark.
- **Where the marks live.** The eviction and loading marks are
  `SchedulerState.evicting` and `.loading`, cleared with the rest of the
  state. Not on the replica: a loading model has no replica until it spawns,
  and a kill that fails would leave a mark on a replica nothing clears. Not on
  `ModelTimes`, which tracks residents only. A grant's pending load is a flag
  on its `Lease`. `_reload_holds` stays on the scheduler beside
  `_reload_lock`: it is the running reload's own state (set and cleared by
  `_reload`, in a `finally`), not a fact about a model or a replica.
- **`slots`** is `np` (or the Strata JSON's `parallel`) times `instances`,
  and null when the engine picks the count (`facts.auto_slots`). The router
  does not read `total_slots` from the replica's `/props`.
- **`/router.models`** lists the models that are loaded or have a live lease;
  `lease_queue` entries carry `position`, `queued_s` and `waiting_for` beside
  `holder`, `model` and `state`. The listing shows `"id": "redacted"`.
  `waiters` is the number of queued leases a lease holds back, and `wanted_by`
  lists only queued leases (not refused requests, which carry no holder).
- **Error shapes.** The catch-all's 409 is OpenAI's (`type:
  invalid_request_error`, `param: model`, `code: model_leased`) plus
  `conflicts`; `/models/load` and `/models/unload` keep their `{success:
  false, error}` shape and add `conflicts`. A load refused by a lease writes
  no `/router/loads` row.

**Exit criteria**

- The Hypothesis machine gains acquire / renew / release / expire / queue
  rules, and checks after every step: no leased model is evicted; no two
  granted leases conflict; an expired lease is not honored; a queued lease is
  granted once nothing conflicts with it.
- Contract tests: 200 / 202 / 409 grant shapes; the long-poll returns on a
  state change; header renewal; a non-holder's 409 with `conflicts`;
  `force` revokes; ids redacted in the listing.

## P2.8 — The router owns its endpoints and its UI (decided 2026-10-17)

Done on `amd-monitoring-param-tags`, deployed with P2.8-2 on 2026-10-17:

- **Route table** (`61c8043`). The catch-all forwarded any path to whichever
  replica was resident: an unknown path loaded its model before the engine's
  404, a request naming no model was answered by whatever model was resident,
  and llama-server's admin routes reached replicas the router owns. Now only
  `routes.INFERENCE` is served (POST, model required, the model's engine must
  serve the path), from the paths clients actually sent (router log, 05-16 Oct).
  Everything else is a 404 before the scheduler sees it. `GET /props?model=X` is
  built from files like `/v1/models` and never loads. `/health` is the router's.
- **Only the router reaches a replica** (`8cc8317`). llama.cpp replicas listened
  on `0.0.0.0` with no auth. Now every replica is on loopback and wants a key
  the scheduler draws at start (handed over in its environment, never on a
  command line). A client's `Authorization` and `id_slot` are not forwarded.
  `soak-exercise.py`'s `key` step checks this on the real binaries.
- **`/instance/{port}/` forwards reads and the UIs' chat only** (`e5424c3`).
  It carries the router's key, so other writes (the embedded UI's own model
  load/unload, slot actions, Strata's `/config` and `/settings`) are a 403.

Then three steps, in this order:

**P2.8-1 — A router-owned chat UI and dashboard; the router's `/metrics` and
`/status`.** `/chat` stops embedding the engines' web UIs. It talks to the
router's own API, so chat goes through the queue and the leases like any
client, and works the same on both engines. The engine-native read endpoints
the route table now 404s get router equivalents:

- **Per-replica live stats, read by the router.** A small adapter per engine
  turns what each one reports into one shape: llama.cpp's Prometheus `/metrics`
  (`--metrics` is on) plus `/slots?model=`; Strata's JSON `/metrics` (live
  phase, tok/s now and mean, prefill tok/s, queued, the recent-request table
  with VRAM expert hit rate, conversation cache) plus `/slots`. The router
  fetches with its key, off the queue and the GPU locks (reads, like the
  `/instance` polling today), and only from ready replicas, so it never loads.
- **`GET /status`**: the router-wide view the fleet asked for (see
  "Unplanned"; `model_snapshot()` was built for it): per GPU status, per model
  residency, in-flight, slots, queue, leases, plus the live stats of each ready
  replica. It replaces Strata's engine-native `/status`, which a client probed
  four times in the log.
- **`GET /metrics`**: Prometheus text for scrapers: the router's own counters
  (queue depth, swaps and load durations, lease counts, requests and tokens
  from the history) and the replicas' engine metrics relabeled with `model`.
- **The dashboard** gains a live panel per ready replica from the same stats:
  slot occupancy, tok/s, phase, queue, and the engine's extras (Strata's
  request table and expert hit rate, llama.cpp's KV usage and draft acceptance).
- **The chat UI**: any configured model, streamed through `/v1/chat/completions`,
  showing reasoning, tok/s and prompt/cached counts from the reply's `timings`,
  with a stop that ends the request (a dropped stream cancels it). Images for a
  model whose row lists image input. History stays in the browser.
- **Not carried over** from Strata's dashboard: its settings and config editing
  (the router owns the config) and its MCP panel.
- **Borrowed, not written from scratch** (decided 2026-10-17): the chat and the
  monitor start from Strata's `serve/web/app.js` (MIT, vanilla JS, no build step,
  so it fits this repo), keeping its notice, restyled to `/webui` and pointed at
  the router's API and stats. llama.cpp's UI was passed over: a Svelte/Vite
  build, and written against llama-server's own endpoints.

Exit: `/chat` and `/dash` make no `/instance` request; the stats adapters are
pinned against recorded llama.cpp and Strata replies; contract tests for
`/status` and `/metrics` with nothing loaded and with a replica up.

*P2.8-1 status (2026-10-17): built on `amd-monitoring-param-tags`'s side
branch, the default suite green, not merged, not deployed.*

- `src/engine_stats.py`: the two adapters, the Prometheus parse / relabel /
  merge / render, and `StatsReader` (over `Scheduler.client`, only
  `ready_replicas()`, a 1 s cache). Field names read from llama.cpp
  27c7a769d (`server-task.cpp` `to_metrics`, `server-context.cpp`
  `server_slot::to_json`) and Strata 0.1.41 (`serve/server.py`
  `Service.metrics`, `/slots`; `serve/prometheus.py`).
- Decisions made building it: the stats are cached for a second because
  llama.cpp's throughput gauges average over the window between two scrapes
  and every scrape starts a new one (so `/status`, `/metrics` and each open
  dashboard share one read). llama.cpp has no KV-usage metric at that commit,
  so "KV usage" is each slot's context fill (`n_prompt_tokens`, which the
  generated tokens join, over `n_ctx`). Prompt totals are net of the cache on
  both engines, the history's meaning. Strata's `/metrics` hardware block is
  dropped (the router's GPU monitor has it); its Prometheus families come from
  its own `?format=prometheus`, relabelled, not re-derived from the JSON.
- `GET /status` (`LLMRouter.status_report`) and `GET /metrics`
  (`metrics_text`: `llama_router_*`, counters from the loads and history
  tables, then the replicas' families labelled `model` and `port`).
- `/chat` is Strata's chat view (`src/chat/assets/`, `NOTICE.md` names the
  copy); `/dash` gains a `v-pre` card of per-replica panels from Strata's
  Monitor (`src/dash/assets/js/replicas.js`). Sampling kept, sending nothing
  the user did not set, so the model's defaults and the router's default
  effort apply.
- Fixtures: `tests/fixtures/engine_stats/`, written from each serializer
  (not live captures: production was down and a capture takes the GPU;
  Strata's Prometheus text is its own `render()` over the JSON fixture).
  Before P2.8-2 leans on them, re-record one reply per engine from the
  deployed replicas and diff.
- Not verified: the pages in a browser against real engines (checked only
  over the fakes: both panels, a stream, Stop cancelling upstream, the 409
  text, light and dark); image input (no fake model lists an image modality);
  the panels' layout with several replicas on a small screen.

**P2.8-2 — `/instance` retired.** Only the test tooling still uses it
(`soak-exercise.py` and the GPU harness read `/slots` through it). Move both to
the P2.8-1 stats, then delete `instance_proxy`, its injected shim and
`INSTANCE_WRITES`. Strata's own dashboard is no longer reachable through the
router (accepted: P2.8-1 carries over what it showed). Exit: no `/instance`
route; soak passes on the deployed code.

*P2.8-2 status: merged (`20eec36`) and deployed to `/opt` 2026-10-17; the
soak passed 31/31 on the deployed code.*

- `instance_proxy`, `_INSTANCE_SHIM`, `INSTANCE_WRITES` and
  `LLMRouter.replica_auth` (only the proxy used it) are gone; `/instance/...`
  is the catch-all's `unknown_url` 404 (`test_replica_key.py`), and the
  direct-to-replica 401 check stays.
- The GPU harness's `slots_snapshot` / `slot_count` / `SlotMonitor` read
  `GET /status`'s `replicas[].stats.slots.items` (`busy` per slot), by port.
  The stats are cached for a second, so the monitor's 0.1 s samples repeat:
  peak occupancy is unaffected for multi-second generations, and
  `busy_drop_after` (printed, not asserted) can read up to a second late.
- `soak-exercise.py`: `drop` reads the slots from `/status`, `unload` polls
  `/status` instead of `/instance/{port}/props` (a stats read, off the queue
  and the locks, so still the reader-starvation case), `key` no longer checks
  the proxy.
- Soak on this build (worktree code, `/opt`'s configs, its own history DB),
  2026-10-17: `soak-exercise.py --card card0 --llama Qwen3.8-27B --strata
  Qwen3.8-Flash-Next --log ... --stop` passed 31/31. The drop step saw the
  slot freed 1.03 s after the disconnect (through `/status`); the unload took
  0.3 s under 236 `/status` polls. Not yet on the deployed code (the exit's
  wording).
- GPU tier on the R9700, 2026-10-17: 6/6 in 8 min 56 s with `SlotMonitor`
  reading `/status` (peak busy 2 of 2, 2 of 2, 4 of 4; the dropped client's
  slot seen free 1.3 s after the drop). The 2026-10-08 weights are gone, so
  `tests/configs.toml` now names gpt-oss-20b UD-Q6_K_XL (model 0: cancel and
  concurrency) and Qwen3.6-35B-A3B UD-Q4_K_S (model 1). Speedups 1.36 / 1.36 /
  1.87 against bars of 1.35 / 1.35 / 1.55: the two-slot stages clear their bar
  by 0.01 on this model (gemma-4-26B-A4B measured 1.61), a model property and
  not the scheduler, but close enough that they may flake.
- Merged into `amd-monitoring-param-tags` (`20eec36`) and **deployed to
  `/opt` 2026-10-17** together with P2.8-1 and the route table / replica key
  commits (backup `~/backups/llama-server-router-opt-2026-10-17.tar.gz`), no
  new dependencies, the configs unchanged. Started under `run.sh | tee`:
  `/health`, `/status`, `/metrics`, `/chat` and `/dash` answer, `/instance/...`
  is a 404. Soak on the deployed code: `soak-exercise.py --card card0 --llama
  Qwen3.8-27B --strata Qwen3.8-Flash-Next --log router.log --stop` passed
  31/31 (drop: slot free 1.03 s after the disconnect; unload 0.3 s under 236
  `/status` polls; SIGTERM exit in 3.0 s, card back at 57 MiB). **P2.8-2's
  exit is met.**

**P2.8-3 — Router API keys, two scopes; the UI behind a proxy** (decided
2026-10-18; it goes in before autonomous non-Anthropic agents use the router
much). Named keys, several, so one client can be revoked without rotating the
others:

- **The keys file.** `[router] api_keys_file` in `router.toml` names it
  (relative to `router.toml`). Each entry is a name, a scope and the key's
  **SHA-256**, never the key. An agent running as the same user can read any
  file that user can, so a 0600 mode alone protects nothing from it. With
  hashes only, reading the file yields nothing usable. A file readable by group
  or other is still refused at load. A script prints a new key once and
  appends its hash. The file is re-read on `POST /router/reload` / SIGHUP; it
  is not restart-only. No `api_keys_file` means auth is off, which is today's
  behavior, so the deploy changes nothing until a file is configured.
- **Presented as** `Authorization: Bearer <key>` or `X-Api-Key: <key>`. A
  missing or unknown key gets a 401 in OpenAI's error shape. A `client` key on
  an admin route gets a 403. A pure-ASGI middleware does the check (like
  `LeaseHeaderRenewal`), so streaming and the disconnect watcher are untouched.
  The client's key is already never forwarded to a replica.
- **Two scopes.** `client`: inference (the route table), the model discovery
  routes (`/v1/models`, `/props`, `/api/*`), every read (`/status`, `/metrics`,
  `/router`, `/router/models`, `/router/gpu`, `/router/history`,
  `/router/loads`, ...), translate, and the lease API (which has no `force`).
  `admin`: `/router/reload`, `/router/start|stop|restart`,
  `/router/reset_history`, `/models/load` and `/models/unload` (force or not:
  a client that wants a model takes a lease with `load`). **Open:** `/health`,
  and the UI's static pages and assets (`/`, `/dash`, `/chat`, `/translate`,
  `/webui`, `/dash/assets`, `/chat/assets`), which carry no data. A test fails
  on any registered route missing from the classification, so a new route
  cannot ship open by accident.
- **The web UIs authenticate at a reverse proxy.** The router stays bound to
  localhost, and the proxy gives the LAN an HTTPS endpoint (TCP 443 on the same
  machine, given the bind capability). The UIs are API
  clients themselves: `/dash` polls `/status` and has the load/unload,
  start/stop and reset buttons, and `/chat` streams `/v1/chat/completions`.
  Proxied traffic and a local agent's both arrive from 127.0.0.1, so leaving
  the API open to the UI would leave it open to every agent too. Instead, the
  proxy authenticates the person and adds `Authorization: Bearer <ui key>` to
  everything it forwards. The UI key is `admin`, so the dashboard's buttons
  work over the LAN. The proxy's config therefore holds an admin key in
  plaintext and must be unreadable by the user the agents run as (for example
  root:caddy 0640). The proxy must not buffer SSE (Caddy `flush_interval -1`,
  nginx `proxy_buffering off`), and its read timeout must outlast a lease
  long-poll. The README gets a worked Caddy example. There is no login page and
  no session cookie in the router.
- **Identity.** The key's name is recorded with each history row (a migrated
  column, like `cache_n`), and with each load row an explicit load or a lease
  triggered. It is kept on each lease as `key`, beside the client's `holder`.
  The holder stays the client's string, which external-subagents' contract
  defines (`esa:<job>@<session>`); the lease id is still the bearer secret
  for renew and release.
- **Clients to move** (out of this repo, listed so the deploy can switch auth on):
  - external-subagents: its path-limited proxy (`src/proxy.ts`) is what the pi
    agents talk to, so it should hold a `client` key and inject it, keeping the
    key out of the agents' reach;
  - pi's `local-models.json` (`apiKey: "local"` today);
  - fleetd;
  - Prometheus, if it scrapes `/metrics`;
  - `soak-exercise.py`, the GPU harness and the benchmark scripts (in this
    repo: `ROUTER_API_KEY`).

Exit: with a keys file, every non-exempt route answers 401 without a key and
403 for a client key on an admin route; a reload adds and revokes a key
without a restart; history rows, load rows and leases carry the key name;
without a keys file, every existing test passes unchanged. On the box: the
proxy over HTTPS serves `/dash` and `/chat` with their buttons and a stream
working; soak passes with a key.

*P2.8-3 status (2026-10-18): built on `p2-8-3-api-keys` (cut from
`amd-monitoring-param-tags` at `8bf735b`), reviewed (`/code-review high`, the
fixes below), the default suite green (656). **Merged into
`amd-monitoring-param-tags` 2026-10-18 (`4a918ed`), the suite green on the
merged tree; not deployed.** The setup and the commands are in
`docs/keys-proxy-cheatsheet.md`.*

- `src/auth.py` (the middleware, the header parsing), `config.load_api_keys`
  and `LoadedConfig.api_keys`, `api.ROUTE_AUTH` and `route_auth`. No keys file
  means nothing changes: every existing test passes without one.
- The key name is recorded in history (`key_name`, migrated), in the load
  rows of explicit and lease-triggered loads (`key_name`), and on leases
  (`key`, shown in the lease views and the listing only when set).
- `scripts/router-key.py` (add, remove, list). `soak-exercise.py` takes
  `--api-key` / `ROUTER_API_KEY`, and its `key` step also checks the router's
  own 401. The GPU harness and the benchmarks send `ROUTER_API_KEY` when it is
  set. The harness counts a 401 from `/router` as up.
- Tests: `tests/contract/test_api_keys.py` and `tests/unit/test_route_auth.py`.
- Decided while building:
  - an unauthenticated request is refused before `LeaseHeaderRenewal`, so it
    cannot renew a lease;
  - FastAPI's own `/docs`, `/redoc` and `/openapi.json` are `client`;
  - a known path with the wrong method is classified as the catch-all that
    answers it, as Starlette routes it;
  - unloads record no key (they write no row).
- Review (`/code-review high`, 2026-10-18), and the fixes:
  - **CSRF:** the proxy adds an admin key to whatever a logged-in browser
    sends, so a page elsewhere could stop or reload the router with an
    `<img>` or a form (and on localhost with no keys, it already could).
    `auth.cross_site` now refuses a browser's cross-site request to any route
    that is not open, keys or no keys. The four side-effecting GETs (`/router/start`,
    `/stop`, `/restart`, `/reset_history`) are POST.
  - **A same-user agent could rewrite the keys file or `router.toml`** and
    SIGHUP a reload. Decided: the router runs as its own user, which owns the
    checkout and configs; the agents run as another (README, API keys).
    *Reverted 2026-10-18 (Andrew), after one night:* every deploy, config
    edit, start, soak and llama.cpp rebuild needed `sudo`, and the kernel
    hides page-cache residency from a process that can't write the file
    (`mincore` reports every page resident, `cachestat` refuses), so P3.5's
    rows read 100% cached. The router runs as the operator's user again; the agents are
    fenced off instead: external-subagents hides `/opt/*`, `/srv/*`, its own
    config and other sensitive paths from its sandbox children, and fleetd
    gets its own account. The API keys stay.
  - **WebSocket scopes are not checked:** documented in `auth.py` and
    CLAUDE.md, since the router serves none.
  - The rest (route matching repeated per request, `HistorySink` typed loosely,
    `router-key.py`'s path resolution and non-atomic `remove`, the
    Configuration section's sample) accepted as they are.
- Weighed after the review: the SameSite=Strict cookie design, a login page
  in the router instead of a key injected by the proxy. That design would give
  identity per person (whose key logged in) and keep admin keys out of the
  proxy config, and SameSite=Strict blocks CSRF by itself. But the LAN still
  needs the proxy for HTTPS, so the cookie design adds a login page, a session
  secret and session expiry to the router on top of it. The cross-site check
  closes CSRF for both designs. **Decided 2026-10-18 (Andrew): keep the key
  injected by the proxy.**
- Not done here (the deploy steps, in the cheatsheet's order):
  - ~~the router's own user (`llama-router`), owning `/opt`'s checkout,
    configs and `/opt/strata`, with `/opt/llama` root-owned~~ (deployed,
    then reverted the same night; above);
  - Caddy (not installed yet) on TCP 443, its local CA trusted on the LAN's
    devices, and `router.lan` resolving;
  - key support in external-subagents (its router client, and its proxy
    injecting the key for pi's agents) and fleetd. Turning auth on before
    that breaks them;
  - the soak with a key.
- Not verified anywhere yet: browser-based clients such as extensions being
  refused as cross-site. (The Caddy setup has run since 2026-10-18.)
- Consequences to keep in mind:
  - ~~deploys hand the branch over as a git bundle; a Claude session can't
    deploy, edit `/opt`'s configs or start the router without the sudo
    password~~ (gone with the revert). Deploys still pull code from a
    checkout agents can commit to, so each deploy is reviewed by a person;
  - `/srv/ai` (weights, Strata packs) stays as it is, readable by the
    router's user and fully the operator's (decided 2026-10-18, Andrew). The
    reasoning: agents can't read the router's configs to learn which files it
    loads, and model work outside the router happens only in dedicated
    sessions while it is stopped. Caveat: the files are out of sight, not
    hidden. `/srv/ai` is world-listable with directories named like the model
    ids, and `/proc/<pid>/cmdline` is world-readable, which for the Strata
    engine lists its pack and GGUF paths. (`GET /props?model=X` returned the
    full weights path to any client key; it now returns the file name only.
    A failed load's 502 still carries the worker's own error line, which may
    name a path.);
  - the operator's user is in the `lxd` group, root-equivalent should LXD ever be
    installed.

## P2.9 — Eviction cooldown and grace (decided 2026-10-18, refined 2026-10-19, before P4)

Two users alternating between two models that can't share a GPU swap on
every request: evict, reload, evict. `QUEUE_HEAD_GRACE` orders requests, but
nothing orders swaps. This rule works under today's count cap, so it ships
before P4, and P4's byte planner inherits it.

**Refined 2026-10-19 (Andrew).** The 2026-10-18 rule protected a model only
while it had demand, and only after it had been swapped out and back. Two
points were open: an agent between tool calls looks exactly like demand that
has dropped off, and "fewer swaps" is not what thrash costs. Both are settled
below: thrash is measured as wasted GPU time, a grace period carries every
resident's protection across short gaps in its demand, and a lease ending is
a signal that the client is done.

**Thrashing, defined by what it wastes.** The goal is to minimize wasted GPU
time, time the GPU spends on something other than useful serving while there
is demand. That also improves mean latency and model-weighted throughput
(per-model throughput, averaged over the models, so a busy model doesn't
hide a starved one). Waste `W` has four terms:

| Term | What it is | Where it is read |
|---|---|---|
| Load | Each swap's load cost, `total_s - wait_s` | `loads` rows (P3.5) |
| Kill | Each swap's eviction, `kill_s` | `unloads` rows, trigger `swap` |
| Lost cache | Prompt tokens re-processed because the evicted process took its prompt cache with it, priced at the model's prefill rate | The thrash test's client (it knows each conversation's previous turn) and each reply's `timings` |
| Held idle | Time a load waits on a protection while the protected model has nothing in flight | The router (the protection's end log line and a counter) |

The lost cache dominates. Measured from `/opt`'s history on 2026-10-19
(12.6k requests, a copy of the DB):

| model | cached prefix, median / p90 (tokens) | re-prefill at ~1000 tok/s | reload (P3.5) |
|---|---|---|---|
| Qwen3.8-Flash-Next | 76k / 153k | ~74 s / ~149 s (its own measured rate: 1027 tok/s) | 15.5 s |
| Qwen3.6-35B-A3B | 49k / 87k | ~50 s / ~87 s | 3.4 s |
| Qwen3.8-27B | 35k / 85k | ~35 s / ~85 s | 3.8 s |
| Qwen3-Coder-Next | 18k / 90k | ~20 s / ~90 s | 15.1 s |

(Only Flash-Next has enough timed rows for its own prefill rate; the others
assume ~1000 tok/s.) So evicting an agent in mid-run costs 20-150 s of GPU
time, not the 2-15 s a reload takes, and it costs it on the *first* swap,
not only when the model comes back. That is why the grace applies to every
resident, not only to one under a cooldown.

The gaps between requests to one model (from the end of the last request
in flight to the next arrival) are bimodal on all four models: about 89%
are under 5 s (tool calls, a client's back-to-back requests), about 95%
under 60 s, and the rest are long. A grace of a few seconds misses one gap
in ten; 60 s covers nineteen in twenty.

**The rule (Andrew, 2026-10-18; refined 2026-10-19).** A swap (an eviction
the planner makes for another model's load) may not evict a **protected**
model. Two things protect a resident, and one ending rule applies to both:

- **Grace (every resident).** A model is protected while it has demand
  (requests queued for it, or reading or generating on its replicas), and for
  `EVICTION_GRACE` seconds after its demand last went to zero. Its deadline is
  `EVICTION_COOLDOWN` seconds after the first load that needs its room started
  waiting.
- **Cooldown (a model swapped out and back).** A model the router evicted in
  a swap, and that is loaded again within `EVICTION_COOLDOWN` seconds of that
  eviction, is protected the same way, with its deadline `EVICTION_COOLDOWN`
  seconds after that reload became ready, whether or not anything waits yet.

A protection ends at the earliest of: no demand for `EVICTION_GRACE` seconds;
its deadline; its model's last lease ending with no demand outside that
lease (below); an override. `EVICTION_COOLDOWN` is therefore the bound on how
long any one load waits on one protection, and 0 turns P2.9 off entirely.
`EVICTION_GRACE = 0` gives the 2026-10-18 rule (protected only while it has
demand).

| Point | Decided |
|---|---|
| What starts a cooldown | Only a swap: an eviction the planner made for another model's load. Not `/models/unload`, a config reload, or a crash |
| The window | A reload counts as a cooldown only within `EVICTION_COOLDOWN` seconds of its eviction, so a model evicted long ago comes back with the grace only |
| Demand | Requests queued for the model, and requests in flight on it (prefill or generation). The grace counts from when the last one in flight ended, not from its dispatch |
| Grace | A fixed knob, `EVICTION_GRACE` seconds in `[router]` (2026-10-19, Andrew). Deriving it per model from what evicting would cost (a ski-rental rule) was considered and left to P4, which ranks by reuse value and cost anyway (Open questions) |
| Who gets the grace | Every resident, from its first swap (2026-10-19, Andrew): the lost cache makes the first eviction of an agent in mid-run as costly as any later one |
| Leases as a done signal | A lease ending (released or expired) on a model is the client saying it is done: the model's grace ends at once, unless demand outside that lease arrived within the grace. Outside the lease means a request that neither carried its `X-Router-Lease` header nor came from its API key (2026-10-19, Andrew). While a lease is granted the model is pinned (P2.7), which is stronger than a protection |
| Strength | **Its resources are held.** A load that would need a protected model's room waits until the protection ends; a load that fits beside it goes ahead. Under the count cap the room is the GPU's slot; under P4's byte budget (and P5's placement), it is the model's VRAM and RAM. When the planner has a choice, it evicts unprotected residents first (with `MAX_MODELS_PER_GPU` ≥ 2, or once models share a GPU by fit). Decided 2026-10-18 (Andrew), planning ahead for co-resident models |
| Arrival order | A protection wins over arrival order (`QUEUE_HEAD_GRACE = 0`): while one lasts, the protected model's requests, including ones that arrive during its grace, are served ahead of the waiting load's head, and the other model's requests wait. The deadline bounds the wait |
| Overrides | An explicit `/models/unload`, the dashboard's button included; an admin's `force` on `/models/load`; `QUEUE_FORCE_LOAD_TIMEOUT` as the last resort |
| Leases | A lease with `load` for a model whose load a protection blocks is **queued**, with the protection named as what it waits for. It is not refused: a protection isn't a lease |
| Clock | Deadlines do not extend with new requests. The grace does restart with each new demand, but never past the deadline |
| Visibility | `/status`'s model row carries `protected` (absent when not): `reason` (`grace` or `cooldown`), `until` (the deadline, null while nothing waits on a grace) and `idle_until` (when the grace lapses, null while it has demand). A request or a lease held back by one says so in `waiting_for`. The log has a line per protection started, ended (with why and its held-idle seconds) and overridden, and `/metrics` counts held-idle seconds |
| Defaults | `EVICTION_GRACE` 5 s and `EVICTION_COOLDOWN` 120 s, from the thrash test (2026-10-19, below): the grace measured, the cooldown a fairness choice to gather data under |

**Where it stands (2026-10-19).** Built on `p2-9-cooldown` (`f267c13`),
then given its defaults by the thrash test (`p2-9-defaults`, `5794a72`),
deployed to `/opt` and on by default: the stateful and contract exit criteria pass
(`ProtectionMachine` and the explicit sequences in
`tests/stateful/test_scheduler_invariants.py`, `tests/contract/test_protections.py`).
The done signal is pinned by explicit sequences rather than by the machine,
whose requests carry no lease. Choices the build made where this section was
silent: an explicit load without `force` waits for the protection, holding
nothing; a config reload's own loads override a protection (an operator's
act, like an unload); a cooldown nobody waited through ends at its own
deadline and the model is a plain resident from then; a deadline started by
a waiting load is dropped once no load wants that room, so a later waiter
starts a new one. The thrash test ran 2026-10-19 (below): defaults `EVICTION_GRACE`
5 s and `EVICTION_COOLDOWN` 120 s. Open: how to choose the cooldown.

**The thrash test (2026-10-19, on the box).** `scripts/thrash-test.py`,
Qwen3.8-27B (llama.cpp) and Qwen3.8-Flash-Next (Strata) on GPU 0 at
`MAX_MODELS_PER_GPU = 1`, no leases, 20 min per arm. Each user is a tool loop
(about 9k tokens to start, about 1.4k more per turn, restarted before 44k,
thinking off, 256-token replies) with gaps drawn from `/opt`'s history (capped
at 180 s); the draws and texts are seeded per user, so every arm replays the
same sequence. Pair runs (seconds; W is wasted GPU time, its share of wall time;
latency is per request, mean):

| arm | W | W % | load | kill | lost cache | held idle | swaps | latency A / B | model-weighted tok/s | longest |
|---|---|---|---|---|---|---|---|---|---|---|
| off | 927 | 75 | 328 | 16 | 584 | 0 | 34 | 32.0 / 56.9 | 2.3 | 93 |
| **g5c120** | **438** | **36** | 116 | 7 | 255 | 59 | 12 | 10.3 / 15.6 | 5.5 | 157 |
| g15c120 | 494 | 40 | 118 | 7 | 251 | 118 | 12 | 9.7 / 22.1 | 5.8 | 157 |
| g60c120 | 761 | 59 | 93 | 5 | 203 | 460 | 9 | 12.1 / 28.1 | 4.1 | 181 |
| g15c300 | 490 | 39 | 114 | 6 | 216 | 155 | 11 | 7.9 / 38.3 | 5.3 | 294 |
| g60c300 | 655 | 54 | 58 | 3 | 149 | 444 | 6 | 10.9 / 38.5 | 4.8 | 330 |

(`g5c120` is `EVICTION_GRACE` 5, `EVICTION_COOLDOWN` 120.) Control runs (user
B stops after 4 turns) at c120: W 56 / 57 / 109 s (5-9%) for g5 / g15 / g60,
of which held idle 10 / 20 / 65 s. Raw rows and summaries:
`~/archive/thrash-2026-10-19/`.

What it showed (Andrew and Claude, 2026-10-19):
- **The grace is the calibration.** It decides when a resident's turn on the
  GPU ends by itself: at a gap longer than the grace. The history's gaps are
  bimodal, so a gap past about 5 s is likely a long one, and holding past it
  is mostly held idle: g5 and g15 made the same 12 swaps, and g15 doubled the
  held idle. g0 is not viable: a protection would end the moment a reply
  finishes, and a waiting load would go ahead before the agent's next tool
  call. **`EVICTION_GRACE` = 5** is the default, a fixed value: the knee is a
  property of the clients (tool-call latency), not of the model, so it
  should be rechecked against the history if the clients change (agents that
  run 30 s test suites between turns).
- **The cooldown is fairness against waste.** It only caps a turn, and only
  when the resident agent never pauses past the grace; at g5 it bound 1 swap
  in 10. A higher cooldown means fewer forced swaps (less W) but a longer
  wait for the other model and a lower share of the GPU for it (Flash-Next
  2.47 -> 1.33 tok/s from g15c120 to g15c300); a lower one is fairer and
  wastes more. Its floor is a few *full* swap costs (load plus the lost
  cache, about 30 s per swap here, and growing with the context), not a few
  load times. **`EVICTION_COOLDOWN` = 120** is the default, chosen to gather
  data under, not measured as an optimum: the exit criterion's "lowest W that
  passes" cannot pick it, since it always prefers a longer cooldown.
- **The longest-wait bound needs restating.** g5c120's longest request (157 s)
  passed the bound as computed (155 s: cooldown + the longest swap load + the
  longest request with no swap) by 2 s, and g60c120's by 26 s. The bound
  leaves out the waiting request's own cold prefill after the swap (about
  50 s for a 40k-token conversation on the 27B). The bound is cooldown + the
  drain of what was in flight + one swap + the waiting request's own full
  prefill. `thrash-test.py` checks that bound per request; every arm of the
  grid is within it (g5c120: 157 s against 179 s; g60c120: 181 s against
  196 s).
- **Open (P4, or with data from `/opt`):** choosing the cooldown by a
  fairness criterion: model-weighted throughput normalized per model profile
  (so a fast small model and a slow large one compare fairly), or a
  wait-based rule, and a per-model cooldown scaled to what its swap costs
  (the full swap cost grows with the conversation; a 200k-token Coder-Next
  session costs minutes to re-prefill, which a fixed 120 s ignores). P4 may
  tune it automatically.

**Scope**
- `EVICTION_GRACE` is declared in `config.py`'s `[router]` settings
  (`NonNegativeFloat`, seconds) with the README, `examples/router.toml` and
  the converter, as `EVICTION_COOLDOWN` was.
- The state lives in `SchedulerState`, like `evicting` and `loading`: per
  model, the time of its last swap eviction, when its demand last went to
  zero (a new stamp at a request's end; `ModelTimes.last_used` is stamped
  at dispatch), and its protection (reason, deadline). All of it is on the
  injected clock (`FakeClock` in the tests).
- `_plan_evictions` orders candidates `(pinned, protected, queued, age)`. A
  plan that can fit the load only by evicting a protected model defers the
  load while the protection lasts, as with a GPU that is busy now, unless an
  override applies. The `QUEUE_FORCE_LOAD_TIMEOUT` path stays the last resort.
- `_loop`: the head hold (`holding`) yields to a protection, so the protected
  model's requests are chosen ahead of the blocked head. A protection whose
  grace or deadline lapses must wake the loop by itself: a timer at the
  earliest end, since nothing else may happen (the virtual-time tier's
  `Deadlock` catches a missing one).
- Leases: `lease_conflicts` is unchanged, since a protection is not a
  conflict. The lease queue's grant of a `load` waits on a protection like a
  request does. A lease ending runs the done-signal check: the key, or the
  `X-Router-Lease` header the middleware already counts, of each request in
  the grace says whether it was outside the lease.
- Read through `self.settings`, so a reload that changes either knob applies
  at once; a lowered value shortens protections already running.

**Exit criteria**
- Stateful (Hypothesis): a protected model is never evicted by a swap unless
  an override happened in the same step; no protection outlives its deadline
  or its grace; no load waits on one protection longer than
  `EVICTION_COOLDOWN` plus the drain of what was in flight; a model whose last
  lease ended with no demand outside it is not protected after that step; and
  the existing invariants hold.
- Contract: `/status` shows `protected` with its reason; a queued request's
  and a queued lease's `waiting_for` name the protection; an explicit unload
  and a forced load override it; a lease release ends the grace.
- On the box, the thrash test: two large models that can't share, at
  `MAX_MODELS_PER_GPU = 1`, no leases, two agentic users (each a tool loop
  whose conversation grows every turn, with gaps drawn from the history's
  distribution), plus a control run of one agentic user and one user who
  stops (to price the held-idle term). Report `W` by term and as a share of
  wall time, mean latency per user, model-weighted throughput, and the
  longest any request waited. Pass: with the protections on, `W` is lower
  than with them off, mean latency and model-weighted throughput are no
  worse, and no request waits longer than `EVICTION_COOLDOWN` plus one swap
  plus one request. The defaults are the pair with the lowest `W` that
  passes.

## P3 — Footprint, advisory only

Nothing in this phase changes a decision. Its whole job is to be wrong
visibly.

**Where it stands (2026-10-18).** Built and deployed, all advisory:
- P3-0, the fdinfo gate (passes on all three engines);
- P3-1, the process-tree ledger (`footprint/measure.py`);
- P3-2, the sampler (`footprint/sampler.py`, wired in `main.py`'s monitor loop
  every 5 s, a 2-hour window in memory; served by P3-6);
- P3-3, the GGUF reader;
- P3-4, the estimator;
- P3-5, the engine-reported terms (`footprint/engine_reported.py`, from the
  `engine` block `/status` already reads), Strata's sizing lines from its log
  (`footprint/strata_log.py`, the last start only) and the `llama-fit-params`
  parser (`footprint/fit_parse.py`), merged 2026-10-18, called by nothing
  until P3-6. Fixtures captured from `/opt` the same day
  (`tests/fixtures/README.md`): the deployed log has no `LOW` or `WARNING`
  start, so those two are written by hand from the engine's format strings.

- P3-6, the footprint served (`GET /router/footprint`, `/status`' footprint
  blocks, `llama_router_footprint_*`, the per-replica EWMA correction), merged
  2026-10-18 (`025b009`);
- P3-7, `scripts/fit-diff.py` (merged `446e760`; its hardware run on the
  deployed files done 2026-10-18, `f642772`);
- P3-8, the `/dash` replica popover's footprint (projected vs p95 measured
  VRAM, the correction, `unattributed` per card) and the docs.

P3-5 to P3-8 are deployed (`/opt` at `ffe8689`), and P3-7's hardware run is
done. Open: the exit checks. Several assumptions below moved with
P2.5 to P2.8, and each bullet now says what holds today.

**Scope**

- The calculable decomposition — dense weights, experts, MTP head, KV cache,
  batch/activation buffers, misc — with the KV term computed **per layer** from
  each model's attention pattern (full attention, sliding-window, or a
  fixed-size linear/recurrent state). The mix is per-architecture metadata read
  from the model; nothing may be hardcoded to one model's ratio. *Done (P3-4).*
- Per-tier measurement over the **process tree**, read from DRM fdinfo
  (`drm-memory-vram`, deduplicated by `(drm-pdev, drm-client-id)`): the ledger
  decided in `scheduler-budgets.md`. A Strata replica holds its VRAM in its
  engine child (`SignalMode.SESSION_GROUP`, `procs.py`); a llama.cpp replica
  holds it in the worker, a grandchild. Device-wide used minus the sum of trees
  is reported as `unattributed` (~147 MiB per HIP process that fdinfo does not
  see). Anonymous RAM is `smaps_rollup`'s `Anonymous + Swap`; mapped is
  `Rss - Anonymous`, tracked separately, with fault-rate deltas. *Done (P3-0 to
  P3-2).* NVML process lists as the NVIDIA fallback are **not built**: this box
  has no NVIDIA card, so they wait for one.
- **Serve the footprint** (P3-6): projected vs measured per model and tier, the
  correction factor (EWMA of measured / estimated), `unattributed` and device
  used/total. `/status` and `/metrics` now exist and are what the dashboard,
  the fleet and scrapers read. P3-6 therefore either adds a `footprint` block
  to `/status`'s model rows plus `llama_router_footprint_*` gauges, or serves
  `GET /router/footprint` that they link to; the card decides. Neither may
  cache an estimate across a reload. The sampler's window is keyed by model id
  and survives a reload, so samples taken under an old `[args]` must be dropped
  or marked when the model's spawn shape changes (`ConfigDiff.affected`).
- Rolling window, p95, and a margin — not a one-shot post-load delta.
- Diff the estimator against llama.cpp's own fit oracle, `llama-fit-params`
  run standalone. Its projection lines are `common_params_fit_impl: projected
  to use N MiB ...` (`tests/fixtures/fit/`). The supervisor's own fit pass
  never runs here: every deployed llama.cpp model sets `ngl = 99`, so each
  worker logs `failed to fit params ... abort`, and router.log has 29 of those
  lines. The fixtures predate the deployed presets: the 27B (IQ3_S-mtp) and
  35B-A3B (Nail) files are gone and gpt-oss-20b has none, so P3-7 needs fresh
  fits.
- **Strata's engine-reported terms come over HTTP now, not from its log.** In
  Strata 0.1.41 (deployed) serve parses every `INFO k=v` line the engine prints
  into `engine.info`, and serves it in `GET /metrics`'s `engine` block
  (`serve/server.py:667`, `:3098`): `expert_slots`, `expert_cache_mib`,
  `vram_free_mib`, `arena_mib`, `context`, ... The router already fetches that
  block for every ready Strata replica, and `/status` shows it as
  `replicas[].stats.extras.engine` (`engine_stats.strata_stats`). Only the
  sizing breakdown is log-only: the `expert cache auto: ... -> N slots` line
  and the `expert cache N slots, X GiB of VRAM` line after it. Both are engine
  stderr, prefixed `strata generate: `, in the JSON's `log` file
  (`StrataRef.log`, read by the loader, used nowhere yet). That file is
  appended across starts, so a parser starts after the last `[strata] <ts>
  engine started:` marker. The Strata checkout is at 0.1.45, where the INFO
  line begins `INFO logit_bias=1 context=...`, so parse key=value pairs, never
  positions.

**Exit criteria**

- ~~Strata models report nonzero VRAM~~: **met** at P3-0's hardware step
  (32033 MiB in the engine, within 0.5% of sysfs).
- Projected within tolerance of measured for the llama.cpp models, over a load
  count per model rather than a week (see "Rollout from P2").
- **KV per architecture, against the fit oracle**, for a 3:1 hybrid (the 27B or
  35B-A3B, where the uniform `n_layer x n_kv_head` formula would be ~4x off)
  and the sliding-window gpt-oss-20b. *Changed 2026-10-18:* the original pair
  was "a dense model and a hybrid", but no deployed model has dense attention
  (the 27B is a hybrid too), and fdinfo measures a client's total, not its KV.
  llama.cpp prints no KV buffer sizes at default verbosity either (none in
  router.log). So the per-term check is the fresh fits (P3-7) and the
  total-VRAM check is fdinfo. A dense model's KV stays pinned by the
  hand-computed unit cases.
- The n-gram table shows up as mapped, not as anonymous RAM. Read it beside
  `arena_mib`: Flash-Next runs `--resident-experts`, so ~25 GiB of experts the
  GPU does not hold sit in anonymous RAM next to the table.
- For a Strata model with the expert tier on, the projected expert term matches
  the engine's `expert_cache_mib` (from `/metrics`'s `engine` block) within
  tolerance. Or the gap is explained by what else was on the card when it
  started, which confirms the residual rule rather than excusing the estimator.
- The sizing line parses into the estimator's units, knowing what each figure
  means. "N MiB reserved" is only `--vram-reserve-mib`; the engine's actual
  reserve adds `prefill_mib` and the first pipe buffer. "-> N slots" counts
  max-size blobs; with a native pack and a profile the cache is re-sized per
  pair, and the real figure is the next line (`expert cache 13215 slots,
  25.09 GiB of VRAM` against 10117 on the auto line).

### P3-0 fdinfo probe (gate): dev box results (2026-10-10)

Probe: `scripts/fdinfo-probe.py`, unit-pinned by `tests/unit/test_fdinfo_probe.py`.
Run on the dev box (kernel 7.0.0-38-generic, amdgpu, uid 1000) against the
live router (pid 554339) while its only loaded model was Qwen3.8-Flash-Next
on Strata — the session's own model. The 27B (llama.cpp **Vulkan**, the
global `llama-server-executable`) and Coder-Next (llama.cpp **ROCm**, its
per-model `llama-server-executable` = `build-rocm/bin/llama-server` in
`configs/config.json`) runs are a hardware step: loading them would evict
the session. The ROCm run decides the gate for Coder-Next **independently**
of the Vulkan one: ROCm allocates through `/dev/kfd`, and whether those
buffers show in the render node's `drm-memory-vram` is exactly the open
question the gate exists for, so a Vulkan pass says nothing about it.

| tree (Strata, Qwen3.8-Flash-Next) | card | tree sum, deduped by (pdev, client id) | sysfs `mem_info_vram_used` | within 5%? |
|---|---|---|---|---|
| pid 555961 → engine 555963 | card1 dGPU `0000:03:00.0` | 32194.4 MiB (client 447) | 32398.4 MiB, scan delta 0.0 MiB (3 samples) | **yes** (diff 0.6%; unattributed 204.1 MiB) |
| same tree | card2 iGPU `0000:7b:00.0` | 0.0 MiB — 32 KiB (client 448) | 1627.9 MiB | no — the card's VRAM users are desktop clients (gnome-shell 1.16 GiB, browsers); the replica's 32 KiB is reported and small |

- The whole 31.4 GiB sits in the tree's **grandchild** (engine 555963, child
  of the serve wrapper 555961): a parent-only scan reads 0, a tree scan
  reads the model. fdinfo sees the Vulkan/RADV client — this box has no
  NVIDIA driver (`/proc/driver/nvidia` absent), so the NVML fallback had
  nothing to cross-check here.
- The 204 MiB `unattributed` on card1 belongs to no process: scanning every
  pid's fdinfo (`grep drm-pdev /proc/*/fdinfo/*`) shows the only other
  card1 clients are ptyxis, Xwayland, resources and gnome-text-edit at
  0–12 KiB each — the floor is display scanout (4 DP outputs). The ledger's
  `unattributed` row makes it visible rather than absorbing it.
- Baseline-insensitive: for any idle floor F in [0, 204 MiB] (the
  unattributed reading bounds it), tree vs (used − F) stays within 0.7%.
  A hardware step records the true idle floor as `--baseline-mib`.
- `--dump DIR` fixtures replay: probing `--proc-root DIR` reproduces the
  same tree sums from the copied `stat`/`smaps_rollup`/fdinfo files, so
  P3-1 starts with a real engine's proc tree (tmpfs `/tmp` on this box —
  move fixtures into the checkout before committing them).

Hardware step per engine (Andrew/Claude), with 27B and Coder-Next loaded:

    scripts/fdinfo-probe.py <router-pid>                    # tree sums vs sysfs
    scripts/fdinfo-probe.py <router-pid> --dump <fixture-dir>
    scripts/fdinfo-probe.py <router-pid> --baseline-mib <idle floor>

**Hardware step, done 2026-10-10 (Claude): the gate passes on all three
engines.** The deployed router (`/opt`, `510a1f6`) loaded each model in turn
on the dGPU, and the probe ran with the measured idle floor (router stopped,
nothing loaded: card1 `mem_info_vram_used` = 57 MiB) as `--baseline-mib 57`:

| engine (model) | fdinfo tree, deduped | sysfs used − 57 MiB | diff | unattributed |
|---|---|---|---|---|
| llama.cpp Vulkan (Qwen3.8-27B) | 30526.1 MiB, all in the worker (grandchild) | 30526.5 MiB | 0.0% | 57.4 MiB |
| llama.cpp ROCm (Qwen3-Coder-Next) | 31729.3 MiB, all in the worker | 31876.4 MiB | 0.5% | 204.1 MiB |
| Strata HIP (Qwen3.8-Flash-Next) | 32033.1 MiB, all in the engine | 32180.2 MiB | 0.5% | 204.1 MiB |

- **ROCm allocations do show in the render node's fdinfo**, so P3-1 and P3-2
  go ahead as written. The open question was whether `/dev/kfd` buffers
  would be invisible there; they are not.
- **Correction to the 204 MiB reading above:** it is not display scanout.
  The idle floor is 57 MiB, and the Vulkan engine leaves exactly that
  unattributed. Both HIP engines (llama.cpp ROCm and Strata) leave 204 MiB,
  i.e. **~147 MiB per ROCm process that fdinfo does not report** (runtime/KFD
  allocations, presumably). P3-2's `unattributed` will show it whenever a HIP
  engine is resident; it is inside the 5% gate.
- The Vulkan worker shows 4 duplicate `(pdev, client id)` sightings (one
  client seen through several fds), which the dedup drops.
- Fixtures, committed: `tests/fixtures/proc/{llama-vulkan,llama-rocm,strata}/`
  (each replays as `--proc-root` to the same sums, router pid 738128) with
  the probe's report beside each; `tests/fixtures/fit/` holds
  `llama-fit-params` for each llama.cpp model on the empty card (see its
  README for what the fit leaves out: `mmproj` and the MTP draft model, so
  27B's projected 25571 MiB undercounts its measured 30526 MiB).

### P3-4 estimator: build results (2026-10-16)

`src/footprint/estimate.py`, `estimate(model_id, config) -> Estimate`, pinned by
`tests/unit/test_footprint_estimate.py`. A pure function over the loaded config
and the files; no endpoint (P3-6) and no decision reads it. One `Term` per row
of `scheduler-budgets.md`'s table per tier (`vram`, `host` = anon, `mapped`),
each with its rule (numbers filled in), source and inputs; `mib` is `None` for a
term not estimated here, and `Estimate.total(tier)` / `unknown(tier)` keep the two
apart. The names P3-6 and P3-7 key on: `dense_weights`, `experts`, `mtp`,
`mmproj`, `kv_full`, `kv_swa`, `kv_recurrent`, `kv_draft`, `compute`, `misc`,
`ngram_table`; a llama.cpp estimate always carries the same 14 `(name, tier)`
pairs, zeros included, a Strata one its 9.

Against the fit oracle (`tests/fixtures/fit/`), from sparse GGUFs carrying each
model's real layer pattern and tensor bytes (`tests/core/gguf_sparse.py`: the
header declares real-sized tensors over a hole, so the 11 GiB 27B takes a few
KiB; the 35B-A3B's and Coder-Next's bytes read off the files on this box, the
27B's, an IQ3_S-mtp no longer on disk, from Andrew's reconciliation). Tolerance
1 MiB on weights and KV (the fit prints integer MiB):

| model | device weights est / fit | host weights est / fit | KV est (full + recurrent) / fit | compute est / fit |
|---|---|---|---|---|
| Qwen3.8-27B (3:1 hybrid, dense FFN) | 10827.4 / 10827 | 388.4 / 388 | 13734.4 (13285.5 + 448.9) / 13734 | 970 / 1010 (−4%) |
| Qwen3.6-35B-A3B (MoE, 3:1) | 19399.3 / 19399 | 515.3 / 515 | 4340.2 (4151.7 + 188.4) / 4340 | 1940 / 2753 (−30%) |
| Qwen3-Coder-Next (MoE, 3:1, `n-cpu-moe` 26) | 17816.0 / 17816 | 18827.3 / 18827 | 9366.8 (9216.0 + 150.8) / 9366 | 2374 / 2808 (−15%) |

The uniform `n_layer × n_kv_head` formula would put the 27B's KV at 53972 MiB,
3.9× the fit; the per-layer rule lands within 0.4 MiB. A dense transformer
(every block full attention, per-layer `n_head_kv`) and sliding-window layers
(bool or int pattern, unified or not, `swa-full`) are pinned with hand-computed
cases.

Decisions beyond the card:
- **The preset keys the estimator reads are typed** (`config.PRESET_KEYS`):
  `b`, `ub`, `n-cpu-moe`, `cpu-moe`, `ctkd`/`ctvd`, `spec-type`, `md`,
  `mmproj-offload`/`no-mmproj-offload`, `swa-full`, `lm`/`load-mode`, by every
  spelling llama.cpp accepts; the integers and bools are now checked at load,
  and two spellings of one of them in a section are refused. `ngl` stays
  untyped (llama.cpp takes `auto`/`all`): full offload is assumed, which every
  deployed preset sets.
- **Cells follow llama.cpp, not just `c`**: `n_ctx = pad256(c)`, and without
  `kv-unified` `np` streams of `pad256(n_ctx / np)` (`src/llama-context.cpp:377-392`);
  `c` unset is `np × kv-unified-per-slot` when that is set (llama-server sizes
  the pool from it only then, `tools/server/server.cpp:176-185`), else the
  training context; `np` auto is 4 unified slots. A sliding-window layer's
  stream is `pad256(min(stream, n_swa × (np if unified else 1) + n_ubatch))`
  (`src/llama-kv-cache-iswa.cpp:73`). A window with no pattern in the file
  takes llama.cpp's per-arch default (`SWA_ARCH_PATTERN`, the `n` of
  `load_swa_pattern(ml, n)` in `src/models/<arch>.cpp`): `/opt`'s gpt-oss-20b
  writes a 128 window and no pattern, and counting all 24 layers as full gave
  it 16320 MiB of KV where alternating gives 8303. An arch outside the table
  counts as full attention, an overestimate the estimate notes.
- **MTP and drafts**: the MTP blocks are 0 unless `spec-type` names
  `draft-mtp`; then their weights and one context's KV at `ctkd`/`ctvd` over the
  main context's cells (`common_base_params_to_speculative` copies `n_ctx`, `np`,
  `kv-unified`). A separate draft model (`md`) is read too, its `token_embd` on
  the host (the host-tier `mtp` term).
- **Host weights are `mapped` under `load-mode` auto/mmap** (llama.cpp's
  default), `host` (anon) under none/mlock/dio: Coder-Next's `lm = none` puts its
  18.8 GiB of CPU experts in anon RAM, which is the number P3-2 gates on.
- **Compute is one crude rule, stated**: the f32 logits of one ubatch,
  `n_ubatch × n_vocab × 4`. Its error (above) is P3-7's to show; nothing cheaper
  reproduced all three. The host compute buffer and `misc` are `None`.
- **Strata**: dense weights (all but the n-gram table, `token_embd` included,
  noted), the n-gram table `mapped`, KV at `--kv`'s bytes (int8 1 + 2/64, an fp16
  scale per 64 values, Strata's 1,056 B per cell for 2 × 512 values, `generate.cpp:668-673`)
  × `--max-context` × `parallel`, the recurrent state by llama.cpp's rule
  (assumed, noted), compute = the reserve (`--vram-reserve-mib`, default 700:
  what `--expert-cache auto` leaves for graphs, scratch and the head). The VRAM
  expert term and the draft head are engine-reported (`mib` None, source
  `engine (P3-5)`); the auto cache is whatever is free once the fixed terms are
  in, less the reserve, the prompt path's buffers and the draft head
  (`generate.cpp:4337-4347`), which `Estimate.expert_residual_mib(free)` gives
  for P3-6. Whether compressed attention and the indexer shrink the KV is
  noted, not guessed. With `--resident-experts` the experts the cache does not
  hold are copied into RAM (`host`, unknown until P3-5), else the table is
  `mapped`.

Facts checked against the answer key: its KV rule, cache-type bytes, the
weights reconciliation and its compute figures all reproduce. Two refinements,
no error: the per-stream padding under `np` > 1 (the key's "padding `n_ctx` to
256" is that, per stream), and the 35B-A3B on disk now (unsloth
`Qwen3.6-35B-A3B-UD-Q4_K_S.gguf`) has exactly the key's tensor bytes, so it is
the fit's Nail file's twin. The key's "the 27B's measured 30526 MiB vs the
fit's 25571 is mostly [the MTP and mmproj] plus the draft's KV" is only partly
borne out by these rules: MTP 332 + draft KV 830 MiB, plus an F16 mmproj of
~0.9 GiB, is ~2.0 of the 4.9 GiB gap; the rest would be the draft context's and
the vision encoder's compute buffers and misc, which nothing here derives. The
deployed presets have moved since the fits (27B now Q5_K_M at `c` 100000 /
`np` 2 with `ngram-mod,draft-mtp` and its mmproj on the host; 35B-A3B at
`c` 250000 / `np` 5), so P3-7 needs fresh fits. The
table above is the fixtures' models and argv only (the 27B row is the
benchmark-era IQ3_S-mtp, no longer on disk). On the current files and `/opt`'s
presets, with **no oracle** to check them against, the estimator projects VRAM
(known terms, `misc` excluded): Qwen3.8-27B Q5_K_M 23920 MiB (mmproj 885 on
the host), Qwen3.6-35B-A3B 25219, Qwen3-Coder-Next 29557 (18827 anon on the
host), gpt-oss-20b 20758, and Flash-Next 5762 of fixed terms plus its
engine-reported expert cache.

Built with the local models: Qwen3.8-27B (Q5_K_M) implemented both halves
against the committed tests (llama.cpp: 21 of 35 passing, three one-line
fixes on review; Strata: all passing but one, where it correctly named a bug
in the committed `expert_residual_mib`, which subtracted the reserve twice).
Flash-Next's two research jobs (llama.cpp and Strata sources) returned nothing
and the facts above were read by Claude.

**Open (2026-11-15 18:50 -06:00): the estimator does not know `moe-cache-mib`.**
llama.cpp 1719dbb0e (installed to `/opt/llama` 2026-11-15) adds
`--moe-cache-mib N`: a device-side cache of the hot host experts, N MiB on
the GPU (split like the layers across several GPUs), plus
`--moe-cache-cpu-share F` (no memory effect). The `/opt` Kolibri-1 preset now
uses `n-cpu-moe = 24` with `moe-cache-mib = 3072`. `estimate.py` sizes the
experts from `n-cpu-moe`/`cpu-moe` only, and the key passes through `[args]`
untyped, so for Kolibri it puts 4 more blocks of experts on the host (correct)
and nothing for the cache: VRAM is **undercounted by ~3072 MiB**. Measured on
`/opt`: 31154 MiB used at load, 31376 after a 98K prompt (c 131072, np 1). This
does no harm while `MAX_MODELS_PER_GPU = 1`, but it would let a co-resident
placement overcommit. Fix: type `moe-cache-mib` in `config.PRESET_KEYS` and add a
`moe_cache` VRAM term (N MiB, split by `tensor-split` across the model's GPUs).
That changes the fixed 14 `(name, tier)` pairs P3-6/P3-7 key on, so also update
the term list and its tests. Source: `docs/moe-cache.md` in llama.cpp; bench in
llama.cpp's `regress-2026-11-15/OPTIONS.md`.

## P3.5 — Reload cost, measured

Eviction optimizes reload cost, and it cannot be calibrated before it is
recorded.

**Where it stands (2026-10-18).** The recorders are built and deployed
(P3.5-1 page-cache residency, P3.5-2 the `loads` table, `/opt` since
2026-10-10). Every load since then is a row: trigger (`request`, `explicit`,
`reload_after_crash`, `reload`, `lease`), outcome, `evicted`, `spawn_s`,
`load_s`, `total_s`, and the model files' page-cache residency read at decision
time. `GET /router/loads` serves them, and `/metrics` counts them. What `/opt`'s
table shows so far (successful loads):

| model | engine | total_s | page-cache residency at decision |
|---|---|---|---|
| Qwen3.8-Flash-Next | Strata | 15.2-27.7 (~19 avg) | ≤ 0.04: not a signal (the engine does not leave its weights in the page cache) |
| Qwen3-Coder-Next | llama.cpp ROCm, `lm = none` | 12.3-36.3 (~18 avg) | 0.0 on all 14 loads |
| Qwen3.8-27B | llama.cpp Vulkan | 4.1-10.3 | 0-1.0 |
| Qwen3.6-35B-A3B | llama.cpp Vulkan | 7.1-12.3 (~9 avg) | 0-0.34 |

**The cost table (measured 2026-10-18, `scripts/benchmark-load-cost.py
--cycles 3`, `/opt` at `b58cd47`).** Each load followed an explicit unload,
so nothing was evicted and every `wait_s` was 0; cost is `total_s - wait_s`.
Raw rows: `/opt/llama-server-router/outputs/benchmark-load-cost-20261019T043814Z.json`.

| model | engine, offload | files | warm s | cold s | cold/warm | `kill_s` |
|---|---|---|---|---|---|---|
| Qwen3.6-35B-A3B | Vulkan, `ngl = 99`, all in VRAM, mmap | 19.9 GiB | 3.36 (3.34-3.47) | 5.67 (5.66-5.78) | 1.69x | 0.14-0.59 |
| Qwen3.8-27B | Vulkan, `ngl = 99`, all in VRAM, mmap | 20.4 GiB | 3.81 (3.66-4.04) | 6.43 (5.75-6.52) | 1.69x | 0.11-0.63 |
| gpt-oss-20b | Vulkan, `ngl = 99`, all in VRAM, mmap | 11.2 GiB | 2.08 (2.07-2.08) | 3.00 (3.00-3.00) | 1.44x | 0.13-0.42 |
| Qwen3-Coder-Next | ROCm, `n-cpu-moe = 26` (experts of 26 blocks on the host), `lm = none` | 35.8 GiB | 15.1 (9.98-17.59) | - | - | 1.13-1.22 |
| Qwen3.8-Flash-Next | Strata, `--resident-experts` (the experts in host RAM) | 127 GiB | 15.5 (15.27-15.80) | - | - | 0.64-1.01 |

What it says:
- **For a model that fits in VRAM, the page cache is a real but secondary
  signal.** A cold reload adds 0.9-2.6 s (0.08-0.13 s per GiB of files on
  this NVMe), 1.4-1.7x the warm cost, not the order of magnitude the exit
  criterion expected. The spreads are tight (within 0.4 s), so the table
  reproduces.
- **The large costs go with the offload setup, not obviously the engine.**
  The two ~15 s models are the two much larger than the card's 32 GiB, and
  both stage a large host-side expert tier at load (Coder-Next reads its CPU
  experts into anonymous RAM under `lm = none`; Strata loads its resident
  experts). The three fast models put everything in VRAM. Engine and offload
  move together across these five models, so the table cannot separate
  them. To separate them: a VRAM-fitting model on the ROCm engine, or
  Coder-Next with `lm = mmap` (warm and cold).
- **Coder-Next's warm cost is noisy** (17.6, 15.1, 10.0 s) and fell as its
  files' residency rose (0.01, 0.10, 0.13): a read-in load seems to gain from
  cached pages too. Three cycles are too few; run more before P4 ranks on it.
- `spawn_s` is 0.11 s (0.21 s on ROCm), down from the 1.01 s the 1.0 s health
  poll forced. Kills take 0.1-0.6 s on Vulkan and about 1 s for the two big
  models.
- The loads rows written while the router ran as `llama-router` (2026-10-18,
  evening) read every file as fully cached: the kernel hides residency from
  a process that can't write the file. Their residency columns are wrong;
  their times are fine.

**Scope**

- Time every load, per engine, **warm** and **cold**. Recorded, with the gaps
  below fixed before the table is trusted.
- Record page-cache residency for each model file at decision time. Done, as
  one total per load.
- Gaps found 2026-10-18, the first four fixed the same day (branch
  `p35-cost-gaps`):
  - ~~`total_s` includes the lease wait, the residency read and the
    evictions~~: a loads row now has `wait_s` (decision to the GPUs' lease
    held; all of `total_s` for a load that never got it) and `evict_s` (the
    evictions' kills, null when none). A load's cost is `total_s - wait_s`;
    `/metrics` adds `load_wait_seconds_total` and `load_evict_seconds_total`.
  - ~~Unloads are not timed~~: an `unloads` table (`GET /router/unloads`), one
    row per model the scheduler kills, trigger `swap` (with `evicted_for`),
    `unload` or `reload`, with `kill_s` (first SIGTERM to the last exit) and
    the lease wait; `unloads_total` / `unload_seconds_total` in `/metrics`. A
    stop's kills and crashes are not rows.
  - ~~`pagecache._strata_model_files` misses a split `--native` GGUF's later
    shards~~: expanded as the llama.cpp path does, so Flash-Next's total counts
    its 36 GiB second shard.
  - ~~`spawn_s` and `load_s` are quantized to 1.0 s polls~~:
    `HEALTH_CHECK_INTERVAL` and `LOAD_POLL_INTERVAL` default to 0.1 s (and
    `examples/router.toml` says so). A deployed `router.toml` that sets them
    to 1.0 keeps the old quantization until it is edited.
  - Collection: `scripts/benchmark-load-cost.py` (2026-10-18), not
    `benchmark-prompt-cache.py`, whose reloads are only its own reset. Warm
    and cold unload/load cycles per model through the admin routes (a 409
    while a lease pins a model in the way; it needs an admin key), cold by
    `POSIX_FADV_DONTNEED` on `model_files` (`pagecache.drop_cache`) for the
    mmap'd llama.cpp models only, and the table built from the router's own
    rows with `wait_s` taken out. Run on the box 2026-10-18 (the table
    above).

**Exit criteria**

- A reproducible cost table per engine, from the `loads` rows with the queue
  wait taken out. *Changed 2026-10-18:* the original check, "consistent with
  the measured ~35 s Strata restart and the slower llama.cpp 80B load", is not
  borne out. Strata reloads in 15-28 s, and Coder-Next is as fast on average.
- ~~For llama.cpp models loaded through mmap, warm and cold reload of the
  same model differ by an order of magnitude, or the page-cache signal is
  wrong.~~ *Changed 2026-10-18:* measured, they differ by 1.4-1.7x for
  models that fit in VRAM, and the signal is right (warm rows read 1.0, cold
  0.0). Restated: for an mmap'd llama.cpp model, the cold cost is the warm
  cost plus a per-GiB read term, measured per box (0.08-0.13 s/GiB here), so
  P4 uses residency as a tie-breaker scaled by that term, never as the main
  rank. For Strata and for `lm = none` models, residency is not a cost
  signal, and the table says so instead of ranking on it.
- Open before P4 trusts the table: separate offload from engine (above),
  and enough Coder-Next cycles to tell its noise from its residency.

## P4 — Budget eviction replaces the count cap

**Scope**

- `_plan_evictions(model_id, loaded, pinned)` (`scheduler.py`) takes bytes, not
  counts. Today it sorts by `(m in pinned, m in queued, age)` and counts
  overflow against `MAX_MODELS_PER_GPU`.
- P2.7's pinned set stays a hard input: a plan that needs to evict a pinned
  model is a lease conflict, not a choice. `lease_conflicts` remains the one
  conflict rule. It calls the planner with **hypothetical** residency, the
  pinned models counted as resident whether loaded or not. A leased model that
  is not loaded has no measured bytes, so the byte planner takes its bytes
  from the estimator (`footprint/estimate.py`) and the measured window (P3-2),
  with the correction factor (P3-6). The sampler only covers live replicas.
- Two lease-path assumptions to keep or redo:
  - `_settle_lease_conflicts` assumes pinning only orders the eviction
    candidates and never changes how much room a load needs. Under bytes, a
    forced revoke may need a re-plan.
  - `sweep_leases` asks the same rule with nothing resident.
- Reuse value (recency-decayed frequency) ranks victims; reload cost (P3.5's
  table) breaks ties and sets escalation order; escalation into hot models is
  an explicit tier with a stated reason.
- Eviction cooldown and grace against thrash: **P2.9** (decided 2026-10-18,
  refined 2026-10-19), built before P4 on the count cap. P4's byte planner
  keeps its candidate order (pinned, protected, queued, age) and its
  overrides, keeps the fixed `EVICTION_GRACE` (the thrash test found it a
  property of the clients), and may replace the fixed `EVICTION_COOLDOWN`
  with a per-model one scaled to the full swap cost (Open questions). A protected model's
  bytes are held: a load that needs them waits, and one that fits beside it
  does not.
- The plan is a typed value with a per-eviction reason. `LoadPlan` (target
  GPUs, affected GPUs, evictions, spawns) is the value to extend with bytes and
  reasons. It is surfaced where clients look now: `/status` (the dashboard
  polls it every 2 s), the load rows (`evicted` is already there; add the
  reasons), and `/metrics`, rather than only in `/router/models`, which is now
  a thin listing.
- Reload: `MAX_MODELS_PER_GPU` is live-reloadable, and lowering it revokes the
  later of two grants that now conflict (`_revoke_conflicting_grants`, revoked
  by `conflict`). Every budget knob P4 adds needs the same treatment, and it
  is read through `self.settings`, never cached.
- `MAX_MODELS_PER_GPU` stays as a secondary constraint for one release, so both
  policies can be compared on the same box.

**Exit criteria**

- A request that cannot fit fails with *needs 31 GiB, 24 GiB free, evicting X and
  Y frees 18 GiB, still short* — not a child process dying of OOM.
- **The thrash case is the acceptance test**: two large models, two users,
  alternating, **with no leases held**. If byte-budget eviction does not beat
  the count cap there, this phase is not done. With a lease, the second user
  gets a 409 `model_leased`, not a swap: that is a separate case, and the test
  says which one it runs.
- Every eviction in the log carries a reason a user can read.

## P5 — Placement becomes a decision

The seam: `Placement` (`replicas.py`), a frozen value built from the config at
startup and rebuilt on every reload, at the startup GPU count, then swapped
under the exclusive lease (`Scheduler._reload`). Its docstring already says "P5
makes it scheduler-owned state". A model with no `gpus` resolves to `(0,)`
today.

**What changed since this was written** (2026-10-18):
- the Vulkan map is per engine (`[engines.<name>].vulkan_devices`), not
  `ROUTER.VULKAN_DEVICES`;
- the idle metadata supervisor is gone (P2.5);
- the Strata spawn is `replicas.strata_command`, still only `--engine strata
  --config --host 127.0.0.1 --port --gpu`, with `STRATA_API_KEY` in its
  environment;
- the router now **parses** the Strata JSON it points at (`StrataRef`:
  `vram_reserve_mib`, `expert_cache`, `resident_experts`, `log`, `native`,
  `parallel`, and a hash for reload) but still neither owns nor copies it.

The box (2026-10-18) has one discrete card, the R9700, plus the iGPU. `/opt`
sets `NUM_GPUS = 2` and every model pins `[0]`. GPU detection is NVML-only
(`detect_num_gpus`), so on AMD the count is `NUM_GPUS`, which is restart-only.
The spare RX 560 (Vulkan only) is earmarked for a vision sidecar and not
installed. Until a second card is in, P5's multi-GPU cases can be built and
tested only over the fakes; on the box, P5 means Strata's reservation and the
ordering rule on one card.

**Scope**

- Config `gpus` becomes a preference/constraint, not truth; placement is derived
  state owned by the scheduler. That touches the reload rules: `ConfigDiff.affected`
  counts a `gpus` edit as a spawn-shape change, and the stateful invariant
  "every live child's command, preset and env are what the current config
  would spawn it with" must become "what the current placement would spawn it
  with". It also touches the leases: a placement is planned with the pinned
  set as input, like evictions, and `lease_conflicts` must answer for the
  placement the plan would choose. A model under a P2.9 protection
  holds its VRAM and RAM the same way: a placement may go beside it, never
  into its room.
- Ordering rules enforced: resident-first claim, and a self-sizing engine is first
  on a GPU that must host others only when its spawn carries a reservation —
  `--vram-reserve-mib` for Strata, the `--fit-*` family for llama.cpp.
- Headroom is a per-engine value on the replica type, not a comment: the router
  computes the reservation and hands it to the engine that knows how to honor
  it. For Strata that means a **derived copy** of the model's JSON (the P2.5
  decision: "Strata's JSON stays the engine's, by reference, until P5 needs a
  derived copy"), written with `--vram-reserve-mib N` in its `args`, plus
  `"vram_elastic": true` when live resize is wanted. It never goes on the serve
  command line. The copy goes into the scheduler's temp directory, like the
  llama.cpp presets (`_write_preset`); the reload hash stays the source file's.
- The reservation is always passed explicitly. Left at its default, Strata lowers
  its own reserve on a tight card (Strata 0.1.45 `generate.cpp:5772-5790`),
  which would silently invalidate the budget the placement was computed from.
  The deployed JSON (`/opt/strata/strata-swift-iq3_s.json`) hardcodes
  `--vram-reserve-mib 620` with `--expert-cache auto` and `--resident-experts`,
  and has no `vram_elastic`.
- Elastic capability is read back, not assumed: `--vram-elastic` switches itself
  off for a layer split, helper caches on other GPUs, a sub-64 MiB segment, or a
  non-NVIDIA card (`generate.cpp:5890-5907`), so `/v1/vram` may only be planned
  against a replica whose `/v1/status` reports `vram.elastic`. On this box it
  is always off (HIP).
- Know which lever a config can actually take: `--vram-elastic` and
  `--resident-experts` are mutually exclusive for the `VRAM` command
  (`generate.cpp:10596-10605`, which also refuses while a prompt's loan is
  out). So on the deployed config the router can only reserve at spawn, and
  making a replica movable is a deliberate config change, not a runtime option.
- Prefer the synchronous path: set the reserve on an *unloaded* replica, where it
  is applied at load, rather than resizing a live one — and know that a live
  shrink bottoms out at the prompt path's floor (`generate.cpp:10618-10627`), below
  which the bytes come back only by restarting the replica.
- The reservation is a spawn-time floor, not a durable one: the engine defends it
  only while the expert cache opens (`generate.cpp:6000-6016`), and the prompt
  path's buffers, the draft bind and the batch slots land after it. Free and
  reserve are stated in different ledgers (allocator versus sysfs), and on the
  live box they differ by ~290 MiB. Placement picks one ledger and reads it; it
  does not subtract across them. The engine's own post-load figures
  (`vram_free_mib`, `expert_cache_mib`) arrive over HTTP now (P3 Scope), so
  reading them back costs nothing.
- Account for VRAM per process tree from fdinfo's `drm-memory-vram`, never from
  which render nodes a process has open. The removed idle supervisor held fds
  on both cards and used 12 KiB, which is what P3-0's dedup and the
  `unattributed` row are for. An empty GPU mask still keeps a process off every
  card, if P5 ever needs a GPU-less helper.
- Router GPU index → backend index: the per-engine `vulkan_devices` map handles
  Vulkan's numbering (iGPU first). P5 may derive it from PCI bus ids, robust
  to two identical cards; the monitor's AMD indexing (`AMDGPUMonitor`, PCI
  order, the iGPU included) must agree with whatever it picks.
- Reload **order** is part of the plan, because evicting A and reloading it after
  B can produce a split in which neither fits.

**Exit criteria**

- A model with no `gpus` entry places correctly (today it means `[0]`).
- Two orderings of the same model set are both feasible, or the plan says which
  one to use and why.
- A Strata replica spawned with `--vram-reserve-mib N` leaves at least N MiB for
  the next resident — the ordering rule, measured instead of asserted. Note the
  engine *enforces* that by shrinking its own expert pool
  (`generate.cpp:5955-6017`), so the measurement is really of the fixed terms: a
  replica that leaves the room by ending up with no expert tier is a placement
  failure, not a pass.
- A `/v1/vram` reservation change is not counted as freed bytes until the replica
  has drained and the new boundary is reported applied.
- The freed bytes come from the engine's reply (`vram_free_mib`,
  `expert_cache_mib`), not from the number the router asked for: the reply is the
  boundary, the request is only the intent.
- A replica reporting `vram.elastic: false` is never planned through `/v1/vram` —
  it is placed with a spawn-time reservation, or not at all.
- The stateful machines run with derived placement: reloads, leases and crashes
  under it keep every invariant, with "what the current config would spawn"
  restated against the placement.

## Unplanned — Non-LLM engines as GPU tenants

Added 2026-10-12 at the request of the fleet orchestrator
(`~/src/cc-orchestrator-mod`, `TEMPLATES-2026-10-12.md` R21). Not scoped, not
sequenced; this project decides both.

**Need**

- Image generation, text-to-speech and speech recognition served by the router,
  so it stays the one owner of VRAM and swaps. The fleet's alternative (fleetd
  unloading the router's model and running engines beside it) was rejected: a
  request from outside the fleet could still trigger a load into the same VRAM.
- Image generation loads in layers: a base checkpoint, stacked LoRAs with
  strengths, VAE and sampler defaults (ComfyUI's model). The fleet will name an
  image profile per request; changing the base checkpoint is a swap, changing
  LoRAs should be cheap. Engine choice (ComfyUI, stable-diffusion.cpp, other) is
  open.
- The fleet's scheduler reads residency and swap state from the router, so the
  new tenants should appear there (`/router` and `/status`, whose model rows
  carry `engine`) like the LLMs do.

**To settle when scoped**

- The README's "only speaks `llama.cpp`" is already out of date with Strata,
  and engines are now a closed union in every layer:
  - the config's `LlamaCppEngine | StrataEngine`;
  - `Replica = LlamaCppReplica | StrataReplica`;
  - `routes.engine_type`;
  - each engine's paths in `routes.INFERENCE`.

  A non-LLM tenant is one more arm in each, which keeps the router the owner of
  placement. `/v1/images/*` and `/v1/audio/*` are the route table's 404 today,
  and P2.8-3's keys and scopes cover them once they are listed.
- Request shapes per engine (OpenAI-style `/v1/images`, `/v1/audio/speech`,
  `/v1/audio/transcriptions`, or the engine's own API proxied).
- Footprint and reload cost for each engine, the way P3 and P3.5 measure them
  for llama.cpp and Strata, before P4's budget eviction can plan around them.

## Unplanned — llama.cpp replicas in serve mode

Added 2026-10-18. Not scoped, not sequenced.

**Need**

- A llama.cpp replica runs llama-server's router mode (`--models-preset` with
  one model, `--no-models-autoload`, `replicas.llama_command`), though the
  router does all routing. Router mode's startup does work we don't want: it
  scans the HF cache (`HF_HOME`/`LLAMA_CACHE`), and an unreadable cache is
  fatal. That surfaced 2026-10-18 when the router moved to its own user and
  `/etc/environment`'s `HF_HOME=/srv/ai/cache` was the operator's user-only. Group access
  to that cache was not enough; the workaround is the engine's `env` pointing
  `HF_HOME`/`LLAMA_CACHE` at directories of the router's own.
- Plain serve mode (`-m` plus flags, one model per process) drops the
  supervisor, the extra process and the cache scan.

**To settle when scoped**

- What router mode gives today and serve mode must replace:
  - `[args]` passes through as the preset INI, `[*]` cascade included, with no
    key-to-flag translation; serve mode needs that translation, or a preset
    serve mode accepts.
  - The load failure carries the worker's stderr line via `/models`'
    `failed`/`exit_code`; in serve mode it is the process exit plus
    `last_error_line()`, like Strata's arm.
  - `LlamaCppReplica.load` (`POST /models/load` + poll) becomes readiness on
    `/health`, which makes the two arms' load paths alike.
- The stats reader's `?model=` on `/metrics` and `/slots`, the fake server's
  router-mode endpoints, and the stateful invariant that a child's preset is
  `[*]` plus its own section.

## Unplanned — Engine crashes handled gracefully

Added 2026-11-05 17:42 -06:00 (Andrew: out-of-band with the planned work).

**Status (2026-11-06 20:24 -06:00): built on `amd-monitoring-param-tags`
(e83ea6f) and deployed (`/opt` at f796031); not yet seen on a real worker
crash.** A failed forward asks the
supervisor's `/models`; a model no longer `loaded` marks the replica dead, the
request fails with the worker's line (502, or a final SSE `error` event), and the
next request reloads it as `reload_after_crash`. Decided: no watchdog (an idle
crash costs the next request, which fails; the one after reloads), no `unloads`
row (the `reload_after_crash` load row is the record), no crash-loop back-off
(every reload is demand-driven, and a crash on load is already the fatal
fast-fail), no transparent retry of the failed request. To check on hardware:
that a real segfaulted worker shows as not `loaded` in 27c7a769d's `/models`
(the source says `UNLOADED` with the exit code), and what the client sees.

**What happened.** During the model bench, the Qwen3-Coder-Next worker
(`/opt/llama/rocm/bin/llama-server`, ROCm) segfaulted at 17:37:44 in
`libamdhip64.so.7.16` (`segfault at 0 ... error 6`, kernel log). The router log
shows `run: instance name=Qwen3-Coder-Next exited with status 1` after `http
client error: Failed to read connection`. The supervisor process (router mode)
stayed up. The in-flight streamed request ended with no `finish_reason`, and pi
reported "Stream ended without finish_reason". Nothing told the client that the
engine had died. The model was unloaded by hand (`POST /models/unload`) so the
next request got a fresh process, so it was not seen whether the router would
have recovered on its own. `_reap_dead()` checks only the tracked process, and
here that was the healthy supervisor.

**Need**

- **Detect a worker death behind a live supervisor.** The llama.cpp arm's
  `/models` shows the dead worker (`failed` / `exit_code`, as the load-failure
  path already reads). Strata's arm already sees its process exit.
- **End the in-flight requests with an error the client can act on.** A
  streamed request gets a final SSE error event, not a silent close; a
  non-streamed one gets a 502 that carries the worker's last stderr line, as a
  failed load does today.
- **Reap and recover.** Drop the replica, release its GPU leases and slots, and
  reload on the next request, as for a whole-process crash. Record the event:
  an `unloads` row with trigger `crash`, or a crash counter in `/metrics`.
- **Don't let a crash loop thrash.** Decide what happens if a model crashes
  again soon after its reload (back off, or refuse with the last error).

## Unplanned — Usage report by API key

Added 2026-11-06 08:42 -06:00, revised 09:01 (Andrew). Not scoped, not
sequenced.

**Need**

A simple report tab in the web UI: per API key (and per model under it), over
a chosen date range, requests and tokens, plus three dollar figures. Nobody is
billed: the figures are for comparing against cloud providers, not real money.

| Figure | Rule |
|---|---|
| Billed value | `prompt_n`·input + `cache_n`·cached_input + `predicted_n`·output, $/MTok from the model's `[openai.pricing]` (all three columns are already in history) |
| Direct cost | inference Wh / 0.91 (PSU efficiency) × $0.095/kWh |
| Recovered value | $0.177 per inference hour − direct cost: roughly how much of the AI-specific upgrades the use has paid off |

- Inference watts are the draw above idle, which differs per model config:
  the GPU's, plus the CPU's (RAPL package energy) for models that run experts
  on the host. About 300 W on average (before the PSU adjustment) is the
  fallback.
- GPU hours are a close proxy for inference hours.
- A checkbox, off by default, adds `cache_n` to the token counts. Cached
  tokens cost nothing in practice.

**To settle when scoped**

- Watts per model: a configured figure per model (router-side, so a key in
  `config.py`, not `[openai]`), or measured. `GPUMonitor` samples each GPU's
  power (NVML, or hwmon for AMD on this branch), but only into a 2-hour window
  in memory, so a measured figure needs energy stored per request or per busy
  interval.
- Inference hours: the time a GPU was busy, not the sum of request times.
  Parallel slots overlap, so a key's share of an overlapping interval needs a
  rule (by tokens, or split evenly). Rows have `prompt_ms` + `predicted_ms`
  (engine time, NULL on a `usage`-only reply) and `response_time -
  request_time` (wall time, queue wait included).
- RAPL is readable by the operator's user since 2026-11-06 (fixed
  `/etc/udev/rules.d/99-rapl.rules`: `energy_uj` is `root:powercap` mode
  0440, the operator's user is in `powercap`; read back 20:24, and btop shows CPU
  watts). Kernels made it root-only after the 2020 Platypus side channel, so
  this re-opens that channel to the `powercap` group. The counter is
  package-wide and wraps at `max_energy_range_uj`, so a reader still needs
  the idle delta and wrap handling.
- Where the tab lives: a tab in `/dash`, or a `/report` page on the shared
  navbar. Either way it needs a new `api.ROUTE_AUTH` entry.
- The data today: `GET /router/history` (`router.get_history`) filters by
  model and time but not by key. Grouping should happen in SQL, not in the
  browser over 500-row pages.
- Gaps that undercount a key. A stream the client drops mid-way writes no row
  (`Scheduler._record` needs the final chunk's counts), and a refused or
  failed request writes none either. `reset_history` erases everything.

## Test strategy

Three tiers, and the first two must run on a machine with no GPU and no weights.

| Tier | Runs by default | Covers |
|---|---|---|
| Unit | yes | translators, config loader, report builders, against the fake `llama-server` |
| Stateful | yes | Hypothesis over load / evict / crash sequences, asserting the invariants that are currently prose |
| Integration | no (`gpu` + `slow`) | the existing real-weights suite, unchanged |

`tests/pytest.ini` keeps `-m "not gpu"`; the fix is that the default set stops
being empty.

## Sequencing

| Phase | Status (2026-10-19) | Risk | Value | Blocks |
|---|---|---|---|---|
| P0 specs + fake server | deployed | none | unblocks all testing | P1-P5 |
| P1 config | deployed | low | kills the `cost`/`pricing` class | P4 |
| P2 state collapse | deployed | high (rewrites the scheduler core) | makes P4 safe to write | P4, P5 |
| P2.5 one model, one file | deployed | mid (config format, idle supervisor removed) | one place per model; metadata for every model | P2.6, P3-4 |
| P2.6 config hot reload | deployed | mid (an owner op over live replicas) | config edits without a restart | — |
| P2.6a default reasoning effort applied | deployed | low | the advertised default is what a request gets | — |
| P2.7 model leases | deployed | mid (new scheduling constraint, clock seam) | external-subagents and fleetd can hold a model | P4 (planner input) |
| P2.8-1 router chat UI, dashboard, `/status`, `/metrics` | deployed | low (new read paths, UI) | one UI for both engines; the fleet's `/status` | P2.8-2 |
| P2.8-2 `/instance` retired | deployed | low | no pass-through to a replica left | P2.8-3 |
| P2.8-3 router API keys, two scopes, UI behind a proxy | deployed (the router's own user reverted; it runs as the operator's user) | mid (every route) | clients identified, revocable, and kept off admin routes | autonomous non-Anthropic agents |
| P2.9 eviction cooldown and grace | deployed 2026-10-19, on by default (grace 5 s, cooldown 120 s, from the thrash test); how to choose the cooldown open | mid (a new deferral in the planner) | two agentic users stop wasting GPU time on swaps | — (P4 inherits it) |
| P3 footprint, advisory | P3-0 to P3-8 deployed, P3-7's hardware run done; exit checks on live traffic open (next) | low | earns the confidence P4 needs | P4 |
| P3.5 reload cost | cost table measured 2026-10-18; offload vs engine and Coder-Next's noise open | low | the number eviction actually optimizes | P4 |
| P4 budget eviction | not started | high | the actual feature | P5 |
| P5 dynamic placement | not started | high | removes fixed GPU allocation | — |

P3 is the highest value-to-risk item in the list and the one to do first after
P0/P1.

**What a coding session can finish vs what needs the box.** P0, P1 and P2 are
completable against the fake `llama-server` alone (plus the one Vulkan mask check
in P0). P3 and P3.5 can be fully *built* in a session, but their exit criteria
("a week of real traffic", warm/cold reload tables) are hardware runs. P4's
acceptance test (the thrash case) and P5's measured reservations need the box and
real weights. A session that reaches a hardware-only exit criterion stops there
and reports what to run.

**Branching.** P0 to P3-3 were one branch per phase, stacked:
`p0-contract-tests` → `p1-typed-config` → `p2-state-collapse` →
`p3-footprint`. From 2026-10-16 there is one integration branch,
`amd-monitoring-param-tags` (what `/opt` tracks), fast-forwarded to
`p3-footprint`'s tip (`81ad92b`); `p3-footprint` is retired. Each phase (P2.5,
P2.6, then P3-4 onward) is a short branch cut from the integration branch and
merged back with `--no-ff`, the way `claude/deflake-inflight-stop` was (P2.7
and P2.8 were `claude/*` branches cut the same way). Each is still reviewable
on its own and carries its own exit criteria.

## Open questions

Answered:

- **Strata accepts a VRAM cap.** `--vram-reserve-mib N` at spawn leaves N MiB
  unallocated; `vram_elastic: true` + `vram_segment_mib` in its config lets
  `POST /v1/vram {"reserve_mib": N}` move that boundary while the process runs,
  applied once the replica's in-flight request has drained. Mechanism, drain
  ordering, and the 512 MiB granularity are in `scheduler-budgets.md` (Answers).
  This unblocks P5: a Strata-first GPU is legal when the spawn carries a
  reservation, and headroom becomes a value the router passes rather than an
  ordering taboo.
- **llama.cpp has a fit oracle, not a fit endpoint.** `llama_params_fit` projects
  per-device use and reports the deficit before allocating; `llama-server` reaches
  it through `--fit-ctx` / `--fit-prompt` / `--fit-extra` / `--fit-target`, and
  `llama-fit-params` runs it standalone. The estimator stays primary for admission
  — the oracle answers *what fits in this much free VRAM*, not *does the model I
  want fit at the parameters I want* — but P3 must diff against it before the
  estimator is trusted as the primary path. **Seen 2026-10-08: the
  supervisor's own fit pass never runs on this box.** Every preset sets
  `ngl = 99`, and each worker logs `common_fit_params: failed to fit params to
  free device memory: n_gpu_layers already set by user to 99, abort`, so no
  `llama_params_fit:` projection reaches the router's log; the diff has to run
  `llama-fit-params` standalone. Nor do the workers print their KV or compute
  buffer sizes at the default verbosity, so the estimator is checked against
  measured fdinfo, not llama.cpp's own figures.
- **The extras stay.** `context_length` is not decoration:
  `src/ollama_compat.py:139-147` derives `model_info["<arch>.context_length"]`
  for `/api/show` straight off the `/v1/models` row, and the dashboard reads the
  rest. So strict mode is a projection, not a deletion: one report builder, one
  internal report that keeps the extras, a config switch that trims them from the
  public body only, and no internal consumer allowed to read the public body.

- **Strata's expert VRAM is bounded, and it is the residual.** `--expert-cache`
  is off by default — the whole expert table then lives in host RAM and the
  replica's VRAM has no expert term at all. When the tier is on, its size is set
  once at startup as `(free − reserve) / expert blob`, capped by the profile and
  floored at zero (`generate.cpp:3836-3840`). Load changes *which* experts are
  resident, never how many; only an explicit `VRAM` command moves the size, and a
  live shrink stops at the prompt path's floor. The two vectors that do grow are
  opt-in and are not experts: `--kv-grow` and `--kv-resident`. The live config
  already runs the tier on, with an explicit `--vram-reserve-mib 620`. What is
  left is policy, not mechanism: what reserve the router demands per GPU, and
  whether a config is allowed to trade resident mode for a movable reservation.

Decided (2026-10-08; references updated 2026-10-18):

- **Router GPU index → Vulkan index: an explicit map**, now per engine
  (`[engines.<name>].vulkan_devices`, P2.5; `/opt`'s Vulkan engine has `[1]`,
  the ROCm and Strata engines need none). Automatic PCI-id derivation is
  deferred to P5.
- **Reserve policy: adopt the engine's rule.** The router passes an explicit
  `--vram-reserve-mib`, reads `vram_free_mib` back after the start (now from
  Strata's `/metrics` `engine` block, see P3 Scope), and if free is under the
  512 MiB target raises the reserve by `reserve + 512 − free` (Strata 0.1.45
  `generate.cpp:10403`) for the next spawn — one iteration, the same arithmetic
  as the `LOW` line. When 512 MiB is not available to give, the load fails
  admission with the shortfall stated rather than spawning with a smaller
  target. Nothing implements this yet (P5).
- **Spawn-time levers only on this box.** `--vram-elastic` is NVIDIA-only
  (`generate.cpp:5890-5907`) and the box is AMD, so live resize via `/v1/vram` is
  unavailable whatever the config says. P5 plans with spawn-time reservations;
  the `/v1/vram` path is built only behind the `vram.elastic` capability check
  and is untested here.
- **Eviction cooldown and grace are knobs:** `EVICTION_COOLDOWN` (seconds)
  in `[router]`, typed and unread until P2.9, 0 disables; `EVICTION_GRACE`
  (seconds) arrives with P2.9. Their meaning and overrides are P2.9's rule
  (decided 2026-10-18, refined 2026-10-19); the defaults (grace 5 s,
  cooldown 120 s) come from the 2026-10-19 thrash test.
- **VRAM ledger:** device-wide free gates admission; per-process-tree DRM fdinfo
  measures footprints; engine allocator figures are read only for what only the
  engine knows. Rationale in `scheduler-budgets.md` (Ledger).
- **Strata's logs are not llama.cpp's.** Strata borrows ggml's quant block
  layouts (useful for the estimator's weight terms) but its runtime is its own
  `generate.cpp`: no `llama_params_fit`, its own `INFO` / `LOW` lines. Two
  parsers, each pinned by fixture lines in tests. Since the `INFO` facts come
  over HTTP (P3 Scope), Strata's parser only reads the log's sizing lines, and
  llama.cpp's reads `llama-fit-params` output.

Answered since (2026-10-17/18):

- **`GET /status`** is the router's own (P2.8-1, built on P2.7's
  `model_snapshot()`). It aggregates every configured model: state, in-flight,
  slots, queued, idle, leases, recent rates, plus `gpu_status`, `lease_queue`
  and each ready replica's live stats. It takes `?stats=0`, not `?model=`.
  Strata's engine-native `/status` shape (`busy`, `phase`, `tail`, ...) was not
  copied; a replica's `phase` and rates are in its stats. Strata's own
  `/status` is the route table's 404.
- **The 27B's advertised window.** `/opt`'s model file no longer sets
  `context_length`; the derived `c / np` = 50000 wins, and
  `max_output_tokens` is 16384.

Still open:

- Reuse value per model or per model-per-GPU (P4).
- How to choose `EVICTION_COOLDOWN` (P2.9's thrash test set 120 s as a
  default to gather data under): a fairness criterion such as model-weighted
  throughput normalized per model profile, or a wait-based rule, and a
  per-model value scaled to the full swap cost (P4 may tune it).
  `EVICTION_GRACE` is settled at 5 s (the clients' gap knee).
- A per-model grace derived from what evicting would waste (P4): hold an
  idle model while its idle time is less than its reload plus the re-prefill
  of its cached tokens (from its slots and `recent` rates), the ski-rental
  rule, within a factor of 2 of the best choice in hindsight. P2.9's fixed
  knob was chosen for now because the planner reads no stats today.
  The thrash test (2026-10-19) argues against it for the grace: the gaps
  are bimodal, so past the ~5 s knee holding is mostly held idle whatever
  the swap costs; the swap cost belongs in the cooldown instead.
- n-gram table page-cache protection (`mlock` / `vmtouch`) — deferred.
- ~~`pagecache._strata_model_files` misses a split `--native` GGUF's later shards~~
  (fixed 2026-10-18, P3.5 Scope).
- **Swap time is partly poll quantization** (acted on 2026-10-18: both
  intervals default to 0.1 s; the measured gain on the box is still to take) (measured 2026-10-16 from 100
  rows of `/router/loads`, not acted on). Every llama.cpp load's `spawn_s` is
  1.01 s, which is `HEALTH_CHECK_INTERVAL` (1.0): the first `/health` probe
  misses and the second hits, so the supervisor's real start is well under a
  second. `load_s` lands at whole seconds plus ~0.05, which is
  `LOAD_POLL_INTERVAL` (1.0). Lowering both (e.g. 0.1-0.25 s) should take up
  to ~1.5 s off each 5-19 s swap at the cost of more polling; worth a
  measured try on the box, and before P3.5's cost table.
- **A newer llama.cpp may already work under the router** (2026-10-16). `/opt`
  stayed on build 11399 because a newer Vulkan build needs
  `GGML_VK_VISIBLE_DEVICES` to hide the iGPU. The router already sets that
  variable on every replica of an engine with `vulkan_devices`. Andrew's tests
  of the newer build ran without the router, so the regression may never show
  under it. To test: add the newer binary as a second engine (e.g.
  `[engines.llama-vulkan-next]`, `vulkan_devices = [1]`) and point one model
  file at it; rolling back is a one-line `engine =` edit and a reload. Its
  `--list-devices` startup log is deliberately unmasked and will list the iGPU.
  The stats fixtures pin llama.cpp 27c7a769d's `/metrics` and `/slots`, so a
  new build is also a re-record of `tests/fixtures/engine_stats/`.
- **Strata 0.1.45** is in the checkout; `/opt` runs 0.1.41 (fb58e0db), which
  the stats fixtures and the borrowed chat UI pin. Deploying it re-records
  the fixtures (the `INFO` line gained a `logit_bias=1` prefix).
- **Not yet seen on real engines** (2026-10-16 deploy, re-checked 2026-10-18):
  - SIGHUP as reload under systemd: the user unit
    (`examples/llama-server-router.service`, installed and enabled
    2026-11-05 21:06 -06:00) has not been started yet; `/opt` still runs from
    a terminal, where SIGHUP shuts down.
  - An engine `env` on a real llama-server (`/opt` sets none).
  - A reload rolled back by a real load failure.
  - Whether each model's chat template does something sensible with the
    `reasoning_effort` P2.6a fills in: now `medium` on the 27B and Flash-Next
    (`xhigh` stays an option), `high` on the 35B. Requests without an effort
    used to get the template's own default.

Deferred by decision:

- `--tensor-split` is out of scope for v1 — explicit config field, not solver
  output.
- `mlock` / `vmtouch` protection for the n-gram table.
- **Unload/load inside a running llama-server instead of a new process**
  (dropped 2026-10-16, "not worth it"). A swap would keep the supervisor
  process and call its `/models/unload` + `/models/load`. llama.cpp loads each
  model in a worker subprocess anyway, so `load_s` would not change; the most
  it could save is the supervisor start (well under a second; the 1.01 s
  measured is poll quantization, above) and the 0.4-0.9 s kill. It would also
  break the one-model-per-replica identity the P2 invariants rest on.
- **Generating the engines' files from `config.json`** (dropped 2026-10-16),
  superseded by P2.5's one file per model. Strata's JSON stays the engine's,
  by reference, until P5 needs a derived copy for the reservation.
- **A session-level reasoning effort** (e.g. carried by a P2.7 lease) (dropped
  2026-10-16). The OpenAI shape is per request, so a client that wants an
  effort sends it every time.

