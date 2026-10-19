# P3 + P3.5: how the cards are built

Scope and exit criteria are in `phased-plan.md`, and the ledger and terms in
`scheduler-budgets.md`. This file is the work breakdown: the cards, who builds
them, and the rules every build session carries.

**Status (2026-10-18).** Done and deployed:
- P3.5-1 and P3.5-2, the recorders;
- P3-0, the fdinfo gate, passed on all three engines;
- P3-1, P3-2 and P3-3;
- P3-4, the estimator, merged 2026-10-16.

Built, merged 2026-10-18, not deployed:
- P3-5, the engine-reported terms and log parsers;
- P3-6, the footprint served (`GET /router/footprint`, `/status`, `/metrics`);
- P3-7, `scripts/fit-diff.py`;
- P3-8, the dashboard's footprint and the docs.

Open: the deploy, P3-7's hardware run (fresh fits for the deployed files) and
the exit checks (see "After the build"). The cards below were rewritten on
2026-10-18 against the code as it is after P2.5 to P2.8. The cards for the
finished work are kept as the specs they were built from.

## How the cards are built (from 2026-10-16)

One card is one short branch, cut from `amd-monitoring-param-tags` and merged
back with `--no-ff`, the way P2.5 to P2.8 were. The separation that mattered in
the first cards stays:

1. **Tests first, from the card alone.** Whoever writes the tests has not seen
   an implementation, and they are committed before implementing starts.
   Failing tests fail only for the missing implementation, never for a broken
   fixture, before they go to a local model.
2. **Implement** against the committed tests. A test is edited only if it
   contradicts the card, and a comment beside it says so.
3. **Review** by someone other than the implementer: `/code-review` with the
   branch as the target, and each defect a failing test. Then fix and review
   again until a round finds nothing.
4. **Merge** after a trial merge onto the integration tip passes
   `pytest tests -m "not gpu"`. The parent session merges and records it in the
   plan.

Who does what (Andrew's assignment of 2026-10-16):
- **Qwen3.8-27B (Q5_K_M)** implements, and writes tests where the card is
  mechanical, through external-subagents' `delegate` (a code job in a
  sandboxed worktree on `esa/<job>`; the parent reviews and cherry-picks the
  branch).
- **Qwen3.8-Flash-Next** does scaffolding, research and extraction (e.g.
  picking fixture lines out of a log). It has one KV slot and a noisy quant,
  so each job gets a narrow prompt and its own output file, and the file is
  checked before anything relies on it.
- **Haiku, Sonnet or Opus** do the rest, each advised by the next tier up.

The local models need the router running. A job holds a lease on its model,
so while it runs a request for a model that would evict it gets a 409
`model_leased` instead of a swap. Run cards **one at a time**: two cards on two
local models is P4's thrash test, not build traffic.

*Retired:* the 2026-10-08 to -10 process, with `scripts/p3-session.py`, the
strong/mid/fast tier table and the pi `p3-guard.ts` extension (now
`~/.pi/agent/extensions/p3-guard.ts-DO-NOT-LOAD`, so nothing enforces it). The
launcher still hardcodes the deleted `p3-footprint` branch and refuses to run.
What it taught is kept in the rules above. Prose findings were lossy, so a
defect is a failing test the fixer cannot edit. And a model does not review
its own diff.

## Rules for every build session (put these in the brief)

- Work in the card's own worktree and branch. Commit there in the repo's
  style (`(feat)`, `(test)`, `(fix)`, `(docs)`, message prefixed with the card
  id). Never merge.
- **Never touch `/opt`, never start, restart or signal the router.** The
  local models run on it.
- Run only the repo's `.venv/bin/python -m pytest tests -m "not gpu"`. A new
  dependency goes in the root `requirements.txt` (or `tests/requirements.txt`)
  and into that `.venv` only; `/opt`'s venv gets it at deploy.
- **Nothing that takes or changes the GPU.** That means:
  - `pytest -m gpu`, `run_tests.sh`, `scripts/benchmark-*.py`,
    `scripts/soak-exercise.py`, `scripts/fdinfo-probe.py`, `llama-fit-params`;
  - `/models/load` or `/models/unload`, `POST /router/reload`, a SIGHUP;
  - a lease with `load`, a `force`;
  - a chat request for a model other than the session's own.
- Wait on a task's exit code or notification, never on a grep of its output.
- A claim about this box (filesystem, user id, kernel or driver behavior) goes
  into a test, comment or commit message only with the command that showed it
  and its output.
- Stay inside the card. If the card is wrong or something outside it blocks
  you, stop and say so in the final report instead of redesigning.
- Do not add `.hermes.md` or `AGENTS.md`; `CLAUDE.md` is the one project
  context file every agent loads.
- Deploys and hardware steps are done by Andrew or the parent session, never
  by a build session.

## Order

Recorders first, so every later swap and load is data.

| # | Card | State |
|---|---|---|
| 1 | P3.5-1 page-cache residency | done, deployed 2026-10-10 (`452b6d7`) |
| 2 | P3.5-2 load-event recorder | done, deployed 2026-10-10 |
| 3 | P3-0 fdinfo probe (gate) | done; hardware step passed on all three engines 2026-10-10 |
| 4 | P3-1 process-tree ledger | done, deployed 2026-10-10 (`0664e96`) |
| 5 | P3-2 footprint sampler | done, deployed 2026-10-10 |
| 6 | P3-3 GGUF reader | done |
| 7 | P3-4 estimator | done, merged 2026-10-16 (`4b05e65`), implemented by the 27B |
| 8 | P3-5 engine-reported terms + log parsers | done, merged 2026-10-18; tests and implementation by the 27B, one review round (4 defects fixed) |
| 9 | P3-6 footprint in `/status`, `/metrics` and `GET /router/footprint` | done, merged 2026-10-18 (`025b009`): shape by Opus, tests and implementation by the 27B, four review rounds (8 defects; the last fixes by the Opus driver); `/status` also carries the top-level `footprint` (`unattributed`, `device`) P3-8 needs |
| 10 | P3-7 fit-oracle diff | script merged 2026-10-18 (`446e760`): tests and implementation by the 27B, four review rounds (12 defects; rounds 2-3 fixed by the Sonnet driver); run 2026-10-18 on an empty R9700 over `/opt`'s config: weights and KV within 1 MiB of the fit on all four llama.cpp models (Coder-Next, 35B-A3B, 27B Q5_K_M, gpt-oss-20b SWA); P3-4's compute rule low by 234 to 882 MiB VRAM and 0 vs 178 to 1664 MiB host; fits and the deployed GGUFs' tables in `tests/fixtures/fit/2026-10-18/`, pinned by `test_footprint_deployed.py` (`f642772`) |
| 11 | P3-8 dashboard + docs | done, merged 2026-10-18 (`0e36f65`): the popover block by the 27B (one job), the row line and the docs by the Sonnet driver; three review rounds (2 defects), checked rendered over `fake_boot` |
| — | **deploy**, then the exit checks (see "After the build") | |

P3-5 to P3-8 land after P2.8-3, so P3-6's routes are `client` scope and the
scripts that read them send `ROUTER_API_KEY`.

## Cards

Each card is the spec the tests are written from. File paths are suggestions
the implementer may change if the reviewer agrees.

### P3.5-1 page-cache residency

`src/pagecache.py`: `resident_bytes(paths) -> (resident, total)` over files and
directories (recursive), using `mmap` + `mincore(2)` through `ctypes`, no
subprocess (`fincore` is not installed here). Unreadable or missing paths count
0/0 and are listed in a third return value, never raised. Tests: a temp file
read fully reads resident ≈ total; after `os.posix_fadvise(..., POSIX_FADV_DONTNEED)`
resident drops (assert `<`, not `== 0`: the kernel may keep some); a directory
sums its files; a missing path is reported, not raised.

Also `model_files(model_id, config) -> list[Path]`: for llama.cpp, the preset's
`model` plus its split shards (`-00001-of-0000N` siblings) and `mmproj` if set;
for Strata, every path-valued arg in the model's engine JSON (the model file's `config`, read as `StrataRef.args`) that exists
(`--pack`, `--native`, `--ple-gguf`, `--mtp`, `--expert-profile`). Tests against
`examples/` and a temp Strata JSON. *(2026-10-18: a split `--native` GGUF's later shards are missed; see `phased-plan.md`, P3.5.)*

### P3.5-2 load-event recorder

A `loads` table in the history DB (migrated by `init_history_db` like `cache_n`
was): `ts`, `model`, `engine`, `gpus`, `trigger` (`request` | `explicit` |
`reload_after_crash`; since P2.6 and P2.7 also `reload` | `lease`), `outcome` (`ok` | `failed` | `cancelled`), `error`,
`evicted` (JSON list), `spawn_s` (spawn → listening), `load_s` (load POST →
ready; null for Strata), `total_s`, `cache_resident_bytes`, `cache_total_bytes`
(from P3.5-1, read **before** the spawn, at decision time). Recorded from
the scheduler's `_load` path through a callback the scheduler is given; the
scheduler does not import SQLite. `GET /router/loads?model=&limit=` returns
rows newest first. Tests: the stateful in-process harness (`tests/core/inproc.py`)
loads, swaps, crashes and fails a load, and the table holds one row per load
with the right `trigger` and `outcome`; the contract tier checks the endpoint
shape.

### P3-0 fdinfo probe (gate)

`scripts/fdinfo-probe.py`: for every process under the router's pid, print
`/proc/<pid>/fdinfo/*` DRM keys (`drm-driver`, `drm-pdev`, `drm-client-id`,
`drm-memory-vram`, `drm-memory-gtt`), deduplicated by `(drm-pdev,
drm-client-id)`, summed per tree, beside the sysfs `mem_info_vram_used` delta.
`--dump DIR` also copies each pid's `stat`, `smaps_rollup` and DRM fdinfo files
into `DIR` as P3-1's fixtures. Flash writes it and may run it against its own
replica (Strata is what is loaded while Flash works); the runs against 27B and
Coder-Next are a hardware step, since loading them would evict the session.
Output: a short report in `docs/phased-plan.md` stating, per engine, whether
the tree sum is within 5% of the sysfs delta. No library code.

### P3-1 process-tree ledger

`src/footprint/measure.py`, every reader taking a `proc_root` (default
`/proc`) so tests run on a fake tree: `tree(pid)` from `/proc/*/stat` ppids;
`vram_bytes(pids)` from fdinfo with the P3-0 dedup; `ram(pids)` from
`smaps_rollup` (`Anonymous + Swap` as anon, `Rss - Anonymous` as mapped;
`smaps_rollup` has no `RssAnon`, that is `/proc/<pid>/status`'s name for the
same pages) and `minflt`/`majflt` from `stat`, in the same result. Tests use
the real `/proc` files P3-0's `--dump` captured, one set per engine. Duplicate
client ids across two pids count once. The committed tests
(`tests/unit/test_measure.py`) pin the return shapes.

### P3-2 footprint sampler

Each replica's tree sampled every 5 s from `main.py`'s monitor loop (off the
event loop via `asyncio.to_thread`), kept in a 2-hour rolling window per
model like `GPUMonitor`; per model: last, p95, max of VRAM, anon, mapped, fault
rate. `unattributed` = sysfs used − Σ trees. (Built with the idle supervisor
sampled as a ~0 VRAM control; P2.5 removed the supervisor and the control
with it.)

Wiring facts (not design; the shape is the tests'): the pids come from
`Scheduler.inspect()` (`replicas[port]` carries `model`, `pid`, `engine`;
the `idle` entry went with the supervisor in P2.5), each tree from P3-1's `measure.tree`/`vram_bytes`/`ram`.
sysfs is per card (`/sys/class/drm/card*/device/mem_info_vram_used`, the card's
pdev from `device/uevent`'s `PCI_SLOT_NAME`, as P3-0's probe reads it), so
`unattributed` is per pdev, against the trees' `per_pdev`. Every reader takes a
root (proc, sysfs) and the sampler a clock, so the tests run on fixture trees
and fake time, with no `main.py` and no real `/proc`. Fault rate is faults per
second between two samples of the same tree; a replica respawned under a new
pid (counters reset) or gone must not produce a negative or spurious rate.

### P3-3 GGUF reader

`src/footprint/gguf_meta.py`:
architecture, `n_layer`, per-layer `n_head_kv` (scalar or array), head dims,
sliding window and its layer pattern, recurrent/linear layer pattern and state
sizes, expert count, and **tensor bytes by category** (expert `*_exps`, MTP /
nextn, everything else dense). Weights come from tensor sizes, not param ×
quant arithmetic. Tests build tiny GGUFs with `gguf.GGUFWriter` in `tmp_path`;
one optional test reads the real 27B header if the file exists.

Facts from this box's model files (2026-10-10, Claude, read with
`gguf.GGUFReader`; they shape the spec):
- **The reader parses the GGUF header itself** (v3: magic, version, tensor
  and KV counts, typed KV pairs, tensor infos), with no quant-type table:
  a tensor's bytes are the gap from its data offset to the next one's (the
  last: to the end of its file), alignment padding included. PyPI `gguf`
  0.19.0's `GGUFReader` raises on Flash-Next (`ValueError: np.uint32(42) is
  not a valid GGMLQuantizationType`; type 42 is `Q2_0`, known only to the
  llama.cpp checkout's own gguf-py under the same version string), so a
  runtime dependency on it would fail on the hybrid the exit check needs.
  `gguf` is a **test** dependency (`tests/requirements.txt`, for
  `GGUFWriter`); the tests size their tensors in multiples of the alignment
  so the bytes come out exact.
- **Split models** (`-00001-of-0000N`): the KV pairs are in the first shard
  (`split.count`, `split.tensors.count`), the tensors spread over all of
  them; tensor bytes sum over every shard (Flash-Next: 373 of 1224 tensors in
  shard 1 of 2).
- **Layer kinds**: the 27B (`qwen35`) and Flash-Next (`qwen4exp`) carry
  `<arch>.attention.recurrent_layers` (bool per layer); the 35B-A3B
  (`qwen35moe`) and Coder-Next (`qwen3next`) carry only
  `<arch>.full_attention_interval` (4). The interval alone is wrong for the
  trailing MTP block: the 27B's array is 65 long and ends `False` (block 64,
  the nextn layer, is full attention, `blk.64.attn_q.weight` etc.), where the
  interval rule `(i + 1) % 4 == 0` would call it recurrent; the 35B-A3B's
  `blk.40` is the same case with no array. The tensors in a block are the
  ground truth (`attn_q`/`attn_k` → attention, `ssm_*` → recurrent).
- **MTP / nextn**: `<arch>.nextn_predict_layers` (1 on the 27B and 35B-A3B)
  counts **whole trailing blocks** inside `block_count` (27B: 65 = 64 + 1);
  every tensor of those blocks is MTP, not only the `blk.N.nextn.*` ones
  (those are 0.04 GiB of the 27B's block 64). Flash-Next has no nextn in its
  GGUF (Strata loads `--mtp` from a directory).
- **Experts**: `*_exps` is the routed experts; `*_shexp` (shared expert) and
  `ffn_gate_inp` are dense.
- **Flash-Next keys the card does not name**, which P3-4 needs and P3-3
  must not drop: `attention.compress_ratios` (4 on every full-attention
  layer), `attention.indexer.{head_count,key_length,top_k}`,
  `hyper_connection.*`, `ple.*` and `embedding_length_per_layer_input`; its
  `per_layer_token_embd.weight` is the n-gram table (dense by name, mapped by
  Strata). So besides the typed fields the result keeps every `<arch>.*` KV
  pair raw and every tensor's bytes by name.
- SSM keys on all four: `ssm.{conv_kernel,state_size,group_count,time_step_rank,inner_size}`.
  No file here has a sliding window; the field still exists (scalar
  `attention.sliding_window`, pattern from the arch's own key if present).

### P3-4 estimator

`estimate(model_id, config) -> Estimate` with one term per row of
`scheduler-budgets.md`'s table, per tier. KV per layer: full-attention layers
`n_head_kv × (k_dim + v_dim) × bytes(cache type) × n_ctx`; sliding-window
layers capped by the window; recurrent layers a fixed state × `parallel`. Cache
type from the preset (`ctk`/`ctv`, default f16), `n_ctx` = preset `c`. Strata:
the fixed terms plus the residual its reserve implies (`phased-plan.md`, P3
scope); the expert term is read, not estimated (P3-5). The strong tier implements
because this is the reasoning card; the mid tier's tests carry hand-computed numbers for one
dense and one 3:1 hybrid fixture, and the hybrid must not come out ~4× high. *(Built 2026-10-16 by the 27B against Claude's tests; results in `phased-plan.md`. It reads the preset facts through `ModelCfg.facts`, not `presets.ini`.)*

### P3-5 engine-reported terms and log parsers

*Rewritten 2026-10-18.* Strata's `INFO` facts are served over HTTP now, so
most of the original Strata log parser is gone. What is left:

- **Strata, over HTTP.** `footprint/engine_reported.py`,
  `strata_reported(stats) -> EngineReported` (all MiB). It takes the stats the
  router already reads (`engine_stats.strata_stats`, `extras.engine`: Strata
  serves every `INFO k=v` fact in `GET /metrics`'s `engine` block) and returns
  `expert_slots`, `expert_cache_mib`, `vram_free_mib`, `arena_mib` and
  `context`, each `None` when absent (an older engine, the tier off). No new
  fetch, and no reader of the GPU locks. The committed fixture
  (`tests/fixtures/engine_stats/strata-metrics.json`) carries `expert_slots`
  and `expert_cache_mib` but not `vram_free_mib` or `arena_mib`. *(Done
  2026-10-18: its `engine` block is now the deployed replica's, from `GET
  /status`, with the whole INFO line; `tests/fixtures/README.md` has the
  diff.)*
- **Strata, from its log.** `footprint/strata_log.py`,
  `sizing(log_path) -> Sizing | None`, reading the log the model's JSON names
  (`StrataRef.log`). The log is appended across starts, so it reads only after
  the last `[strata] <ts> engine started:` marker, from the end of the file
  (it is large), off the event loop. It parses:
  - `strata generate: expert cache auto: 19.06 GiB free, 620 MiB reserved
    (+218 MiB for the draft head) -> 7356 slots`: free, reserve, draft head
    and the blob-count slots;
  - the `expert cache N slots, X GiB of VRAM` line after it, which is the real
    size: per-pair sizing under a native pack and a profile gives more slots
    than the auto line;
  - `LOW` (the recommended `--vram-reserve-mib`) and the `WARNING` a
    `reserve_adapted` card prints instead.

  Parse `k=v` pairs and labelled numbers, never positions: 0.1.45's `INFO`
  line gained a `logit_bias=1` prefix. Know that "N MiB reserved" is only
  `--vram-reserve-mib`; the engine's reserve also adds `prefill_mib` and the
  first pipe buffer. Fixture lines are copied out of
  `/opt/strata/strata-swift-iq3_s.log` into `tests/fixtures/strata_log/` by the
  parent (a `/opt` read), at least two starts' worth, so the marker logic is
  tested. *(Done 2026-10-18, `tests/fixtures/strata_log/`: the deployed log
  has no `LOW` or `WARNING` start, so those fixtures are written by hand from
  the deployed engine's format strings. Both are variants of the engine's
  `strata serve: N MiB of VRAM free with everything loaded` line, which every
  start prints, so the free figure after loading is parsed from it too.)*
  The `[strata] note: ... MiB of VRAM free` line is not parsed: it is
  serve's stdout (it lands in the router's log), conditional, and repeats
  `vram_free_mib`.
- **llama.cpp.** `footprint/fit_parse.py` parses `llama-fit-params` output
  (`tests/fixtures/fit/*.fit.txt`): the `common_params_fit_impl: projected to
  use N MiB ...` lines per device, in the estimator's term names where the fit
  names them. It recognizes `failed to fit params to free device memory:
  n_gpu_layers already set by user ..., abort` (what every deployed worker logs
  under `ngl = 99`; the line also reaches the router's stderr tail) as "no
  oracle data", not an error.
- `estimate()` stays pure over the config and the files. The engine-reported
  terms (`mib` None, source `engine (P3-5)`) are filled in by P3-6's join, not
  by the estimator.

Tests are mechanical against the fixtures (the 27B writes them), and Flash-Next
can pick the fixture lines.

### P3-6 the footprint, served

*Rewritten 2026-10-18.* Per model, the response carries:
- `projected`: P3-4's terms per tier;
- `measured`: P3-2's last, p95 and max per tier;
- `correction`: an EWMA of measured over projected VRAM, α = 0.2, updated per
  sample;
- `engine_reported`: P3-5.

At the top level it carries `unattributed` per card and `device`, the sysfs
used and total. Where it is served:
- **`GET /router/footprint`** returns the whole thing.
- **`GET /status`'s model rows** gain a short `footprint` block (projected
  VRAM, p95 measured, correction), since `/status` is what the dashboard and
  the fleet poll.
- **`/metrics`** gains `llama_router_footprint_*` gauges per model and tier.
- All three are `client` scope (P2.8-3).

The exact JSON shape is fixed in the card's tests before implementation.

Constraints the code imposes:
- **Nothing derived from the config is cached across a reload.** Compute
  `estimate()` per read through a GGUF reader cached by file version (the
  `read=` seam, `estimate.py`), the way `MetaCache` caches its rows.
- **The sampler's window outlives a reload.** It is keyed by model id and
  nothing tells it about a reload. When a model is in `ConfigDiff.affected`,
  drop or mark its samples, so the correction compares like with like. That
  needs a hook from `LLMRouter.reload()`.
- **The EWMA needs a per-sample hook** in the sampler. `main.py`'s loop only
  calls `sample()`.
- **The contract test runs the real `main.py`** (`fake_boot`), so the sampler
  samples the fake replicas and the host's real `/sys/class/drm`. Make the
  sysfs root injectable (an env var or a `main` parameter, like
  `HISTORY_DB_PATH`), so `device` and `unattributed` are deterministic over
  the fake. `measured` is empty only while nothing is loaded.

### P3-7 fit-oracle diff

*Rewritten 2026-10-18.* `scripts/fit-diff.py`: for each llama.cpp model, run
`llama-fit-params` with the model's args as the router would hand them over.
- The args are the engine `defaults` and the model's `[args]`, through the
  router's own view (`ModelCfg.merged_args()`), minus `ngl`, which aborts a
  fit.
- The env is `Placement.replica_env` plus the engine `env`.
- The binary is `llama-fit-params` beside the engine's `binary`
  (`/opt/llama/{vulkan,rocm}/bin`).
- It runs against the free VRAM of an empty card, parses the projection with
  P3-5, and prints it beside P3-4's estimate, term by term.

It loads nothing through the router, but the **run** touches the GPU, so it is
a hardware step. That run also replaces the fixtures' models. The committed
fits are the 27B IQ3_S-mtp and the 35B-A3B Nail file, neither on disk any more,
and Coder-Next, the only one still deployed. gpt-oss-20b has none. Fresh fits
for the deployed files and presets (the 27B Q5_K_M at `c` 100000 / `np` 2
with `ngram-mod,draft-mtp`, the 35B-A3B UD-Q4_K_S at `c` 250000 / `np` 5,
Coder-Next, gpt-oss-20b) go in beside the old ones, which P3-4's tests pin.

### P3-8 dashboard + docs

The `/dash` model rows (live since `8bf735b`) and their replica popover show
the footprint from `/status`: projected vs p95 measured VRAM, the correction
factor and `unattributed`. They poll nothing new: `test_web_ui.py` requires
every fetch to be a router route. Then the README (the endpoint and fields),
CLAUDE.md (the new modules, the footprint block) and `phased-plan.md` status.

## After the build (Andrew / Claude)

1. Deploy, then the one-shot exit checks as `phased-plan.md`'s P3 states them
   since 2026-10-18 (Strata's nonzero VRAM is already met):
   - KV per architecture against the fresh fits, for a 3:1 hybrid and the
     sliding-window gpt-oss-20b;
   - the n-gram table as mapped, read beside `arena_mib`;
   - the expert term against `expert_cache_mib`;
   - the sizing lines parsed.
2. Collection by sample count. Each model is loaded ≥ 10 times across warm and
   cold, at varied context fill. Fix P3.5's gaps first:
   - the queue wait counted in `total_s`;
   - Flash-Next's second shard missing from the residency and from the cold
     DONTNEED;
   - the 1 s poll quantization.

   `scripts/benchmark-prompt-cache.py` reloads through `/models/*`, so it
   needs an admin key and no lease on the model.
3. Results into `phased-plan.md`, then P4.
