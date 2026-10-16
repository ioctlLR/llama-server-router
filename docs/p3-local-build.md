# P3 + P3.5 built by the local models

The local models build P3 (footprint, advisory) and P3.5 (reload cost) through
the deployed `/opt` router. That build is also the P2 soak traffic and, once the
recorders land, the first P3/P3.5 data. Scope and exit criteria are in
`phased-plan.md`; the ledger and terms are in `scheduler-budgets.md`. This file
is the work breakdown: which model does which step, and why each step changes
models.

## Roles

The Order table names **tiers**, not models; `TIERS` in `scripts/p3-session.py`
maps each tier to the model serving it, so a model swap is one line there. All
three models pin GPU 0 at `MAX_MODELS_PER_GPU = 1`, so **every change of tier is
a swap** (measured: 27B ~4-8 s, 35B-A3B ~9 s cold, Flash-Next ~17-23 s; the
`loads` table records every one since the 2026-10-10 deploy).

| Tier | Model now | Engine | Why this tier | Role |
|---|---|---|---|---|
| strong | `Qwen3.8-Flash-Next` | Strata | strongest (~Haiku); 200k context, ~63 tok/s | **Reviewer** of most cards; implementer of the cards that are mostly reasoning (fdinfo investigation, KV math) |
| mid | `Qwen3.8-27B` | llama.cpp Vulkan | thinking, tuned for low token use; fully in VRAM, ~40 tok/s; best of the three on agentic, tool-use and coding benchmarks; 200k per slot | **Implementer** of most cards; writes the tests that need reasoning |
| fast | `Qwen3.6-35B-A3B` | llama.cpp Vulkan | MoE (~3B active), thinking, so the thinking costs little wall time; the preset's sampling (temp 0.6, top-p 0.95) is Qwen's thinking-mode set; fully in VRAM; 200k per slot, 3 slots | **Test writer** from the card's spec; reviewer of P3-4. Writing tests from a spec is reasoning work: P3.5-2's non-thinking tests missed spec cases Claude had to add |
| fast-nothink | `Qwen3.6-35B-A3B` | llama.cpp Vulkan | the same model with thinking off and Qwen's non-thinking sampling (temp 0.7, top-p 0.8, sent per request) | **Implementer** of the fully specified cards (parsers against fixture lines, endpoint wiring, dashboard, docs), and so their fix rounds |

The roles were first assigned the other way round (27B as the
instruction-follower, Coder-Next as the coder); card P3.5-1 ran that way, and
Coder-Next's implement session misread `mincore(2)` and stalled. From P3.5-2 on
the table uses the tiers above. The fast tier has since moved from
`Qwen3-Coder-Next` (Qwen3, llama.cpp ROCm, partly in system RAM, ~25 tok/s) to
`Qwen3.6-35B-A3B`. Coder-Next stays in `/opt`'s config as a non-tier model: it
is the only ROCm engine, and P3-0's hardware step needs it loaded for the ROCm
case. If it ever leaves the config, run another model on the ROCm build first.

## Why the model changes

Each card runs the same phases, each as a **fresh session** on the named
model (fresh context also suits the small models):

1. **Tests** (the card's tests tier): write failing tests from the card's spec alone, without
   seeing an implementation. Tests written by the implementer test what was
   built, not what was asked. The session does not commit: Claude reviews the
   tests against the spec, fixes them up if needed, and commits them.
2. **Implement** (the card's implementer): make the tests pass. No test edits
   except to fix one that contradicts the spec, said so in a comment beside
   it. No commit.
3. **Review** (strong, or another tier where strong implemented): the
   uncommitted work against the spec. A model does not review its own diff.
   The reviewer owns the tests and only the tests: each defect becomes a test
   that fails on the tree (an invariant in the Hypothesis machines where the
   defect is one case of a rule, with the found sequence pinned beside it),
   and the finding in `docs/reviews/<card>.md` under `## Round <n>` names those
   tests, the file:line and why it matters, not the fix. Probes are written
   into `tests/stateful/` from the start, and a later round reads only the
   latest round of the review file: the suite checks the earlier outcomes. A
   round with no findings commits the work, the tests and the review file.
4. **Fix** (the implementer): make the latest round's tests pass by changing
   the implementation, never the tests, and append the outcome under each
   finding. A test it thinks is wrong stays failing with `Outcome: disputed`,
   and the next review round corrects it or says why it stands. No commit; the
   next review round checks the outcomes and the whole of the work again.

The split is there because prose findings were lossy: the reviewer built its
repros as scripts in `/tmp` and threw them away, the fixer rewrote them as
pins of its own reading, and twice an `Outcome:` its own pins passed was not
true (P3.5-2 rounds 3 and 5). A failing test the fixer cannot edit pins the
defect, and it cannot be a misremembered claim.

Review and fix alternate until a review round finds nothing, so a second or
third round is the same two commands again, not a new phase.

That is three or four swaps per card, about 40 over the plan, each one a
recorded load once card 1 lands. The swaps are not an artifact: they are the
separation between who specifies, who builds and who checks.

## Guardrails (put these in every session's prompt)

- Work in `~/src/vendor/llama-server-router` on branch `p3-footprint`. **Never
  touch `/opt`, never restart or signal the router**: the session runs on it.
- Run only `.venv/bin/python -m pytest tests -m "not gpu"` (the repo's own
  venv). A new dependency goes in `docker/requirements.txt` (or
  `tests/requirements.txt`) and is installed into that `.venv` only; `/opt`'s
  venv gets it at deploy.
- **Never** run `pytest -m gpu`, `run_tests.sh`, `scripts/benchmark-*.py`,
  `scripts/soak-exercise.py`, or anything else that loads or unloads a model,
  or calls `/models/load`, `/models/unload` or another model's chat endpoint:
  they take the GPU from the session's own model.
- Do not add `.hermes.md` or `AGENTS.md`: Hermes loads only one project context
  file, and these sessions rely on `CLAUDE.md` being that file (pi loads
  `CLAUDE.md` natively; the same rule keeps the two agents on one file).
- A claim about this box (filesystem, user id, kernel or driver behavior) goes
  into a test, comment or commit message only with the command that showed it
  and its output, run with the terminal tool in this checkout. The first
  session reported uid 0 and DONTNEED dropping pages on `/tmp`; the box runs
  as uid 1000 and `/tmp` is tmpfs, where DONTNEED drops nothing.
- Stay inside the card. If the spec is wrong or something outside it blocks
  you, stop and say so in your final message (a reviewer: in the review file)
  instead of redesigning.
- Cards run **one at a time**. Two sessions on different models alternate
  swaps on every request; that is P4's thrash test, not build traffic.
- Commit only when your phase says to: the one commit a session makes is a
  review round with no findings committing the card's work, message prefixed
  with the card id, e.g. `(feat) P3.5-1: ...`. The commit style is the repo's
  (`(feat)`, `(test)`, `(fix)`, `(docs)`).
- Deploys to `/opt` and the hardware steps are done by Andrew or Claude, never
  by a session.

## Order

Recorders first, so every later swap and load is data.

| # | Card | Tests | Implement | Review |
|---|---|---|---|---|
| 1 | P3.5-1 page-cache residency | mid | fast | strong |
| 2 | P3.5-2 load-event recorder | fast | mid | strong |
| — | **deploy** (cards 1-2), **done 2026-10-10** (`452b6d7`); every later swap is recorded | | | |
| 3 | P3-0 fdinfo probe (gate) | — | strong | mid |
| — | **hardware**, **done 2026-10-10** (gate passes on all three engines): probe with `--dump` while 27B and Coder-Next are each loaded, fixtures into `tests/fixtures/proc/`; `llama-fit-params` once per llama.cpp model on an empty card, output into `tests/fixtures/fit/` | | | |
| 4 | P3-1 process-tree ledger | fast | mid | strong |
| 5 | P3-2 footprint sampler | fast | mid | strong |
| — | **deploy** (cards 3-5), **done 2026-10-10** (`0664e96`, by Claude); footprints accumulate | | | |
| 6 | P3-3 GGUF reader | fast | mid | strong |
| 7 | P3-4 estimator (weights, KV per layer, buffers) | mid | strong | fast |
| 8 | P3-5 engine log parsers | mid | fast-nothink | strong |
| 9 | P3-6 `GET /router/footprint` | mid | fast-nothink | strong |
| 10 | P3-7 fit-oracle diff script | fast | mid | strong |
| 11 | P3-8 dashboard tile + docs | — | fast-nothink | strong |
| — | **deploy** (no new runtime dependency: P3-3 parses GGUF itself); hardware exit checks; collection | | | |

Card 3 is a gate: if fdinfo does not report a Vulkan `llama-server`'s VRAM,
cards 4-5 change and the session stops and reports instead of building.

## Running a phase

The router must be up (`/opt`, started by hand with `run.sh`). Sessions run
under pi: `pi-local-models` (`~/.pi/agent/local-models.json`) discovers the
router's models as provider `local-model`, and two extensions in
`~/.pi/agent/extensions/` do what Hermes's toolsets did: `todo.ts` (pi's own
example, the `todo` tool) and `p3-guard.ts`, which enforces the Guardrails
instead of asking the model to remember them. The guard activates on `P3_CARD`
and blocks the GPU-taking commands, `/opt`, process signals, history-rewriting
git, writes to `AGENTS.md`/`.hermes.md`/`.pi/`, and `git commit` outside a
review phase (`P3_PHASE`); a review writes only `tests/` and its review file
in the repo, and a fix nothing under `tests/` (its write/edit tools and shell
redirects; the launcher snapshots `tests/` when a fix starts and tells the next
review which files changed anyway). A tier's thinking and sampling reach
requests through the guard too (pi has no command-line knob for either):
`P3_THINKING=off` makes it send `chat_template_kwargs.enable_thinking=false`,
and `P3_SAMPLING` (JSON, e.g. `{"temperature": 0.7, "top_p": 0.8}`) is merged
into every request body, which llama.cpp prefers over the preset's sampling;
the launcher sets both from `TIERS` (`fast-nothink` uses both). Hermes takes
only `--reasoning`, so `--hermes` runs a tier's sampling at the preset's. `--hermes` runs
the phase under Hermes as before (`~/.hermes/config.yaml` provider
`llama-server-router`). Then, on `p3-footprint`:

```bash
scripts/p3-session.py P3.5-2 tests          # fast; then Claude reviews and commits the tests
scripts/p3-session.py P3.5-2 implement      # mid
scripts/p3-session.py P3.5-2 review         # strong; commits if it finds nothing
scripts/p3-session.py P3.5-2 fix            # mid again; then review, fix, ... until a review commits
```

The launcher builds the prompt from this file (the phase's task, the
Guardrails section and the card's section), picks the model from the Order
table through `TIERS`, and starts `pi` in the repo with only the
`read,bash,edit,write,grep,find,ls,todo` tools, the prompt as the first
message, and the session named `<card> <phase> r<round>` (under `--hermes`:
`hermes chat` with `--checkpoints`, the `terminal,file,todo` toolsets and the
tier's `--reasoning` level). It refuses another branch, a phase the card
does not have (`—`), tests or implement on a dirty tree (the previous step is
not committed), review or fix on a clean one (nothing to review), and fix
before a review round. It numbers the round from the `## Round` headings in
the review file. `--print` shows the prompt without starting anything.
`<card> snapshot` retakes the `tests/` snapshot: run it after fixing a round by
hand (no fix session), or the next review reports the previous review's own
test changes as tampering. The
separation between phases is by model and fresh context (pi keeps no memory
across sessions; Hermes's persistent memory may carry something across, which
is acceptable). There is no checkpointing under pi yet: every phase starts
from a commit, so git is the rollback; `pi install npm:pi-hooks` (its
`checkpoint` extension) is the later option.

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
for Strata, every path-valued arg in the `strata-config` JSON that exists
(`--pack`, `--native`, `--ple-gguf`, `--mtp`, `--expert-profile`). Tests against
`examples/` and a temp Strata JSON.

### P3.5-2 load-event recorder

A `loads` table in the history DB (migrated by `init_history_db` like `cache_n`
was): `ts`, `model`, `engine`, `gpus`, `trigger` (`request` | `explicit` |
`reload_after_crash`), `outcome` (`ok` | `failed` | `cancelled`), `error`,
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
`idle` carries `pid`), each tree from P3-1's `measure.tree`/`vram_bytes`/`ram`.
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
dense and one 3:1 hybrid fixture, and the hybrid must not come out ~4× high.

### P3-5 engine log parsers

Two parsers, each pinned by real fixture lines:
- Strata: `expert cache auto: 19.06 GiB free, 620 MiB reserved (+218 MiB for
  the draft head) -> 7356 slots` → MiB-valued fields; the `[strata] note: 512
  MiB of VRAM free with the model loaded` line → `vram_free_mib`. Read from the
  config's `log` file, not HTTP.
- llama.cpp: `llama-fit-params` output, from the real runs captured in
  `tests/fixtures/fit/` at the hardware step (a session never runs a fit: it
  touches the GPU). Note the supervisor's own
  fit pass never runs here: with `ngl = 99` every worker logs `common_fit_params:
  failed to fit params to free device memory: n_gpu_layers already set by user
  to 99, abort`. The parser recognizes that line as "no oracle data", not an
  error.
The mid tier writes the tests (it picks the fixture lines from the logs and
`tests/fixtures/fit/`); the fast tier implements against them.

### P3-6 `GET /router/footprint`

Per model: `projected` (P3-4 terms), `measured` (P3-2: last, p95, max per
tier), `correction` (EWMA of measured / projected VRAM, α = 0.2, updated per
sample), `engine_reported` (P3-5), plus top-level `unattributed` and
`device` (sysfs used/total). Exact JSON shape fixed in the card's tests before
implementation. Contract test over the fake server (measured is empty there;
shape and projected are checked).

### P3-7 fit-oracle diff

`scripts/fit-diff.py`: for each llama.cpp model, run `llama-fit-params` with
the preset's args (minus `ngl`, which aborts the fit) against the free VRAM
of an empty card, parse its projection with P3-5, print it beside P3-4's
estimate per term. Runs without loading anything through the router, but it
does touch the GPU, so the **run** is a hardware step, not a session step.

### P3-8 dashboard tile + docs

A footprint card on `/dash`: per model projected vs p95 measured VRAM, the
correction factor, and `unattributed`. README, CLAUDE.md (new modules and the
endpoint), `phased-plan.md` status.

## After the build (Andrew / Claude)

1. Deploy, then the one-shot exit checks: Strata nonzero VRAM; KV projection
   within tolerance for the 27B (dense) and Flash-Next (3:1 hybrid); the n-gram
   table as mapped, not anon; the Strata sizing line parsed.
2. Collection by sample count: each model loaded ≥ 10 times across warm and
   cold (P3.5's cold is `POSIX_FADV_DONTNEED` on `model_files`, no root
   needed), at varied context fill via `scripts/benchmark-prompt-cache.py`, on
   top of the build's own loads.
3. Results into `phased-plan.md`, then P4.
