# Model and config benchmark plan

**What changed:** 2026-10-22 09:02 -05:00. First version. This is a plan only; nothing has run.
**Human section checked:** 2026-10-22 09:02 -05:00

## Read this first

- **Status:** a plan to run later. Each phase takes the GPU for hours, so ask Andrew before starting each one.
- **It answers two separate questions.** How fast is each config (one per model file)? And what is each set of weights good at, at each thinking level? Two configs of the same weights (the planned 27B-256k and 27B-50000) need speed runs only.
- **Its output is a results file that ESA and fleetd read.** ESA uses it to build its profiles. fleetd uses it to choose a profile for each agent type, to fill its `speed_class` and `quality_class` fields (nothing reads them yet), and to replace its hand-written model table.
- **First step:** a thinking-level sweep on the 27B's implement tasks. It is small, it sets the default thinking level for the variant entries, and it builds the harness the later phases reuse.
- **Needs Andrew:** the values `speed_class` and `quality_class` take (fleetd's call); the recording gaps in ESA and fleetd (below), which must be fixed before the real-traffic phase means anything; and whether to dig up why `kv-unified` was dropped.

## Why

Today a person picks every ESA profile and fleetd agent type by impression. fleetd's model table (its `DESIGN.md` §12) was written by hand and already names a model the router no longer serves. The October fast-tier bench (2026-10-10 to 10-15) found three things that shape this plan. The task's inputs mattered more than the model. Two runs per cell were far too noisy. And scoring against a fixed reference shape cost models points they hadn't earned.

## What gets measured

| Part | Run for | Answers | Cost |
|---|---|---|---|
| **Speed sweep** | every model file (each `c` / `np` / quant / engine) | tok/s by context depth and by user count, time to first token, VRAM, energy per token, load and swap cost | cheap, deterministic, overnight |
| **Quality suite** | each set of weights × thinking level | what the model is good for, per task class | GPU-heavy; needs repeats |
| **Equivalence check** | same weights on two engines, or two quants of one model | whether they compute the same thing (KLD: how far one model's next-token probabilities drift from a reference's) | cheap once a reference exists |
| **Real traffic** | every ESA job and fleetd attempt, ongoing | what works on the actual work | free once recorded |

The rule that keeps the matrix small: **quality depends on the weights and the thinking level; speed depends on the config.** Never run the quality suite twice for two files that point at the same weights.

## Quality task classes

| Class | Score | Answers |
|---|---|---|
| **Implement against tests** | tests passing, iterations, wall time | who implements |
| **Long context** (find and connect facts across this repo at 50k / 100k / 200k tokens) | accuracy against an answer key | whether a long-context entry earns its speed cost |
| **Tool-use reliability** (from real sessions) | malformed calls, loops, output-cap hits per 100 turns | who can run unattended |
| **Thinking-level sweep** (the implement tasks at each level) | pass rate against tokens spent | each entry's default thinking level |

Review is left out: in the October bench no local model kept a single real finding under any prompt.

## How the results reach ESA and fleetd

1. Each run appends rows to the results file: speed rows per config, quality rows per weights × thinking level.
2. A summary step reduces them to one line per **frontier point**. For a task class, a config is on the frontier when no other config both passes more often and finishes sooner, with queueing and swaps counted.
3. **ESA profiles:** a profile is a model id plus a thinking level and sampling, so each frontier point becomes a candidate profile, and its description says what it is good for.
4. **fleetd:** each agent type names one profile. `speed_class`, `quality_class` and `max_parallel` are filled from the speed and quality rows, and the table's "Use" column comes from the frontier.

## Phases

1. **Prerequisites:** the variant model files, the harness and its sandbox, the result-file format, and the recording gaps in ESA and fleetd.
2. **Speed sweep** over every deployed config and the planned variants.
3. **Thinking-level sweep** on the 27B's implement tasks (the first quality run).
4. **The rest of the quality suite**, across the remaining models.
5. **Equivalence checks:** Flash-Next IQ3_S vs Q4_K_M; Qwen3.6-35B-A3B on Strata vs llama.cpp.
6. **Real traffic:** ongoing once the recording gaps are fixed; it re-checks the frontier and replaces the bench where they disagree.

## Open questions

- What values `speed_class` and `quality_class` take. That is fleetd's design; this plan only supplies the numbers.
- Where the results file lives, so that two other projects can read it (proposed below).
- Why `kv-unified` was dropped (no note survives), and whether a larger `c` is slow in itself or only when VRAM is nearly full.
- Whether Flash-Next Q4_K_M stays deployed: it reads experts from the SSD on this box (below).

<!-- agents: read the whole file. Humans can stop here. -->

## Agent detail

### Configs under test (as deployed in `/opt/llama-server-router/configs/models/`, 2026-10-22)

| Id | Engine | Weights | Shape | Thinking levels (`[openai.reasoning_effort].options`) |
|---|---|---|---|---|
| Qwen3.8-27B | vulkan | Swift 1.5 Q5_K_M + mmproj on the CPU | `c` 100000, `np` 2, q8 KV, MTP n-max 2 + ngram | low / medium / xhigh (default medium) |
| Qwen3.6-35B-A3B | vulkan | unsloth UD-Q4_K_S (MTP) | `c` 250000, `np` 5, q8 KV, MTP n-max 3 | high only |
| Qwen3.8-Flash-Next | strata | Swift 1.5 GSQ-RCO IQ3_S (78 GiB) | `--max-context` 262144, int8 KV, `--kv-resident` 32768, `parallel` 1 | low / medium / xhigh |
| Qwen3.8-Flash-Next-Q4 | strata | Swift 1.5 Q4_K_M (111 GiB) | the same, but no `--ple-gguf` (unexplained) | low / medium / xhigh |
| Qwen3-Coder-Next | rocm | unsloth UD-IQ4_XS, `n-cpu-moe` 26 | `c` 393216, `np` 2, `kv-unified`, 200000 per slot | none |
| gpt-oss-20b | vulkan | unsloth UD-Q6_K_XL | `c` 655360, `np` 5 | low / medium / high |

Quality cells: 27B × 3 levels, 35B × 1, Flash-Next IQ3_S × 3, Flash-Next Q4 × 3 (only if the equivalence check shows a real gap), gpt-oss × 3, Coder-Next × 1. The variants below add speed cells only.

**Planned variants** (each is its own model file, so its own id; only one can be loaded on the R9700 at a time, so switching between them is a full reload that also loses the host prompt cache):
- **27B long:** `np` 1, with `c` set to what the harness really uses (pi's `contextWindow` is 200000), not 262144. Andrew measured that a larger `c` is slower even when little of it is in use, so every unused token of `c` costs speed. The estimator puts `c` 262144 at about 29.5 GiB of 32.
- **27B parallel:** `c` 150000, `np` 3 (3 × 50k, about 25.8 GiB by the estimator); 4 slots is about 27.8 GiB.
- **Flash-Next IQ3_S parallel:** `"parallel": 2` with `--batch-mtp` in the JSON's `args`. A Strata variant needs its own JSON, with `model_name` equal to the new id and its own `log` path (the loader checks the id). Strata recommends slots only where the experts mostly fit in VRAM; IQ3_S's VRAM expert hit rate is about 97%, so it is plausible. Each slot comes out of the expert cache: only about 380 MiB of VRAM is free after load, and a slot takes 0.56 GiB at 32K.
- **Qwen3.6-35B-A3B on Strata:** UD-Q4_K_XL (Strata names that file), `"parallel"` 3 at 32K is what Strata's setup offers on 32 GB. Strata keeps fp32 KV, about 45 KB per token per slot (1.5 GB at 32K, about 5.6 GB at 128K), against llama.cpp's q8 5 × 50k in 24.6 GiB. Strata's own R9700 numbers (134 / 207 / 275 tok/s at 1 / 2 / 4 users with `--batch-mtp`) and Andrew's llama.cpp numbers (197 / 261 / 303 at 1 / 2 / 5, 2026-10-13) come from different harnesses and must not be compared until both run through this sweep.

The VRAM figures come from `footprint.estimate` (`misc` unknown). Recompute them with the current files before loading anything: build a scratch `router.toml` and model directory and call `estimate(model_id, load_config(...))`.

### Speed sweep

- **Run everything through the router, using a dedicated client key per arm.** History rows then carry `key_name`, and their `prompt_n`, `cache_n`, `predicted_n`, `prompt_ms` and `predicted_ms` columns are the measurements. Exclude the arm's own rows from anything that reads history for real traffic, as `scripts/thrash-test.py` does with its gap source.
- **Context depth:** 0, 8k, 32k, 100k, 200k (each capped at the config's per-request window). Use prompts with no prefix in the cache (`cache_n` 0), plus one pass that revisits a prompt to measure cache reuse (`scripts/benchmark-prompt-cache.py` covers that pass).
- **Users:** 1 up to `np` (or the Strata `parallel` count) concurrent streams. Record per-stream and total tok/s, and time to first token at the median and the slowest.
- **VRAM:** `GET /router/footprint` gives measured p95 against the projection. **Energy:** `/router/gpu` power history over the arm's time window, divided by tokens.
- **Load and swap cost:** `scripts/benchmark-load-cost.py` (warm and cold). `scripts/thrash-test.py` covers a pair of models that alternate (two variants of the same weights are exactly that case).
- **Andrew's "bigger `c` is slower" observation:** compare two `c` values that both leave several GiB of VRAM free before calling it intrinsic, since a nearly full card is the other suspect. This also bears on why `kv-unified` (one large shared pool) was dropped.
- **Flash-Next Q4_K_M:** its JSON's 35 GiB `--resident-budget-gib` is full, and the log shows thousands of expert reads from the file (`/opt/strata/strata-swift-q4_k_m.log`: "blob reads") and an 84–95% VRAM hit rate. The files are 111 GiB; Strata says this quant class needs about 88 GB of RAM to keep every expert there, and the box has 59 GiB. Strata measured only 8–16% between IQ3_S and UD-Q4_K_XL on an R9700 with enough RAM, so most of Andrew's measured gap (35% decode, 50% prefill) is the SSD. Arms worth one row each: a higher `--resident-budget-gib` in small steps (the 2026-10-11 out-of-memory crash is the warning), a lower `--max-context` (its KV beyond the 32K window takes pinned RAM).

### Quality suite

- **Implement against tests** reuses the implement test built in October and never run: `tools/mkimpl.sh` and `tools/score-impl.sh` in `~/archive/p3-bench-2026-10/p3-bench.tar.zst`, plus Sonnet's test drafts (the ST-* trees, in `p3-bench-runs-D-ST-trees.tar.zst`; 100% kills on all four runs). Tasks are past cards from this repo's history: the commit before the implementation, the card, and the finished tests. Use cards that passed review, since card defects confounded everything downstream in October. Score tests passing and iterations; there is no adapter or shim, because the tests define the interface.
- **Repeats:** about 5 tasks × 5–8 repeats per cell, the same tasks and seeds for every arm, the deployed sampling. Report bootstrap intervals, not means. Settle every scoring rule before the first run (October needed rulings mid-run).
- **Output cap:** decide pi's cap up front. The 16384 default killed whole runs in October; the 27B and Flash-Next files set `max_output_tokens` 16384 and `reasoning_budget_tokens` 16384 (Flash-Next).
- **Thinking levels:** read them from the router (`/v1/models`, `reasoning_effort` options), since ESA rejects a level the router does not list (`external-subagents/src/engine.ts:177-179`). A profile's default thinking level is the lowest one whose pass rate sits inside the best level's interval.
- **Long context:** an answer key of 20–30 facts spread across this repo's source and docs, with questions that need two or more of them together, asked at 50k / 100k / 200k of padding taken from the repo itself. Run it on each set of weights at its default level, and through the long variant only to confirm the cap is not the limit.
- **Tool-use reliability:** mined from the pi session JSONL of ESA jobs (`~/.local/state/external-subagents/jobs/<id>/`, 54 jobs as of 2026-10-22) and of the quality runs: malformed tool calls, repeated identical calls, and output-cap hits per 100 turns.

### Equivalence checks

- **KLD:** `tuning-2026-10-13/quality/run.sh <label> <gguf> base` (unpacked in `~/archive/p3-bench-2026-10/`). The 76 GB of reference logits were not kept, so the first run regenerates them.
- **A corpus of thinking traces** (proposed in October, never built): agentic traces from pi `session.jsonl` files. Wiki and code text could not tell the Swift quants apart, because Swift's fine-tune changes how the model thinks, which is exactly what that text never exercises. Build it once and reuse it for every quant and engine comparison.
- **Strata vs llama.cpp on the same 35B weights:** KLD over the same corpus, then the speed sweep. Strata states that every slot's tokens equal the same request run alone (greedy), so batching is not expected to change the text.

### Results file (proposed; settle in phase 1)

- **Location:** proposed `bench/results/` in this repo. Raw rows go in `<date>-<arm>.jsonl`, and a reduced `summary.json` is what ESA and fleetd read. Both consumers run on this host; fleetd reads its config from `~/.config/fleet/`, so it could instead symlink or copy the summary there.
- **Speed row:** `{kind: "speed", model_id, config_hash, engine, depth, users, prefill_tok_s, decode_tok_s, ttft_s, vram_mib, j_per_token, run, ts}`. `config_hash` is the model file's spawn shape (the router already hashes a Strata JSON), so a row goes stale when its file changes.
- **Quality row:** `{kind: "quality", weights, model_id, thinking, task_class, task, rep, passed, tokens_out, wall_s, run, ts}`.
- **Summary line:** `{task_class, model_id, thinking, pass_rate, ci: [lo, hi], wall_s_p50, frontier: bool}`, plus one speed block per model id.
- **What ESA needs from it:** ESA's `Profile` is `{model, kinds, thinking, sampling, description}` (`external-subagents/src/config.ts:17-28`). A frontier line gives `model` and `thinking`; `kinds` follows from the task class (implement → `code`, long-context facts → `research`); `description` states the class and the numbers. ESA has no built-in profiles; the user config now has `implement` (27B, medium) and `scaffold` (Flash-Next, medium).
- **What fleetd needs from it:** its profiles are its own `~/.config/fleet/esa-profiles.json` (`cc-orchestrator-mod/DESIGN.md:647`; that file does not exist yet, and the example agent types name `fix` and `flash`, which no file defines). `endpoints.json` holds per model `max_parallel`, `speed_class` and `quality_class` (`fleetd/src/config/schemas.ts:42-43`, unread). `DESIGN.md:709` (§12b, deferred) already asks for "model benchmarking tasks that refresh `speed_class` and `quality_class`". `max_parallel` follows from the user-count curve: the most users at which per-stream decode stays above a floor fleetd chooses.
- **fleetd's table is stale:** `DESIGN.md:655-662` lists Ornith-1.5-35B. Ornith was a bench-only entry, removed from `/opt` on 2026-10-15; its weights are still in `/srv/ai/models`. The summary replaces that table.

### Recording gaps (phase 1 prerequisites, owned by the consuming projects)

The real-traffic phase cannot attribute outcomes without these:
- **ESA `job.json` does not keep `thinking` or `sampling`** (`external-subagents/src/types.ts:223-256`); only the profile name, which can change later. Record the resolved values per job.
- **ESA emits per-request timing and usage only as live events** (`job.ts:694`, `job.ts:829`). Persist them, or join the router's history rows by key and time window (crude when two jobs overlap). A cleaner join would be the router recording a per-request job or conversation id; the router keeps no such column today, so that would be a router change.
- **Neither project records whether a job's branch was merged.** ESA leaves cleanup as a manual command (`types.ts:176`). fleetd's `attempts` table has outcome `done | blocked | gave-up` (`store/schema.sql.ts:103-124`), but merging is a pipeline-level fact. Merge, or reviewer acceptance, is the outcome signal real traffic needs.
- **fleetd's `usage` table may not receive local-model tokens** (no writer was found outside `store/usage.ts`). Check this.
- **fleetd's build status:** no `delegate` call was found yet (`main.ts:104` creates the engine). Real traffic from fleetd starts only once it runs local jobs.

### When it may run

- Every phase except mining real traffic takes the GPU. Do not overlap with the P3/P4 build loop (memory `p3-unattended-card-loop`) or with ESA jobs Andrew is relying on. Hold a P2.7 lease on the model under test (`POST /router/leases`, admin or client key) so that ESA jobs get `model_busy` with its facts instead of evicting the bench. ESA yields on its own after holding the GPU for `min_hold_s` 120 s.
- Ask Andrew before each phase and before any edit under `/opt`. Unattended runs need allow rules set beforehand; the auto-mode classifier ignores approval given in chat (memory `auto-mode-needs-allow-rules`). Start the router in a named app Terminal tab (memory `router-in-watched-terminal`).
- Variant model files go into `/opt/llama-server-router/configs/models/` and need a reload. Claude has no admin key, and the tty router must never get SIGHUP (memory `temp-admin-key-needs-andrew`).

### Hazards from October (each was hit and fixed then; keep the fixes)

- Run each session in the bubblewrap sandbox (`tools/sandbox.sh`), in a standalone repo (`tools/mkrun.sh`), not a worktree sharing refs: a model escaped a string guard through a symlink and edited the dev checkout.
- Give each run its own venv: a dev venv's pip shebang pointed at `/opt`, and a candidate installed packages into production.
- Cap memory with `systemd-run --user --scope -p MemoryMax=… -p MemorySwapMax=0` (10G per session, 6G for scoring): an unbounded script took down the app, the router and the driver on 2026-10-11.
- Wrap every pytest in `timeout`: hung asyncio runs, and a contract fixture leaked about 96 router processes during scoring.
- Give each session a context window no larger than the slot it lands on: pi's 200k against 128k slots overflowed.
- False guard blocks change behaviour as well as costing time: a Flash-class model routes around a refusal instead of retrying.

### Rejected alternatives

- **Scoring against a fixed reference shape** (October's adapter): the shims needed judgement and drifted, and raw scores of 0 sat beside adapted scores of 60–90. Tests that define the interface remove the adapter.
- **Running the quality suite per model file:** the variants share weights, so it would double the GPU hours and measure nothing new.
- **Comparing quants with quality tasks:** the task noise (spreads of 50 points within a cell) swamps a quant gap that KLD measures directly.
- **Local models as judges:** none kept a real finding in October's review arms. Where a class has no tests, a Claude judge with a rubric is the fallback, and its scores are labelled as judged.
- **Public benchmarks:** they don't match the roles ESA and fleetd hand out, and they are likely in the training data.
