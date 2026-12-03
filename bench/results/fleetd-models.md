# Local model characterization for fleetd (from the 2026-11-05/06 role bench)

Replaces the table in `cc-orchestrator-mod/DESIGN.md` §12 (which still names Ornith, removed 2026-10-15). Evidence and method: `bench/results/REPORT.md` in llama-server-router.

| Model | Use | Notes |
|---|---|---|
| Qwen3.8-27B (IQ4_XS, 3 × 128Ki) | implement, test-write, fix, review (first pass), triage, QA defect list; fiction edit, continuity, chapter review, reviser, review writer, bible updater; local judge pre-screen | Best all-round. Served as IQ4_XS since 2026-11-06: 3 slots × 128Ki, ~53 tok/s alone, ~70 total at 2 users (the 3rd slot adds parallelism, not throughput). Weights fully in VRAM; host RAM is the prompt cache (`cache-ram` 24 GiB cap, ~18 GB under load). Quick to swap in. Ignores word limits: give hard caps and check them |
| Qwen3.8-Flash-Next-Q4 | test-write, implement, fiction drafts, reviser; review at xhigh | Equal to 27B on implement/fix, slightly better on tests and drafting. **Reasoning effort:** medium for every role except review, which gets xhigh (0.63 → 0.94; 2026-11-25 run, REPORT.md "medium vs xhigh"). Elsewhere xhigh is ~2.8x slower for no gain, and it overruns word limits and cuts drafts short. 1 slot, ~72 tok/s. Holds ~40 GB host RAM (Strata) and is slow to swap in; with a test session alongside it the box ran short of memory |
| Qwen3.8-Flash-Next (IQ3_S) | as Q4 | Same results as Q4 within noise on agentic work; ~12% faster; the IQ4_XS quant is preferred for quality (Andrew) |
| Gemma-4-31B | bible summarizer, copyedit, fix, triage | 2 slots × 64k, but the 2nd slot adds no throughput (~46 tok/s total). Weak bible updater (0.19). Host RAM 39–42 GB under load: rein in `cache-ram` before deploying. Writes small test suites (12–13 tests per card) |
| Qwen3.6-35B-A3B | fast triage, continuity, short single-shot checks | Fastest useful model (~158 tok/s alone, 5 slots). Its 50k slot and 16k output cap end long agentic sessions (P3-3 implement failed twice) |
| gpt-oss-20b | none recommended | Fastest (165 tok/s) but weakest on every fiction role; agentic sessions end on malformed harmony tool calls |
| Qwen3-Coder-Next | none recommended | Fixes fine, but slow: P3-3 implement timed out twice; ROCm worker segfaulted once |
| Devstral-Small-2 | none recommended | Reviewer 0.77, but slowest (29 tok/s) and hung on P3-3 implement |
| Heretic | content other models refuse | No model refused the bench's gory scene; sexual content untested |

## `endpoints.json` per-model fields (proposed values; the classes are fleetd's call)

`max_parallel` is the most users at which per-stream decode stays useful at short context, from the speed sweep. `speed_class` and `quality_class` use a proposed 3-step scale (fast/medium/slow at ≥100 / 40–100 / <40 tok/s alone; quality A = best local in most roles, B = good in some roles, C = not recommended).

| Model id | max_parallel | speed_class | quality_class |
|---|---|---|---|
| Qwen3.8-27B | 2 (3 slots; 2 for throughput) | medium | A |
| Qwen3.8-Flash-Next-Q4 | 1 | medium | A |
| Qwen3.8-Flash-Next | 1 | medium | A |
| Gemma-4-31B | 1 (2 slots; no throughput gain) | medium | B |
| Qwen3.6-35B-A3B | 4 (5 slots) | fast | B |
| gpt-oss-20b | 4 (5 slots) | fast | C |
| Qwen3-Coder-Next | 1 | medium | C |
| Devstral-Small-2 | 1 | slow | C |
