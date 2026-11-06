# What each local model is good for: model role bench, 2026-11-05/06

**What changed:** 2026-11-06 16:28 -06:00. Added the 27B IQ4_XS results and the tight-tests prompt variant. All runs are complete.
**Human section checked:** 2026-11-06 16:28 -06:00

## Read this first

- **27B is the best all-round local model.** Counting either quant, it has the highest score, or ties for it, in 12 of the 14 single-shot roles (Gemma leads the summarizer, Flash-Next-Q4 the reviser), and every one of its 15 agentic runs (12 Q5, 3 IQ4) passed the card's tests. Flash-Next-Q4 (Strata) matches it as implementer and fixer and is a little better at writing tests, drafting and revising, but it holds about 40 GB of the box's 60 GB of RAM.
- **27B at IQ4_XS keeps the lead and is the better deployment:** quality within noise of Q5_K_M (better on reviewer 0.88, chapter reviewer 0.77, drafter 0.60; slightly lower on the bible updater and writer), 20% faster (52.6 tok/s alone), and 3 slots of 128Ki instead of 72k. Its one weakness: it ignores word limits (3 of 4 summaries over the limit, scored 0; the one under it scored 0.89, the best summary of the bench). On P3-3 it passed implement in 11 min (53/66 on the reference tests, the best of any model), wrote 30 tests with a 100% kill rate, and fixed the planted bugs in 3 min with no other changes.
- **Local is good enough for:** implementer, fixer, test-writer, triage, the QA defect list, copyeditor, continuity checker, chapter reviewer, reviser, review writer and bible summarizer.
- **Keep on Anthropic:** bible writer, chapter notes, and the chapter drafter unless a weaker first draft is acceptable, since the best local drafter scored 0.60 (27B IQ4, 2 answers). Code review stays with an Opus judge: local reviewers find the bugs the tests already catch and miss almost all the silent ones.
- **Not worth deploying for these roles:** gpt-oss-20b (tool-call format slips end its agentic sessions), Devstral-Small-2 (hung on P3-3), Qwen3-Coder-Next (slow; it timed out on P3-3 twice and crashed once). 35B-A3B is fast and decent single-shot, but its 50k slot is too small for agentic P3-3 work.
- **Decided 2026-11-06 16:40:** `Qwen3.8-27B` now serves IQ4_XS (3 × 128Ki); Gemma's `cache-ram` is 8192; the forward timeouts became `[router]` tunables (`UPSTREAM_READ_TIMEOUT` 3600 s, `UPSTREAM_STREAM_READ_TIMEOUT` 600 s; in the dev checkout, not yet deployed); ESA and fleetd import `esa-profiles.json` and `fleetd-models.md`.

## Recommended assignment

Scores run 0 to 1. Single-shot roles are Opus-judged or scripted, from 2 items × 2 repeats; agentic roles are pi sessions on two real cards from this repo, P3-1 and the harder P3-3. Andrew's preference for 27B over Flash-Next (RAM) is applied where the two are close.

| Role | Pick | Also good | Evidence |
|---|---|---|---|
| test-writer | **27B** | Flash-Next-Q4 | Mutant kill rate: 27B 78 / 90 / 100%; Flash-Next 100% on all 5 runs (both quants). Gemma writes 12–13 tests per card where the others write 29–56 |
| implementer | **27B** | Flash-Next-Q4 | P3-3, the card that separates models: 27B and Flash-Next pass every card test in 5–10 min; Coder-Next timed out twice; Devstral hung; 35B and gpt-oss crashed |
| reviewer | **27B**, behind an Opus judge | Devstral 0.77, Flash-Next 0.76 | 27B 0.80. Every model mostly finds the planted bugs a test already fails on |
| fixer | **27B** | Gemma, Coder-Next, Flash-Next-Q4 | Every one passed both fix cards; 27B 3–8 min, Gemma 3–4 min |
| triage | **27B** | 35B-A3B (fast), Gemma, Flash-Next | 1.00 for 27B, Gemma and Flash-Next; 0.96 for 35B |
| QA run (defect list) | **27B** | Gemma, Flash-Next | 27B 1.00, the other two 0.94. Measured from captured suite output, not by running the suite |
| bible summarizer | **Gemma** or 27B | Flash-Next-Q4 | Gemma 0.69, 27B 0.63, Q4 0.61 (share of 28 facts recoverable from the summary) |
| bible updater | **27B**, with a check | Flash-Next-Q4 0.55 | 27B 0.62. Others miss rulings or invent detail (Gemma 0.19) |
| bible writer | **Anthropic** | 27B 0.55 | No local model writes a consistent, usable bible |
| chapter drafter | **Anthropic**; or 27B IQ4 / Flash-Next-Q4 with review | 27B Q5 0.44 | Best local 0.60 (27B IQ4, n=2) and 0.57 (Flash-Next-Q4) (style gate + Opus rubric) |
| chapter reviewer | **27B** | 35B 0.70 | 27B 0.72 (planted deviations found, precision counted) |
| reviser | **27B** | Flash-Next-Q4 0.84, Gemma 0.79 | 27B 0.80 (Q5) / 0.81 (IQ4) |
| chapter notes | **Anthropic** | 27B 0.37 | No local model finds most of the real issues |
| review writer | **27B** | Flash-Next 0.72 | 27B 0.78 |
| continuity checker | **27B**, or 35B for speed | Gemma, Flash-Next | 27B 0.96; 35B, Gemma and Flash-Next 0.90–0.91 |
| copyeditor | **27B** or Gemma | Flash-Next 0.98 | 1.00 for both |
| judge (a pre-screen only) | **27B** | Flash-Next-Q4 | Against Opus: 27B rank correlation 0.89, +0.09 lenient, no self-preference; Flash-Next 0.81, +0.13, prefers its own answers |
| "spicy" passages | any | Heretic | No model refused the gory kill scene; Heretic is needed only for content the others refuse (sexual content was not tested) |

## Speed, as configured now

Decode tok/s for one user at short context, and the total at the model's slot count. VRAM is measured.

| Model | Slots × window | 1 user | All slots | VRAM | Host RAM under load |
|---|---|---|---|---|---|
| gpt-oss-20b | 5 × 131k | 165 | 340 (5) | – | – |
| Qwen3.6-35B-A3B | 5 × 50k | 158 | 257 (5) | – | – |
| Flash-Next IQ3_S | 1 × 262k | 81 | – | – | – |
| Flash-Next-Q4 (IQ4_XS) | 1 × 262k | 72 | – | – | 38 GB + 10 GB mapped |
| Gemma-4-31B | 2 × 64k | 47 | 46 (2) | 30.6 GiB | 39–42 GB |
| Qwen3.8-27B | 3 × 72k | 44 | 67 (2), 62 (3) | 29.6 GiB | ~18 GB (prompt cache) |
| Qwen3.8-27B-IQ4 | 3 × 128Ki | 53 | 70 (2), 56 (3) | 30.3 GiB | not read |
| Qwen3-Coder-Next | 2 × 200k | 42 | – | – | – |
| Devstral-Small-2 | 1 × 100k | 29 | – | – | – |

All models slow down a lot past 32k of context. The 27B's third slot adds parallelism, not throughput. Gemma's second slot adds no throughput at all.

## Problems found along the way

- **Card defects cost local models points they hadn't earned.** About 20 were found and fixed before results counted (`card-lessons.md`, `bench/items/CHANGES.md`). Two whole agentic runs were lost to one missing rule ("read the GGUF header only").
- **Router: a non-streamed reply that sends nothing for 300 s fails** with an empty `upstream_error` (`src/scheduler.py:2297`). Long answers from slow models hit it; the bench streams.
- **Router: engine crashes.** The Coder-Next worker (ROCm) segfaulted once, and the deployed router did not notice: the supervisor was healthy and the worker dead. A fix is in the dev checkout (e83ea6f, not deployed to `/opt`; `docs/phased-plan.md`, "Engine crashes handled gracefully").
- **Config changes made during the bench (Andrew):** 27B to 3 × 72k without unified KV (two deep requests had overflowed the shared 110k pool); Gemma to 2 × 64k; a new `Qwen3.8-27B-IQ4` file.
- **RAM:** Flash-Next-Q4 plus a test session triggered Claude Code's low-memory reaper once. Gemma's and 27B's host RAM is mostly llama.cpp's prompt cache (`cache-ram = 24576`), which grows under load.

## 27B: IQ4_XS against Q5_K_M

Mean scores, 0 to 1. IQ4 cells rest on 1–2 answers per item against Q5's 2 (its second repeat was cut for time), so a gap under about 0.1 is noise.

| Role | Q5_K_M | IQ4_XS |
|---|---|---|
| reviewer | 0.80 | **0.88** |
| chapter reviewer | 0.72 | **0.77** |
| drafter | 0.44 | **0.60** |
| chapter notes | 0.37 | **0.45** |
| reviser | 0.80 | 0.81 |
| bible updater | **0.62** | 0.55 |
| bible writer | **0.55** | 0.49 |
| continuity | **0.96** | 0.92 |
| review writer | 0.78 | 0.75 |
| copyeditor | 1.00 | 0.99 |
| QA, triage | 1.00 | 1.00 |
| bible summarizer | **0.63** | 0.22 (3 of 4 over the word limit; the 4th scored 0.89) |
| P3-3 implement / test-write / fix | all pass | all pass (implement 53/66 on the reference tests, the best of any model) |
| decode, 1 user / 2 users | 44 / 67 tok/s | 53 / 70 tok/s |
| slots | 3 × 72k | 3 × 128Ki |

## Prompt variant: tight-tests for test-writers

Andrew asked whether a coverage-demanding prompt gets Gemma to write a fuller suite. The launcher's `tight-tests` variant asks for exact values, one test per fact the card states, every named fixture exercised, and tests confirmed red for the right reason.

| Model | Card | Base prompt (tests, kill rate) | tight-tests |
|---|---|---|---|
| Gemma | P3-1 | 12, 78% | 25, 100% |
| Gemma | P3-3 | 12–13, 80–90% | 12, 80% (and it broke an existing test) |
| 27B | P3-3 | 29–30, 90–100% | 35, 100% |
| Flash-Next-Q4 | P3-3 | 36–56, 100% | 31, 100% |

The variant doubles Gemma's suite on the easier card but does not lift it past 27B or Flash-Next. It costs nothing on the strong models, so it is a reasonable default for the test-writer prompt.

<!-- agents: read the whole file. Humans can stop here. -->

## Agent detail

- Numbers: `data-appendix.md` (rebuild: `python3 bench/score.py report && python3 bench/build/compile_results.py`). Raw: `answers/*.jsonl`, `scores.jsonl`, `agentic.jsonl`, `speed.jsonl`, `judge-agreement.md`. Prompts as sent: `prompts/`.
- Excluded runs: `dry-gptoss-impl-P3-1` (dry run), `a-gptoss-impl-P3-3` and `a-35b-impl-P3-3` (card defect, rerun as `a2-*`). Stale answers to cards that changed are in `stale/`, not scored.
- Speed rows for 27B before 2026-11-05 16:02 and Gemma before 22:29 are from older configs; `compile_results.py` drops them.
- P3-1 implement saturates: every model that finished it passed 32/32, so implement conclusions rest on P3-3. P3-3 fix totals are 63/66 with 3 tests skipped (real model files absent), which is a full pass.
- Reviewer silent-plant recall: only gpt-oss found one (1/3 on reviewer-02), so local review adds little beyond the tests; this matches October's finding.
- Thinking level: 27B low, medium and xhigh all passed P3-1 implement, which saturates, so the bench cannot set a default thinking level; medium stays.
- Local judges were scored through `score.py`'s `finalize()` on the same 36 blind prompts as Opus (drafter, chapter-notes, review-writer, bible-updater). Every judge is most lenient on bible-updater (+0.19 to +0.36).
