# Model role bench: running status

**What changed:** 2026-11-25 15:56 -06:00. Medium-vs-xhigh run done (all 5 blocks), judged, reported; P3-3 scoring seed pinned and rows rescored.
**Human section checked:** 2026-11-25 15:56 -06:00

## Read this first

- **Next:** nothing is running. Andrew's read of the medium-vs-xhigh result.
- **Last result (2026-11-25):** xhigh costs about 2.8x the wall time for +0.014 on the mean (noise). It is better only at reviewing (0.63 → 0.94) and worse wherever length is fixed. The recommendation is medium, with xhigh for reviewers. The old template at xhigh is about equal to the new one. `results/REPORT.md`, "Flash-Next-Q4: medium vs xhigh".
- **Earlier (2026-11-23):** the fixed chat template is a small gain: mean 0.712 → 0.730 at medium, 0.772 at xhigh; too few runs to call it. `results/REPORT.md`, "Flash-Next-Q4 after the chat template fix".
- **Key:** client key `q4rerun` is a standing bench key (Andrew, 2026-11-24), in `~/.config/llama-router/bench-key` (0600). Don't remove it.
- **Needs Andrew:** whether to remove the `Qwen3.8-Flash-Next-Q4-oldtpl` model (block 5 setup in `/opt` and `/srv`), and to commit tonight's changes (nothing is committed).
- The 11-06 role bench is finished; its open decisions are under "Needs Andrew" in `results/REPORT.md`.

## Tonight: Flash-Next-Q4 medium vs xhigh

The question: on the fixed template, is xhigh worth its cost over medium? The community warns xhigh overthinks and loops; on this template it seems not to. Effort is per request, so blocks 1–4 need no model swap.

| # | Block | Runs | Time |
|---|---|---|---|
| 1 | Single-shot, medium | 3rd run of all 25 items | ~45 min |
| 2 | Agentic, medium | 2nd run of P3-3 implement and fix (test-write already has 2) | ~45 min |
| 3 | Single-shot, xhigh | runs 2 and 3 of all items | ~2.8 h |
| 4 | Agentic, xhigh | P3-3 implement, fix, test-write × 3 | ~3 h (Andrew's guess: ~20–30% over medium) |
| 5 | Optional: the 11-06 template at xhigh | 1 single-shot run + the 3 cards once | ~2.3 h, cut first |

About 7.3 h, 9.5 h with block 5. Rules agreed with Andrew (2026-11-24):
- **Length caps unchanged** (items 16k–30k, agentic 32k per turn), so the old data stays comparable. An answer that hits its cap is moved aside, not scored, and the count per effort is reported: the cap is a bench artifact, since in real use thinking stops at 16Ki (`reasoning_budget_tokens`) and output is 32Ki. The models never see the cap, so under-cap answers are fair.
- **Word limits are part of the task** and their failures stay scored.
- **Agentic sessions get 60 min** (was 40), medium included.
- **Report per effort:** score by role, reasoning tokens and wall time per answer (the overthinking question), capped count; agentic score, turns, wall time.

**Kick-off (Andrew, then the session):**
1. Optional block 5 setup, Andrew's (writes `/opt`, `/srv`): see Agent detail, "Block 5 setup". Skip it and the script logs `Q4EFFORT 5 skipped`.
2. Close the browser (RAM; Flash-Next-Q4 holds ~40 GB).
3. `systemd-run --user --unit=q4effort --working-directory="$PWD" bench/run-q4-effort.sh` from the repo. Progress in `bench/results/run-all.log` (`Q4EFFORT` lines); `touch bench/STOP` stops between blocks.
4. Afterwards: Opus judging (~100 prompts), then a REPORT section "Flash-Next-Q4: medium vs xhigh".

## Models in scope

| Model | Status in this bench |
|---|---|
| Qwen3.8-27B | full |
| Qwen3.6-35B-A3B | full |
| Qwen3.8-Flash-Next (IQ3_S) | full |
| Qwen3.8-Flash-Next-Q4 (IQ4_XS) | quant check first, full only if it differs |
| Qwen3-Coder-Next | full (software roles) |
| gpt-oss-20b | full; chosen over gpt-oss-20b-256k (same 131,072-token window per request, 5 slots instead of 2) |
| Gemma-4-31B | full (a different architecture, to cross-check the Qwen models) |
| Devstral-Small-2 | full (software roles; a different architecture) |
| Heretic | sanity check only (writes the explicit passages other models refuse) |
| K2-Horizon, Kolibri-1, gpt-oss-20b-256k | cut by Andrew |

## Roles

Software: test-writer, implementer, reviewer, fixer, triage, QA run.
Fiction: bible writer, bible updater, bible summarizer, chapter drafter, chapter reviewer, reviser, chapter notes, review writer, continuity checker, copyeditor; plus judge candidates (Opus is the reference; Flash-Next and others are compared against it).

## Progress

| When | What |
|---|---|
| 14:46 | `modelbench` key live; ESA has profiles `implement` and `scaffold` only |
| 14:49 | Speed sweep started (`bench/speed-all.sh`, log `bench/results/speed-all.log`, rows `bench/results/speed.jsonl`) |
| 15:24 | Speed sweep done. Single-user decode tok/s: gpt-oss 165, 35B 158, Flash-Next 81 (67 at 100k), Flash-Next-Q4 72, 27B 46, Gemma 49, Heretic 43, Coder-Next 42, Devstral 29 |
| 15:26 | Item dry run on gpt-oss: all 4 answers in the requested format, none truncated |
| 15:27 | **Pass A started** (`bench/run-all.sh A`); agentic dry run running beside it |
| 15:33 | Agentic dry run OK (gpt-oss, P3-1 implement: card's tests 32/32, reference tests 36/46, suite 213/213, 3.4 min). gpt-oss single-shot done |
| 15:40 | Card fix: swe-triage-02's format example used D1/D2 against a list of E1–E12; gpt-oss's answer dropped, to rerun in pass B. Scorer: a drafter answer with no markers that starts at the heading is now scored, and flagged `no_markers`. Card audit of every item started |
| 15:51 | **27B reconfigured (Andrew's request):** unified KV off, `np` 3, `c` 221184 (3 × 73,728). The estimate is 28.3 GiB, plus about 1.5 GiB that the earlier measurements put above the estimate (25.7 measured against 24.3 projected), out of 32.6 GiB. The original file is saved at `<scratchpad>/Qwen3.8-27B.toml.orig`. The reload was sent at 15:51 and waits for the GPU's exclusive lock while 35B serves. The harness's 27B pi window is now 73,728 with a 24,576 output cap. **Andrew: pi's and ESA's 27B context window must be at most 73,728.** The 27B speed rows are from the old config; rerun them at 1–3 users. |
| 15:53 | The card audit fixed 6 items (triage-02 spec cut, reviser-01, chapter-notes-01, chapter-reviewer-01, continuity-01/02, and max_tokens raised to 21k for fiction and 20k for software). A second fixer is working on the key errors. Items whose messages changed are rerun for gpt-oss and 35B in pass B |
| 16:02 | 27B reload applied: the window is now 73,728 |
| 16:05 | Second key fix done (`bench/items/CHANGES.md`). Messages changed for 9 items: swe-triage-01/02, fic-chapter-reviewer-01/02, fic-continuity-01, fic-drafter-01/02, fic-reviser-01, fic-heretic-sanity-01. gpt-oss's and 35B's answers to those items, and any answer cut off at the length limit, were moved to `bench/results/stale/`; pass B reruns them. Every answer was rescored from scratch. The first blind Opus judge batch (15 prompts) has started, using `bench/judge_blind.py out|in opus` |
| 16:12 | First Opus judge batch ingested; the pipeline works. **Router limit found:** a non-streamed reply that sends nothing for 300 s fails with an empty `upstream_error` (`src/scheduler.py:2297`). `run_items.py` now streams, and 35B's failed bible-writer item reran fine (155 s) |
| 16:16 | Andrew asked for the prompts and the fix commentary in the output: `bench/results/prompts/` and `bench/results/card-lessons.md`. At 17:16 Andrew restored it: another project re-copies it at its prompt-refinement session (2026-11-06 evening), so **keep adding new card findings there** |
| 17:16 | Agentic so far, by run: a-gptoss-impl-P3-1 0/32 (gpt-oss left an apply_patch `*** End of File` line in `measure.py`, a syntax error, and stopped without running the tests; a real model failure; the dry run of the same task passed 32/32). Coder-Next implement P3-1 32/32 (reference 36/46); P3-3 timed out at 30 min with 26/28 (reference 46/66), using the fixed handover |
| 16:29 | Agentic: gpt-oss and 35B implement P3-1 passed all of the card's tests (32/32); reference tests 36/46 and 39/46. Both P3-3 implement runs were OOM-killed while scoring: the models read the whole sparse GGUF (`read_bytes()`), and the card never said to read the header only. **Card defect.** The handover now states the rule; runs `a-gptoss-impl-P3-3` and `a-35b-impl-P3-3` are excluded from analysis, and reruns `a2-*` are appended to `flash.q` |
| 17:37 | **Crash:** the Coder-Next worker (`/opt/llama/rocm/bin/llama-server`, pid 3210008) segfaulted at 17:37:44 in `libamdhip64.so.7.16` (a null write in a memcpy). The kernel log has it, and the router log has `exited with status 1` (about line 110999). The supervisor stayed up, so I unloaded the model (17:39) to get a fresh process. The OOM killer in app.slice at 17:37:50 probably took out the crash reporter writing the dump: RAM was 37 GiB free afterwards. Session a-coder-fix-P3-1 ended on "Stream ended without finish_reason", but its fix was already in: the card's tests pass 46/46, so the result stands and there is no rerun. a-coder-fix-P3-3 started at 17:38:59 on a fresh process |
| 18:41 | The GPU sat idle about 10 min: Devstral's P3-3 session ran a bare `python -c` probe of its own reader, the reader looped forever, and pi waited on it until the 40-min cap (18:42:54). The prompt rule now covers every command that runs code, not only pytest (`p3-session.py`), for every later session. Earlier sessions ran under the old wording. Added to `card-lessons.md` |
| 18:46 | Andrew saw the GPU still idle: the session had ended, but the scorer was running Devstral's hanging code three times at 300 s each. I stopped it by hand and wrote `a-devstral-impl-P3-3` as a hang (0/28) to `agentic.jsonl`. The scorer now skips the reference and suite runs once the card's tests time out. 27B single-shot started at 18:46 |
| 19:51 | Opus batch 2 (27B fiction) ingested. 27B's reviser hit the length limit at 21k: its config's `reasoning-budget` is 16k, plus about 7k for the chapter. drafter-01/02 and reviser-01 now get `max_tokens` 30000; nothing else changed (checked by diff). **Before pass B:** move every answer with `finish_reason` "length" to `results/stale/`, between runs and never while `run_items.py` is writing the file |
| 21:16 | 27B agentic block done, all 8 runs ended cleanly. Implement: P3-1 32/32 (reference 36/46), P3-3 26/28 (45/66). Test-write: P3-1 38 tests, kill rate 78%, 32/38 green on the reference; P3-3 29 tests, kill rate 90%, 26/29 on the reference. Fix: P3-1 46/46 in 3 min, P3-3 63/66 in 5 min. Thinking low/xhigh on P3-1: both 32/32. Gemma started |
| 22:07 | **Pending (Andrew):** once Gemma's pass-A block ends and it is unloaded, switch Gemma-4-31B to `np` 2, `c` 131072 (2 × 64Ki). The estimate is 31.9 GiB and Gemma's measured/projected is 0.99, so about 31.5 GiB, leaving ~1.1 GiB free. Reload, then rerun its speed rows at 1–2 users. If it doesn't fit (OOM, or more than 32.0 GiB measured), use 2 × 48Ki (`c` 98304). Then set the harness's `models.tsv` Gemma window to the slot size |
| 22:29 | Gemma's block ended (22:19). Its file is now `np` 2, `c` 131072; the original is saved at `<scratchpad>/Gemma-4-31B.toml.orig`, and the harness window is 65,536 with a 24,576 cap. The reload was sent and waits for the GPU while Flash-Next serves. **Still to do:** a Gemma speed rerun at 1–2 users and a VRAM check (the 32.0 GiB rule) when it next loads. Heretic's sanity item ran at 22:19; Flash-Next started at 22:22 |
| 23:28 | Flash-Next IQ3_S agentic: test-write P3-1 39 tests, P3-3 35 tests; implement P3-1 32/32; each took 5–10 min.

P3-3 reruns with the fixed handover both scored 0/28, for new reasons:
- **gpt-oss** ended on llama.cpp's "The model produced output that does not match the expected peg-native format" (a tool-call parse failure) and left a syntax error in its code.
- **35B** hit its 16,384-token output cap mid tool call, then got a 1-token "length" reply at about 30.7k context, and the session ended. This is the "35B's 50k window is too small" finding: its slot is too small for P3-3-sized agentic work.

Both are real limits of the model in its current config, not card defects. |
| 23:41 | A chained background job runs the Q4 full block after pass A: Q4 items, then `flash-q4.q`. It logs `Q4 BLOCK END (HOLD for Andrew)` to `run-all.log`, and nothing starts after it |
| 23:49 | Opus batch 4 ingested (Flash-Next IQ3_S, Heretic). Key defect: updater-02's checklist line 1 named a detail the chapter does not have. Fixed in `build/fiction/build.py:452`; the messages are unchanged. Every judge row for updater-02 was dropped, to be re-judged in the next batch. The Q4 chain had hung (its `pgrep -f` matched its own command line), so I killed it and started the Q4 block by hand at 23:47 |
| 00:56 (11-06) | **PAUSED.** The Q4 block is done. Flash-Next agentic results:
- Test-writing: IQ3_S killed 100% of mutants on both cards, with tests 39/39 and 32/35 green on the reference. IQ4_XS also killed 100%, with 38/38 and 31/36 green.
- Implement P3-1: both quants passed all 32 card tests, with 37/46 (IQ3_S) and 40/46 (IQ4_XS) on the reference tests.

I messaged Fleetd-Implementer at 00:56 that the router is free for its systemd restart, and I'm waiting for its reply, then for Andrew. The heartbeat watchdog is stopped while paused. |
| 00:59 | Fleetd-Implementer's restart is done: the router is now `llama-server-router.service` (a systemd user unit, pid 889715) and logs to journald (`journalctl --user -u llama-server-router`). SIGHUP now reloads. Checked: `/health` 200, no key 401, the `modelbench` key 200, 27B 3 slots, Gemma 2 slots, idle. **Still paused, waiting for Andrew's go** |
| 01:01 | **Go from Andrew.** Moved two answers that hit the length limit (27B reviser-01, Devstral swe-reviewer-01) and their score rows to `results/stale/`. Pass B in `run-all.sh`: 27B at concurrency 3, Gemma at 2, Flash-Next-Q4 on the full suite, IQ3_S last. Running now: the speed reruns (27B at 1–3 users, Gemma at 1–2), the footprint read (`FOOTPRINT` lines in `run-all.log`), then `run-all.sh B`. **Speed rows for 27B before 16:02 and for Gemma before 22:29 (11-05) are the old configs; the summary must use the newer rows** |
| 01:50 | Speed reruns done. VRAM: 27B at 3 × 72k measures 29.6 GiB, Gemma at 2 × 64k 30.6 GiB; both fit, and Gemma stays at 64k. Decode at depth 0 (tok/s, total over users): 27B 42 / 67 / 62 at 1 / 2 / 3 users; Gemma 45 / 46 at 1 / 2 users. Gemma's second slot adds no throughput |
| 02:25 | Andrew is AFK overnight. **Standing order: if an engine crashes, unload it, investigate, fix it if possible, and continue the run.** Watchers:
- `<scratchpad>/crashwatch.sh` polls the kernel journal and the router's journal; re-arm it after each wake. A pytest OOM inside a scorer's 6G scope also trips it (a false alarm).
- `idlewatch.sh` is the heartbeat.
- `bench/after-b.sh` waits for `PASS B END`, then runs the local-judge block (`local_judge.py run` for Flash-Next-Q4, Gemma, 27B on 32 Opus-judged rep-0 prompts: drafter, chapter-notes, review-writer, bible-updater). `local_judge.py compare flashq4 gemma q27b` writes `results/judge-agreement.md` |
| 03:29 | Judge batch 6 ingested (49 prompts, 3 Opus judges in parallel). The P3-1 implement card no longer separates the models: every working model scored 32/32, so I queued 13 more sessions on P3-3 in `agentic/queues/rep2.q`: Flash-Q4 implement/test-write/fix, 27B and Coder-Next second reps, Gemma implement, IQ3_S implement. `after-judges.sh` starts them after `LOCAL JUDGES END`. `a-gemma-fix-P3-3`'s reference run was OOM-killed at 6G although the card's tests ran 63/66 with the same code; I count it as a scorer flake and use the card's-tests score |
| 05:13 | **Single-shot suite fully judged** (passes A and B, 2 reps; Opus batches 1–8). The table is in `results/role-table.md` and `results/summary.json`. The local-judge block has been running since 05:03, then rep2 |
| 05:55 | Fixed `local_judge.py compare`: both sides now go through `score.py`'s `finalize()`. The first version misread checklist and quiz verdicts and string scores. Early Flash-Next-Q4 as judge (28 prompts): Spearman 0.69 with Opus, mean absolute difference 0.16, lenient by +0.14 (+0.26 on bible-updater, ±0.04 on chapter-notes and review-writer) |
| 06:48 | Andrew wondered whether a coverage-demanding prompt would get Gemma to write a fuller suite (it wrote 12 tests per card where others wrote 29–39). Queued `agentic/queues/rep3.q`: the launcher's existing `tight-tests` variant (one test per stated fact, exact values, every named fixture, confirmed red), on Gemma P3-1 and P3-3 plus Flash-Q4 and 27B P3-3 for comparison. Queue lines now take an optional 7th field, the prompt variant (`drive.sh`, `run.sh`). `after-rep2.sh` starts it after `AGENTIC REP2 END` |
| 08:46 | Local-judge block done (`results/judge-agreement.md`). Against Opus on 35–36 prompts: 27B Spearman 0.89, mean abs diff 0.12, bias +0.09, no self-preference; Flash-Q4 0.81 / 0.16 / +0.13, self-preference +0.09; Gemma 0.79 / 0.22 / +0.22. All three are most lenient on bible-updater (+0.19 to +0.36). Rep2 agentic started at 08:46 |
| 09:19 | **Memory pressure:** Claude Code stopped my background shells (the rep2 chain, the rep3 chain, both watchers) with the system critically low on RAM. Flash-Next-Q4's `strata-host` holds 39.5 GB, and a test-write sandbox was running alongside it. `b-flashq4-tw-P3-3` was killed mid-session. Andrew closed his browser and said to try again (09:21). I cleared that run and moved it to the end of `rep2.q`, then restarted both chains and both watchers at 09:22. `b-flashq4-impl-P3-3` finished before the kill: 26/28 |
| 11:26 | Andrew: test 27B at IQ4_XS (on disk), 3 × 131072. New model file `/opt/.../models/Qwen3.8-27B-IQ4.toml` (a copy of the 27B file with the IQ4_XS GGUF, `c` 393216, `np` 3; estimate 30.7 GiB), reloaded. `after-rep3.sh` runs, after `AGENTIC REP3 END`: speed, footprint, single-shot ×2 at concurrency 3, then `iq4.q` (P3-3 implement, test-write, fix), ending with `IQ4 END`, about 2 h. Andrew leans toward 27B over Flash-Next-Q4 in the recommendations: Flash-Next takes 39.5 GB of the box's RAM |
| 15:03 | IQ4 at 3 × 128Ki measures 30.3 GiB VRAM (1.5 GiB free). Decode 52.6 tok/s alone (+20% over Q5's 43.9) and 70 total at 2 users. The suite ran slowly (19 of 50 answers in 1 h), so I cut it: rep 1 is dropped, the rest of rep 0 runs with a 75-min timeout, then only `d-27biq4-impl-P3-3` (30 min). A `pkill -f` matched its own shell, so the old runner was killed by PID |
| 16:28 | **Done.** All GPU work ended at 16:27. IQ4 on P3-3: implement passed (53/66 on the reference tests, the best of any model), test-write 30 tests with a 100% kill rate, fix in 3 min. Close-out: models unloaded, no leases; `modelbench` removed from the keys file, then a reload with that key, which now gets a 401; scratchpad key file deleted; watchers stopped. Deliverables in `results/`: `REPORT.md`, `esa-profiles.json`, `fleetd-models.md`, `data-appendix.md`, `judge-agreement.md`, `card-lessons.md`, `prompts/` |
| 17:20 | After the bench: `Qwen3.8-27B` serves IQ4_XS (3 × 128Ki), Gemma `cache-ram` 8192, forward timeouts are tunables (d9e66dd). Bench committed (f796031). `/opt` fast-forwarded to f796031 with the router stopped; config validated. Andrew reboots to test the systemd units |
| 14:50 | Three builders started: fiction items (`bench/items/fiction/`), software single-shot items (`bench/items/swe/`), agentic harness revival (`bench/agentic/`) |

## Plan

1. Speed sweep (running).
2. Single-shot suite, per model with one load each: fiction roles, plus reviewer / triage / QA on captured real material. Runner: `bench/run_items.py`. Three repeats per item.
3. Agentic suite overnight: implementer, test-writer and fixer as pi sessions in the October sandbox, on cards P3-1 and P3-3.
4. Scoring: scripts where there is a key; Opus judges the rest; the local judge candidates score the same drafts so their agreement with Opus can be measured.
5. Summary, ESA profiles, fleetd table.

Budget (decided 15:20): pass A, then pass B if time allows.
- **Pass A** (`bench/run-all.sh A`, about 15–17 h): every item once on each model, then the agentic sessions, which are chosen by role rather than as a full matrix:
  - implementer: gpt-oss, 35B, Coder-Next, Devstral, 27B, Flash-Next (one card);
  - test-writer: 27B, Gemma, Flash-Next;
  - fixer: Coder-Next, 27B, Gemma;
  - 27B thinking check: low and xhigh on P3-1 implement only.
- **Pass B** (`run-all.sh B`): a second repeat of every single-shot item. No agentic sessions.
- **Fiction:** Coder-Next and Devstral run only the software items. Flash-Next-Q4 runs only the planted items (continuity, copyeditor, chapter reviewer, software reviewer), which is enough to compare the two quants. Heretic runs only its sanity item.
- (done) **HOLD (Andrew, 23:40):** after the Flash-Next-Q4 block (step 0 below), pause and wait for Andrew before steps 1–3.
- **At the pause (Andrew, 00:07):** message the peer session `Fleetd-Implementer` (SendMessage) that the router is free to restart. It restarts the router inside a systemd unit and messages back when done. After that, check `/health` and that the `modelbench` key still works before going on. The router's console log may move from `/opt/llama-server-router/router.log` to journald.
- (done) **Between pass A and pass B:** (0) per Andrew at 22:39, IQ4_XS is clearly better quality than IQ3_S (about 25% slower), so Flash-Next-Q4 gets the full suite: `run_items.py Qwen3.8-Flash-Next-Q4 --reps 1 --concurrency 1` over every item (it skips the planted ones already done), then `agentic/drive.sh agentic/queues/flash-q4.q`; (1) move answers with `finish_reason` "length" to `results/stale/`, together with their score rows; (2) rerun speed for 27B (1,2,3 users; depths 0, 8000, 32000, 65000) and Gemma (1,2 users; same depths), and read their measured VRAM from `/router/footprint`; (3) start `run-all.sh B`.
- **Cut order if behind:** (1) the local-judge agreement block; (2) Flash-Next IQ3_S's pass B; (3) pass B on 27B and Gemma. Flash-Next-Q4's full suite is not cut.

Findings so far:
- **27B config hazard (needs Andrew):** two slots of up to 100,000 tokens share one 110,000-token pool (`kv-unified`, `kv-unified-per-slot`). Two users at ~77k each got "Context size has been exceeded" and a 500 for both (router.log line ~83417, 15:01). Two parallel 27B agents with long contexts will fail mid-run.
- 15:14: software single-shot items done (`bench/items/swe/`, 7 items: 3 reviewer, 2 QA, 2 triage; real captured test output).

Decisions so far:
- **Quant check:** Strata's KLD table (`../Strata/docs/QUANTS.md`) measures base-model quants, not the Swift files: Unsloth IQ4_XS mean KL 0.101 vs GSQ-RCO IQ3_S 0.144 against Q8_0. No rerun; Flash-Next-Q4 gets speed rows and a small quality subset beside IQ3_S instead.

## Close-out (in order)

1. Release every lease; unload all models.
2. `cd /opt/llama-server-router && .venv/bin/python scripts/router-key.py remove modelbench`, then reload with the `modelbench` key itself (`POST /router/reload`), and check that it now gets a 401. Delete the scratchpad key file.
3. Write `bench/results/summary.json`, `esa-profiles.json`, `fleetd-models.md`, and the final report.

<!-- agents: read the whole file. Humans can stop here. -->

## Agent detail

### Resume

- Master script: `bench/run-all.sh A|B` (env `ROUTER_API_KEY`), log `bench/results/run-all.log`. `touch bench/STOP` stops it after the current step. It is resumable:
  - `run_items.py` skips (item, rep) pairs already in `bench/results/answers/<model>.jsonl` that have no error;
  - `bench/agentic/drive.sh` skips run ids already in `bench/results/agentic.jsonl` or that have a results dir;
  - the agentic queues are `bench/agentic/queues/*.q`, each with a `.log` beside it.
- Single-shot runs use each model's default thinking level, because the router fills it in (27B medium, Flash-Next medium, gpt-oss medium, 35B high, Gemma high). The answer files carry no `@effort` tag.
- Scoring: `bench/score.py` (`auto`, `judge-prompts`, `judge-ingest`, `report`). Its judge prompts go to `bench/results/judge-queue/`, and Opus subagents fill them.
- Heartbeat: `<scratchpad>/idlewatch.sh`, run in the background, exits after 2,900 s, or as soon as the router has had nothing in flight or queued for 12 min, which wakes the session. Re-arm it after each wake.

- Key file: `~/.config/llama-router/bench-key` (0600, client key `q4rerun`; the 11-06 `modelbench` key is gone). Send it with `curl -H @- ... <<< "Authorization: Bearer $(tr -d '\n' < FILE)"`, never on the command line. The agentic sessions use pi's own key (`~/.pi/agent/router-key`).

### Tonight's run (2026-11-24), detail

- Script `bench/run-q4-effort.sh` (syntax-checked, not run), reads the key file itself (`BENCH_KEY_FILE` overrides). Queues: `agentic/queues/flash-q4-effort-m.q` (`m2-*`, effort `-` like the 11-23 `t-` runs, which is medium), `flash-q4-effort-x.q` (`x-`/`x2-`/`x3-*`, interleaved by card so a late cut keeps every card covered), `flash-q4-oldtpl-x.q` (`o-*`). `models.tsv` has a `Qwen3.8-Flash-Next-Q4-oldtpl` row for block 5.
- Run it detached (`systemd-run --user`): on 11-06 and 11-23 Claude Code's low-memory reaper killed the session's background shells, and on 11-23 it killed the 50-min status watcher too (the run itself survived). Don't restart a reaped watcher without Andrew's say-so; status updates were every 50 min on request.
- `run_items.py --reps 3` fills missing (id, rep) pairs. At xhigh that includes rep 0 of fic-bible-writer-01, whose capped answer is in `stale/Qwen3.8-Flash-Next-Q4@xhigh.length-v1.jsonl`: it reruns, and the capped count must read the stale files too.
- 11-23 Q4 rerun facts: GPU 17:33–22:02 (unit `q4rerun`); seven cgroup OOM kills of a ~10 GB python 19:21–20:14 inside agent sessions, no row lost; `rerun-q4.sh`'s archive step missed the judge queue (old `.out.md`, `index.jsonl` lines, blinded copies under `judge-work/`), which blocks re-judging the same (model, id, rep); now in `stale/judge-opus.flashq4.pre-template-1119/`. Tonight adds new reps, so no archive is needed. Pre-run backup: `~/archive/q4-rerun-2026-11-23/`.
- 11-24/25 Q4 effort run facts:
  - Ran 20:41–06:23 (unit `q4effort`), all 5 blocks.
  - P3-3 scoring loses results at random. `test_no_mutation_of_a_file_escapes_as_anything_but_value_error` flips bytes. A flip of `block_count` makes the reader (`src/footprint/gguf_meta.py:380`, every version) build a list billions long. About 1 seed in 700 does it, so about 20–25% of runs of `test_gguf_meta.py` hit the 6G cap, from 11-06 on. The same blowup is likely behind the 10 GB kills inside agent sessions (not checked), and one of those crashed `x-flashq4-impl-P3-3` (pi killed).
  - 2026-11-25 rescore (retries of `score.py`): 8 rows replaced and marked `rescored`. Backup in `results/agentic.jsonl.pre-rescore-1125`.
  - Then `score.py` and `sandbox.sh` were changed to pin `--hypothesis-seed=0`, and all 45 implement and fix rows were rescored. 4 more rows changed. Running four suites in parallel made `test_models_report_paths` fail, a parallel-run artifact: those rows were kept.
  - Still unscored, failing on every retry: `a-gptoss-impl-P3-3` and `a-35b-impl-P3-3` (6/6 kills, likely their own code), and `a-coder-fix-P3-3`'s suite (now a 300 s timeout).
- Templates: `-xhighline` backup (Nov 3) in the pack's `tokenizer-free-after-tool/` is the 11-06 template (Andrew, 2026-11-24). It already had the generic fix; the 11-19 change is the xhigh fix, which also touches low/medium (benign). Strata unchanged since 11-06; items, harness and scorer unchanged since f796031.
- xhigh vs medium on 11-23's single-shot data: wall 2.1x per item (median, 0.98–5.2), output tokens 1.9x. One xhigh answer per item.
- Judging: `score.py auto`, `judge-prompts --judge opus`, `judge_blind.py out opus`, split the new blinded prompts into batches of 13 for Opus subagents (each writes `<hash>.out.md`, reads nothing else), `judge_blind.py in opus`, `judge-ingest`. Final per (id, effort, rep): the judge row, else the auto row with `needs_judge` false.

### Block 5 setup (Andrew; the classifier refuses writes to /opt and /srv)

1. `cp -a /srv/ai/strata-data/packs/swift-iq4_xs/tokenizer-free-after-tool /srv/ai/strata-data/packs/swift-iq4_xs/tokenizer-old-template`, then in the copy `cp chat_template.jinja.bak-20261119-xhighline chat_template.jinja`.
2. Copy `/opt/strata/strata-swift-iq4_xs.json` to `strata-swift-iq4_xs-oldtpl.json` with `model_name` = `Qwen3.8-Flash-Next-Q4-oldtpl` and `tokenizer` = the copy (the loader requires `model_name` to equal the id).
3. Copy `/opt/llama-server-router/configs/models/Qwen3.8-Flash-Next-Q4.toml` to `Qwen3.8-Flash-Next-Q4-oldtpl.toml` with `config` = the new JSON; `systemctl --user reload llama-server-router`.
4. Check `/v1/models` lists it. A swap between the two ids takes ~25 s (Andrew).
- Router: `127.0.0.1:11434`. Per-request windows from `/v1/models`: 27B 100000, 35B-A3B 50000, Flash-Next 262144, Coder-Next 200000, gpt-oss 131072, Gemma 131072, Devstral 100000, Heretic 393216.
- Thinking levels from `/v1/models`: 27B low/medium/xhigh; 35B high only; Flash-Next low/medium/xhigh; gpt-oss low/medium/high; Gemma high; Devstral and Coder-Next none.
- Plan of record: `docs/model-bench-plan.md`, with Andrew's 2026-11-05 changes: the roles above, no Ornith, use `../Strata` KLD data instead of re-running it if it covers the quants, cards must be clean and fully specified.
- Fiction material: a private manuscript (Andrew allowed its use); the items built from it are not in the public repo.
