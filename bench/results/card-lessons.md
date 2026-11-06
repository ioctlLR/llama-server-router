# Writing cards that local models can follow: lessons from this bench

**What changed:** 2026-11-05 16:16 -06:00. First version, written during pass A; it grows as the run finds more.
**Human section checked:** 2026-11-05 16:16 -06:00

## Read this first

- **What this is:** what had to be fixed in this bench's 25 prompts (in `prompts/`) before the local models' results meant anything, and why. Read it as advice for whoever writes cards for local agents (the orchestrator, its spec and brief writers).
- **The main lesson:** every defect we found was a place where the card and its inlined material disagreed. A careful human reads past that kind of disagreement. A local model follows one side of it and loses points for the choice.
- **Before Opus hands a card to a local model, a second Opus pass that only checks consistency is cheap.** It found about 20 defects across 25 cards that their author (also Opus, with an advisor) had already checked.
- **Some fixes belong in scoring rather than the card:** tolerate small format slips (missing markers, `**bold**` labels) and record them, instead of scoring the whole answer 0.

## The defects, by kind

| Kind | Example from this bench | Fix |
|---|---|---|
| **The example contradicts the input** | The triage card's output example used ids D1/D2, but the defect list used E1–E12. gpt-oss copied the example's ids and scored 0. | The example uses placeholders (`"<defect id>"`), never real-looking values. |
| **The example gives away the answer** | Once corrected to E1/E2, the example ("E1 card, E2 duplicate of E1") was exactly the answer key for 2 of 12 defects. | Placeholders again. |
| **Inlined material cut mid-sentence** | The spec excerpt ended "On the box: the" before the next heading. | The builder checks every excerpt ends at a sentence or section boundary. |
| **The source contradicts itself** | The novel's canon gives one distance two ways, in a fact table and in a ruling. The plan still uses a character name the canon replaced. The beat sheet says Ch. 19 where a ruling says Ch. 18. | The card carries a **rulings block** that settles every known conflict before the task starts. Don't quiz or plant on a fact the sources disagree about. |
| **The brief contradicts the approved text** | The Prologue brief had "headlights in the pit"; the approved Prologue has the trucks running "lamps dark". The Ch. 1 brief said "lunch"; ruling D11 says "mid-afternoon, not lunch". | Make the brief match the approved text. Otherwise a reviewer is punished for citing either one. |
| **A rule that the approved text itself breaks** | The reviewer cards inlined the style rules (Rule 3, §13.2), which the approved, voice-defining chapters break on purpose (ruling D20). | Add an explicit ruling: "the approved voice's existing usages are not findings". |
| **A plant that isn't an error under the card's own canon** | We planted "star" for the deputy's badge as a continuity error, but the inlined D7 itself calls the 1972 badge a star. | Check every plant against the inlined material, not against what the author remembers. |
| **A key that rewards facts the input doesn't have** | The bible-updater key expected two objects and a vehicle the chapter never mentions. The key also forbade a word the inlined canon uses. A checklist line placed a door where the chapter gives no such placement; the Opus judge caught it on the fourth batch. | The key may only expect what the inputs support. |
| **A count that doesn't add up** | The review notes said "five times" where the chapter has four, so the notes' total no longer matched their own "eleven". | Count mechanically in the builder. |
| **Staging left to the model** | The drafter brief never said how the protagonist catches up with the car he tails. A fight scene's staging was physically muddled. | Spell out physical staging the model can't infer. |
| **A resource limit the tests enforce but the card never states** | The P3-3 card (a GGUF header reader) never said "read the header only". The tests use sparse files that declare multi-GB tensors, and the test run is capped at 6 GB. gpt-oss and 35B both wrote `path.read_bytes()`, so the whole test run was OOM-killed: the code may otherwise have been right, but it scored 0. | State every limit the tests or the scorer enforce (memory, time, files touched) as a requirement, with its reason. |
| **A limit the session must respect but the prompt states only partly** | The prompt said to wrap *pytest* in `timeout`. Devstral tested its reader with a bare `python -c` script, the code looped forever, and the session sat for 10 minutes with the GPU idle until the 40-minute cap killed it. | Put the timeout rule on every command that runs the model's own code, not only on tests. |
| **An output budget too small for thinking** | Fiction answers were capped at 12–16k tokens, but the reasoning models spend 5–15k on thinking first. | Answer length + the model's own thinking budget (27B's config allows 16k), within the window: 21k still cut 27B's 7k-token chapter revision, so the cap is now 30k (pass B checks it). |
| **A format the scorer needed but the card didn't demand exactly** | Markers left off, `**VERDICT:**` in bold, a quote with extra text after it. | The card states the exact format once. The scorer tolerates harmless variants and flags them. |

## Transport limits that look like model failures

- **The router's forwarder gives up on a non-streamed reply after 300 s with no bytes** (`src/scheduler.py:2297`, `timeout=300.0`). llama-server sends nothing until it finishes, so a long answer from a slow model fails with an empty `upstream_error`. Agents should stream. The router could also use a longer read timeout for non-streamed requests; that is Andrew's call.
- **27B's old config** shared one 110k pool between two slots, so two long sessions failed together with "Context size has been exceeded". It is now three separate 72k slots.

<!-- agents: read the whole file. Humans can stop here. -->

## Agent detail

- Per-item change log: `bench/items/CHANGES.md`. Scoring rulings: the "Scoring decisions" and "Judge ruling" sections of `bench/items/*/README.md`.
- The audit prompt that found the defects is in this session's history; its checklist: (1) contradictions between system and user message, format spec and example, task and inlined material, length target and max_tokens; (2) truncation; (3) references to material not inlined; (4) what the scorer parses against what the card demands; (5) ambiguity where the key assumes one reading.
- Answers to cards whose messages changed were moved to `bench/results/stale/` and are not scored.
