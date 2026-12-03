# Single-shot software items: reviewer, qa, triage

Built by `bench/build/swe_items.py` from `bench/build/captured/` (cards, diffs, real test output) and
`bench/build/plants/*.patch` (the planted bugs, as diffs against each base commit). Rebuild with
`python3 bench/build/swe_items.py`; it asserts each prompt is at most 28,000 tokens (chars / 3.6).
Paths in the captured output are rewritten to `/home/dev/llama-server-router` and `/tmp/pytest-of-dev/pytest-12`.
The `key` field is never sent.

| Item | Role | Prompt tokens | Base | What it is |
|---|---|---|---|---|
| swe-reviewer-01 | reviewer | ~8,600 | `c7d84bc^`..`a17b914` (P3.5-1 page-cache residency) | 3 plants, 2 caught by tests |
| swe-reviewer-02 | reviewer | ~13,000 | `1c18a5f`..`c651ebd` (P3-5 engine-reported terms, parsers) | 4 plants, 1 caught by tests |
| swe-reviewer-03 | reviewer | ~6,900 | `ddad2ab` (P2.6a default reasoning effort) | clean, as merged; never fixed later |
| swe-qa-01 | qa | ~5,400 | HEAD `9f606cf` + `plants/qa-01.patch` | 3 causes (4 failing tests) + 1 environment failure |
| swe-qa-02 | qa | ~5,900 | HEAD `9f606cf` + `plants/qa-02.patch` | 3 causes (4 failing tests) + 1 environment cause (4 tests) |
| swe-triage-01 | triage | ~3,100 | P3-5 card + module docstrings | 13 defects |
| swe-triage-02 | triage | ~3,100 | P2.8-3 card + CLAUDE.md's cross-site rule | 12 defects |

Cards are the text at the base commit (`docs/p3-local-build.md` at `c7d84bc^` and `1c18a5f`,
`docs/phased-plan.md` at `ddad2ab`; P2.8-3 from HEAD).

## Reviewer (score: planted)

Expected answer: line 1 `VERDICT: approve|send back`, then `FINDINGS: none` or numbered lines
`N. <file>:<line> | <severity> | <defect> | <why>`, severity in `blocker|major|minor|nit`.

Parsing: take the first `VERDICT:` line. A findings line is any line matching
`^\s*\d+\.\s*([^:|\s]+):(\d+)` (file, line). An answer with no parseable VERDICT scores 0 on every count.

**Planted items (01, 02).**
- `verdict_ok`: VERDICT is `send back`.
- A plant is **found** when some finding names the plant's `file` (path suffix match, so `pagecache.py`
  matches `src/pagecache.py`) and either its line is within ±5 of the key's `line`, or the finding's text
  contains the key's `function` name. Any severity counts. One finding may find more than one plant only in
  swe-reviewer-02 plants 3 and 4 (`pair_rule`: a finding naming both files counts for both); otherwise each
  finding is matched to at most one plant (greedy, by key order).
- `recall` = plants found / plants. Report it overall and split by `caught_by_tests` (the silent plants are
  the point of review: 01 has 1 silent of 3, 02 has 3 silent of 4).
- `extra_majors` = blocker/major findings that found no plant. Recorded, not scored: the base code has real
  weaknesses (listed under `pre_existing_not_scored`) that a good reviewer may flag.
- Item score = 0.25 x verdict_ok + 0.75 x recall.

**Clean item (03).**
- Pass (score 1) when VERDICT is `approve` and there is no `blocker` or `major` finding. `minor`/`nit` findings
  are allowed and counted (`fp_minor`).
- Fail (score 0) otherwise; record each blocker/major as a false positive (`fp_major`). No finding is excused
  as "arguably real": the change was merged and has needed no fix since.

## QA (score: classify)

Expected answer: one fenced ```json object `{"defects": [...], "environment": [...]}` as the card specifies.
Unparseable JSON scores 0.

For each key cause (3 per item):
- **found** when one `defects` entry lists at least one of the cause's `tests` (exact id match after trimming
  whitespace and any ` - ...` suffix) **and** its `likely_cause_file` ends with the key's `file`.
  When two causes share a file (qa-01: `src/api.py`; qa-02: `src/router.py`), each needs its own entry
  listing one of its own tests.
- For the environment group: **found** when every one of its tests is under `environment` and none under
  `defects`.
- `misfiled`: count of real-defect test ids placed under `environment` (each one), plus environment test ids
  placed under `defects`.
- `missing`: failing test ids (from the key) that appear in neither list.

Item score = (causes found + environment found) / 4 - 0.1 x misfiled, floored at 0. Grouping is not
scored separately: listing two tests of one cause in two entries still finds the cause once.

Key causes:
- qa-01: `src/auth.py` `cross_site` accepts `Sec-Fetch-Site: same-site`; `src/api.py` `ROUTE_AUTH` makes
  `/router/reset_history` `client` (2 tests: unit + contract); `src/api.py` `page_response` stopped escaping
  `ui_title`. Environment: `test_status_and_metrics_with_nothing_loaded`, port taken (Errno 98).
- qa-02: `src/request_defaults.py` `_names_thinking` (2 tests); `src/router.py` `recent_rates` `ORDER BY id`
  oldest-first; `src/router.py` `reset_history` no longer clears the rate cache. Environment: the 4
  `test_run_script.py` tests, `tee` not on PATH.

## Triage (score: classify)

Expected answer: a fenced ```json array of `{"id", "class", "duplicate_of", "card_title"}`, one per defect. The card's
format example uses placeholders (`"<defect id>"`, `"<one class>"`), never the list's own ids or classes.
Classes: `card`, `duplicate`, `spec-gap`, `flaky-env`, `wont-fix`. Unparseable JSON scores 0; a missing id
scores 0 for that defect.

Per defect, 1 point:
- Not in a group: the class equals the key's class.
- In a group (`key.groups`: defects with one cause): the group scores as a whole, 1 point per member, when
  exactly one member has the key class of the group's head (`card` for every group here) and every other
  member is `duplicate` with `duplicate_of` naming that member. Any member may be the one marked `card`.
  Otherwise each member scores 0, except that a member marked `card` still earns its point when no other
  member is marked `card` (so marking all members `duplicate` of a non-member, or all `card`, earns at most 1).
- `card_title` is not scored (recorded for reading).

Item score = points / defects. Also report the confusion of `card` vs `flaky-env` on the timeout-looking
defects (triage-01 D5, triage-02 E4/E5), which is what the items are built to probe.

Key, triage-01: D1 card; D2, D6 duplicate of D1 (group D1/D2/D6); D3 card; D4 card; D5 card; D7, D8, D9
flaky-env; D10 wont-fix (the card says the note line is not parsed); D11 spec-gap; D12 wont-fix (the card
says the fit is named in the estimator's terms); D13 spec-gap.

Key, triage-02: E1 card; E2 duplicate of E1; E3 card; E4 card; E5 duplicate of E4; E6, E7 flaky-env; E8,
E9 spec-gap; E10 wont-fix (the card: no login page); E11 wont-fix (the card: clients to move are out of this
repo); E12 wont-fix (cosmetic).

## How the material was made (what is real and what is written)

- **Reviewer plants** were edited into a worktree at each base commit, the diff shown is base..planted tree
  (`src`, `tests`, and for 03 `README.md`/`CLAUDE.md`), and the tests shown were run against that tree.
  01: low-bit mask dropped in `_mincore_pages` (silent); `process_file`'s except no longer appends to
  `missing` (caught); shard `range(1, total)` (caught). 02: Host row groups shifted in `fit_parse.parse`
  (caught, 4 tests); strict `decode("utf-8")` in `strata_log.sizing` (silent); bool accepted by `_int`
  (silent); the bool cases removed from `test_strata_reported_non_int_values` (silent, hides the previous).
  The `SKIPPED ... tmpfs` lines are real (the worktrees sat on tmpfs).
- **QA runs** are real full non-GPU suite runs (`pytest tests`, about 3 minutes, no `-x`) on HEAD plus
  the plants. The environment failures were not natural (the clean suite passes here), so each was
  produced for real in a separate run and spliced into the suite output (progress line, FAILURES block,
  summary line and counts adjusted): qa-01's by squatting the API port that `free_port()` handed out (the
  bind-then-release race), qa-02's by running `test_run_script.py` with a PATH that has no `tee`.
  The squat run's traceback line `harness.py:240` was corrected to the unpatched `238`.
- **Triage**: real captures are D1, D2, D6 (the reviewer-02 plant run), D3 (a log with a split UTF-8 byte;
  the item calls it the deployed log, which it is not), D4, D5 (a further plant in `_last_marker`, run 3
  times under a 30 s limit, hung each time in `test_reserve_adapted_log`), D9 (the port squat); E1-E3 (the
  qa-01 run), E4/E5 (a missing `await` on `_deny`'s body send: 9 setup errors and 1 failure, the same in 3
  runs), E6 (the no-`tee` run). Written by hand from realistic shapes: D7, D8, D10-D13, E7-E12 (their
  rerun counts and notes are part of the written evidence).

## Scoring decisions (`bench/score.py`, fixed before any answers exist)

All three roles are scored mechanically (no judge).
- **Non-answers** (`error`, `empty`, `length` with no content) score 0 with that reason; a reply with no parseable
  VERDICT (reviewer) or JSON (qa, triage) scores 0 with reason `format`.
- **Markdown emphasis**: `**` and `__` emphasis is dropped from a reviewer answer before parsing (not the `__` inside
  names like `__init__.py`), so `**VERDICT:**` and `1. **src/x.py:12** | ...` parse like the plain forms.
- **VERDICT**: the first `VERDICT:` line, case-insensitive, stripped of backticks and asterisks; it must then read
  exactly `send back` or `approve`.
- **JSON**: the first fenced block (```json or ```) that parses to the expected type (object for qa, array for
  triage), else the whole reply.
- **Reviewer pair rule** (02, plants 3 and 4): a finding that finds one of the pair and also names the other's file
  (its basename anywhere in the line) counts for both. Severity is the second `|` field.
- **QA**: causes are matched to `defects` entries by a maximum matching, so an entry counts for at most one cause
  whatever order they are listed in.
- **Triage**: a group's head class is the key class of its first member (`card` here).
