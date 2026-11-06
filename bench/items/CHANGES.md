# Item changes, 2026-11-05 (audit fixes)

Made in the builders (`build/swe_items.py`; the fiction items' builder is private) and regenerated. The fiction rows are left out: they quote the private source.
"Messages changed" = what the model is sent changed; those items must be rerun for models already run.
Key-only changes need only a rescore.

| Item | What changed | Messages changed |
|---|---|---|
| swe-triage-01 | Output example no longer shows D1 `card` / D2 `duplicate_of` D1 (which was the key); now one placeholder object (`"<defect id>"`, `"<one class>"`, ...) | yes |
| swe-triage-02 | Same (example had E1 `card` / E2 `duplicate_of` E1) | yes |

Scorer (`score.py`, all items): `**`/`__` emphasis is dropped before parsing reviewer, continuity, swe-reviewer and
chapter-notes answers; a fiction reviewer answer with no parseable verdict is recorded `verdict: null`,
`verdict_missing: true` and halves F1 like a PASS (READMEs updated). Rescore existing answers.

Unchanged: swe-reviewer-01..03, swe-qa-01/02.
