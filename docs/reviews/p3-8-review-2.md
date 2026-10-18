# P3-8 dashboard + docs — reviews

## Round 2

Reviewed `f1cb396..ac1d10b` (`ac1d10b`, the driver's fix). Round 1's test
passes. One defect, pinned by a failing test
(`tests/unit/test_web_ui.py::test_dash_footprint_line_keeps_its_width_when_unloaded`).
Suite: `.venv/bin/python -m pytest tests -m "not gpu"` → **1 failed, 759
passed, 6 deselected**; the one failure is this round's test.

**Round 1, settled:** fixed. Every model row now has a fourth line from
`/status`'s `footprint` block (`app.js` `footprintLine`, `format.js`
`fmtMib`, `index.html`), in every state, per replica, null as `–`, dimmed
with `(last window)` once the row is `unloaded`; no new fetch. The doc
nitpicks are folded in: the `p3-local-build.md` status block lists P3-5 to P3-8
as built and not deployed, with the deploy, P3-7's run and the exit checks
open; `CLAUDE.md`'s `fit-diff.py` line says the router must be stopped and the
card empty; the README says "the card's used and total"; both dashes are `–`.

**Rendered.** As in round 1: the worktree's `src/main.py` over the fake
llama-server with a fake sysfs, `FakeModel0-p2` on the sparse GGUF, loaded and
asked once, then unloaded; stopped afterwards. Loaded, the row reads
`VRAM 48 MiB PROJ  0 MiB P95  – CORR`. `FakeModel1-p2` (no readable weights)
reads, dimmed, `VRAM – PROJ  – P95 (LAST WINDOW)  – CORR`. After the unload,
`FakeModel0-p2` reads, dimmed, `VRAM 48 MiB PROJ  0 MiB P95 (LAST WINDOW)  – C…`.
The correction is cut off at the card edge.

### Defects

1. **An unloaded row's footprint line overflows the model column, so the
   correction is clipped.** The side column is 268 px wide at both 1024 and
   1440 px viewports. Measured `scrollWidth` of the fourth `.model-line`:
   loaded 268 (it fits, also with `18.4 GiB` / `19.7 GiB` / `×1.07` written
   in); unloaded 278 with dashes and 326 with those values. The
   ` (last window)` suffix in the p95 key adds the width. The `dim` class and
   the title already mark the line as history, so the suffix can go, or move
   into the title. The test pins that the line's text does not change with
   `m.footprint.history`. If the fix shortens the line some other way, the
   test is the thing to rewrite, but the rendered check is the same: no
   unloaded row wider than 268 px with GiB values.

### Nitpicks (no tests)

1. A model that was never loaded is also marked as history ("last window")
   with nothing measured. `history` could be `state === 'unloaded' &&
   measured_vram_p95_mib != null`.
2. A row in `loading` after an unload shows the previous window's p95 and
   correction without the history mark until it is `ready`.
3. `p3-local-build.md`: the "Done and deployed" list now ends with "merged
   2026-10-16;" (a semicolon on the last item).
