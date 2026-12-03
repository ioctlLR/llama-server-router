# P3-8 dashboard + docs — reviews

## Round 1

Reviewed `b6fa4fc..5c10625` (`6d84c03` docs, `9d113bd` test, `5c10625`
feat). One defect, pinned by a failing test
(`tests/unit/test_web_ui.py::test_dash_model_rows_show_the_footprint`).
Suite: `.venv/bin/python -m pytest tests -m "not gpu"` → **1 failed, 758
passed, 6 deselected**; the one failure is this round's test.

**Rendered.** The worktree's `src/main.py` was booted over the fake
llama-server (`core.fake_boot.boot_router`, a fake sysfs under
`FOOTPRINT_SYSFS_ROOT`, the sparse dense GGUF of
`test_footprint_served_http.py` as `FakeModel0-p2`'s weights), the model
loaded and asked once, then unloaded; the process was stopped afterwards.
`/status?stats=0` carried `projected_vram_mib` 47.95, `measured_vram_p95_mib`
0.0, `correction` null for the loaded model, all null for `FakeModel1-p2`
(no readable weights), and the top-level `footprint` with card
`0000:03:00.0` unattributed 1024 / device 1024 of 32768 MiB. In `/dash` the
popover shows "VRAM footprint (per replica)": Projected 48 MiB, Measured p95
0 MiB, Correction —; then "Unattributed VRAM per card": `last 1,024 · p95
1,024 · max 1,024 MiB · card used 1,024 of 32,768 MiB`; then the replica
card. Fields and units are right: per-replica p95 against the per-replica
projection, the EWMA correction as `×n.nn`, MiB throughout, null as `—`. No
new fetch (it reads the `/status` `app.js` already polls), no `/instance`.
With the popover left open across the unload, it redraws with the footprint,
"from the last window" beside the p95, and "Not loaded".

### Defects

1. **The model rows show no footprint, so an unloaded model's is never
   shown.** The card says "the `/dash` model rows and their replica popover
   show the footprint"; only the popover does. The popover opens only from
   the row's details button, which `index.html` disables on `!m.replicas`.
   So the projection of a model that is not loaded (the number worth seeing
   before a load), and the measured p95 and correction kept as history after
   an unload, are reachable only by holding the popover open across the
   unload; once closed it cannot reopen. The "from the last window" note is
   therefore effectively dead code. Fix: a compact footprint on the row
   (projected / p95, the correction), marked as history when the row is
   `unloaded`, or let the details button open the footprint for an unloaded
   model; either way the README's dashboard paragraph follows. Test:
   `test_dash_model_rows_show_the_footprint` (the `rows` computed in `app.js`
   or the row markup in `index.html` must read `footprint`).

### Nitpicks (no tests)

1. `docs/p3-local-build.md`'s status block: the "Done and deployed" list still
   ends at P3-5 with "nothing calls them until P3-6", stale now that P3-6
   calls them; the new "Open: only the deploy and the hardware steps (...)"
   line is not wrapped like the rest, and names neither the exit checks nor
   P3-7's run the way `phased-plan.md` now does.
2. `CLAUDE.md`'s `fit-diff.py` line says it takes the GPU but not that the
   router must be stopped (the fit projects against an empty card, and warns
   otherwise); the README says it.
3. README's dashboard paragraph: "each card's `unattributed` VRAM beside its
   total"; the line shows the card's used and total.
4. The unattributed block lists every card in every model's popover, also
   cards the model does not use. Fine with one card; with several, the
   model's own (`row.gpus` → pdev is not in `/status`) cannot be picked out.
5. `footprint.js` writes a null as an em dash `—`, `replicas.js` as an en dash
   `–`; one popover now shows both.
6. The "Projected" tooltip is static text about unknown terms. It says the
   same for a llama.cpp model with a full estimate as for an unloaded Strata
   model GBs short; `/status` carries no `unknown` count to tell them apart
   (P3-6 review 4's last-pass note left that to P3-8).
