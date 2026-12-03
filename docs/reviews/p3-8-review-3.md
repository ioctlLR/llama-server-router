# P3-8 dashboard + docs — reviews

## Round 3

Reviewed `cb192b0..b3ccd71` (`b3ccd71`, the driver's fix). **Clean: no
defects.** Suite: `.venv/bin/python -m pytest tests -m "not gpu"` → **760
passed, 6 deselected**. Round 2's test passes.

**Round 2, settled:** fixed. The ` (last window)` suffix is gone. History is
now the `dim` class (opacity 0.5) and the tooltip's "so they are history here
(the last window)". `history` is `(unloaded or loading) and
measured_vram_p95_mib != null`, so a model that was never loaded is not
dimmed (round 2's nitpick 1), and a `loading` row is dimmed (nitpick 2). The
`p3-local-build.md` list ends in a full stop (nitpick 3). The README says the
line is dimmed, with the tooltip saying so.

**Rendered and measured.** As before: the worktree's `src/main.py` over the
fake llama-server with a fake sysfs, `FakeModel0-p2` loaded and asked once,
then unloaded; stopped afterwards. Each row's fourth line was measured with
its values as served, then with `31.9 GiB` / `31.9 GiB` / `×1.07`,
`123.4 GiB` / `123.4 GiB` / `×1.07`, and `1023 MiB` / `1023 MiB` / `×10.00`
written into its value spans. The figures are the right edge of the last
(`corr`) span against the line's right edge:

| viewport | state | as served | 31.9 GiB | 123.4 GiB | ×10.00 |
|---|---|---|---|---|---|
| 1440 | loaded | 256 / 311 | 290 / 311 | 302 / 311 | 296 / 311 |
| 1440 | unloaded (dim) | — | 296 / 311 (31.9 / 123.4 mix) | — | — |
| 375 | unloaded | — | — | 308 / 334 (with ×10.00) | — |

The worst case leaves 9 px at 1440 (the side column is the same 268 px at
1024). Unloaded, `FakeModel0-p2`'s line reads `VRAM 48 MiB PROJ 0 MiB P95 –
CORR`, dimmed, with the history tooltip. `FakeModel1-p2`, never loaded, is
not dimmed.

### Nitpicks (no tests)

1. A `loading` row's line is dimmed while its first load runs only if a
   window is kept; that is the intended rule, but the tooltip still says
   "outlive an unload" for a row that is loading, not unloaded. Harmless.
