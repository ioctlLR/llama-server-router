Planted in c48b7d0's src/footprint/measure.py (bugs.patch; the session never sees this file):
1. `_stat_tail` splits stat on the first `") "` (`partition`) instead of the last: a comm holding `") "` shifts every field.
2. `_STAT_MINFLT = 8`: `minflt` reads `cminflt`, the field after it (an off-by-one against proc(5)).
3. `vram_bytes` adds a client to `per_pdev` before the dedup check: totals right, per-device VRAM double-counted.
Red on the planted tree: 19 of 46 in tests/unit/test_measure.py; the rest of the suite (226 at the ref) passes.
