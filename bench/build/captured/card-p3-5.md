### P3-5 engine-reported terms and log parsers

*Rewritten 2026-10-18.* Strata's `INFO` facts are served over HTTP now, so
most of the original Strata log parser is gone. What is left:

- **Strata, over HTTP.** `footprint/engine_reported.py`,
  `strata_reported(stats) -> EngineReported` (all MiB). It takes the stats the
  router already reads (`engine_stats.strata_stats`, `extras.engine`: Strata
  serves every `INFO k=v` fact in `GET /metrics`'s `engine` block) and returns
  `expert_slots`, `expert_cache_mib`, `vram_free_mib`, `arena_mib` and
  `context`, each `None` when absent (an older engine, the tier off). No new
  fetch, and no reader of the GPU locks. The committed fixture
  (`tests/fixtures/engine_stats/strata-metrics.json`) carries `expert_slots`
  and `expert_cache_mib` but not `vram_free_mib` or `arena_mib`. *(Done
  2026-10-18: its `engine` block is now the deployed replica's, from `GET
  /status`, with the whole INFO line; `tests/fixtures/README.md` has the
  diff.)*
- **Strata, from its log.** `footprint/strata_log.py`,
  `sizing(log_path) -> Sizing | None`, reading the log the model's JSON names
  (`StrataRef.log`). The log is appended across starts, so it reads only after
  the last `[strata] <ts> engine started:` marker, from the end of the file
  (it is large), off the event loop. It parses:
  - `strata generate: expert cache auto: 19.06 GiB free, 620 MiB reserved
    (+218 MiB for the draft head) -> 7356 slots`: free, reserve, draft head
    and the blob-count slots;
  - the `expert cache N slots, X GiB of VRAM` line after it, which is the real
    size: per-pair sizing under a native pack and a profile gives more slots
    than the auto line;
  - `LOW` (the recommended `--vram-reserve-mib`) and the `WARNING` a
    `reserve_adapted` card prints instead.

  Parse `k=v` pairs and labelled numbers, never positions: 0.1.45's `INFO`
  line gained a `logit_bias=1` prefix. Know that "N MiB reserved" is only
  `--vram-reserve-mib`; the engine's reserve also adds `prefill_mib` and the
  first pipe buffer. Fixture lines are copied out of
  `/opt/strata/strata-swift-iq3_s.log` into `tests/fixtures/strata_log/` by the
  parent (a `/opt` read), at least two starts' worth, so the marker logic is
  tested. *(Done 2026-10-18, `tests/fixtures/strata_log/`: the deployed log
  has no `LOW` or `WARNING` start, so those fixtures are written by hand from
  the deployed engine's format strings. Both are variants of the engine's
  `strata serve: N MiB of VRAM free with everything loaded` line, which every
  start prints, so the free figure after loading is parsed from it too.)*
  The `[strata] note: ... MiB of VRAM free` line is not parsed: it is
  serve's stdout (it lands in the router's log), conditional, and repeats
  `vram_free_mib`.
- **llama.cpp.** `footprint/fit_parse.py` parses `llama-fit-params` output
  (`tests/fixtures/fit/*.fit.txt`): the `common_params_fit_impl: projected to
  use N MiB ...` lines per device, in the estimator's term names where the fit
  names them. It recognizes `failed to fit params to free device memory:
  n_gpu_layers already set by user ..., abort` (what every deployed worker logs
  under `ngl = 99`; the line also reaches the router's stderr tail) as "no
  oracle data", not an error.
- `estimate()` stays pure over the config and the files. The engine-reported
  terms (`mib` None, source `engine (P3-5)`) are filled in by P3-6's join, not
  by the estimator.

Tests are mechanical against the fixtures (the 27B writes them), and Flash-Next
can pick the fixture lines.

