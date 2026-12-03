# Hardware fixtures (P3-0 hardware step, 2026-10-10)

Captured by Claude on the dev box (kernel 7.0.0-38-generic, amdgpu, R9700 as
router GPU 0 = card1 `0000:03:00.0`; the iGPU is card2 `0000:7b:00.0`) from
the deployed router at `510a1f6`, one model loaded at a time, idle VRAM floor
57 MiB (router stopped, nothing loaded). Never regenerate these from a
session: both captures take the GPU.

## proc/

`scripts/fdinfo-probe.py <router-pid> --baseline-mib 57 --dump proc/<engine>`
with the router at pid 738128. Each directory is a `--proc-root`: the
router's children (`<pid>/stat`, `smaps_rollup`, the DRM `fdinfo/<fd>`
files), replaying to the same tree sums. `<engine>.report.txt` is the probe's
output at capture time.

| dir | model | tree | VRAM holder |
|---|---|---|---|
| `llama-vulkan` | Qwen3.8-27B | supervisor 738199 → worker 738249 | worker, 30526.1 MiB (4 duplicate client sightings) |
| `llama-rocm` | Qwen3-Coder-Next | supervisor 738378 → worker 738420 | worker, 31729.3 MiB |
| `strata` | Qwen3.8-Flash-Next | serve wrapper 738585 → engine 738587 | engine, 32033.1 MiB |

## fit/

`llama-fit-params` per llama.cpp model on the empty card, argv built from
`/opt`'s `presets.ini` as it was before P2.5 (`[*]` + the model's section,
minus `ngl`, which aborts a fit; a fresh capture, P3-7, builds it from the
engine's `defaults` + the model file's `[args]`), env `CUDA_VISIBLE_DEVICES=0 HIP_VISIBLE_DEVICES=0
GGML_VK_VISIBLE_DEVICES=1` as the router masks a replica (ROCm through the
ROCm build, the others through the Vulkan build). Each file's first lines
are the exact command and env.

- `<model>.estimate.txt`: `--fit-print on`, the per-device estimate table
  (device, model, context, compute MiB).
- `<model>.fit.txt`: the fit pass at `-lv 4` (the projection lines are
  trace-level): the `common_memory_breakdown_print` table, `projected to use
  ... vs ... free`, and the fitted CLI args.
- `<model>.skipped`: preset keys `llama-fit-params` does not accept, dropped
  from its argv. Most are server-only, but **`mmproj` and the MTP draft
  model (`md`, `spec-type`) do take VRAM**, so the fit undercounts 27B (and
  35B-A3B's MTP head); `kv-unified`/`kv-unified-per-slot` are dropped too,
  so the KV is sized as non-unified at the same total `c`.

# Engine stats fixtures (P2.8-1, 2026-10-17)

`engine_stats/` pins `src/engine_stats.py`'s adapters. Not live captures: the
production router was down and a capture would take the GPU, so each reply is
written from the serializer that produces it, field for field and in its
order, at the versions the router runs.

- `llamacpp-metrics.txt`: llama.cpp `27c7a769d`, `GET /metrics?model=<id>`
  (`tools/server/server-task.cpp`, `server_task_result_metrics::to_metrics`:
  the counters, the gauges, then the per-draft-position family; values as
  `std::stringstream` prints a double). A replica mid-generation with MTP
  drafting.
- `llamacpp-slots.json`: the same commit's `GET /slots?model=<id>` with
  `LLAMA_SERVER_SLOTS_DEBUG` unset (`server-context.cpp`,
  `server_slot::to_json(only_metrics=true)`): one slot generating, one done
  with a previous task, one never used (no task: only `id`, `n_ctx`,
  `speculative`, `is_processing`).
- `strata-metrics.json`: Strata 0.1.41 (`/opt/strata`, fb58e0db),
  `Service.metrics()` in `serve/server.py`: `live` while generating with one
  queued, two `requests` rows as the DONE handler appends them (newest
  first), `conversation_cache_view`, `totals`. Its `engine` block is a live
  capture (P3-5, 2026-10-18; see below).
- `strata-metrics.prom`: Strata's own `serve/prometheus.py` `render()` run
  over `strata-metrics.json`, with `Latencies` observed from its two rows
  (`?format=prometheus`, the text the router relabels).
- `strata-slots.json`: `GET /slots` for an engine without `--batch` (one
  entry, `n_prompt_tokens` = the running prompt).

# P3-5 captures (2026-10-18)

Taken by Claude from `/opt` at `8bf735b`, Flash-Next loaded by one chat
request on the otherwise idle router.

- `engine_stats/strata-metrics.json`'s `engine` block: verbatim from `GET
  /status` (`replicas[0].stats.extras.engine`, which is Strata 0.1.41's
  `/metrics` `engine` with only scalars kept; the raw block is all scalars
  but for a `vram` dict a VRAM rebalance adds). The serializer-built block it
  replaced had only the Monitor tab's keys: no `context`, `vram_free_mib`,
  `arena_mib`, `expert_*_primary` or the rest of the INFO line. Strata types
  an INFO value as an int when it is all digits, so `pcie_frac` and
  `spec_min_p` are strings. The rest of the file is still serializer-built.
- `strata_log/swift-iq3_s.log`: lines 1160-1304 of
  `/opt/strata/strata-swift-iq3_s.log` (engine 0.1.41): the tail of one run,
  then two starts. The first (`--max-context 262144 --kv-resident 32768`)
  sized 10220 / 13346 slots, the last 10117 / 13215 with 510 MiB free after
  loading.
- `strata_log/low.log`, `reserve-adapted.log`, `starting.log`: **written by
  hand**, no such start being in the deployed log. Each line is a format
  string from the deployed engine (`strings /opt/strata/engine/strata`, the
  same text as `src/program/generate.cpp` at 0.1.45) with numbers filled in
  the way the engine computes them: the LOW line's reserve is
  `--vram-reserve-mib + 512 - free`, and the WARNING line follows the
  "reserve leaves too few slots" line of the `reserve_adapted` path.
  `starting.log` ends in a start that has not reached its sizing lines yet.
- `fit/abort.router-tail.txt`: lines 98-101 of `/opt/llama-server-router/router.log`,
  a llama.cpp worker's stderr as the router echoes it (`[pid] ` prefixed),
  with the `failed to fit params ... n_gpu_layers already set by user to 99,
  abort` line every `ngl = 99` worker logs (`common/fit.cpp` at `27c7a769d`).
