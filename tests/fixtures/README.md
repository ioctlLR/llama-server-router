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
`/opt`'s `presets.ini` (`[*]` + the model's section, minus `ngl`, which aborts
a fit), env `CUDA_VISIBLE_DEVICES=0 HIP_VISIBLE_DEVICES=0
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
