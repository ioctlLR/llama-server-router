# Fresh fits of the deployed files, 2026-10-18

`llama-fit-params` runs of the four llama.cpp models as /opt's router had them
deployed, on an empty R9700 (Vulkan1 / ROCm0), written at 19:20 by
`scripts/fit-diff.py --save-dir` (P3-7's hardware run). The older fixtures one
directory up are other presets and stay: `tests/unit/test_footprint_estimate.py`
pins them.

| fixture | deployed file | preset (`/opt/llama-server-router/configs/models/`) |
|---|---|---|
| `Qwen3-Coder-Next.fit.txt` | `unsloth/Qwen3-Coder-Next-GGUF/Qwen3-Coder-Next-UD-IQ4_XS.gguf` | `Qwen3-Coder-Next.toml`, engine `rocm`: `n-cpu-moe 26`, `b/ub 4096`, `c 393216`, `np 2`, `lm none` |
| `Qwen3.6-35B-A3B.fit.txt` | `unsloth/Qwen3.6-35B-A3B-MTP-GGUF/Qwen3.6-35B-A3B-UD-Q4_K_S.gguf` | `Qwen3.6-35B-A3B.toml`, engine `vulkan`: `ub 2048`, `c 250000`, `np 5`, q8_0 KV, `spec-type draft-mtp` |
| `Qwen3.8-27B.fit.txt` | `ukisai/Swift-1.5-Qwen3.8-27B-GGUF/Swift-1.5-Qwen3.8-27B-Q5_K_M.gguf` | `Qwen3.8-27B.toml`, engine `vulkan`: `ub 1024`, `c 100000`, `np 2`, q8_0 KV and draft KV, `spec-type ngram-mod,draft-mtp`, mmproj on the CPU |
| `gpt-oss-20b.fit.txt` | `unsloth/gpt-oss-20b-GGUF/gpt-oss-20b-UD-Q6_K_XL.gguf` | `gpt-oss-20b.toml`, engine `vulkan`: `ub 2048`, `c 655360`, `np 5`, q8_0 KV |

(Paths are under `/srv/ai/models/`.) Qwen3.8-Flash-Next is Strata and has no
oracle. The first two lines of each fit are the argv and the env the run used;
the env holds only device masks (`CUDA_VISIBLE_DEVICES`, `HIP_VISIBLE_DEVICES`,
`GGML_VK_VISIBLE_DEVICES`, and the box's own `ROCR_VISIBLE_DEVICES` GPU id).
No keys or tokens.

- `fit-diff.out`: the script's term-by-term diff of that run (fit vs estimate).
- `<model>.tables.json`: each deployed GGUF's header, read-only, by
  `dump-gguf-tables.py <file.gguf>`: every tensor's bytes in file order plus
  the `<arch>.*` keys the estimator reads. `tests/unit/test_footprint_deployed.py`
  rebuilds a sparse GGUF from it (`tests/core/gguf_sparse.py`) and checks the
  estimate against the fit; `tests/unit/test_fit_parse.py` parses the fits.
  Regenerate a table only when the deployed file changes, and then record a
  fresh fit with it.
