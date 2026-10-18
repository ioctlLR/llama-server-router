# P3-7 fit-oracle diff — reviews

## Round 1

Reviewed `git diff 37bc313..2416c17` on `p3-7-fit-diff`: `scripts/fit-diff.py`
(new), `tests/unit/test_fit_diff.py` (new), one README line. Each defect below
is a failing test appended to `tests/unit/test_fit_diff.py`. The script is
unchanged. Nothing was run against a GPU, and no llama binary was started.

**The llama.cpp source used.** `~/src/vendor/llama.cpp` is checked
out at `27c7a769d`, the commit the script cites and the build the fixtures
came from. Facts about options come from `common/arg.cpp` and
`common/preset.cpp` there. I extracted every `add_opt(common_arg(...))`
(359 options): its spellings, its negations, whether its handler takes a value
(`handler_void` / `handler_bool` take none), and its `set_examples` /
`set_excludes`, with `mmproj_examples` resolved from `arg.cpp:60`. The options
`llama-fit-params` accepts are the ones in `LLAMA_EXAMPLE_FIT_PARAMS` or
`LLAMA_EXAMPLE_COMMON` and not excluded from it (`arg.cpp:1441`, 122 options).
An argument outside that table aborts the run:
`error: invalid argument: <arg>` (`arg.cpp:829-830`). `fit-params.cpp:23`
then returns 1.

### The driver's three calls

1. **`FIT_UNSUPPORTED`: refuted.** It is right to drop and report the keys
   fit-params rejects. It is also right that mmproj and the MTP draft then go
   uncounted by the oracle. The set itself is not fit-params' option table.
   It is the three fixtures' `.skipped` files, matched by key spelling. Two
   gaps follow: other spellings of those options (finding 1), and other
   router preset keys fit-params also rejects (finding 2). The second half of
   the call is also only half done: what the fit is not given is still
   counted on the estimate side of the rows (finding 6).
2. **Argv rendering: refuted on both counts.** The one/two-dash list does not
   match `arg.cpp`. Fit-params accepts single-dash options of three or more
   letters that the list lacks: `-ncffn`, `-kvo`/`-nkvo`, `-lzm`, `-Crb`,
   `-hff`/`-hfr`/`-hft`. The server-only ones (`-ctxcp`, `-sps`, `-lcs`, ...)
   do not matter here because fit-params rejects them anyway (finding 4).
   The heuristic is not needed at all. `common_preset::to_args`
   (`preset.cpp:37-79`) is how llama.cpp itself turns a preset into an argv:
   it uses the option's **last** spelling, the long form. Booleans as `on`/`off`
   are right for value options: `-fa` takes `on|off|auto`, `arg.cpp:1758`.
   They are wrong for flag options, which take no argument (finding 3).
3. **`num_gpus` = max pin + 1, no NVML: refuted.** The router's count is
   `replicas.detect_num_gpus` (`replicas.py:61`): `[router] NUM_GPUS`, then
   NVML, then pins. On this box (AMD, no NVML) skipping NVML changes nothing.
   Ignoring `NUM_GPUS` does: a `gpus = "all"` model is then masked
   differently from its replica (finding 8). The script should call
   `detect_num_gpus` itself instead of keeping a second copy of its last
   branch.

### What was checked and cleared

- *`ngl` and its spellings.* `arg.cpp` has `-ngl`, `--gpu-layers`,
  `--n-gpu-layers`, which is exactly `_NGL_KEYS`. Dropped from engine
  defaults and from `[args]`.
- *The env.* `fit_env` is `Placement.replica_env`: the router's environment,
  then the engine `env`, then the CUDA/HIP masks and the Vulkan map on top.
  That is what `Scheduler.replica_env` (`scheduler.py:306`) hands
  `_start_replica` (`scheduler.py:517`), less the engines' API key
  (`API_KEY_VARS`), which a fit does not need. It agrees once the GPU count
  agrees (finding 8).
- *Strata.* It is not run. It renders a `skipped:` line, and has no estimate
  or error.
- *Term coverage.* Every one of `TERM_NAMES` either lands in a row's sum or
  in an `est-only` line, so no estimate term is silently lost. Which tier and
  row a term lands in is wrong in findings 5 and 6.
- *Merged order.* Engine defaults come before `[args]`. When the same option
  has an alias pair that `merge_args` does not know (e.g. `t` in defaults and
  `threads` in `[args]`), both reach the argv, and the model's comes later,
  which wins on llama.cpp's CLI. That is the same outcome as the preset
  cascade.

### Defects

1. **An unsupported option under another spelling reaches the argv.**
   `fit_argv` matches `FIT_UNSUPPORTED` against the key as written
   (`fit-diff.py:145`). `cram`, `mm`, `kvu`, `model-draft` and
   `spec-draft-model` are spellings the router accepts (`config.PRESET_KEYS`)
   of options fit-params rejects, and they are passed through. Example:
   `-cram 8192`, which gives `error: invalid argument: -cram`. The canonical
   `examples/router.toml` puts `cram = 8192` in the engine defaults, so
   **every** model on that template fails its fit.
   `test_an_unsupported_option_is_dropped_by_every_spelling` (parametrized
   over the five spellings).
2. **Other router preset keys that fit-params rejects reach the argv.**
   `chat-template`, `chat-template-file`, `no-jinja`, `mmproj-offload` /
   `no-mmproj-offload` and `no-kv-unified` / `no-kvu` are all router preset
   keys. None of them is in fit-params' table: chat templates are server/CLI
   options, the mmproj options are `mmproj_examples`, and `kv-unified` belongs to the server and batch tools.
   They are missing from `FIT_UNSUPPORTED` because no fixture
   happened to use them. `test_every_preset_key_fit_params_rejects_is_dropped`.
   The fix for 1 and 2 is one change: decide by option, against
   fit-params' table, not by spelling against three fixtures.
3. **A flag option is given a value.** `_value` turns `True` into `on`, and a
   flag (`handler_void` / `handler_bool`) consumes no argument
   (`arg.cpp:846-853`). So `--swa-full on` makes `on` an invalid argument.
   `swa-full` and `cmoe`/`cpu-moe` are flags fit-params accepts, and the
   estimator reads both. A false flag becomes `--swa-full off`, which fails
   the same way. llama.cpp's own rule (`preset.cpp:53-64`): truthy means the
   flag alone; falsey means its negation, or nothing when it has none.
   `test_a_flag_option_takes_no_value` (`swa-full` true / false, `cmoe` true).
4. **Single-dash options missing from `_SINGLE_DASH` are double-dashed.**
   `ncffn = 4` becomes `--ncffn 4`, but `arg.cpp` has only `-ncffn` /
   `--n-cpu-ffn`. That is an invalid argument, and it is a footprint key.
   `test_a_single_dash_option_outside_the_list_is_spelled_as_llama_cpp_accepts`.
5. **The Host row ignores the mapped tier.** `_est_sum(est, "host", ...)`
   (`fit-diff.py:218`) leaves out `mapped`. Under the default load mode the
   estimate puts the host-side weights (token_embd, n-cpu-moe experts) on
   `mapped`. The fit's Host model column counts them anyway: P3-4 matches the
   27B's 388 MiB *mapped* dense weights to the fit's Host 388
   (`test_footprint_estimate.host_side`). The diff then reads `host weights
   388 / 0 / -388`, and the 388 shows again as `est-only mapped`. The module
   docstring's "the oracle has no row for it" is wrong for the same reason.
   `test_the_host_row_counts_mapped_weights`.
6. **Terms for keys the fit was not given stay in the compared rows.** With
   `mmproj` and `spec-type`/`md` dropped, the fit loads neither the mmproj nor
   the MTP blocks or draft model, and keeps no draft KV. P3-4 pins
   `mtp == 0` and `kv_draft == 0` for the fit's argv without `spec-type`. The
   estimate's `mmproj`, `mtp` and `kv_draft` are still summed into the vram
   weights and kv rows. Every deployed MTP or vision model then reports those
   terms' whole size as estimate error, which defeats the purpose of naming
   the wrong term. They belong in `est-only` (or in a row labelled as not
   passed).
   `test_terms_of_keys_the_fit_was_not_given_are_not_compared`.
7. **Only the first device row is compared.** A model pinned to two GPUs is
   masked to both, so the fit prints one row per device. The estimate's vram
   tier is the model's whole VRAM, but `fit.devices[0]` alone is diffed
   against it (`fit-diff.py:209-214`). `examples/models/` pins `[0, 1]` and
   `[0, 2]`. `test_every_device_row_is_counted` (two device rows, summed).
8. **`_num_gpus` ignores `[router] NUM_GPUS`.** With `NUM_GPUS = 2` and a
   `gpus = "all"` model, the replica's mask is `0,1` and the fit's is `0`.
   `test_main_counts_gpus_as_the_router_does`.
9. **A run that failed is reported as "no oracle: None" with exit 0.** When
   fit-params rejects its argv, it prints the parser's error and no table.
   `parse` then returns `no_oracle=True, reason=None` ("text with neither a
   projection nor a table"), and `diff_model` treats that as a clean
   no-oracle. The binary's own words are dropped, and `main` exits 0.
   Findings 1 to 4 all end this way, so the first hardware run would print
   `no oracle: None` for every model. Only an abort with a reason is
   no-oracle; anything else without a table is an error that carries the
   text. `test_a_run_that_printed_no_table_is_an_error`.

### Nitpicks (no test)

- `render(..., free_vram_note=False)` takes a parameter it never reads.
- `_option`'s branch for a key that is "already dashed" is unreachable: the
  loader's `_INI_KEY` refuses a key starting with `-`.
- The rows are the fit's three columns (weights / kv / compute). The estimate
  terms behind each sum (dense vs experts vs mtp; kv_full vs kv_swa vs
  kv_recurrent) are not printed, so a delta cannot be traced to a term
  without rerunning the estimate. The card asks for "term by term". An
  indented breakdown under each row would cost little.
- A preset key spelled as llama.cpp's env name (e.g. `LLAMA_ARG_CTX_SIZE`)
  is valid for llama-server: `get_map_key_opt` maps env names. The script
  would render it `--LLAMA_ARG_CTX_SIZE`. The same applies to
  `LLAMA_ARG_N_GPU_LAYERS`, which escapes the `ngl` drop, and an
  `LLAMA_ARG_N_GPU_LAYERS` in the router's own environment would abort the
  fit too.
- `est-only` lists 0 MiB `mapped` terms (e.g. `mtp mapped 0`), which is noise.
- The card says the fit runs "against the free VRAM of an empty card". The
  script neither checks nor warns that the card is empty (router stopped).
  The `fit:` line's free MiB is the only hint.
- In the tests, `test_default_runner_exists_and_is_not_called_when_injected`
  checks only that `run_fit_params` is callable and its `__name__`.
  `test_unsupported_keys_land_in_skipped_in_merged_order` pins
  `FIT_UNSUPPORTED` as a literal, so it restates the constant rather than
  checking it against anything.
