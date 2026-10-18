# P3-7 fit-oracle diff — reviews

## Round 4

I reviewed `git diff 2a94dff..005616b`: the driver's tests (`46bea00`) and the
fix (`005616b`, which touches `scripts/fit-diff.py` and the README line). I
found **no defects**, so this round is clean apart from one acceptance point,
below, that the coordinator has to decide. I added no test. At `005616b`,
`test_fit_diff.py`, `test_fit_parse.py` and `test_footprint_estimate.py` all
pass (102 tests).

### Round-3 defect: fixed

`_first_table` drops every breakdown table after the first: lines
containing `common_memory_breakdown_print` that follow a second
`memory breakdown [MiB]` header. `parse` therefore sees only the
initial-parameters table, and the Host row comes from that same table.
That function name is part of each message (`LOG(..."%s: ", __func__)`), not
of the optional log prefix, so the filter works with or without
`--log-prefix`. For `c` unset with `np` > 1, the first table is also the
right one: it is the total `n_ctx_train` context a replica gets, which is
what the router's `context_window` assumes (`fit.cpp:270-277`).
`test_a_fit_that_measures_twice_is_not_counted_twice` passes, and so does
`test_every_device_row_is_counted` (two devices in one table).

### The pre-run items

1. **The argv and env are printed, and `--save-dir` writes fixtures. Done.**
   I checked that a saved file goes through the same two paths the
   committed fixtures do: `footprint.fit_parse.parse`, and P3-4's
   `fit_breakdown` regex in `test_footprint_estimate.py`. For each of the
   three fixtures I fed its raw text (the fixture minus its two `#` lines)
   through `main(..., --save-dir)` and read the saved `Llama.fit.txt`.
   `parse(saved) == parse(fixture)` and
   `fit_breakdown(saved) == fit_breakdown(fixture)` held for all three. They
   also held with the text re-split the way `run_fit_params` concatenates it
   (unprefixed stdout lines first, then the timestamped stderr). The header
   format is the fixtures' own: `# <argv>`, then `# env: <masks> <engine
   env>`. `ROCR_VISIBLE_DEVICES` is included when the environment has it, as
   it does on this box.
2. **A failed run quotes the error line, not the usage hint. Done.** The
   message is the first line that starts with `error`, and otherwise the last
   line.
3. **The warning for a card that is not empty is in place, but it does not
   use sysfs.** It reads `free` and `total` from the fit's own first table,
   after the run, and warns below 90% free. That needs no GPU access beyond
   the fit itself, and the first table's terms do not depend on free VRAM,
   so the rows stay valid either way. **It is not the sysfs check the
   coordinator asked for**, and it has two real weaknesses:
   - It can only warn after the GPU-taking run, never refuse before it.
   - It trusts the backend's free figure. That figure is device-wide only if
     the backend reports device-wide budgets (RADV's memory budget does, as
     far as I know; I did not verify it here). If it did not, the warning
     would never fire.

   **Exact fix, if sysfs is required.** Before the runs in `main`, for each
   `/sys/class/drm/card*/device` that has `mem_info_vram_total`:
   - match it to a pinned GPU through `unique_id` (on this box `card0`'s
     `unique_id` is `645c02b6243db073`, the id in `ROCR_VISIBLE_DEVICES`
     `GPU-645c02b6243db073`), or check every card;
   - compute `used = int(mem_info_vram_used)` and
     `total = int(mem_info_vram_total)`;
   - when `used > 0.1 * total`, print
     `warning: the card is not empty (cardN: <used MiB> of <total MiB> used): stop the router first`
     to stderr.

   Wrap the read in `try/except OSError`, so a box without amdgpu sysfs
   prints nothing. The table-based warning can stay as a second signal.
   These are plain file reads; they do not touch the GPU. (When I read them
   during this review, `card0` showed 24.8 GiB of 31.9 GiB used, so a model
   is resident right now. The check would have fired.)

### Nitpicks (no test)

- `test_save_dir_writes_each_models_raw_fit_in_the_fixture_format` feeds
  `FIT_TEXT`, which already carries the fixture's two `#` header lines, so
  the saved file has four. It also checks only the bytes, not that the file
  parses. Feeding `FIT_TEXT` without its header lines and asserting
  `parse(saved) == parse(FIT_TEXT)` would pin what I checked above by hand.
- The error-line search needs the line to *start* with `error`. A model-load
  failure logs `<ts> E llama_model_load: error loading model: ...` behind
  the log prefix, so its quoted line falls back to the last line, which is
  the generic `failed to fit CLI arguments to free memory, exiting...`.
  Fix: strip the prefix the way `fit_parse._strip` does and search for
  `error` in each line.
- `diff_model` builds the argv twice (once in `_diff_llama`, once for the
  record). That is harmless, because `fit_argv` is pure.
