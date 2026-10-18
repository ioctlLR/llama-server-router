# P3-7 fit-oracle diff — reviews

## Round 2

I reviewed `git diff 880558d..98649f5` (`scripts/fit-diff.py` only), against
llama.cpp at `27c7a769d` (`~/src/vendor/llama.cpp`) as in round 1.
There are two defects. Each has a failing test appended to
`tests/unit/test_fit_diff.py`, and one earlier test that pinned wrong
behaviour has been corrected (below). The script itself is unchanged.

### Round-1 defects: all nine fixed

I re-extracted every `add_opt(common_arg(...))` from `common/arg.cpp`:
the spellings, the negations, whether the handler takes a value, and the
examples with `mmproj_examples` resolved. `FIT_OPTIONS` is exactly the 122
options fit-params accepts, with the same spellings, negations and flag
flags. No row is missing, and none is extra.

1. Spellings such as `cram`, `mm`, `kvu` and `model-draft` are now decided
   by option. They land in `skipped`.
2. `chat-template[-file]`, `no-jinja`, `[no-]mmproj-offload` and
   `no-kv-unified` are not in the table, so they are skipped.
3. A truthy flag is now passed with no value, and a flag with no negation is
   left out when falsey. A falsey flag that has a negation is still wrong:
   see new defect 1.
4. Every spelling now takes its dashes from the table (`-ncffn`).
5. The Host row now sums `host` and `mapped`.
6. `_left_out` takes the `mmproj`, `mtp` and `kv_draft` terms out of the rows
   when their keys were skipped. The match is on every `PRESET_KEYS` spelling
   (`mm`/`mmproj`, `spec-type`, `md`/`model-draft`/`spec-draft-model`).
7. The device rows are summed.
8. The script now uses `detect_num_gpus`, the router's own function.
9. Text with no table and no abort reason is now an error that quotes the
   last line of output.

### The driver's points

- **Each key is rendered in its own spelling, with the table's dashes.**
  Accepted. Every spelling in the table is a real `arg.cpp` spelling, so
  `-fa` and `--flash-attn` both parse. llama.cpp's own `to_args` would use
  the long form, but nothing depends on that choice.
- **`FIT_UNSUPPORTED` is kept but decides nothing, and a test pins it.** Not
  a defect. Its comment says it is documentation of the fixtures and that the
  table decides. The pin restates the constant, but the same test also checks
  `skipped`, which is real behaviour. Nitpick: delete the constant and the
  literal assertion. As documentation it is also incomplete: `cram` and
  `chat-template` are missing from it.
- **`est-only` still repeats a mapped term that the Host row counts, and a
  test pins `est-only mapped dense_weights 100`.** This is a defect (new
  defect 2), and the pin is wrong. `est-only` means "the oracle has no row
  for this term". After round 1's fix 5, the mapped weights terms are in the
  Host row. Listing them as `est-only` invites a reader to add them a second
  time, and it contradicts the module docstring, which says in the same
  paragraph both that the Host row sums `mapped` and that `mapped` terms are
  `est-only`.
  **Earlier test corrected:** in `test_none_mib_counts_zero_and_is_est_only`
  I removed the assertion `"est-only mapped dense_weights 100" in lines`,
  with a comment. The new failing test pins the correct behaviour in its
  place.
- **`LLAMA_ARG_*` keys.** The router's loader *can* carry them:
  `config._INI_KEY` (`[a-zA-Z_][a-zA-Z0-9_.-]*`) accepts upper case.
  llama-server's preset reader maps an option's env name to the option
  (`preset.cpp:251-262`, `get_map_key_opt`), so a replica honours
  `LLAMA_ARG_CTX_SIZE = 4096`. The driver's description is out of date for
  98649f5. Such a key matches no row, so it is **skipped and reported**
  (`not passed to llama-fit-params: LLAMA_ARG_CTX_SIZE`), not rendered as
  `--LLAMA_ARG_...`. Likewise `LLAMA_ARG_N_GPU_LAYERS` does not reach the
  argv; it is listed as skipped. **Not a P3-7 defect.** The router's own
  view does not read env-named keys either (`PRESET_KEYS`, `facts`,
  `context_window`). The estimate would therefore miss
  `LLAMA_ARG_CTX_SIZE` in the same way the fit does, and the gap is the
  loader's. Nitpick: the loader should refuse env-named keys or map them,
  and the "not passed" line mislabels them as options fit-params rejects.

### New defects

1. **A falsey flag that has a negation is dropped instead of negated**
   (`fit-diff.py:287-289`). llama.cpp's `common_preset::to_args`
   (`preset.cpp:53-64`) turns a falsey flag into its negation
   (`args_neg.back()`) and drops the flag only when it has no negation. So
   `kv-offload = false` (or `kvo = false`) gives the replica
   `--no-kv-offload`, which puts its KV cache on the host. The fit gets
   nothing, so it projects the KV on the card, and `skipped` stays empty, so
   the gap is invisible. `op-offload = false` and `repack = false` are lost
   the same way. The opposite case is harmless: a negation key that is falsey
   (`no-kv-offload = false`) means the default for every footprint-relevant
   pair, and dropping it changes nothing.
   `test_a_false_flag_with_a_negation_renders_the_negation`, parametrized
   over `kv-offload`, `kvo` and `op-offload`.
2. **A mapped term that the Host row counts is also listed as `est-only`**
   (`fit-diff.py:439`, `t.tier == "mapped"`). See above.
   `test_a_mapped_term_counted_in_the_host_row_is_not_est_only`. The test
   also asserts that the Host row's sum includes the term, which already
   passes.

### Nitpicks (no test)

- The error for a run with no table quotes the *last* line. For an
  `invalid argument` that is the whole error. For a bad value
  (`error while handling argument`, `arg.cpp:875-878`), however, the message
  ends with the usage text, so the last line is
  `to show complete usage, run with -h`. Quoting the first line that starts
  with `error` would keep the cause.
- `_truthy` is case-insensitive and treats `no` as falsey. llama.cpp's
  `is_falsey` is case-sensitive and accepts `off`, `disabled`, `false` and
  `0`. TOML booleans arrive as Python bools, so this only matters for string
  values.
- `_value(True)` gives `on`, while the preset hands the replica `true`. Both
  are accepted by every value option that takes a boolean (`is_truthy`), so
  the difference is cosmetic.
- These nitpicks from round 1 still stand: `free_vram_note` is unused; the
  rows do not show which estimate terms make up each sum; and nothing checks
  that the card is empty.
