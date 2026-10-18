# P3-7 fit-oracle diff — reviews

## Round 3

I reviewed `git diff db37a87..fed75a9`, which changes only
`scripts/fit-diff.py`. I checked it against llama.cpp at `27c7a769d`
(`~/src/vendor/llama.cpp`). There is one defect, pinned by a
failing test appended to `tests/unit/test_fit_diff.py`. The script is
unchanged. Round 1's fix 7 introduced the defect, and my round-1 test asked
for that fix.

### Round-2 defects: both fixed

1. **A falsey flag with a negation now renders as its negation.** A positive
   spelling that is falsey appends `negations[-1]`, the long form, which is
   what `common_preset::to_args` does. Examples: `kv-offload = false` and
   `kvo = false` become `--no-kv-offload`; `op-offload = false` becomes
   `--no-op-offload`; `repack = false` becomes `--no-repack`. A negation
   spelling that is falsey (e.g. `nkvo = false`) still renders as nothing.
   That is the default for each of these pairs, so it is right.
2. **A mapped term the Host row counts is no longer listed as `est-only`.**
   A mapped `ngram_table` (Strata only) would still be listed, by its name.
   The module docstring now agrees with the code.

### New defect

1. **A fit that measures more than once is counted once per measurement.**
   `fit-diff.py:389` sums `dev.terms[term]` over every entry in
   `fit.devices`. `parse()` appends the device rows of *every* breakdown
   table in the text, and llama.cpp prints a whole table on every
   measurement: `common_get_device_memory_data_impl` calls
   `common_memory_breakdown_print`, `common/fit.cpp:147`. The fit measures
   again in these cases:
   - when `c` is unset and `np` > 1 (`fit.cpp:276`). The router allows that
     shape; it refuses only an unset `np` under `kv-unified`;
   - on every retry when the initial parameters do not fit
     (`fit.cpp:415`, `596`, `625`). That covers a config at the edge, which
     is exactly what the diff is for, and any run on a card that is not
     empty.

   On a single card, two tables give twice the card's weights, KV and
   compute. Meanwhile `fit.host` is overwritten by each table, so the Host
   row comes from the *last* table while the device rows add up all of them.
   Before round 1's fix, `devices[0]` read the first table's card and so was
   right for one card. My round-1 test `test_every_device_row_is_counted`
   still holds: it is two devices in one table. The fix must sum the devices
   of **one** table, the initial-parameters one. Where it belongs is the
   driver's call. `fit_parse` flattens tables, and P3-5's `Fit` has no table
   boundary, so the fix may be a `Fit` that keeps the first table (the
   header line `| memory breakdown [MiB]` starts each one).
   Test: `test_a_fit_that_measures_twice_is_not_counted_twice` (two
   identical one-card tables: one table gives 10827 / 13734 / 1010, the sum
   gives 21654 / ...).

### Worth fixing before the hardware run

These are the nitpicks from rounds 1 and 2, plus one new gap, that would
mislead whoever does the run. The rest (`free_vram_note`, `_truthy`'s `no`,
`on` vs `true` on value options, 0 MiB `est-only` lines, the dead
`FIT_UNSUPPORTED`) can wait.

1. **The fixtures cannot be made from the script's output.** The card's
   hardware run "replaces the fixtures' models": fresh `*.fit.txt` files go
   in beside the old ones. Each committed fixture starts with
   `# <argv>` and `# env:` lines, then the raw `llama-fit-params` text.
   The script prints neither the argv nor the env, and it throws the raw text
   away after parsing. So the person at the box would have to rebuild each
   command by hand, which is the very argv/env derivation this script exists
   to do. Either print the argv and the relevant env, or add an option to
   write `<model>.fit.txt` in the fixtures' format.
2. **A failed run quotes the wrong line.** The no-table error quotes the
   *last* line of output. A rejected value (for example a mistyped `ctk`)
   raises `error while handling argument "...": ...` followed by the usage
   text and `to show complete usage, run with -h` (`arg.cpp:875-878`). The
   error then reads
   `llama-fit-params printed no memory table: to show complete usage, run with -h`.
   Quote the first line that starts with `error` (the router's own
   `last_error_line` looks for the error line the same way), and fall back to
   the last line when there is none.
3. **Nothing warns when the card is not empty.** After the defect above is
   fixed, the initial table's terms do not depend on free VRAM. The
   `fit: projected X MiB vs Y MiB free` line does, and on a card with a
   model resident it reads as a failed fit. One warning line when free VRAM
   is well below the card's total, or a note in `--help`/the README that the
   router must be stopped, would prevent a misreading.
4. **Env-named keys are labelled as rejected.** `not passed to
   llama-fit-params:` lists `LLAMA_ARG_*` preset keys as if fit-params
   rejected them, even though it accepts the options they name. This only
   matters if a deployed model file uses such a key. Before the run, grep the
   deployed `configs/models/` for `LLAMA_ARG_`. If none, nothing to do.
