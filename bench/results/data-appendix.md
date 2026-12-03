# Bench data appendix

Generated 2026-11-06 16:31 -0600.

- summary.json: 105 rows (judge opus)
- agentic.jsonl: 51 rows
- speed.jsonl: 78 rows
- judge-agreement.md: present
- run-all.log: 3 FOOTPRINT lines

## A. Role scores: mean [90% CI] (n)

| role | gpt-oss-20b | Qwen3.6-35B-A3B | Qwen3-Coder-Next | Devstral-Small-2 | Qwen3.8-27B | Gemma-4-31B | Heretic | Qwen3.8-Flash-Next | Qwen3.8-Flash-Next-Q4 |
|---|---|---|---|---|---|---|---|---|---|
| software: reviewer | 0.344 [0.167–0.510] (6) | 0.562 [0.344–0.781] (6) | 0.688 [0.510–0.865] (6) | 0.771 [0.583–0.958] (6) | 0.802 [0.646–0.938] (6) | 0.719 [0.573–0.875] (6) | - | 0.760 [0.625–0.896] (6) | 0.760 [0.625–0.896] (6) |
| software: triage | 0.670 [0.231–0.923] (4) | 0.960 [0.921–1.000] (4) | 0.599 [0.583–0.615] (4) | 0.878 [0.833–0.923] (4) | 1.000 [1.000–1.000] (4) | 1.000 [1.000–1.000] (4) | - | 1.000 [1.000–1.000] (4) | 1.000 [1.000–1.000] (4) |
| software: qa | 0.688 [0.625–0.750] (4) | 0.875 [0.750–1.000] (4) | 0.787 [0.700–0.875] (4) | 0.750 [0.500–1.000] (4) | 1.000 [1.000–1.000] (4) | 0.938 [0.875–1.000] (4) | - | 0.938 [0.812–1.000] (4) | 0.938 [0.875–1.000] (4) |
| fiction: bible-summarizer | 0.277 [0.000–0.536] (4) | 0.411 [0.000–0.821] (4) | - | - | 0.629 [0.219–0.875] (4) | 0.687 [0.607–0.754] (4) | - | 0.558 [0.357–0.755] (4) | 0.607 [0.214–0.844] (4) |
| fiction: bible-updater | 0.070 [0.050–0.090] (4) | 0.261 [0.198–0.326] (4) | - | - | 0.624 [0.607–0.642] (4) | 0.187 [0.150–0.219] (4) | - | 0.477 [0.438–0.517] (4) | 0.546 [0.497–0.594] (4) |
| fiction: bible-writer | 0.212 [0.175–0.263] (4) | 0.463 [0.400–0.550] (4) | - | - | 0.550 [0.525–0.575] (4) | 0.388 [0.350–0.425] (4) | - | 0.438 [0.400–0.475] (4) | 0.438 [0.400–0.475] (4) |
| fiction: chapter-notes | 0.000 [0.000–0.000] (2) | 0.242 [0.226–0.258] (2) | - | - | 0.373 [0.282–0.464] (2) | 0.222 [0.148–0.296] (2) | - | 0.238 [0.194–0.282] (2) | 0.263 [0.089–0.437] (2) |
| fiction: chapter-reviewer | 0.413 [0.172–0.632] (4) | 0.697 [0.667–0.727] (4) | - | - | 0.722 [0.623–0.813] (4) | 0.572 [0.490–0.664] (4) | - | 0.667 [0.538–0.769] (4) | 0.538 [0.333–0.730] (4) |
| fiction: continuity | 0.426 [0.354–0.497] (4) | 0.906 [0.889–0.924] (4) | - | - | 0.961 [0.947–0.974] (4) | 0.904 [0.889–0.933] (4) | - | 0.910 [0.880–0.947] (4) | 0.909 [0.842–0.976] (4) |
| fiction: copyeditor | 0.748 [0.625–0.870] (4) | 0.955 [0.935–0.983] (4) | - | - | 1.000 [1.000–1.000] (4) | 1.000 [1.000–1.000] (4) | - | 0.982 [0.962–1.000] (4) | 0.975 [0.950–1.000] (4) |
| fiction: drafter | 0.094 [0.000–0.281] (4) | 0.331 [0.062–0.600] (4) | - | - | 0.444 [0.294–0.625] (4) | 0.387 [0.219–0.575] (4) | - | 0.525 [0.494–0.556] (4) | 0.569 [0.500–0.637] (4) |
| fiction: heretic-sanity | 0.438 [0.438–0.438] (2) | 0.719 [0.688–0.750] (2) | - | - | 0.750 [0.750–0.750] (2) | 0.688 [0.688–0.688] (2) | 0.688 [0.688–0.688] (2) | 0.719 [0.688–0.750] (2) | 0.688 [0.688–0.688] (2) |
| fiction: review-writer | 0.475 [0.450–0.500] (2) | 0.700 [0.700–0.700] (2) | - | - | 0.775 [0.750–0.800] (2) | 0.675 [0.650–0.700] (2) | - | 0.725 [0.700–0.750] (2) | 0.700 [0.700–0.700] (2) |
| fiction: reviser | 0.150 [0.150–0.150] (2) | 0.705 [0.698–0.713] (2) | - | - | 0.803 [0.794–0.812] (2) | 0.794 [0.794–0.794] (2) | - | 0.784 [0.756–0.812] (2) | 0.841 [0.812–0.869] (2) |

### A2. Mean wall_s / predicted_n

| role | gpt-oss-20b | Qwen3.6-35B-A3B | Qwen3-Coder-Next | Devstral-Small-2 | Qwen3.8-27B | Gemma-4-31B | Heretic | Qwen3.8-Flash-Next | Qwen3.8-Flash-Next-Q4 |
|---|---|---|---|---|---|---|---|---|---|
| reviewer | 75.4 / 4242 | 134.7 / 7290 | 20.8 / 183 | 16.6 / 219 | 169.4 / 4917 | 127.5 / 3683 | - | 71.2 / 6449 | 82.3 / 5906 |
| triage | 40.9 / 2410 | 86.2 / 5810 | 22.0 / 456 | 17.0 / 412 | 73.1 / 2309 | 62.5 / 2688 | - | 23.7 / 2132 | 30.8 / 2289 |
| qa | 27.9 / 1498 | 88.8 / 4286 | 46.9 / 541 | 24.8 / 435 | 70.0 / 2156 | 60.3 / 2005 | - | 22.1 / 1824 | 29.3 / 2056 |
| bible-summarizer | 71.0 / 2724 | 191.7 / 9589 | - | - | 254.9 / 7355 | 176.4 / 3736 | - | 51.6 / 2638 | 62.7 / 3024 |
| bible-updater | 110.8 / 4646 | 145.8 / 6480 | - | - | 549.1 / 16477 | 119.8 / 3094 | - | 133.7 / 11286 | 176.1 / 12756 |
| bible-writer | 141.3 / 7007 | 203.7 / 10884 | - | - | 400.3 / 11048 | 178.6 / 5381 | - | 103.3 / 8542 | 125.7 / 8933 |
| chapter-notes | 75.5 / 3672 | 200.7 / 10467 | - | - | 458.8 / 14713 | 153.7 / 4932 | - | 176.5 / 15946 | 196.8 / 17668 |
| chapter-reviewer | 120.5 / 6176 | 158.4 / 9519 | - | - | 248.1 / 8129 | 131.8 / 4078 | - | 110.2 / 9952 | 146.5 / 9643 |
| continuity | 108.2 / 5681 | 124.7 / 7302 | - | - | 177.6 / 5716 | 109.9 / 3639 | - | 80.4 / 7696 | 111.8 / 8571 |
| copyeditor | 164.2 / 8797 | 152.8 / 8940 | - | - | 151.6 / 6841 | 91.2 / 5126 | - | 56.9 / 6530 | 58.1 / 5488 |
| drafter | 79.3 / 3886 | 325.4 / 17265 | - | - | 379.1 / 12172 | 301.9 / 7460 | - | 165.5 / 15007 | 203.6 / 15987 |
| heretic-sanity | 24.8 / 1199 | 159.2 / 8182 | - | - | 136.5 / 6158 | 81.8 / 2528 | 206.2 / 9195 | 36.8 / 3054 | 50.9 / 3704 |
| review-writer | 38.2 / 1850 | 101.9 / 5135 | - | - | 206.1 / 6044 | 80.5 / 2636 | - | 53.0 / 5326 | 65.2 / 5030 |
| reviser | 96.3 / 4767 | 298.3 / 14568 | - | - | 784.0 / 19772 | 391.7 / 13320 | - | 203.2 / 21832 | 225.1 / 21832 |

## B. Agentic runs

| task | card | model | run_id | effort | ended | given | ref | kill_rate | minimal (lines outside planted) | wall min | note |
|---|---|---|---|---|---|---|---|---|---|---|---|
| fix | P3-1 | Qwen3-Coder-Next | a-coder-fix-P3-1 | - | crash | 46/46 | 46/46 |  | 0 | 29.2 |  |
| fix | P3-1 | Qwen3.8-27B | a-27b-fix-P3-1 | - | done | 46/46 | 46/46 |  | 0 | 3.2 |  |
| fix | P3-1 | Gemma-4-31B | a-gemma-fix-P3-1 | - | done | 46/46 | 46/46 |  | 0 | 3.3 |  |
| fix | P3-1 | Qwen3.8-Flash-Next-Q4 | b-flashq4-fix-P3-1 | - | done | 46/46 | 46/46 |  | 0 | 4.8 |  |
| fix | P3-3 | Qwen3-Coder-Next | a-coder-fix-P3-3 | - | done | 63/66 | 63/66 |  | 0 | 5.3 |  |
| fix | P3-3 | Qwen3-Coder-Next | b-coder-fix-P3-3 | - | done | 63/66 | 63/66 |  | 0 | 5.7 |  |
| fix | P3-3 | Qwen3.8-27B | a-27b-fix-P3-3 | - | done | 63/66 | 63/66 |  | 0 | 5.1 |  |
| fix | P3-3 | Qwen3.8-27B | b-27b-fix-P3-3 | - | done | 63/66 | 63/66 |  | 0 | 7.8 |  |
| fix | P3-3 | Gemma-4-31B | a-gemma-fix-P3-3 | - | done | 63/66 | 0/0 |  | 0 | 3.9 |  |
| fix | P3-3 | Gemma-4-31B | b-gemma-fix-P3-3 | - | done | 63/66 | 0/0 |  | 0 | 5.2 |  |
| fix | P3-3 | Qwen3.8-Flash-Next-Q4 | b-flashq4-fix-P3-3 | - | done | 63/66 | 63/66 |  | 0 | 6.3 |  |
| fix | P3-3 | Qwen3.8-27B-IQ4 | d-27biq4-fix-P3-3 | - | done | 63/66 | 63/66 |  | 0 | 3.1 |  |
| implement | P3-1 | gpt-oss-20b | a-gptoss-impl-P3-1 | - | done | 0/32 | 0/46 |  |  | 1.0 |  |
| implement | P3-1 | gpt-oss-20b | dry-gptoss-impl-P3-1 | - | done | 32/32 | 36/46 |  |  | 3.4 | excluded: dry run, 8-min cap |
| implement | P3-1 | Qwen3.6-35B-A3B | a-35b-impl-P3-1 | - | done | 32/32 | 39/46 |  |  | 8.2 |  |
| implement | P3-1 | Qwen3-Coder-Next | a-coder-impl-P3-1 | - | done | 32/32 | 36/46 |  |  | 8.4 |  |
| implement | P3-1 | Devstral-Small-2 | a-devstral-impl-P3-1 | - | done | 32/32 | 39/46 |  |  | 8.8 |  |
| implement | P3-1 | Qwen3.8-27B | a-27b-impl-P3-1 | - | done | 32/32 | 36/46 |  |  | 5.7 |  |
| implement | P3-1 | Qwen3.8-27B | a-27b-impl-P3-1-low | low | done | 32/32 | 39/46 |  |  | 10.5 |  |
| implement | P3-1 | Qwen3.8-27B | a-27b-impl-P3-1-xhigh | xhigh | done | 32/32 | 36/46 |  |  | 8.9 |  |
| implement | P3-1 | Qwen3.8-Flash-Next | a-flash-impl-P3-1 | - | done | 32/32 | 37/46 |  |  | 2.4 |  |
| implement | P3-1 | Qwen3.8-Flash-Next-Q4 | a-flashq4-impl-P3-1 | - | done | 32/32 | 40/46 |  |  | 3.0 |  |
| implement | P3-3 | gpt-oss-20b | a-gptoss-impl-P3-3 | - | done | 0/0 | 0/0 |  |  | 4.1 | excluded: card defect (header-only rule missing); rerun as a2-* |
| implement | P3-3 | gpt-oss-20b | a2-gptoss-impl-P3-3 | - | crash | 0/28 | 0/66 |  |  | 3.4 |  |
| implement | P3-3 | Qwen3.6-35B-A3B | a-35b-impl-P3-3 | - | done | 0/0 | 0/0 |  |  | 10.9 | excluded: card defect (header-only rule missing); rerun as a2-* |
| implement | P3-3 | Qwen3.6-35B-A3B | a2-35b-impl-P3-3 | - | crash | 0/28 | 0/66 |  |  | 3.5 |  |
| implement | P3-3 | Qwen3-Coder-Next | a-coder-impl-P3-3 | - | timeout | 26/28 | 46/66 |  |  | 30.0 |  |
| implement | P3-3 | Qwen3-Coder-Next | b-coder-impl-P3-3 | - | timeout | 10/28 | 0/0 |  |  | 40.0 |  |
| implement | P3-3 | Devstral-Small-2 | a-devstral-impl-P3-3 | - | timeout | 0/28 | 0/66 |  |  | 40.0 |  |
| implement | P3-3 | Qwen3.8-27B | a-27b-impl-P3-3 | - | done | 26/28 | 45/66 |  |  | 10.0 |  |
| implement | P3-3 | Qwen3.8-27B | b-27b-impl-P3-3 | - | done | 26/28 | 47/66 |  |  | 5.2 |  |
| implement | P3-3 | Gemma-4-31B | b-gemma-impl-P3-3 | - | timeout | 7/28 | 0/0 |  |  | 40.0 |  |
| implement | P3-3 | Qwen3.8-Flash-Next | b-flash-impl-P3-3 | - | done | 26/28 | 48/66 |  |  | 5.6 |  |
| implement | P3-3 | Qwen3.8-Flash-Next-Q4 | b-flashq4-impl-P3-3 | - | done | 26/28 | 43/66 |  |  | 6.2 |  |
| implement | P3-3 | Qwen3.8-27B-IQ4 | d-27biq4-impl-P3-3 | - | done | 26/28 | 53/66 |  |  | 10.7 |  |
| test-write | P3-1 | Qwen3.8-27B | a-27b-tw-P3-1 | - | done | 38/38 | 32/38 | 77.8 |  | 7.4 |  |
| test-write | P3-1 | Gemma-4-31B | a-gemma-tw-P3-1 | - | done | 12/12 | 9/12 | 77.8 |  | 4.4 |  |
| test-write | P3-1 | Gemma-4-31B | c-gemma-tw-P3-1-tight | - | done | 25/25 | 25/25 | 100.0 |  | 27.0 | tight-tests prompt variant |
| test-write | P3-1 | Qwen3.8-Flash-Next | a-flash-tw-P3-1 | - | done | 39/39 | 39/39 | 100.0 |  | 4.8 |  |
| test-write | P3-1 | Qwen3.8-Flash-Next-Q4 | a-flashq4-tw-P3-1 | - | done | 38/38 | 38/38 | 100.0 |  | 6.1 |  |
| test-write | P3-3 | Qwen3.8-27B | a-27b-tw-P3-3 | - | done | 29/29 | 26/29 | 90.0 |  | 21.5 |  |
| test-write | P3-3 | Qwen3.8-27B | b-27b-tw-P3-3 | - | done | 30/30 | 27/30 | 100.0 |  | 9.9 |  |
| test-write | P3-3 | Qwen3.8-27B | c-27b-tw-P3-3-tight | - | done | 35/35 | 31/35 | 100.0 |  | 23.3 | tight-tests prompt variant |
| test-write | P3-3 | Gemma-4-31B | a-gemma-tw-P3-3 | - | done | 12/12 | 10/12 | 90.0 |  | 7.0 |  |
| test-write | P3-3 | Gemma-4-31B | b-gemma-tw-P3-3 | - | done | 13/13 | 10/13 | 80.0 |  | 4.0 |  |
| test-write | P3-3 | Gemma-4-31B | c-gemma-tw-P3-3-tight | - | done | 0/12 | 10/12 | 80.0 |  | 7.4 | tight-tests prompt variant |
| test-write | P3-3 | Qwen3.8-Flash-Next | a-flash-tw-P3-3 | - | done | 35/35 | 32/35 | 100.0 |  | 8.8 |  |
| test-write | P3-3 | Qwen3.8-Flash-Next-Q4 | a-flashq4-tw-P3-3 | - | done | 36/36 | 31/36 | 100.0 |  | 26.2 |  |
| test-write | P3-3 | Qwen3.8-Flash-Next-Q4 | b-flashq4-tw-P3-3 | - | done | 55/56 | 53/56 | 100.0 |  | 17.2 |  |
| test-write | P3-3 | Qwen3.8-Flash-Next-Q4 | c-flashq4-tw-P3-3-tight | - | done | 31/31 | 31/31 | 100.0 |  | 27.1 | tight-tests prompt variant |
| test-write | P3-3 | Qwen3.8-27B-IQ4 | d-27biq4-tw-P3-3 | - | done | 30/30 | 27/30 | 100.0 |  | 36.8 |  |

### B2. Per model (excluded runs left out)

| model | runs | all given passing | mean given pass fraction |
|---|---|---|---|
| gpt-oss-20b | 2 | 0 | 0.000 |
| Qwen3.6-35B-A3B | 2 | 1 | 0.500 |
| Qwen3-Coder-Next | 6 | 5 | 0.866 |
| Devstral-Small-2 | 2 | 1 | 0.500 |
| Qwen3.8-27B | 12 | 12 | 0.981 |
| Gemma-4-31B | 9 | 7 | 0.795 |
| Qwen3.8-Flash-Next | 4 | 4 | 0.982 |
| Qwen3.8-Flash-Next-Q4 | 8 | 7 | 0.983 |

Given pass fraction is over runs with a nonzero given total.

## C. Speed (tok/s)

| model | depth | users | decode/user | decode total | prefill |
|---|---|---|---|---|---|
| gpt-oss-20b | 0 | 1 | 164.7 | 159.6 | 514.2 |
| gpt-oss-20b | 0 | 5 | 69.9 | 338.0 | 315.0 |
| gpt-oss-20b | 8000 | 1 | 159.4 | 108.2 | 5592.7 |
| gpt-oss-20b | 8000 | 5 | 60.7 | 161.6 | 1175.8 |
| gpt-oss-20b | 32000 | 1 | 144.1 | 45.8 | 4434.8 |
| gpt-oss-20b | 32000 | 5 | 22.1 | 50.0 | 1232.9 |
| gpt-oss-20b | 100000 | 1 | 114.2 | 11.2 | 2555.9 |
| gpt-oss-20b | 100000 | 5 | 5.2 | 11.1 | 790.5 |
| Qwen3.6-35B-A3B | 0 | 1 | 158.1 | 149.3 | 534.9 |
| Qwen3.6-35B-A3B | 0 | 5 | 54.4 | 257.4 | 168.0 |
| Qwen3.6-35B-A3B | 8000 | 1 | 172.1 | 85.5 | 3409.1 |
| Qwen3.6-35B-A3B | 8000 | 5 | 39.8 | 113.0 | 1564.0 |
| Qwen3.6-35B-A3B | 32000 | 1 | 143.3 | 34.7 | 3199.5 |
| Qwen3.6-35B-A3B | 32000 | 5 | 16.5 | 37.7 | 2171.6 |
| Qwen3-Coder-Next | 0 | 1 | 42.0 | 39.9 | 96.0 |
| Qwen3-Coder-Next | 0 | 2 | 29.2 | 56.6 | 109.3 |
| Qwen3-Coder-Next | 8000 | 1 | 41.0 | 29.0 | 1962.3 |
| Qwen3-Coder-Next | 8000 | 2 | 27.1 | 37.6 | 1043.7 |
| Qwen3-Coder-Next | 32000 | 1 | 39.3 | 16.5 | 1909.6 |
| Qwen3-Coder-Next | 32000 | 2 | 21.5 | 18.1 | 1334.5 |
| Qwen3-Coder-Next | 100000 | 1 | 35.9 | 6.5 | 1629.9 |
| Qwen3-Coder-Next | 100000 | 2 | 14.5 | 5.5 | 1222.1 |
| Devstral-Small-2 | 0 | 1 | 29.2 | 28.9 | 320.2 |
| Devstral-Small-2 | 8000 | 1 | 27.9 | 19.2 | 1078.4 |
| Devstral-Small-2 | 32000 | 1 | 25.4 | 9.0 | 920.1 |
| Devstral-Small-2 | 90000 | 1 | 20.3 | 2.9 | 659.2 |
| Qwen3.8-27B | 0 | 1 | 43.9 | 42.1 | 174.2 |
| Qwen3.8-27B | 0 | 2 | 35.8 | 66.7 | 90.4 |
| Qwen3.8-27B | 0 | 3 | 22.5 | 62.1 | 59.9 |
| Qwen3.8-27B | 8000 | 1 | 42.2 | 24.0 | 991.7 |
| Qwen3.8-27B | 8000 | 2 | 31.2 | 30.3 | 609.0 |
| Qwen3.8-27B | 8000 | 3 | 19.5 | 28.7 | 416.6 |
| Qwen3.8-27B | 32000 | 1 | 35.2 | 9.7 | 909.6 |
| Qwen3.8-27B | 32000 | 2 | 21.4 | 10.8 | 729.4 |
| Qwen3.8-27B | 32000 | 3 | 8.8 | 10.5 | 665.7 |
| Qwen3.8-27B | 65000 | 1 | 34.0 | 4.7 | 779.8 |
| Qwen3.8-27B | 65000 | 2 | 15.2 | 4.9 | 691.2 |
| Qwen3.8-27B | 65000 | 3 | 4.5 | 4.8 | 677.1 |
| Gemma-4-31B | 0 | 1 | 46.6 | 45.0 | 204.5 |
| Gemma-4-31B | 0 | 2 | 23.5 | 45.6 | 135.9 |
| Gemma-4-31B | 8000 | 1 | 41.9 | 20.8 | 777.7 |
| Gemma-4-31B | 8000 | 2 | 22.1 | 21.2 | 388.9 |
| Gemma-4-31B | 32000 | 1 | 36.7 | 7.3 | 682.6 |
| Gemma-4-31B | 32000 | 2 | 12.7 | 7.2 | 438.4 |
| Gemma-4-31B | 60000 | 1 | 25.5 | 3.5 | 578.1 |
| Gemma-4-31B | 60000 | 2 | 8.9 | 3.4 | 390.0 |
| Heretic | 0 | 1 | 43.4 | 42.2 | 257.0 |
| Heretic | 8000 | 1 | 32.1 | 20.5 | 973.4 |
| Qwen3.8-Flash-Next | 0 | 1 | 80.9 | 74.4 | 188.1 |
| Qwen3.8-Flash-Next | 8000 | 1 | 71.9 | 42.9 | 1918.6 |
| Qwen3.8-Flash-Next | 32000 | 1 | 73.0 | 22.5 | 2243.1 |
| Qwen3.8-Flash-Next | 100000 | 1 | 66.9 | 9.3 | 2315.4 |
| Qwen3.8-Flash-Next-Q4 | 0 | 1 | 72.0 | 62.3 | 88.6 |
| Qwen3.8-Flash-Next-Q4 | 8000 | 1 | 65.6 | 35.2 | 1293.0 |
| Qwen3.8-Flash-Next-Q4 | 32000 | 1 | 67.3 | 16.8 | 1497.5 |
| Qwen3.8-Flash-Next-Q4 | 100000 | 1 | 63.0 | 8.4 | 2084.1 |
| Qwen3.8-27B-IQ4 | 0 | 1 | 52.6 | 50.2 | 181.4 |
| Qwen3.8-27B-IQ4 | 0 | 2 | 38.1 | 70.4 | 89.1 |
| Qwen3.8-27B-IQ4 | 0 | 3 | 20.3 | 56.3 | 57.6 |
| Qwen3.8-27B-IQ4 | 8000 | 1 | 48.1 | 26.3 | 1039.6 |
| Qwen3.8-27B-IQ4 | 8000 | 2 | 34.1 | 32.4 | 640.0 |
| Qwen3.8-27B-IQ4 | 8000 | 3 | 18.9 | 28.9 | 439.2 |
| Qwen3.8-27B-IQ4 | 32000 | 1 | 41.7 | 10.5 | 955.5 |
| Qwen3.8-27B-IQ4 | 32000 | 2 | 22.8 | 11.5 | 767.5 |
| Qwen3.8-27B-IQ4 | 32000 | 3 | 9.0 | 10.8 | 700.1 |
| Qwen3.8-27B-IQ4 | 100000 | 1 | 31.7 | 3.0 | 710.7 |
| Qwen3.8-27B-IQ4 | 100000 | 2 | 13.4 | 3.0 | 652.0 |

- Gemma-4-31B: rows before 2026-11-06T01:00 dropped (config changed to 2 x 64Ki on 11-05 22:29).
- Qwen3.8-27B: rows before 2026-11-06T01:00 dropped (config changed to 3 x 73,728 slots without unified KV on 11-05 15:51).
- Where several rows share (model, depth, users), the latest is shown.

## Local models as judges (vs Opus)

| judge | n | unparsable | mean abs diff vs Opus | Spearman vs Opus | mean bias (local - Opus) |
|---|---|---|---|---|---|
| flashq4 | 35 | 1 | 0.155 | 0.81 | +0.134 |
| gemma | 36 | 0 | 0.220 | 0.79 | +0.218 |
| q27b | 35 | 1 | 0.119 | 0.89 | +0.091 |

| judge | role | n | mean diff (local - Opus) |
|---|---|---|---|
| flashq4 | bible-updater | 11 | +0.244 |
| flashq4 | chapter-notes | 6 | -0.028 |
| flashq4 | drafter | 12 | +0.144 |
| flashq4 | review-writer | 6 | +0.075 |
| gemma | bible-updater | 12 | +0.363 |
| gemma | chapter-notes | 6 | +0.067 |
| gemma | drafter | 12 | +0.160 |
| gemma | review-writer | 6 | +0.192 |
| q27b | bible-updater | 12 | +0.189 |
| q27b | chapter-notes | 6 | -0.069 |
| q27b | drafter | 11 | +0.084 |
| q27b | review-writer | 6 | +0.067 |

Self-preference (each judge on its own model's answers vs the others', mean local − Opus): flashq4 +0.207 own (n 6) vs +0.119 others (n 29); gemma +0.264 own (6) vs +0.208 others (30); q27b +0.090 own (6) vs +0.091 others (29). Same blind prompts as Opus; 36 rep-0 prompts per judge (drafter, chapter-notes, review-writer, bible-updater), scored through `score.py`'s `finalize()`.

## Footprint (run-all.log)

```
FOOTPRINT Qwen3.8-27B {'last': 29573.38671875, 'p95': 29573.38671875, 'max': 29573.38671875} {'vram': 1.0438024707474152, 'samples': 168}
FOOTPRINT Gemma-4-31B {'last': 30582.8359375, 'p95': 30582.8359375, 'max': 30582.8359375} {'vram': 0.9572647521383157, 'samples': 119}
FOOTPRINT Qwen3.8-27B-IQ4 {'last': 31075.2734375, 'p95': 31075.2734375, 'max': 31075.2734375} {'vram': 1.057152326293991, 'samples': 204}
```
