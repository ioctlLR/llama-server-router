# Andrew 06:47: does a prompt demanding coverage get Gemma to write a fuller suite, and does it beat the others?
# variant tight-tests (p3-session.py): exact values, no private names, at least one test per fact the card states,
# every named fixture exercised, tests confirmed red for the right reason. Same variant on the two strongest test-writers.
c-flashq4-tw-P3-3-tight test-write P3-3 Qwen3.8-Flash-Next-Q4 - 40 tight-tests
c-27b-tw-P3-3-tight test-write P3-3 Qwen3.8-27B - 40 tight-tests
c-gemma-tw-P3-1-tight test-write P3-1 Gemma-4-31B - 40 tight-tests
c-gemma-tw-P3-3-tight test-write P3-3 Gemma-4-31B - 40 tight-tests
