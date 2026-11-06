#!/bin/bash
# Speed sweep over the in-scope models: model users efforts depths
set -u
cd "$(dirname "$0")/.."
run() { echo "== $1 $(date +%T)"; timeout 3600 .venv/bin/python bench/speed.py "$1" --users "$2" ${3:+--effort $3} --depths "$4" || echo "FAILED $1"; }
run gpt-oss-20b          1,5 low  0,8000,32000,100000
run Qwen3.6-35B-A3B      1,5 high 0,8000,32000
run Qwen3.8-27B          1,2 low  0,8000,32000,90000
run Gemma-4-31B          1   high 0,8000,32000,100000
run Devstral-Small-2     1   ""   0,8000,32000,90000
run Qwen3-Coder-Next     1,2 ""   0,8000,32000,100000
run Heretic              1   low  0,8000
run Qwen3.8-Flash-Next   1   low  0,8000,32000,100000
run Qwen3.8-Flash-Next-Q4 1  low  0,8000,32000,100000
echo "== done $(date +%T)"
