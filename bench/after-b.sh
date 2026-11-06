#!/bin/bash
# After pass B: the local-judge agreement block (cut first if behind). Logs to run-all.log.
cd "$(dirname "$0")/.."
L=bench/results/run-all.log
until grep -q 'PASS B END' $L; do sleep 30; done
[ -e bench/STOP ] && exit 0
log() { echo "$(date '+%m-%d %H:%M:%S') $*" >> $L; }
log "LOCAL JUDGES"
timeout 3h .venv/bin/python bench/local_judge.py run Qwen3.8-Flash-Next-Q4 flashq4 >> $L 2>&1; [ -e bench/STOP ] && exit 0
timeout 3h .venv/bin/python bench/local_judge.py run Gemma-4-31B gemma --concurrency 2 >> $L 2>&1; [ -e bench/STOP ] && exit 0
timeout 3h .venv/bin/python bench/local_judge.py run Qwen3.8-27B q27b --concurrency 3 >> $L 2>&1
log "LOCAL JUDGES END"
