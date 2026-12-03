#!/bin/bash
# After rep3: the 27B IQ4_XS block (speed, single-shot x2, agentic P3-3).
cd "$(dirname "$0")/.."
L=bench/results/run-all.log
until grep -q 'AGENTIC REP3 END' $L; do sleep 30; done
[ -e bench/STOP ] && exit 0
log() { echo "$(date '+%m-%d %H:%M:%S') $*" >> $L; }
log "IQ4 SPEED"
timeout 3600 .venv/bin/python bench/speed.py Qwen3.8-27B-IQ4 --users 1,2,3 --effort low --depths 0,8000,32000,100000 >> $L 2>&1
curl -s -H @- 'http://127.0.0.1:11434/router/footprint' <<< "Authorization: Bearer $ROUTER_API_KEY" | python3 -c 'import json,sys;d=json.load(sys.stdin)["models"]["Qwen3.8-27B-IQ4"];print("FOOTPRINT Qwen3.8-27B-IQ4", d["measured"]["vram"], d["correction"])' >> $L
[ -e bench/STOP ] && exit 0
log "IQ4 ITEMS"
timeout 4h .venv/bin/python bench/run_items.py Qwen3.8-27B-IQ4 --reps 2 --concurrency 3 >> $L 2>&1
[ -e bench/STOP ] && exit 0
log "IQ4 AGENTIC"
bench/agentic/drive.sh bench/agentic/queues/iq4.q
log "IQ4 END (all GPU work done)"
