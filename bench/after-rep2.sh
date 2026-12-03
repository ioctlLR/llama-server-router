#!/bin/bash
cd "$(dirname "$0")/.."
L=bench/results/run-all.log
until grep -q 'AGENTIC REP2 END' $L; do sleep 30; done
[ -e bench/STOP ] && exit 0
echo "$(date '+%m-%d %H:%M:%S') AGENTIC REP3 (tight-tests)" >> $L
bench/agentic/drive.sh bench/agentic/queues/rep3.q
echo "$(date '+%m-%d %H:%M:%S') AGENTIC REP3 END (all GPU work done)" >> $L
