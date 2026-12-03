#!/bin/bash
# After the local-judge block: the second agentic rep (rep2.q). Cut it with bench/STOP.
cd "$(dirname "$0")/.."
L=bench/results/run-all.log
until grep -q 'LOCAL JUDGES END' $L; do sleep 30; done
[ -e bench/STOP ] && exit 0
echo "$(date '+%m-%d %H:%M:%S') AGENTIC REP2" >> $L
bench/agentic/drive.sh bench/agentic/queues/rep2.q
echo "$(date '+%m-%d %H:%M:%S') AGENTIC REP2 END (all GPU work done)" >> $L
