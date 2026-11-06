#!/bin/bash
# drive.sh <queue file>: runs the queue's sessions in order, one at a time, scores each and appends
# its row to bench/results/agentic.jsonl.
#   line: <run-id> <task> <card> <model> <effort|-> <limit-min> [prompt-variant]     (# comments, blank lines skipped)
#   task: implement | test-write | fix; card: P3-1 | P3-3; model: a line of models.tsv;
#   effort: one of the model's levels in models.tsv, or - for the router's default.
# A run id already in agentic.jsonl, or with a results dir, is skipped; touch <queue>.STOP to stop
# after the current session. Progress goes to <queue>.log. A scored test-write tree is removed
# (its draft is kept); implement and fix trees are kept for a look (rmrun.sh removes one).
set -u
Q=$(readlink -f "$1")
G=$(dirname "$(readlink -f "$0")")
OUT=$G/../results/agentic.jsonl
log() { echo "$(date +%H:%M:%S) $*" >> "$Q.log"; }
grep -v '^#' "$Q" | while read -r id task card model effort limit variant rest; do
  [ -z "${id:-}" ] && continue
  [ -e "$Q.STOP" ] && { log STOPPED; break; }
  if [ -e "$G/../results/agentic/$id" ] || grep -q "\"run_id\": \"$id\"" "$OUT" 2>/dev/null; then
    log "SKIP $id (already run)"; continue
  fi
  [ -n "${limit:-}" ] && [ -z "${rest:-}" ] || { log "BAD LINE $id"; continue; }
  log "START $id $task $card $model $effort ${limit}m"
  "$G/run.sh" "$id" "$task" "$card" "$model" "$effort" "$limit" "${variant:-base}" > /dev/null 2>> "$Q.log" < /dev/null \
    || { log "RUN FAILED $id"; continue; }
  if row=$(python3 "$G/score.py" "$id" 2>> "$Q.log"); then
    echo "$row" >> "$OUT"; log "DONE $id $row"
  else
    log "SCORE FAILED $id"
  fi
  [ "$task" = test-write ] && "$G/rmrun.sh" "$id" >> "$Q.log" 2>&1
done
log "QUEUE END"
