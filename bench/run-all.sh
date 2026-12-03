#!/bin/bash
# Master queue: per model, its single-shot items then its agentic sessions, so each model loads once.
# Resumable: run_items.py skips (item, rep) already answered; drive.sh skips run ids already scored.
# Stop after the current step: touch bench/STOP.   Log: bench/results/run-all.log
#   usage: ROUTER_API_KEY=... bench/run-all.sh A|B      (A = rep 0 of everything + agentic; B = rep 1)
set -u
cd "$(dirname "$0")/.."
PASS=${1:-A}; REPS=1; [ "$PASS" = B ] && REPS=2
LOG=bench/results/run-all.log
log() { echo "$(date '+%m-%d %H:%M:%S') $*" | tee -a "$LOG"; }
stop() { [ -e bench/STOP ] && { log "STOP file seen"; exit 0; }; }
FIC=$(ls bench/items/fiction/*.json 2>/dev/null | xargs -n1 basename | sed 's/.json//' | paste -sd,)
SWE=$(ls bench/items/swe/*.json | xargs -n1 basename | sed 's/.json//' | paste -sd,)
PLANTED=fic-continuity-01,fic-continuity-02,fic-copyeditor-01,fic-copyeditor-02,fic-chapter-reviewer-01,fic-chapter-reviewer-02,swe-reviewer-01,swe-reviewer-02,swe-reviewer-03
items() {  # model concurrency only-list
  stop; log "ITEMS $1 conc $2 reps $REPS"
  timeout 6h .venv/bin/python bench/run_items.py "$1" --reps $REPS --concurrency "$2" --only "$3" >> "$LOG" 2>&1 \
    || log "ITEMS EXIT $? $1"
}
agentic() {  # queue file
  stop; [ "$PASS" = A ] || return 0
  log "AGENTIC $1"; bench/agentic/drive.sh "$1"; log "AGENTIC END $1"
}
Q=bench/agentic/queues
items gpt-oss-20b        4 "$FIC,$SWE";  agentic $Q/gpt-oss.q
items Qwen3.6-35B-A3B    4 "$FIC,$SWE";  agentic $Q/35b.q
items Qwen3-Coder-Next   2 "$SWE";       agentic $Q/coder.q
items Devstral-Small-2   1 "$SWE";       agentic $Q/devstral.q
items Qwen3.8-27B        3 "$FIC,$SWE";  agentic $Q/27b.q     # 3 separate 72k slots since 2026-11-05 15:51 (was 1: a shared 110k pool)
items Gemma-4-31B        2 "$FIC,$SWE";  agentic $Q/gemma.q
items Heretic            1 "fic-heretic-sanity-01"
items Qwen3.8-Flash-Next-Q4 1 "$FIC,$SWE"   # full suite since 2026-11-05 22:39 (Andrew: IQ4_XS is the better quant)
items Qwen3.8-Flash-Next 1 "$FIC,$SWE";  agentic $Q/flash.q   # IQ3_S last: first to cut in pass B
log "PASS $PASS END"
