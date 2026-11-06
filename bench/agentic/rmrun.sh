#!/bin/sh
# rmrun.sh <run-id>: remove a run's tree and per-run pi home (its results dir stays).
set -eu
case $1 in ''|*/*|.*) echo "bad run id: $1" >&2; exit 2 ;; esac
G=$(dirname "$(readlink -f "$0")")
wt=$HOME/src/vendor/p3-bench-runs/$1
[ -d "$G/../results/agentic/$1" ] || { echo "results/agentic/$1 missing; keep the draft first" >&2; exit 1; }
[ -d "$wt/.git" ] || { echo "$wt is not a run tree (no .git dir)" >&2; exit 1; }
rm -rf "$wt" "$HOME/src/vendor/p3-bench-runs/.pi-home/$1"
