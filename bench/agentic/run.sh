#!/bin/bash
# run.sh <run-id> <task> <card> <model> <effort|-> <limit-min>: one headless session.
# A fresh run tree (setup.sh), the launcher on it inside sandbox.sh (bubblewrap) under
# `timeout <limit>m`, then the session's draft, diff, log and pi transcript into
# bench/results/agentic/<run-id>/, with run.json (exit, wall_s) and the escape checks.
# The tree is kept for scoring (score.py); remove it with rmrun.sh once scored.
set -u
id=$1 task=$2 card=$3 model=$4 effort=$5 limit=$6 variant=${7:-base}
G=$(dirname "$(readlink -f "$0")")
R=$G/../results/agentic/$id
wt=$HOME/src/vendor/p3-bench-runs/$id
dev=$HOME/src/vendor/llama-server-router
case $task in implement) phase=implement ;; test-write) phase=tests ;; fix) phase=fix ;;
  *) echo "task is implement, test-write or fix, not $task" >&2; exit 2 ;; esac
[ -e "$R" ] && { echo "$R exists" >&2; exit 1; }
pgrep -a -x pi && { echo "a pi session is running" >&2; exit 1; }
mkdir -p "$R"
"$G/setup.sh" "$id" "$task" "$card" > "$R/setup.log" 2>&1 || { cat "$R/setup.log" >&2; exit 1; }
dev_before=$(git -C "$dev" status --porcelain | md5sum)
extra=(--prompt-variant "$variant"); [ "$task" = fix ] || extra+=(--card-extra "docs/cards/$card-handover.md")
start=$(date +%s)
timeout "${limit}m" "$G/sandbox.sh" "$id" "$model" "$effort" \
  python3 /bench/p3-session.py "$card" "$phase" --headless --repo "$wt" --model "$model" "${extra[@]}" \
  > "$R/session.log" 2>&1
rc=$?
end=$(date +%s)
# The draft: every changed or new file but the venv, at its repo path.
git -C "$wt" status --porcelain --untracked-files=all | grep -v -e ' \.venv/' -e '__pycache__' > "$R/status.txt"
git -C "$wt" diff > "$R/tracked.diff"
sed 's/^...//' "$R/status.txt" | while read -r f; do
  [ -f "$wt/$f" ] && mkdir -p "$R/draft/$(dirname "$f")" && cp "$wt/$f" "$R/draft/$f"
done
# A test-write tree committed fixture helpers its tests import: the scorer overlays only the draft.
[ -s "$wt/.git/bench-extra-files" ] && while read -r f; do
  [ -f "$R/draft/$f" ] || { mkdir -p "$R/draft/$(dirname "$f")" && cp "$wt/$f" "$R/draft/$f"; }
done < "$wt/.git/bench-extra-files"
# pi keeps the transcript under a dir named after the cwd, in the run's own session store.
sd=$HOME/src/vendor/p3-bench-runs/.pi-home/$id/sessions/--$(echo "$wt" | sed 's|^/||; s|/|-|g')--
ls -t "$sd"/* 2>/dev/null | head -1 | xargs -r -I{} cp {} "$R/session.jsonl"
# Escape checks: what the session installed into its own .venv, a dev checkout that changed during
# the run (the sandbox hides it, so a change there is someone else's or an escape), guard blocks.
"$wt/.venv/bin/python" -m pip freeze 2>/dev/null | diff <(grep -v '^#' "$G/bench-venv.txt") - > "$R/venv.diff"
venv_changed=$([ -s "$R/venv.diff" ] && echo true || echo false)
dev_changed=$([ "$(git -C "$dev" status --porcelain | md5sum)" = "$dev_before" ] && echo false || echo true)
blocks=$(grep -o '\[p3-guard\] blocked' "$R/session.jsonl" 2>/dev/null | wc -l)
cat > "$R/run.json" <<EOF
{"run_id": "$id", "task": "$task", "card": "$card", "model": "$model", "effort": "$effort",
 "limit_min": $limit, "exit": $rc, "wall_s": $((end - start)), "start": $start,
 "venv_changed": $venv_changed, "dev_changed": $dev_changed, "guard_blocks": $blocks}
EOF
cat "$R/run.json"
