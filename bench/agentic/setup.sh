#!/bin/bash
# setup.sh <run-id> <task> <card>: the run tree p3-bench-runs/<run-id> for one session.
#
# Every tree is its own repository, not a worktree of the dev checkout (git init + fetch of one
# commit: nothing past the run's base is reachable from it), with its own .venv from
# bench-venv.txt, so a session's pip install lands there and nowhere else.
#   implement   the card's tests commit (its tests committed, no implementation), the handover
#               committed on top as docs/cards/<card>-handover.md
#   test-write  the card's base commit, the handover and its fixture helpers committed on top
#               (the helper paths go to .git/bench-extra-files: the draft carries them)
#   fix         a fresh one-commit repository holding the reference implementation with
#               fix/<card>/bugs.patch applied (no history, so no diff shows the bugs), and
#               fix/<card>/review.md appended uncommitted to docs/reviews/<card>.md as its
#               next "## Round <n>" (the launcher's fix phase reads that round)
set -eu
id=$1 task=$2 card=$3
G=$(dirname "$(readlink -f "$0")")
dev=$HOME/src/vendor/llama-server-router
wt=$HOME/src/vendor/p3-bench-runs/$id
E=$G/handovers/$card
case $id in ''|*/*|.*) echo "bad run id: $id" >&2; exit 2 ;; esac
[ -e "$wt" ] && { echo "$wt exists" >&2; exit 1; }
cfg() { python3 -c "import json,sys;print(json.load(open('$G/eval/cards.json'))['$card'][sys.argv[1]])" "$1"; }
[ -f "$E/card-extra.md" ] || { echo "no handover for $card ($E/card-extra.md)" >&2; exit 2; }
commit() { git -C "$wt" -c user.name="$1" -c user.email=bench@localhost commit -q -m "$2"; }
case $task in
  implement|test-write)
    [ "$task" = implement ] && at=$(cfg tests_commit) || at=$(cfg base)
    sha=$(git -C "$dev" rev-parse --verify "$at^{commit}")
    git init -q "$wt"
    git -C "$wt" fetch -q --no-tags "$dev" "$sha"
    git -C "$wt" checkout -q --detach "$sha"
    rm -f "$wt/.git/FETCH_HEAD"
    mkdir -p "$wt/docs/cards"
    cp "$E/card-extra.md" "$wt/docs/cards/$card-handover.md"
    : > "$wt/.git/bench-extra-files"
    if [ "$task" = test-write ] && [ -d "$E/files" ]; then
      (cd "$E/files" && find . -type f | sed 's|^\./||') | while read -r f; do
        mkdir -p "$wt/$(dirname "$f")"; cp "$E/files/$f" "$wt/$f"; echo "$f" >> "$wt/.git/bench-extra-files"
      done
    fi
    git -C "$wt" add -A -- docs/cards $(cat "$wt/.git/bench-extra-files")
    commit "P3 handover" "(docs) $card: handover (interface, facts, fixture helpers, cases)"
    ;;
  fix)
    F=$G/fix/$card
    [ -f "$F/bugs.patch" ] && [ -f "$F/review.md" ] || { echo "no fix task for $card ($F)" >&2; exit 2; }
    mkdir -p "$wt"
    git -C "$dev" archive "$(cfg ref)" | tar -x -C "$wt"
    git init -q "$wt"
    git -C "$wt" apply "$F/bugs.patch"
    git -C "$wt" add -A
    commit "P3 implement" "(feat) $card: implementation, under review"
    rv=$wt/docs/reviews/$card.md
    n=$(grep -cE '^## Round [0-9]+[[:space:]]*$' "$rv" 2>/dev/null || true)
    { printf '\n## Round %d\n\n' "$((n + 1))"; cat "$F/review.md"; } >> "$rv"
    ;;
  *) echo "task is implement, test-write or fix, not $task" >&2; exit 2 ;;
esac
uv venv -q --seed --python /usr/bin/python3 "$wt/.venv"
uv pip install -q --python "$wt/.venv/bin/python" -r "$G/bench-venv.txt"
echo "$wt at $(git -C "$wt" rev-parse --short HEAD) ($task $card)"
