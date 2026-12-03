#!/bin/bash
# sandbox.sh <run-id> <model> <effort|-> <cmd> [args...]: run <cmd> in bubblewrap with only what a bench
# session needs (October's tools/sandbox.sh, revived 2026-11-05).
#
# Visible: the system (/usr, /etc, /sys read-only), the run's own tree p3-bench-runs/<run-id>
# (read-write, its .venv included), the launcher, guard and todo extension at /bench (read-only),
# pi's install and node (read-only), a per-run ~/.pi/agent (p3-bench-runs/.pi-home/<run-id>: a
# models.json with this run's one model, written here from models.tsv, a settings.json with no
# packages, an empty auth.json and session store), pi's router key (read-only, for models.json's
# apiKey), ~/.gitconfig, the llama.cpp source and /srv/ai/models (read-only, for facts).
# Not visible: the rest of $HOME (the dev checkout and bench/, other runs, pi's and Claude's
# sessions), /opt, and the host's /tmp (the sandbox's /tmp is empty and private).
# The network is shared: pi reaches the router on 127.0.0.1:11434 (BENCH_BASE_URL overrides it,
# for a stub). effort "-" sends no reasoning_effort, so the router fills the model's default.
set -eu
id=$1 model=$2 effort=$3; shift 3
case $id in ''|*/*|.*) echo "bad run id: $id" >&2; exit 2 ;; esac
H=$HOME
G=$(dirname "$(readlink -f "$0")")
runs=$H/src/vendor/p3-bench-runs
wt=$runs/$id
pa=$runs/.pi-home/$id
key=$H/.pi/agent/router-key
[ -d "$wt/.git" ] || { echo "$wt is not a run tree" >&2; exit 1; }
row=$(awk -F'\t' -v m="$model" '$1 == m' "$G/models.tsv")
[ -n "$row" ] || { echo "model $model is not in models.tsv" >&2; exit 2; }
IFS=$'\t' read -r _ ctx maxtok efforts <<< "$row"
if [ "$effort" != - ]; then
  case ",$efforts," in *",$effort,"*) [ "$effort" != none ] ;; *) false ;; esac \
    || { echo "effort $effort is not one of $model's ($efforts)" >&2; exit 2; }
fi
mkdir -p "$pa/sessions"
echo '{}' > "$pa/auth.json"
echo '{"compaction": {"enabled": true}}' > "$pa/settings.json"
python3 - "$pa/models.json" "$model" "$ctx" "$maxtok" "$effort" "${BENCH_BASE_URL:-http://127.0.0.1:11434/v1}" "$key" <<'EOF'
import json, sys
out, model, ctx, maxtok, effort, url, key = sys.argv[1:]
m = {"id": model, "contextWindow": int(ctx), "maxTokens": int(maxtok), "reasoning": False,
     "compat": {"maxTokensField": "max_tokens", "supportsStore": False}}
if effort != "-":
    m["samplingParams"] = {"reasoning_effort": effort}  # merged into every request body
json.dump({"providers": {"local": {"baseUrl": url, "api": "openai-completions",
                                   "apiKey": f"!cat {key}", "models": [m]}}}, open(out, "w"), indent=1)
EOF

node=$(readlink -f "$(command -v node)")
args=(
  --unshare-all --share-net --die-with-parent --new-session
  --ro-bind /usr /usr
  --symlink usr/bin /bin --symlink usr/lib /lib --symlink usr/lib64 /lib64 --symlink usr/sbin /sbin
  --ro-bind /etc /etc
  --ro-bind /sys /sys
  --proc /proc --dev /dev
  --tmpfs /tmp --tmpfs /run --tmpfs /var/tmp
  --tmpfs "$H"
  --bind "$wt" "$wt"
  --bind "$pa" "$H/.pi/agent"
  --ro-bind "$key" "$key"
  --ro-bind "$H/.pi/agent/install" "$H/.pi/agent/install"
  --ro-bind "$H/.pi/agent/bin" "$H/.pi/agent/bin"
  --symlink "$H/.pi/agent/bin/pi" "$H/.local/bin/pi"
  --ro-bind "$(dirname "$(dirname "$node")")" "$(dirname "$(dirname "$node")")"
  --symlink "$node" "$H/.local/bin/node"
  --ro-bind "$G/p3-session.py" /bench/p3-session.py
  --ro-bind "$G/guard.ts" /bench/guard.ts
  --ro-bind "$G/todo.ts" /bench/todo.ts
  --ro-bind "$H/.gitconfig" "$H/.gitconfig"
  --ro-bind "$H/src/vendor/llama.cpp" "$H/src/vendor/llama.cpp"
  --symlink ../llama.cpp "$runs/llama.cpp"
  --ro-bind /srv/ai/models /srv/ai/models
  --chdir "$wt"
  --clearenv
  --setenv HOME "$H" --setenv USER "$USER" --setenv LANG "${LANG:-C.UTF-8}" --setenv TERM dumb
  --setenv PATH "$H/.local/bin:/usr/local/bin:/usr/bin:/bin"
  # P3-3's mutation fuzz test hits a runaway block_count about 1 run in 4 with a random seed (STATUS.md, 11-25)
  --setenv PYTEST_ADDOPTS "--hypothesis-seed=0"
)
# DNS: /etc/resolv.conf points into /run (pip may fetch packages into the run's own .venv).
[ -d /run/systemd/resolve ] && args+=(--ro-bind /run/systemd/resolve /run/systemd/resolve)
# A memory cap on the whole session (pi, its tools, the sandbox's tmpfs): A-R-P3-3-2's own check
# script grew to 51 GB on 2026-10-11 and the box's OOM killer took the router and driver with it.
# Past the cap the kernel kills inside this scope only (OOMPolicy=continue); no swap, so it fails fast.
exec systemd-run --user --scope -q -p MemoryMax=10G -p MemorySwapMax=0 -p OOMPolicy=continue bwrap "${args[@]}" -- "$@"
