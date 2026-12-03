#!/usr/bin/env bash
# Runs the GPU integration tests against a throwaway router, from the repo .venv
# (.venv/bin/pip install -r requirements.txt -r tests/requirements.txt)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

PY="$ROOT/.venv/bin/python"
if [[ ! -x "$PY" ]] || ! "$PY" - <<'PY'
import importlib.util, sys
sys.exit(any(importlib.util.find_spec(m) is None
             for m in ("fastapi", "uvicorn", "httpx", "aiosqlite", "pytest")))
PY
then
    echo "missing test dependencies: python3 -m venv .venv &&" \
         ".venv/bin/pip install -r requirements.txt -r tests/requirements.txt" >&2
    exit 1
fi

nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv || true

# -s keeps the per request tables visible while the models load and swap
exec "$PY" -m pytest tests -m gpu -s -v "$@"
