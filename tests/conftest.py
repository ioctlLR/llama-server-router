"""
Hands pytest the fixtures that live in core, since only a top level conftest may

The fixtures themselves are in core/conftest.py next to the harness they drive
"""

import sys
from pathlib import Path

# Unit tests import src modules directly (api_addon, router, openai_spec), so put
# src on the path the way the nix dev shell's PYTHONPATH does.
_SRC = str(Path(__file__).resolve().parents[1] / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

pytest_plugins = ["core.conftest"]
