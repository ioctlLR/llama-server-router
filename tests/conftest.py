"""
Hands pytest the fixtures that live in core, since only a top level conftest may

The fixtures themselves are in core/conftest.py next to the harness they drive
"""

import sys
from pathlib import Path

# Tests import src modules directly (api_addon, router, openai_spec), so put src
# on the path the way the nix dev shell's PYTHONPATH does; tests/fake too, for
# the fake server's shape constants (llama_server.CREATED).
_TESTS = Path(__file__).resolve().parent
for _path in (str(_TESTS.parent / "src"), str(_TESTS / "fake")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

pytest_plugins = ["core.conftest"]
