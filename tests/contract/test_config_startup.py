"""
A config.json the loader rejects stops the router before it serves anything

The process exits with the loader's message, which names the file and the key,
instead of starting with the key silently ignored.
"""

import json
from pathlib import Path

import pytest

from core.fake_boot import boot_router, fake_cfg

pytestmark = pytest.mark.contract


def test_unknown_router_key_fails_startup_naming_it(tmp_path: Path) -> None:
    """A misspelled ROUTER key exits the router with the key and file in its log"""
    def misspell(config_path: Path, _presets: Path) -> None:
        cfg = json.loads(config_path.read_text())
        cfg["ROUTER"]["MAX_MODEL_PER_GPU"] = 2
        config_path.write_text(json.dumps(cfg))

    with pytest.raises(RuntimeError) as err:
        boot_router(tmp_path, fake_cfg(), patch=misspell)
    assert "ROUTER.MAX_MODEL_PER_GPU: unknown key" in str(err.value)
    assert "config.json" in str(err.value)
