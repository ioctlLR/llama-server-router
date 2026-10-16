"""
A router.toml the loader rejects stops the router before it serves anything

The process exits with the loader's message, which names the file and the key,
instead of starting with the key silently ignored.
"""

from pathlib import Path

import pytest

from core import tomlw
from core.fake_boot import boot_router, fake_cfg

pytestmark = pytest.mark.contract


def test_unknown_router_key_fails_startup_naming_it(tmp_path: Path) -> None:
    """A misspelled [router] key exits the router with the key and file in its log"""
    def misspell(router_path: Path, _models_dir: Path) -> None:
        tomlw.edit(router_path, lambda d: d["router"].__setitem__("MAX_MODEL_PER_GPU", 2))

    with pytest.raises(RuntimeError) as err:
        boot_router(tmp_path, fake_cfg(), patch=misspell)
    assert "router.MAX_MODEL_PER_GPU: unknown key" in str(err.value)
    assert "router.toml" in str(err.value)


def test_unknown_model_key_fails_startup_naming_it(tmp_path: Path) -> None:
    """A misspelled key in a model file exits the router naming that file"""
    def misspell(_router_path: Path, models_dir: Path) -> None:
        tomlw.edit(models_dir / "FakeModel1-p2.toml", lambda d: d.__setitem__("instance", 2))

    with pytest.raises(RuntimeError) as err:
        boot_router(tmp_path, fake_cfg(), patch=misspell)
    assert "FakeModel1-p2.toml: invalid config" in str(err.value)
    assert "instance: unknown key" in str(err.value)
