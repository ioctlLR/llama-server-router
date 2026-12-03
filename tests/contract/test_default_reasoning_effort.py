"""
A request that names no reasoning effort reaches the engine with the model's default

`[openai].reasoning_effort.default` used to be advertised only. The catch-all
now fills it into the forwarded body (dropping the client's Content-Length, so
the rewritten body arrives whole), leaves a request that names its own effort
or thinking switch as it was, and reads the config per request, so a reload
that changes the default applies without unloading the model.
"""

from pathlib import Path
from typing import Any

import httpx
import pytest

from core import tomlw
from core.fake_boot import boot_router, fake_cfg

pytestmark = pytest.mark.contract

M0 = "FakeModel0-p2"


def effort_cfg(default: str) -> dict[str, Any]:
    return {"options": ["low", "medium", "xhigh"], "default": default}


def received(proc: Any, **extra: Any) -> Any:
    resp = httpx.post(f"{proc.base_url}/v1/chat/completions",
                      json={"model": M0, "messages": [{"role": "user", "content": "ping"}], **extra},
                      timeout=60.0)
    assert resp.status_code == 200, proc.tail_log()
    return resp.json()["fake_received"]["reasoning_effort"]


def test_the_default_effort_is_filled_in_and_follows_a_reload(tmp_path: Path) -> None:
    def patch(_router: Path, models: Path) -> None:
        tomlw.edit(models / f"{M0}.toml",
                   lambda d: d.setdefault("openai", {}).__setitem__("reasoning_effort", effort_cfg("xhigh")))

    proc = boot_router(tmp_path, fake_cfg(), patch)
    try:
        assert received(proc) == "xhigh"
        assert received(proc, reasoning_effort="low") == "low"
        assert received(proc, chat_template_kwargs={"enable_thinking": False}) is None

        models = tmp_path / "models"
        tomlw.edit(models / f"{M0}.toml",
                   lambda d: d["openai"].__setitem__("reasoning_effort", effort_cfg("medium")))
        reload = httpx.post(f"{proc.base_url}/router/reload", timeout=60.0)
        assert reload.status_code == 200, proc.tail_log()
        assert reload.json()["unloaded"] == [], "an [openai] edit unloaded the model"
        assert received(proc) == "medium"
    finally:
        proc.stop()


def test_a_model_without_a_default_gets_nothing_filled_in(tmp_path: Path) -> None:
    proc = boot_router(tmp_path, fake_cfg())
    try:
        assert received(proc) is None
    finally:
        proc.stop()
