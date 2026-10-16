"""
POST /router/reload and SIGHUP re-read the config and apply it

Both run the same reload. A valid edit applies (an [openai]-only one with no
unload, an [args] one by unloading and reloading that model, trigger "reload"
in /router/loads); an invalid file answers 400 with the loader's message and a
restart-only [router] key 409, and either way the running config stays. From
SIGHUP, with no caller to answer, the outcome is logged.
"""

import os
import signal
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

from core import tomlw
from core.fake_boot import boot_router, fake_cfg

pytestmark = pytest.mark.contract

M0, M1 = "FakeModel0-p2", "FakeModel1-p2"


@pytest.fixture
def booted(tmp_path: Path) -> Any:
    """A router over the fake server, with the paths of the files it reads"""
    paths: dict[str, Path] = {}

    def remember(router_path: Path, models_dir: Path) -> None:
        paths["router"], paths["models"] = router_path, models_dir

    proc = boot_router(tmp_path, fake_cfg(), patch=remember)
    try:
        yield proc, paths["router"], paths["models"]
    finally:
        proc.stop()


def context_length(base_url: str, model: str) -> int | None:
    return httpx.get(f"{base_url}/v1/models/{model}", timeout=10.0).json().get("context_length")


def test_openai_only_edit_applies_without_a_load(booted: Any) -> None:
    """An [openai] edit reloads with nothing unloaded, and /v1/models shows it"""
    proc, _router_path, models = booted
    tomlw.edit(models / f"{M1}.toml", lambda d: d.setdefault("openai", {}).__setitem__("context_length", 4321))
    resp = httpx.post(f"{proc.base_url}/router/reload", timeout=30.0)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["success"] and body["openai_only"] == [M1] and body["affected"] == [] and body["unloaded"] == []
    assert context_length(proc.base_url, M1) == 4321
    assert httpx.get(f"{proc.base_url}/router/loads", timeout=10.0).json() == []


def test_args_edit_reloads_that_model(booted: Any) -> None:
    """An [args] edit to a loaded model unloads and reloads it, recorded with trigger reload"""
    proc, _router_path, models = booted
    load = httpx.post(f"{proc.base_url}/models/load", json={"model": M0}, timeout=60.0)
    assert load.status_code == 200, proc.tail_log()
    tomlw.edit(models / f"{M0}.toml", lambda d: d["args"].__setitem__("fake-note", 1))
    body = httpx.post(f"{proc.base_url}/router/reload", timeout=60.0).json()
    assert body["affected"] == [M0] and body["unloaded"] == [M0] and body["reloaded"] == [M0], body
    rows = httpx.get(f"{proc.base_url}/router/loads", timeout=10.0).json()
    assert (rows[0]["model"], rows[0]["trigger"], rows[0]["outcome"]) == (M0, "reload", "ok")
    assert list(httpx.get(f"{proc.base_url}/router", timeout=10.0).json()["instances"].values()) == [M0]


def test_bad_file_is_a_400_and_a_restart_only_key_a_409(booted: Any) -> None:
    """A refused reload names the problem and leaves the running config in place"""
    proc, router_path, models = booted
    good = (models / f"{M1}.toml").read_bytes()
    tomlw.edit(models / f"{M1}.toml", lambda d: d.__setitem__("instance", 2))
    resp = httpx.post(f"{proc.base_url}/router/reload", timeout=30.0)
    assert resp.status_code == 400, resp.text
    assert f"{M1}.toml" in resp.json()["error"]["message"] and "instance: unknown key" in resp.json()["error"]["message"]
    (models / f"{M1}.toml").write_bytes(good)

    tomlw.edit(router_path, lambda d: d["router"].__setitem__("llm_base_port", d["router"]["llm_base_port"] + 1))
    resp = httpx.post(f"{proc.base_url}/router/reload", timeout=30.0)
    assert resp.status_code == 409 and "llm_base_port" in resp.json()["error"]["message"], resp.text
    assert context_length(proc.base_url, M1) is not None


def test_sighup_runs_the_same_reload(booted: Any) -> None:
    """SIGHUP applies an edit like the POST does, and a refused one is logged with the running config kept"""
    proc, _router_path, models = booted
    assert proc._proc is not None
    tomlw.edit(models / f"{M1}.toml", lambda d: d.setdefault("openai", {}).__setitem__("context_length", 5555))
    os.kill(proc._proc.pid, signal.SIGHUP)
    deadline = time.monotonic() + 10.0
    while context_length(proc.base_url, M1) != 5555:
        assert time.monotonic() < deadline, proc.tail_log()
        time.sleep(0.1)
    assert '"openai_only": ["FakeModel1-p2"]' in proc.tail_log(200)

    tomlw.edit(models / f"{M1}.toml", lambda d: d.__setitem__("instance", 2))
    os.kill(proc._proc.pid, signal.SIGHUP)
    deadline = time.monotonic() + 10.0
    while "reload refused" not in proc.tail_log(200):
        assert time.monotonic() < deadline, proc.tail_log()
        time.sleep(0.1)
    assert "instance: unknown key" in proc.tail_log(200)
    assert proc._proc.poll() is None, "SIGHUP stopped the router"
    assert context_length(proc.base_url, M1) == 5555
