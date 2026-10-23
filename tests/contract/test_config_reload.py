"""
POST /router/reload and SIGHUP re-read the config and apply it

Both run the same reload. A valid edit applies (an [openai]-only one with no
unload, an [args] one by unloading and reloading that model, trigger "reload"
in /router/loads); an invalid file answers 400 with the loader's message and a
restart-only [router] key 409, and a resident model failing on the new config
rolls the whole reload back with a 422; in every refusal the running config
stays. From SIGHUP, with no caller to answer, the outcome is logged; but only
when the router's stdin is not a terminal (systemd's ExecReload). Started from
a terminal, SIGHUP is the terminal closing, and the router shuts down cleanly
even though the tee its output went through died with the terminal.
"""

import os
import pty
import select
import signal
import subprocess
import threading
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


def output_cap(base_url: str, model: str) -> int | None:
    """max_output_tokens: an [openai]-owned field (the fixture sets no n-predict), so an [openai] edit shows in it"""
    return httpx.get(f"{base_url}/v1/models/{model}", timeout=10.0).json().get("max_output_tokens")


def test_openai_only_edit_applies_without_a_load(booted: Any) -> None:
    """An [openai] edit reloads with nothing unloaded, and /v1/models shows it"""
    proc, _router_path, models = booted
    tomlw.edit(models / f"{M1}.toml", lambda d: d.setdefault("openai", {}).__setitem__("max_output_tokens", 4321))
    resp = httpx.post(f"{proc.base_url}/router/reload", timeout=30.0)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["success"] and body["openai_only"] == [M1] and body["affected"] == [] and body["unloaded"] == []
    assert output_cap(proc.base_url, M1) == 4321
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


def test_ui_title_edit_renames_the_pages(booted: Any) -> None:
    """[router] ui_title names every UI page, escaped, and a reload renames them without a load"""
    proc, router_path, _models = booted
    pages = ("/dash", "/chat", "/translate")
    for page in pages:
        html = httpx.get(f"{proc.base_url}{page}", timeout=10.0).text
        assert "<title>LLaMa Router" in html and "__ROUTER_TITLE__" not in html, page
    tomlw.edit(router_path, lambda d: d["router"].__setitem__("ui_title", "Den <&> Router"))
    body = httpx.post(f"{proc.base_url}/router/reload", timeout=30.0).json()
    assert body["success"] and body["affected"] == [] and body["unloaded"] == [], body
    for page in pages:
        html = httpx.get(f"{proc.base_url}{page}", timeout=10.0).text
        assert '<span class="lr-brand-name">Den &lt;&amp;&gt; Router</span>' in html, page
        assert "<title>Den &lt;&amp;&gt; Router" in html and "LLaMa Router" not in html, page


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
    assert httpx.get(f"{proc.base_url}/v1/models/{M1}", timeout=10.0).status_code == 200


def test_sighup_runs_the_same_reload(booted: Any) -> None:
    """SIGHUP applies an edit like the POST does, and a refused one is logged with the running config kept"""
    proc, _router_path, models = booted
    assert proc._proc is not None
    assert "[main] SIGHUP reloads the config (stdin is not a terminal)" in proc.tail_log(200)
    tomlw.edit(models / f"{M1}.toml", lambda d: d.setdefault("openai", {}).__setitem__("max_output_tokens", 5555))
    os.kill(proc._proc.pid, signal.SIGHUP)
    deadline = time.monotonic() + 10.0
    while output_cap(proc.base_url, M1) != 5555:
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
    assert output_cap(proc.base_url, M1) == 5555


def test_a_failing_model_rolls_the_reload_back(booted: Any) -> None:
    """A resident model whose new config fails to load: 422 with the worker's line, the previous config back"""
    proc, _router_path, models = booted
    assert httpx.post(f"{proc.base_url}/models/load", json={"model": M0}, timeout=60.0).status_code == 200
    before = output_cap(proc.base_url, M1)
    tomlw.edit(models / f"{M0}.toml", lambda d: d["args"].__setitem__("fake-fail", "invalid device: Vulkan5"))
    tomlw.edit(models / f"{M1}.toml", lambda d: d.setdefault("openai", {}).__setitem__("max_output_tokens", 7777))
    resp = httpx.post(f"{proc.base_url}/router/reload", timeout=60.0)
    assert resp.status_code == 422, resp.text
    body = resp.json()
    assert body["error"]["code"] == "reload_failed" and body["rolled_back"] is True and body["success"] is False
    assert "invalid device: Vulkan5" in body["failed"][M0], body
    assert body["restored"] == [M0] and body["rollback_failed"] == {}
    assert output_cap(proc.base_url, M1) == before, "the rolled-back reload's [openai] edit stayed"
    assert list(httpx.get(f"{proc.base_url}/router", timeout=10.0).json()["instances"].values()) == [M0]
    rows = httpx.get(f"{proc.base_url}/router/loads", timeout=10.0).json()
    assert [(r["trigger"], r["outcome"]) for r in rows[:2]] == [("reload", "ok"), ("reload", "failed")], rows

    os.kill(proc._proc.pid, signal.SIGHUP) # the same failing files: SIGHUP logs the same body
    deadline = time.monotonic() + 15.0
    while '"rolled_back": true' not in proc.tail_log(400):
        assert time.monotonic() < deadline, proc.tail_log()
        time.sleep(0.1)


def test_sighup_from_a_terminal_shuts_down_cleanly(tmp_path: Path) -> None:
    """
    Started from a terminal, SIGHUP is a hangup: exit 0 and no child left, though the output pipe died

    Closing the terminal tab that runs `./run.sh | tee` sends SIGHUP to the whole job: tee and the
    llama-server replicas (same process group) die with the router. The router's stdin is a pty,
    its stdout a pipe whose reader (the "tee") is gone by the time the signal lands.
    """
    master, slave = pty.openpty()
    read_end, write_end = os.pipe()
    seen: list[bytes] = []
    done = threading.Event()

    def tee() -> None:
        while not done.is_set():
            if select.select([read_end], [], [], 0.1)[0]:
                chunk = os.read(read_end, 65536)
                if not chunk:
                    return
                seen.append(chunk)

    reader = threading.Thread(target=tee, daemon=True)
    reader.start()
    proc = boot_router(tmp_path, fake_cfg(), stdin=slave, stdout=write_end)
    os.close(slave)
    os.close(write_end)
    try:
        assert proc._proc is not None
        assert httpx.post(f"{proc.base_url}/models/load", json={"model": M0}, timeout=60.0).status_code == 200
        done.set()
        reader.join(5)
        os.close(read_end) # tee is gone: every later write to the router's stdout is EPIPE
        log = b"".join(seen).decode(errors="replace")
        assert "[main] SIGHUP shuts down (stdin is a terminal: a hangup)" in log, log
        pgid = os.getpgid(proc._proc.pid)
        os.killpg(pgid, signal.SIGHUP)
        try:
            code = proc._proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            pytest.fail("router still running 15 s after a terminal hangup")
        assert code == 0
        with pytest.raises(ProcessLookupError):
            os.killpg(pgid, 0)
    finally:
        os.close(master)
        proc.stop()
