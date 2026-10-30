"""
run.sh writes the console and a log file, and the job's signals still stop the router cleanly

The real run.sh and src/main.py over the fake llama-server, in a copy of the checkout's layout
(run.sh takes its paths from where it lives). A signal goes to the whole process group, as the
terminal's Ctrl-C and hangup do: the log's tee gets it too, and must outlast the shutdown.
"""

import os
import pty
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

from core.fake_boot import REPO_ROOT, fake_cfg, launcher_script
from core.harness import free_port, write_configs

pytestmark = pytest.mark.contract

MODEL = "FakeModel0-p2"


def _start(root: Path, stdin: int, env: dict[str, str]) -> tuple[subprocess.Popen[bytes], str]:
    """Lays out a checkout under root and starts its run.sh in its own process group; returns it and its URL."""
    shutil.copy(REPO_ROOT / "run.sh", root / "run.sh")
    (root / "src").symlink_to(REPO_ROOT / "src")
    (root / ".venv").symlink_to(sys.prefix)
    cfg = fake_cfg(str(launcher_script(root)))
    port = free_port()
    cfg["Router"]["api_port"] = port
    cfg["Router"]["llm_base_port"] = free_port()
    (root / "configs").mkdir()
    write_configs(cfg, root / "configs")
    proc = subprocess.Popen([str(root / "run.sh")], stdin=stdin, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            env={**os.environ, "ROCR_VISIBLE_DEVICES": "0", **env}, start_new_session=True)
    url = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 30.0
    while True:
        assert proc.poll() is None, "run.sh exited during startup"
        assert time.monotonic() < deadline, "router never answered"
        try:
            httpx.get(f"{url}/router", timeout=2.0)
            return proc, url
        except httpx.HTTPError:
            time.sleep(0.1)


def _group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False


def _kill_group(pgid: int) -> None:
    """Whatever a failed test left behind."""
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM, signal.SIGHUP], ids=lambda s: s.name)
def test_group_signal_stops_the_router_and_logs_it_all(tmp_path: Path, sig: signal.Signals) -> None:
    """The router keeps run.sh's PID, exits 0, leaves nothing, and its last line is on the console and in the log"""
    log = tmp_path / "router.log"
    log.write_text("the previous run\n")
    master, slave = pty.openpty() # a terminal's stdin, so SIGHUP is the hangup
    proc, url = _start(tmp_path, slave, {})
    os.close(slave)
    try:
        assert b"src/main.py" in Path(f"/proc/{proc.pid}/cmdline").read_bytes()
        assert httpx.post(f"{url}/models/load", json={"model": MODEL}, timeout=30).status_code == 200
        os.killpg(proc.pid, sig)
        console = proc.communicate(timeout=15)[0].decode(errors="replace") # to EOF: tee has exited too
        assert proc.returncode == 0, console
        assert "[STOP SUCCESS]" in console, console
        text = log.read_text(errors="replace")
        assert text.startswith("the previous run\n"), text
        assert "[STOP SUCCESS]" in text, text
        assert "Traceback" not in text, text
        deadline = time.monotonic() + 5.0 # tee's EOF is just before its exit, and init reaps it after that
        while _group_alive(proc.pid):
            assert time.monotonic() < deadline, "the job's process group outlived the router"
            time.sleep(0.05)
    finally:
        _kill_group(proc.pid)
        os.close(master)


def test_router_log_override_and_off(tmp_path: Path) -> None:
    """ROUTER_LOG names the file; set empty there is none, and python writes straight to the console"""
    elsewhere = tmp_path / "elsewhere.log"
    for name, env, written in (("named", {"ROUTER_LOG": str(elsewhere)}, elsewhere), ("off", {"ROUTER_LOG": ""}, None)):
        root = tmp_path / name
        root.mkdir()
        proc, _ = _start(root, subprocess.DEVNULL, env)
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            console = proc.communicate(timeout=15)[0].decode(errors="replace")
            assert proc.returncode == 0, console
            assert "[main] all instances stopped." in console, console
            assert not (root / "router.log").exists()
            if written is not None:
                assert "[main] all instances stopped." in written.read_text(errors="replace")
        finally:
            _kill_group(proc.pid)
