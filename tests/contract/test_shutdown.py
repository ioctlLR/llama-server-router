"""
A shutdown signal stops the router once, cleanly, with exit status 0

uvicorn captures SIGINT/SIGTERM while it serves and re-raises the signal after
serve() returns. A main.py handler that ran its own shutdown on that re-raise
stopped the router a second time beside the one in main()'s finally, then
called loop.stop() under asyncio.run, which exits 1 with "Event loop stopped
before Future completed". Cleanup still finished, so only the exit status and
the log showed it; a supervisor reading the status would see every stop fail.
"""

import os
import signal
import subprocess
import threading
from pathlib import Path

import httpx
import pytest

from core import tomlw
from core.fake_boot import boot_router, fake_cfg

pytestmark = pytest.mark.contract


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT], ids=["SIGTERM", "SIGINT"])
def test_shutdown_signal_exits_zero_and_stops_once(tmp_path: Path, sig: signal.Signals) -> None:
    """With a replica loaded, the signal leaves status 0, one stop, no traceback, no child"""
    proc = boot_router(tmp_path, fake_cfg())
    try:
        r = httpx.post(f"{proc.base_url}/models/load", json={"model": "FakeModel0-p2"}, timeout=30)
        assert r.status_code == 200, r.text
        pgid = os.getpgid(proc._proc.pid)
        proc._proc.send_signal(sig)
        try:
            code = proc._proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            pytest.fail(f"router still running 15 s after {sig.name}\n{proc.tail_log()}")
        log = proc.log_path.read_text(errors="replace")
        assert code == 0, proc.tail_log()
        assert "Traceback" not in log, proc.tail_log()
        assert log.count("[STOP SUCCESS]") == 1, proc.tail_log()
        with pytest.raises(ProcessLookupError):
            os.killpg(pgid, 0)
    finally:
        proc.stop()


def _slow_stream(_router_path: Path, models_dir: Path) -> None:
    """Every fake model streams over 60 s, far past the test's deadline."""
    for model_file in models_dir.glob("*.toml"):
        tomlw.edit(model_file, lambda d: d["args"].__setitem__("fake-stream-s", 60))


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT], ids=["SIGTERM", "SIGINT"])
def test_shutdown_signal_stops_models_before_draining_streams(tmp_path: Path, sig: signal.Signals) -> None:
    """
    A signal mid-generation stops the models at once instead of after uvicorn's drain

    uvicorn handles the signal while it serves and returns only once every
    in-flight request has finished, so a router that stopped its models after
    serve() waited out a whole generation first; a second kill or a closed
    terminal in that window orphaned the engine (Strata sits in its own session,
    so the terminal's Ctrl-C never reaches it). The signal goes to the router
    alone, as a supervisor's SIGTERM does: the fake is not told to quit.
    """
    proc = boot_router(tmp_path, fake_cfg(), patch=_slow_stream)
    try:
        model = "FakeModel0-p2"
        r = httpx.post(f"{proc.base_url}/models/load", json={"model": model}, timeout=30)
        assert r.status_code == 200, r.text
        first_chunk = threading.Event()
        ended: list[str] = []

        def generate() -> None:
            try:
                with httpx.stream("POST", f"{proc.base_url}/v1/chat/completions", timeout=90,
                                  json={"model": model, "stream": True,
                                        "messages": [{"role": "user", "content": "hi"}]}) as resp:
                    for _ in resp.iter_raw():
                        first_chunk.set()
                ended.append("closed")
            except httpx.HTTPError as exc:
                ended.append(type(exc).__name__)
            finally:
                first_chunk.set()

        client = threading.Thread(target=generate, daemon=True)
        client.start()
        assert first_chunk.wait(15), proc.tail_log()
        pgid = os.getpgid(proc._proc.pid)
        proc._proc.send_signal(sig)
        try:
            code = proc._proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pytest.fail(f"router still running 10 s after {sig.name} mid-stream\n{proc.tail_log()}")
        client.join(5)
        log = proc.log_path.read_text(errors="replace")
        assert code == 0, proc.tail_log()
        assert "Traceback" not in log, proc.tail_log()
        assert log.count("[STOP SUCCESS]") == 1, proc.tail_log()
        assert ended, "the client's stream never ended"
        with pytest.raises(ProcessLookupError):
            os.killpg(pgid, 0)
    finally:
        proc.stop()


def test_shutdown_signal_survives_a_dead_stdout(tmp_path: Path) -> None:
    """
    SIGINT with stdout's reader already gone still stops the models, with status 0

    `./run.sh | tee router.log` and Ctrl-C: the terminal signals tee and the router together, and
    the signal never reaches a Strata engine (its own session), so only the router's stop kills it.
    tee dying first made the shutdown's first print raise BrokenPipeError, before any stop.
    """
    read_end, write_end = os.pipe()
    proc = boot_router(tmp_path, fake_cfg(), stdout=write_end)
    os.close(write_end)
    try:
        r = httpx.post(f"{proc.base_url}/models/load", json={"model": "FakeModel0-p2"}, timeout=30)
        assert r.status_code == 200, r.text
        pgid = os.getpgid(proc._proc.pid)
        os.close(read_end)
        proc._proc.send_signal(signal.SIGINT)
        try:
            code = proc._proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            pytest.fail("router still running 15 s after SIGINT with a dead stdout")
        assert code == 0
        with pytest.raises(ProcessLookupError):
            os.killpg(pgid, 0)
    finally:
        proc.stop()
        try:
            os.killpg(pgid, signal.SIGKILL) # the orphan this test exists to catch
        except ProcessLookupError:
            pass
