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
from pathlib import Path

import httpx
import pytest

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
