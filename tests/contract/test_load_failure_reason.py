"""
A failed load tells the client what the worker said, through the real pipe

The fake llama-server marks FakeModel0-p2 failed on load (`fake-fail` in its
preset section) and prints the worker's error line to its stderr, exactly as
llama-server's supervisor does when a worker dies. The router pipes every
child's stderr, keeps its tail, and puts the last error line in the 502
instead of guessing "likely CUDA OOM"; the GPU is idle afterwards, not stuck
swapping, and a model whose load works is unaffected.
"""

from pathlib import Path

import httpx
import pytest

from core import tomlw
from core.fake_boot import boot_router, fake_cfg

pytestmark = pytest.mark.contract

WORKER_LINE = "invalid device: Vulkan1"


def add_fake_fail(_router_path: Path, models_dir: Path) -> None:
    # A key in [args] reaches the replica's generated preset untouched, where the fake reads it.
    tomlw.edit(models_dir / "FakeModel0-p2.toml", lambda d: d["args"].__setitem__("fake-fail", WORKER_LINE))


def test_load_failure_carries_the_workers_error_line(tmp_path: Path) -> None:
    proc = boot_router(tmp_path, fake_cfg(), patch=add_fake_fail)
    try:
        resp = httpx.post(f"{proc.base_url}/models/load", json={"model": "FakeModel0-p2"}, timeout=60.0)
        assert resp.status_code == 502, proc.tail_log()
        message = resp.json()["error"]["message"]
        assert WORKER_LINE in message, message
        assert "CUDA OOM" not in message
        assert "exit_code 1" in message

        status = httpx.get(f"{proc.base_url}/router", timeout=10.0).json()
        assert status["gpu_status"] == {"0": "idle"}, status
        assert status["instances"] == {}

        ok = httpx.post(f"{proc.base_url}/models/load", json={"model": "FakeModel1-p2"}, timeout=60.0)
        assert ok.status_code == 200, proc.tail_log()
        assert list(httpx.get(f"{proc.base_url}/router", timeout=10.0).json()["instances"].values()) == ["FakeModel1-p2"]
        # The worker's line reached the router's own log through the piped stderr as well.
        assert WORKER_LINE in proc.tail_log(400)
    finally:
        proc.stop()
