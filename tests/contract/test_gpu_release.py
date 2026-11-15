"""
Outside GPU use: POST /router/release unloads everything and refuses every load
until POST /router/reclaim, across a router restart (the marker beside the history DB)
"""

from pathlib import Path

import httpx
import pytest

from core.fake_boot import boot_router, fake_cfg

pytestmark = pytest.mark.contract

MODEL = "FakeModel0-p2"


def chat(base: str) -> httpx.Response:
    return httpx.post(f"{base}/v1/chat/completions", timeout=60.0,
                      json={"model": MODEL, "messages": [{"role": "user", "content": "ping"}], "max_tokens": 8})


def test_release_holds_across_restart_until_reclaimed(tmp_path: Path) -> None:
    cfg = fake_cfg()
    proc = boot_router(tmp_path, cfg)
    try:
        base = proc.base_url
        assert chat(base).status_code == 200, proc.tail_log()
        assert httpx.get(f"{base}/router").json()["ports"]

        resp = httpx.post(f"{base}/router/release", timeout=60.0)
        assert resp.json() == {"success": True, "gpu_released": True}, proc.tail_log()
        router = httpx.get(f"{base}/router").json()
        assert router["gpu_released"] and not router["ports"]
        assert httpx.get(f"{base}/status?stats=0").json()["gpu_released"]

        resp = chat(base)
        assert resp.status_code == 503 and resp.json()["error"]["code"] == "gpu_released"
        resp = httpx.post(f"{base}/models/load", json={"model": MODEL}, timeout=60.0)
        assert resp.status_code == 503 and resp.json()["success"] is False
        resp = httpx.post(f"{base}/router/leases", json={"model": MODEL, "holder": "t", "ttl_s": 60, "load": True})
        assert resp.status_code == 503 and resp.json()["error"]["code"] == "gpu_released"
        assert not httpx.get(f"{base}/router").json()["ports"] # nothing spawned
    finally:
        proc.stop()

    proc = boot_router(tmp_path, cfg) # same history dir: the release survives the restart
    try:
        base = proc.base_url
        assert chat(base).status_code == 503
        assert httpx.post(f"{base}/router/reclaim").json() == {"success": True, "gpu_released": False}
        assert chat(base).status_code == 200, proc.tail_log()
    finally:
        proc.stop()
