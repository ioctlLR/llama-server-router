"""
P2.9's protections on the wire: /status, a queued lease's waiting_for, /metrics, the overrides

One router over the fake llama-server (both fake models on GPU 0, one resident
at a time) with a cooldown and a grace long enough that nothing lapses during a
test: a model that just served a request is protected, so the other model's
load waits. The scheduling rules behind these shapes (deadlines, the grace, the
done signal, the queue draining first) are pinned in
tests/stateful/test_scheduler_invariants.py.
"""

import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx
import pytest

from core.fake_boot import RouterProcess, boot_router, fake_cfg

pytestmark = pytest.mark.contract

M0, M1 = "FakeModel0-p2", "FakeModel1-p2" # both on GPU 0, one resident at a time


@pytest.fixture
def router(tmp_path: Path) -> Iterator[RouterProcess]:
    proc = boot_router(tmp_path, fake_cfg(settings={"EVICTION_COOLDOWN": 120.0, "EVICTION_GRACE": 60.0}))
    try:
        yield proc
    finally:
        proc.stop()


def chat(proc: RouterProcess, model: str) -> httpx.Response:
    return httpx.post(f"{proc.base_url}/v1/chat/completions", timeout=60.0,
                      json={"model": model, "messages": [{"role": "user", "content": "ping"}]})


def status(proc: RouterProcess) -> dict[str, Any]:
    return httpx.get(f"{proc.base_url}/status", params={"stats": 0}, timeout=30.0).json()


def until(check: Any, timeout: float = 30.0) -> None:
    deadline = time.monotonic() + timeout
    while not check():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.05)


def test_status_shows_the_grace_and_the_load_waiting_on_it(router: RouterProcess) -> None:
    assert chat(router, M0).status_code == 200
    row = status(router)["models"][M0]
    assert row["protected"]["reason"] == "grace"
    assert row["protected"]["until"] is None # nothing waits for its room yet
    assert row["protected"]["idle_until"] is not None
    assert "protected" not in status(router)["models"][M1]

    with ThreadPoolExecutor(1) as pool:
        waiting = pool.submit(chat, router, M1)
        until(lambda: status(router)["models"][M1].get("waiting_for") == [M0])
        view = status(router)["models"]
        assert view[M0]["protected"]["until"] is not None # the wait started its deadline
        assert view[M1]["queued"] == 1 and not waiting.done()
        # The protected model's own requests still go first.
        assert chat(router, M0).status_code == 200
        assert not waiting.done()
        # An explicit unload overrides the protection, and the waiting request then loads its model.
        resp = httpx.post(f"{router.base_url}/models/unload", json={"model": M0}, timeout=60.0)
        assert resp.status_code == 200, resp.text
        assert waiting.result(timeout=60.0).status_code == 200
    view = status(router)["models"]
    assert view[M1]["state"] == "ready" and "waiting_for" not in view[M1]


def test_a_queued_lease_names_the_protection(router: RouterProcess) -> None:
    assert chat(router, M0).status_code == 200
    resp = httpx.post(f"{router.base_url}/router/leases", timeout=30.0,
                      json={"model": M1, "holder": "esa:p29@test", "ttl_s": 60, "load": True, "queue": True})
    assert resp.status_code == 202, resp.text
    lease = resp.json()["lease"]
    assert lease["state"] == "queued"
    assert {"holder": "protection", "model": M0} in lease["ahead"]
    entry = status(router)["lease_queue"][0]
    assert entry["waiting_for"] == [M0] and entry["protected"] == [M0]
    # A forced load overrides the protection; the queue then grants the lease.
    resp = httpx.post(f"{router.base_url}/models/load", json={"model": M1, "force": True}, timeout=60.0)
    assert resp.status_code == 200, resp.text
    until(lambda: httpx.get(f"{router.base_url}/router/leases/{lease['id']}", timeout=30.0).json()["lease"]["state"]
          == "granted")
    httpx.delete(f"{router.base_url}/router/leases/{lease['id']}", timeout=30.0)


def test_metrics_carry_the_protection(router: RouterProcess) -> None:
    assert chat(router, M0).status_code == 200
    text = httpx.get(f"{router.base_url}/metrics", timeout=30.0).text
    assert f'llama_router_model_protected{{model="{M0}"}} 1' in text
    assert f'llama_router_model_protected{{model="{M1}"}} 0' in text
