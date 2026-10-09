"""
GET /router/loads?model=&limit=: the load-event rows, newest first

The module shares one router (fake_router), so every test that needs a new row
unloads the model first: loading a resident model is not a load and records
nothing. The scheduler-side behaviour (triggers, outcomes, crash reloads) is
pinned in tests/stateful/test_loads_recording.py; this file pins the wire shape.
"""

from typing import Any

import httpx
import pytest

from core.fake_boot import RouterProcess

pytestmark = pytest.mark.contract

M0, M1 = "FakeModel0-p2", "FakeModel1-p2"  # both on GPU 0, so loading one evicts the other


def get_loads(proc: RouterProcess, **params: Any) -> list[dict[str, Any]]:
    """GET /router/loads with params; asserts a 200 and returns the parsed list"""
    resp = httpx.get(f"{proc.base_url}/router/loads", params=params, timeout=30.0)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert isinstance(body, list)
    return body


def fresh_load(proc: RouterProcess, model: str) -> None:
    """Unloads model, then loads it, so the load records a row"""
    for action in ("unload", "load"):
        resp = httpx.post(f"{proc.base_url}/models/{action}", json={"model": model}, timeout=60.0)
        assert resp.status_code == 200, proc.tail_log()


def test_loads_endpoint_returns_a_list(fake_router: RouterProcess) -> None:
    get_loads(fake_router)


def test_loads_row_shape(fake_router: RouterProcess) -> None:
    fresh_load(fake_router, M0)
    row = get_loads(fake_router)[0]
    assert {
        "ts", "model", "engine", "gpus", "trigger", "outcome",
        "error", "evicted", "spawn_s", "load_s", "total_s",
        "cache_resident_bytes", "cache_total_bytes",
    } <= set(row)
    assert isinstance(row["ts"], (int, float))
    assert row["model"] == M0
    assert row["engine"] == "llama.cpp"
    assert row["gpus"] == [0]
    assert (row["trigger"], row["outcome"]) == ("explicit", "ok")
    assert row["error"] is None
    assert isinstance(row["evicted"], list)  # decoded JSON, not the stored string
    for key in ("spawn_s", "load_s", "total_s"):
        assert isinstance(row[key], (int, float)), key
    assert isinstance(row["cache_resident_bytes"], int)
    assert isinstance(row["cache_total_bytes"], int)


def test_loads_newest_first_with_eviction(fake_router: RouterProcess) -> None:
    fresh_load(fake_router, M0)
    fresh_load(fake_router, M1)
    rows = get_loads(fake_router)
    assert [r["model"] for r in rows[:2]] == [M1, M0]
    assert rows[0]["evicted"] == [M0]
    ts = [r["ts"] for r in rows]
    assert ts == sorted(ts, reverse=True)


def test_loads_model_filter(fake_router: RouterProcess) -> None:
    fresh_load(fake_router, M0)
    fresh_load(fake_router, M1)
    rows0 = get_loads(fake_router, model=M0)
    rows1 = get_loads(fake_router, model=M1)
    assert rows0 and all(r["model"] == M0 for r in rows0)
    assert rows1 and all(r["model"] == M1 for r in rows1)
    assert len(get_loads(fake_router, model="")) == len(get_loads(fake_router))


def test_loads_limit(fake_router: RouterProcess) -> None:
    fresh_load(fake_router, M0)
    fresh_load(fake_router, M1)
    assert len(get_loads(fake_router)) >= 2
    rows = get_loads(fake_router, limit=1)
    assert len(rows) == 1
    assert rows[0]["model"] == M1


def test_a_request_records_trigger_request(fake_router: RouterProcess) -> None:
    httpx.post(f"{fake_router.base_url}/models/unload", json={"model": M0}, timeout=60.0)
    resp = httpx.post(
        f"{fake_router.base_url}/v1/chat/completions",
        json={"model": M0, "messages": [{"role": "user", "content": "ping"}], "max_tokens": 8},
        timeout=60.0,
    )
    assert resp.status_code == 200, fake_router.tail_log()
    row = get_loads(fake_router)[0]
    assert (row["model"], row["trigger"], row["outcome"]) == (M0, "request", "ok")
