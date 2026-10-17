"""
Model leases (P2.7) on the wire: external-subagents' docs/router-lease-api.md

The module shares one router (fake_router: one GPU, one resident model, both
fake models on GPU 0, so a lease on one makes the other a conflict). Every test
releases the leases it took (the leases fixture), so the next one starts with
none live. The scheduling rules behind these shapes (the pinned set, the FIFO
lease queue, expiry on the clock) are pinned in tests/stateful.
"""

import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import httpx
import pytest

from core.fake_boot import RouterProcess

pytestmark = pytest.mark.contract

M0, M1 = "FakeModel0-p2", "FakeModel1-p2"  # both on GPU 0: a lease on one conflicts with the other


class Leases:
    """Takes leases through the API and releases every one at teardown"""

    def __init__(self, proc: RouterProcess) -> None:
        self.proc = proc
        self.ids: list[str] = []

    def url(self, path: str = "") -> str:
        return f"{self.proc.base_url}/router/leases{path}"

    def acquire(self, model: str, holder: str, **body: Any) -> httpx.Response:
        resp = httpx.post(self.url(), json={"model": model, "holder": holder, "ttl_s": 60, **body}, timeout=30.0)
        if resp.status_code in (200, 202):
            self.ids.append(resp.json()["lease"]["id"])
        return resp

    def get(self, lease_id: str, wait: float = 0.0) -> httpx.Response:
        return httpx.get(self.url(f"/{lease_id}"), params={"wait": wait}, timeout=wait + 30.0)

    def release_all(self) -> None:
        for lease_id in self.ids:
            httpx.delete(self.url(f"/{lease_id}"), timeout=30.0)


@pytest.fixture
def leases(fake_router: RouterProcess) -> Iterator[Leases]:
    helper = Leases(fake_router)
    try:
        yield helper
    finally:
        helper.release_all()


def resident(proc: RouterProcess) -> set[str]:
    return set(httpx.get(f"{proc.base_url}/router", timeout=30.0).json()["instances"].values())


def until(check: Any, timeout: float = 30.0) -> None:
    deadline = time.monotonic() + timeout
    while not check():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.05)


def chat(proc: RouterProcess, model: str, headers: dict[str, str] | None = None) -> httpx.Response:
    return httpx.post(f"{proc.base_url}/v1/chat/completions", headers=headers or {}, timeout=60.0,
                      json={"model": model, "messages": [{"role": "user", "content": "ping"}]})


def test_grant_is_200_and_loads_with_trigger_lease(fake_router: RouterProcess, leases: Leases) -> None:
    httpx.post(f"{fake_router.base_url}/models/unload", json={"model": M0}, timeout=60.0)
    resp = leases.acquire(M0, "esa:grant@test", load=True)
    assert resp.status_code == 200, resp.text
    lease = resp.json()["lease"]
    assert {"id", "model", "state", "expires_at", "model_state"} <= set(lease)
    assert lease["model"] == M0 and lease["state"] == "granted"
    assert lease["model_state"] in ("loading", "ready")
    assert isinstance(lease["expires_at"], (int, float)) and lease["expires_at"] > time.time()
    until(lambda: M0 in resident(fake_router))
    rows = httpx.get(f"{fake_router.base_url}/router/loads", params={"model": M0}, timeout=30.0).json()
    assert (rows[0]["trigger"], rows[0]["outcome"]) == ("lease", "ok"), rows[0]
    assert leases.get(lease["id"]).json()["lease"]["model_state"] == "ready"


def test_conflicting_lease_is_409_with_conflicts(leases: Leases) -> None:
    assert leases.acquire(M0, "esa:first@test").status_code == 200
    resp = leases.acquire(M1, "esa:second@test")
    assert resp.status_code == 409, resp.text
    err = resp.json()["error"]
    assert err["code"] == "model_leased" and err["message"]
    assert [c["holder"] for c in err["conflicts"]] == ["esa:first@test"]
    conflict = err["conflicts"][0]
    assert {"holder", "model", "age_s", "idle_s", "inflight", "waiters"} <= set(conflict)
    assert conflict["model"] == M0


def test_shared_lease_on_the_same_model_is_granted(leases: Leases) -> None:
    assert leases.acquire(M0, "esa:one@test").status_code == 200
    assert leases.acquire(M0, "esa:two@test").status_code == 200


def test_queued_lease_is_202_with_its_place(leases: Leases) -> None:
    assert leases.acquire(M0, "esa:holder@test").status_code == 200
    resp = leases.acquire(M1, "esa:waiter@test", queue=True)
    assert resp.status_code == 202, resp.text
    lease = resp.json()["lease"]
    assert lease["state"] == "queued" and lease["position"] == 1
    assert lease["ahead"] == [{"holder": "esa:holder@test", "model": M0}]


def test_long_poll_returns_on_the_state_change(leases: Leases) -> None:
    first = leases.acquire(M0, "esa:holder@test").json()["lease"]["id"]
    queued = leases.acquire(M1, "esa:waiter@test", queue=True).json()["lease"]["id"]
    with ThreadPoolExecutor(1) as pool:
        started = time.monotonic()
        poll = pool.submit(leases.get, queued, 20.0)
        time.sleep(0.5)
        assert not poll.done(), "the long-poll returned with nothing changed"
        assert httpx.delete(leases.url(f"/{first}"), timeout=30.0).status_code == 200
        resp = poll.result(timeout=15.0)
    assert time.monotonic() - started < 10.0, "the poll waited out its wait instead of returning on the change"
    assert resp.status_code == 200 and resp.json()["lease"]["state"] == "granted"


def test_long_poll_returns_unchanged_after_wait(leases: Leases) -> None:
    lease_id = leases.acquire(M0, "esa:holder@test").json()["lease"]["id"]
    started = time.monotonic()
    resp = leases.get(lease_id, wait=0.5)
    assert 0.4 <= time.monotonic() - started < 5.0
    assert resp.json()["lease"]["state"] == "granted"


def test_renew_returns_wanted_by(leases: Leases) -> None:
    holder = leases.acquire(M0, "esa:holder@test").json()["lease"]["id"]
    leases.acquire(M1, "esa:waiter@test", queue=True)
    resp = httpx.post(leases.url(f"/{holder}/renew"), timeout=30.0)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["lease"]["state"] == "granted"
    assert [(w["holder"], w["model"]) for w in body["wanted_by"]] == [("esa:waiter@test", M1)]
    assert isinstance(body["wanted_by"][0]["queued_s"], (int, float))


def test_header_renews_the_lease(fake_router: RouterProcess, leases: Leases) -> None:
    """A request carrying X-Router-Lease keeps a short lease alive; without one it expires"""
    lease_id = leases.acquire(M0, "esa:header@test", ttl_s=2).json()["lease"]["id"]
    for _ in range(6):  # 3 s, past the 2 s TTL, renewed only by the header on other requests
        time.sleep(0.5)
        assert httpx.get(f"{fake_router.base_url}/router", headers={"X-Router-Lease": lease_id},
                         timeout=30.0).status_code == 200
    listed = httpx.get(leases.url(), timeout=30.0).json()["leases"]
    mine = [l for l in listed if l["holder"] == "esa:header@test"]
    assert mine and mine[0]["state"] == "granted" and mine[0]["idle_s"] < 1.5, mine
    time.sleep(2.5)
    listed = httpx.get(leases.url(), timeout=30.0).json()["leases"]
    assert [l["state"] for l in listed if l["holder"] == "esa:header@test"] == ["expired"]


def test_non_holder_request_is_409_with_conflicts(fake_router: RouterProcess, leases: Leases) -> None:
    assert leases.acquire(M0, "pi:interactive@host", load=True).status_code == 200
    until(lambda: M0 in resident(fake_router))
    resp = chat(fake_router, M1)
    assert resp.status_code == 409, resp.text
    err = resp.json()["error"]
    assert err["code"] == "model_leased" and err["type"] == "invalid_request_error"
    assert [(c["holder"], c["model"]) for c in err["conflicts"]] == [("pi:interactive@host", M0)]
    assert M0 in resident(fake_router) and M1 not in resident(fake_router)
    assert chat(fake_router, M0).status_code == 200, "the leased model serves everyone"


def test_force_load_and_unload_revoke(fake_router: RouterProcess, leases: Leases) -> None:
    lease_id = leases.acquire(M0, "esa:forced@test", load=True).json()["lease"]["id"]
    until(lambda: M0 in resident(fake_router))
    resp = httpx.post(f"{fake_router.base_url}/models/load", json={"model": M1}, timeout=60.0)
    assert resp.status_code == 409 and resp.json()["error"]["code"] == "model_leased", resp.text
    err = resp.json()["error"]
    assert (err["type"], err["param"]) == ("invalid_request_error", "model") and resp.json()["success"] is False
    assert err["conflicts"][0]["holder"] == "esa:forced@test"
    resp = httpx.post(f"{fake_router.base_url}/models/load", json={"model": M1, "force": True}, timeout=60.0)
    assert resp.status_code == 200, resp.text
    assert resident(fake_router) == {M1}
    lease = leases.get(lease_id).json()["lease"]
    assert lease["state"] == "revoked" and "forced load" in lease["reason"] and lease["revoked_by"] == "force"

    lease_id = leases.acquire(M1, "esa:forced2@test").json()["lease"]["id"]
    resp = httpx.post(f"{fake_router.base_url}/models/unload", json={"model": M1}, timeout=60.0)
    assert resp.status_code == 409, resp.text
    resp = httpx.post(f"{fake_router.base_url}/models/unload", json={"model": M1, "force": True}, timeout=60.0)
    assert resp.status_code == 200 and not resident(fake_router)
    lease = leases.get(lease_id).json()["lease"]
    assert (lease["state"], lease["revoked_by"]) == ("revoked", "force")


def test_listing_redacts_ids(leases: Leases) -> None:
    lease_id = leases.acquire(M0, "esa:listed@test").json()["lease"]["id"]
    resp = httpx.get(leases.url(), timeout=30.0)
    assert resp.status_code == 200 and lease_id not in resp.text
    row = next(l for l in resp.json()["leases"] if l["holder"] == "esa:listed@test")
    assert {"holder", "model", "state", "age_s", "idle_s", "expires_at"} <= set(row)
    assert row["id"] == "redacted" and row["model"] == M0 and row["state"] == "granted"


def test_router_reports_models_and_lease_queue(fake_router: RouterProcess, leases: Leases) -> None:
    leases.acquire(M0, "esa:status@test", load=True)
    leases.acquire(M1, "esa:queued@test", queue=True)
    until(lambda: M0 in resident(fake_router))
    body = httpx.get(f"{fake_router.base_url}/router", timeout=30.0).json()
    for key in ("status", "gpu_status", "ports", "instances", "num_gpus", "model_gpus"):
        assert key in body, key  # the existing fields stay
    m0 = body["models"][M0]
    assert {"inflight", "slots", "queued", "idle_s", "leases"} <= set(m0)
    assert m0["slots"] == 2 and m0["inflight"] == 0 and m0["queued"] == 0
    assert [(l["holder"], l["state"]) for l in m0["leases"]] == [("esa:status@test", "granted")]
    assert {"holder", "state", "age_s", "idle_s"} <= set(m0["leases"][0])
    assert [(q["holder"], q["model"]) for q in body["lease_queue"]] == [("esa:queued@test", M1)]


def test_release_is_200_then_404(leases: Leases) -> None:
    lease_id = leases.acquire(M0, "esa:released@test").json()["lease"]["id"]
    assert httpx.delete(leases.url(f"/{lease_id}"), timeout=30.0).status_code == 200
    assert httpx.delete(leases.url(f"/{lease_id}"), timeout=30.0).status_code == 404
    assert leases.get(lease_id).status_code == 404
    assert httpx.post(leases.url(f"/{lease_id}/renew"), timeout=30.0).status_code == 404


def test_bad_lease_requests(leases: Leases) -> None:
    assert leases.acquire("NoSuchModel", "esa:x@test").json()["error"]["code"] == "model_not_found"
    assert leases.acquire(M0, "").status_code == 422
    assert leases.acquire(M0, "esa:x@test", ttl_s=0).status_code == 422


def test_long_poll_past_the_ttl_keeps_the_lease(leases: Leases) -> None:
    """A poll longer than the lease's TTL renews while it waits, so the lease is still granted when it returns"""
    lease_id = leases.acquire(M0, "esa:poller@test", ttl_s=1).json()["lease"]["id"]
    started = time.monotonic()
    resp = leases.get(lease_id, wait=2.5)
    assert time.monotonic() - started >= 2.3, "the poll returned on a change: its lease expired under it"
    assert resp.json()["lease"]["state"] == "granted"


def test_abandoned_poll_stops_renewing(leases: Leases) -> None:
    """A client that hangs up on its long-poll leaves its lease to expire on its TTL"""
    lease_id = leases.acquire(M0, "esa:abandoned@test", ttl_s=1).json()["lease"]["id"]
    with pytest.raises(httpx.ReadTimeout):
        httpx.get(leases.url(f"/{lease_id}"), params={"wait": 60}, timeout=0.5)
    time.sleep(2.5)  # the router notices the hang-up within its disconnect poll, then the TTL runs out
    listed = httpx.get(leases.url(), timeout=30.0).json()["leases"]
    assert [l["state"] for l in listed if l["holder"] == "esa:abandoned@test"] == ["expired"]
