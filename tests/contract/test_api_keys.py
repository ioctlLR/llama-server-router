"""
P2.8-3: the router's API keys, over the real router and the fake llama-server

A browser's cross-site request to a route that is not open is a 403 with or
without a keys file, an admin key included, so a page elsewhere cannot drive
the router through a logged-in proxy or on localhost. With a keys file, every route but health and the UI's static files wants a key
(401 without one, or with an unknown one), the admin routes want an admin key
(403 for a client key), and either header carries it. The key's name lands in
the history row, the load row and the lease. A reload re-reads the file: a
removed key stops working and an added one starts, without a restart, and a
keys file that fails to load is a 400 that leaves the running keys in place.
"""

import hashlib
import os
from pathlib import Path
from typing import Any

import httpx
import pytest

from core import tomlw
from core.fake_boot import boot_router, fake_cfg

pytestmark = pytest.mark.contract

M0, M1 = "FakeModel0-p2", "FakeModel1-p2"
CLIENT_KEY, ADMIN_KEY, LATER_KEY = "lrk-client-test", "lrk-admin-test", "lrk-later-test"


def keys_text(*entries: tuple[str, str, str]) -> str:
    return "".join(f'[keys."{name}"]\nscope = "{scope}"\nsha256 = "{hashlib.sha256(key.encode()).hexdigest()}"\n'
                   for name, scope, key in entries)


def write_keys(path: Path, text: str, mode: int = 0o600) -> None:
    path.write_text(text)
    os.chmod(path, mode)


def bearer(key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}"}


@pytest.fixture(scope="module")
def keyed(tmp_path_factory: pytest.TempPathFactory) -> Any:
    """A router with a keys file: cli (client) and adm (admin); the file's path beside it"""
    work = tmp_path_factory.mktemp("keyed-router")
    keys = work / "api-keys.toml"
    write_keys(keys, keys_text(("cli", "client", CLIENT_KEY), ("adm", "admin", ADMIN_KEY)))

    def patch(router_path: Path, _models: Path) -> None:
        tomlw.edit(router_path, lambda d: d["router"].__setitem__("api_keys_file", "api-keys.toml"))

    proc = boot_router(work, fake_cfg(), patch=patch)
    try:
        yield proc, keys
    finally:
        proc.stop()


def chat(base: str, model: str, headers: dict[str, str]) -> httpx.Response:
    return httpx.post(f"{base}/v1/chat/completions", headers=headers, timeout=60.0,
                      json={"model": model, "max_tokens": 4, "messages": [{"role": "user", "content": "hi"}]})


def test_no_key_is_a_401_in_openais_shape(keyed: Any) -> None:
    proc, _ = keyed
    resp = httpx.get(f"{proc.base_url}/status", timeout=10.0)
    assert resp.status_code == 401
    assert resp.json()["error"]["code"] == "invalid_api_key"
    assert resp.headers["www-authenticate"].startswith("Bearer")
    assert chat(proc.base_url, M0, {}).status_code == 401
    assert httpx.post(f"{proc.base_url}/router/reload", timeout=10.0).status_code == 401


def test_an_unknown_key_is_a_401(keyed: Any) -> None:
    proc, _ = keyed
    resp = httpx.get(f"{proc.base_url}/v1/models", headers=bearer("lrk-nobody"), timeout=10.0)
    assert resp.status_code == 401
    assert resp.json()["error"]["message"] == "Incorrect API key provided."


def test_health_and_the_ui_files_stay_open(keyed: Any) -> None:
    proc, _ = keyed
    for path in ("/health", "/v1/health", "/dash", "/chat", "/translate", "/webui/theme.css"):
        assert httpx.get(f"{proc.base_url}{path}", timeout=10.0).status_code == 200, path


def test_a_client_key_reads_and_serves_by_either_header(keyed: Any) -> None:
    proc, _ = keyed
    assert httpx.get(f"{proc.base_url}/status", headers=bearer(CLIENT_KEY), timeout=10.0).status_code == 200
    assert httpx.get(f"{proc.base_url}/v1/models", headers={"X-Api-Key": CLIENT_KEY},
                     timeout=10.0).status_code == 200
    assert chat(proc.base_url, M0, bearer(CLIENT_KEY)).status_code == 200


def test_a_client_key_is_refused_the_admin_routes(keyed: Any) -> None:
    proc, _ = keyed
    for method, path, body in (("POST", "/router/reload", None), ("POST", "/models/load", {"model": M1}),
                               ("POST", "/models/unload", {"model": M0}), ("POST", "/router/reset_history", None)):
        resp = httpx.request(method, f"{proc.base_url}{path}", json=body, headers=bearer(CLIENT_KEY), timeout=10.0)
        assert resp.status_code == 403, path
        assert resp.json()["error"]["code"] == "insufficient_scope"
        assert "'cli'" in resp.json()["error"]["message"]


def test_the_key_name_is_recorded_in_history_loads_and_leases(keyed: Any) -> None:
    proc, _ = keyed
    admin, client = bearer(ADMIN_KEY), bearer(CLIENT_KEY)
    assert httpx.post(f"{proc.base_url}/models/load", json={"model": M1}, headers=admin,
                      timeout=60.0).status_code == 200
    rows = httpx.get(f"{proc.base_url}/router/loads", params={"model": M1}, headers=client, timeout=10.0).json()
    assert rows[0]["trigger"] == "explicit" and rows[0]["key_name"] == "adm"

    assert chat(proc.base_url, M1, client).status_code == 200
    rows = httpx.get(f"{proc.base_url}/router/history", params={"model": M1}, headers=client, timeout=10.0).json()
    assert rows and rows[0]["key_name"] == "cli"

    resp = httpx.post(f"{proc.base_url}/router/leases", headers=client, timeout=30.0,
                      json={"model": M1, "holder": "esa:job@test", "ttl_s": 30})
    assert resp.status_code == 200
    lease = resp.json()["lease"]
    assert lease["holder"] == "esa:job@test" and lease["key"] == "cli"
    listing = httpx.get(f"{proc.base_url}/router/leases", headers=client, timeout=10.0).json()
    entries = listing if isinstance(listing, list) else listing["leases"]
    assert any(e["key"] == "cli" and e["holder"] == "esa:job@test" for e in entries)
    httpx.delete(f"{proc.base_url}/router/leases/{lease['id']}", headers=client, timeout=10.0)


def test_a_reload_revokes_and_adds_keys(keyed: Any) -> None:
    proc, keys = keyed
    admin = bearer(ADMIN_KEY)
    original = keys.read_text()
    try:
        write_keys(keys, keys_text(("adm", "admin", ADMIN_KEY), ("later", "client", LATER_KEY)))
        assert httpx.post(f"{proc.base_url}/router/reload", headers=admin, timeout=30.0).status_code == 200
        assert httpx.get(f"{proc.base_url}/status", headers=bearer(CLIENT_KEY), timeout=10.0).status_code == 401
        assert httpx.get(f"{proc.base_url}/status", headers=bearer(LATER_KEY), timeout=10.0).status_code == 200

        # a keys file that fails to load is the loader's 400, and the keys in force stay
        os.chmod(keys, 0o644)
        resp = httpx.post(f"{proc.base_url}/router/reload", headers=admin, timeout=30.0)
        assert resp.status_code == 400 and "chmod 600" in resp.text
        assert httpx.get(f"{proc.base_url}/status", headers=bearer(LATER_KEY), timeout=10.0).status_code == 200
    finally:
        write_keys(keys, original)
        httpx.post(f"{proc.base_url}/router/reload", headers=admin, timeout=30.0)


CROSS_SITE = {"Sec-Fetch-Site": "cross-site"}


def test_a_cross_site_request_is_refused_whatever_its_key(keyed: Any) -> None:
    proc, _ = keyed
    for headers in ({**bearer(ADMIN_KEY), **CROSS_SITE},
                    {**bearer(ADMIN_KEY), "Origin": "https://evil.example"}):
        resp = httpx.post(f"{proc.base_url}/router/reload", headers=headers, timeout=10.0)
        assert resp.status_code == 403 and resp.json()["error"]["code"] == "cross_site_request"
    same = {**bearer(CLIENT_KEY), "Sec-Fetch-Site": "same-origin"}
    assert httpx.get(f"{proc.base_url}/status", headers=same, timeout=10.0).status_code == 200
    # the static pages stay open to a cross-site navigation (a link to the dashboard)
    assert httpx.get(f"{proc.base_url}/dash", headers=CROSS_SITE, timeout=10.0).status_code == 200


def test_a_cross_site_request_is_refused_without_a_keys_file(fake_router: Any) -> None:
    """A router on localhost with no keys answers any page the browser visits, unless it refuses cross-site"""
    for method, path in (("POST", "/router/stop"), ("POST", "/router/reload"), ("POST", "/v1/chat/completions")):
        resp = httpx.request(method, f"{fake_router.base_url}{path}", headers=CROSS_SITE, timeout=10.0)
        assert resp.status_code == 403, path
    assert httpx.get(f"{fake_router.base_url}/status", timeout=10.0).status_code == 200


def test_the_side_effect_routes_are_post_only(keyed: Any) -> None:
    proc, _ = keyed
    for path in ("/router/stop", "/router/start", "/router/restart", "/router/reset_history"):
        assert httpx.get(f"{proc.base_url}{path}", headers=bearer(ADMIN_KEY), timeout=10.0).status_code == 404, path
