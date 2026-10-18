"""
P2.8-3: the keys file, the presented key, and what every route needs

The keys file holds names, scopes and SHA-256 digests; a file readable by group
or other, a malformed digest, a bad name or one key under two names is a
ConfigError. Every registered route is classified (open / client / admin), so a
new route cannot ship without a decision, and a request is classified the way
Starlette routes it.
"""

import hashlib
import os
from pathlib import Path

import pytest

import api
import auth
import config

pytestmark = pytest.mark.unit


def digest(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def write_keys(path: Path, text: str, mode: int = 0o600) -> Path:
    path.write_text(text)
    os.chmod(path, mode)
    return path


def entry(name: str, scope: str, key: str) -> str:
    return f'[keys."{name}"]\nscope = "{scope}"\nsha256 = "{digest(key)}"\n'


def test_lookup_by_the_presented_key(tmp_path: Path) -> None:
    keys = config.load_api_keys(str(write_keys(tmp_path / "k.toml", entry("esa", "client", "k1")
                                               + entry("ui", "admin", "k2"))))
    assert keys.lookup("k1") == ("esa", "client")
    assert keys.lookup("k2") == ("ui", "admin")
    assert keys.lookup("k3") is None
    assert keys.lookup(digest("k1")) is None, "the digest itself is not a key"


def test_an_empty_file_has_no_keys(tmp_path: Path) -> None:
    assert config.load_api_keys(str(write_keys(tmp_path / "k.toml", ""))).by_hash == {}


@pytest.mark.parametrize("mode", [0o640, 0o604, 0o660])
def test_a_file_others_can_read_is_refused(tmp_path: Path, mode: int) -> None:
    path = write_keys(tmp_path / "k.toml", entry("esa", "client", "k1"), mode)
    with pytest.raises(config.ConfigError, match="chmod 600"):
        config.load_api_keys(str(path))


@pytest.mark.parametrize("text, message", [
    ('[keys.esa]\nscope = "client"\nsha256 = "abc"\n', "64 lowercase hex"),
    ('[keys.esa]\nscope = "client"\nsha256 = "' + "A" * 64 + '"\n', "64 lowercase hex"),
    ('[keys.esa]\nscope = "root"\nsha256 = "' + "a" * 64 + '"\n', "keys.esa.scope"),
    ('[keys.esa]\nscope = "client"\nsha256 = "' + "a" * 64 + '"\nkey = "plaintext"\n', "unknown key"),
    ('[keys."has space"]\nscope = "client"\nsha256 = "' + "a" * 64 + '"\n', "may hold only"),
    ('[other]\n', "unknown key"),
])
def test_a_malformed_file_is_refused(tmp_path: Path, text: str, message: str) -> None:
    with pytest.raises(config.ConfigError, match=message):
        config.load_api_keys(str(write_keys(tmp_path / "k.toml", text)))


def test_one_key_under_two_names_is_refused(tmp_path: Path) -> None:
    path = write_keys(tmp_path / "k.toml", entry("esa", "client", "same") + entry("fleet", "admin", "same"))
    with pytest.raises(config.ConfigError, match="the same key as keys.esa"):
        config.load_api_keys(str(path))


def test_a_missing_file_is_a_config_error(tmp_path: Path) -> None:
    with pytest.raises(config.ConfigError, match="cannot be read"):
        config.load_api_keys(str(tmp_path / "absent.toml"))


def test_load_config_resolves_the_file_beside_router_toml(tmp_path: Path) -> None:
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "M.toml").write_text('engine = "llama"\n[args]\nmodel = "/m.gguf"\nnp = 1\n')
    router = tmp_path / "router.toml"
    base = 'llm_base_port = 30000\n'
    engines = '[engines.llama]\ntype = "llama.cpp"\nbinary = "/bin/true"\n'
    router.write_text(f"[router]\n{base}{engines}")
    assert config.load_config(str(router)).api_keys is None, "no api_keys_file: auth is off"
    write_keys(tmp_path / "keys.toml", entry("esa", "client", "k1"))
    router.write_text(f'[router]\n{base}api_keys_file = "keys.toml"\n{engines}')
    loaded = config.load_config(str(router))
    assert loaded.api_keys is not None and loaded.api_keys.lookup("k1") == ("esa", "client")


@pytest.mark.parametrize("headers, expected", [
    ([(b"authorization", b"Bearer k1")], "k1"),
    ([(b"authorization", b"bearer  k1 ")], "k1"),
    ([(b"x-api-key", b"k2")], "k2"),
    ([(b"x-api-key", b"k2"), (b"authorization", b"Bearer k1")], "k1"),
    ([(b"authorization", b"Basic dXNlcjpwYXNz")], None),
    ([(b"authorization", b"Bearer ")], None),
    ([], None),
])
def test_the_presented_key(headers: list[tuple[bytes, bytes]], expected: str | None) -> None:
    assert auth.presented_key(headers) == expected


def test_every_route_is_classified() -> None:
    registered = {route.path for route in api.app.router.routes}
    assert registered - set(api.ROUTE_AUTH) == set(), "a route with no auth decision"
    assert set(api.ROUTE_AUTH) - registered == set(), "a decision for a route that no longer exists"


def test_the_footprint_routes_are_client_scope() -> None:
    """P3-6: GET /router/footprint is registered and, like /status and /metrics, a client key reads it"""
    assert any(route.path == "/router/footprint" and "GET" in getattr(route, "methods", ())
               for route in api.app.router.routes), "GET /router/footprint is not registered"
    for path in ("/router/footprint", "/status", "/metrics"):
        assert api.ROUTE_AUTH[path] is auth.CLIENT, path
        assert api.route_auth(http_scope("GET", path)) == auth.CLIENT, path


def http_scope(method: str, path: str) -> dict:
    return {"type": "http", "method": method, "path": path, "root_path": "", "headers": [], "query_string": b""}


@pytest.mark.parametrize("method, path, need", [
    ("GET", "/health", auth.OPEN),
    ("GET", "/dash", auth.OPEN),
    ("GET", "/dash/assets/js/replicas.js", auth.OPEN),
    ("GET", "/webui/theme.css", auth.OPEN),
    ("GET", "/", auth.OPEN),
    ("POST", "/v1/chat/completions", auth.CLIENT),
    ("GET", "/v1/models/FakeModel0", auth.CLIENT),
    ("GET", "/status", auth.CLIENT),
    ("POST", "/router/leases", auth.CLIENT),
    ("DELETE", "/router/leases/abc", auth.CLIENT),
    ("POST", "/router/reload", auth.ADMIN),
    ("POST", "/models/load", auth.ADMIN),
    ("POST", "/models/unload", auth.ADMIN),
    ("POST", "/router/stop", auth.ADMIN),
    ("POST", "/router/reset_history", auth.ADMIN),
    # they were GETs before P2.8-3; a GET now falls to the catch-all's 404
    ("GET", "/router/stop", auth.CLIENT),
    # a known path with a method it does not take falls to the catch-all, as Starlette routes it
    ("GET", "/models/load", auth.CLIENT),
    ("POST", "/no/such/path", auth.CLIENT),
])
def test_a_request_is_classified_as_routed(method: str, path: str, need: str) -> None:
    assert api.route_auth(http_scope(method, path)) == need


@pytest.mark.parametrize("headers, refused", [
    ([], False),                                                       # curl, httpx, an SDK
    ([(b"sec-fetch-site", b"same-origin")], False),                    # the router's own pages
    ([(b"sec-fetch-site", b"none")], False),                           # typed or bookmarked
    ([(b"sec-fetch-site", b"cross-site")], True),
    ([(b"sec-fetch-site", b"same-site")], True),                       # another host on the same site
    ([(b"origin", b"https://router.lan"), (b"host", b"router.lan")], False),
    ([(b"origin", b"https://router.lan"), (b"host", b"router.lan:443")], False),
    ([(b"origin", b"http://127.0.0.1:11434"), (b"host", b"127.0.0.1:11434")], False),
    ([(b"origin", b"https://evil.example"), (b"host", b"router.lan")], True),
    ([(b"origin", b"http://127.0.0.1:8080"), (b"host", b"127.0.0.1:11434")], True),
    ([(b"origin", b"null"), (b"host", b"router.lan")], True),
    ([(b"origin", b"https://router.lan")], True),                      # no Host to compare with
    # Sec-Fetch-Site decides when both are sent
    ([(b"sec-fetch-site", b"same-origin"), (b"origin", b"https://x"), (b"host", b"y")], False),
])
def test_a_cross_site_browser_request_is_recognized(headers: list[tuple[bytes, bytes]], refused: bool) -> None:
    assert (auth.cross_site(headers) is not None) == refused
