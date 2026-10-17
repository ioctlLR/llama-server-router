"""
The router serves the engine endpoints it lists, and refuses the rest before anything loads

The catch-all used to forward any path to whichever engine was resident: an
unknown path still loaded its model before the engine's 404, a request naming
no model was answered by whatever model happened to be resident, and a
GET /props?model=X probe (Hermes for its active model, Zed for loaded ones)
swapped the GPU to X just to read its n_ctx.
"""

from pathlib import Path

import httpx
import pytest

from core.fake_boot import boot_router, fake_cfg

pytestmark = pytest.mark.contract


def _instances(proc) -> dict:
    return httpx.get(f"{proc.base_url}/router", timeout=10.0).json()["instances"]


def test_props_probe_reads_the_files_and_loads_nothing(tmp_path: Path) -> None:
    """/props?model=X answers X's window from its files, with another model resident or none"""
    proc = boot_router(tmp_path, fake_cfg())
    try:
        cold = httpx.get(f"{proc.base_url}/props", params={"model": "FakeModel1-p2"}, timeout=30.0)
        assert cold.status_code == 200, proc.tail_log()
        assert cold.json()["model_alias"] == "FakeModel1-p2" and cold.json()["is_sleeping"] is True
        assert cold.json()["default_generation_settings"]["n_ctx"] == 512
        assert _instances(proc) == {}

        chat = httpx.post(f"{proc.base_url}/v1/chat/completions",
                          json={"model": "FakeModel0-p2", "messages": [{"role": "user", "content": "ping"}]},
                          timeout=60.0)
        assert chat.status_code == 200, proc.tail_log()
        resident = httpx.get(f"{proc.base_url}/props", params={"model": "FakeModel0-p2"}, timeout=30.0).json()
        assert resident["is_sleeping"] is False
        other = httpx.get(f"{proc.base_url}/props", params={"model": "FakeModel1-p2"}, timeout=30.0)
        assert other.json()["is_sleeping"] is True
        assert set(_instances(proc).values()) == {"FakeModel0-p2"}, "the probe swapped nothing"
    finally:
        proc.stop()


def test_props_without_a_model_is_the_router_and_an_unknown_one_a_404(tmp_path: Path) -> None:
    """No ?model= gets llama-server's router answer with the configured ids; an unknown id OpenAI's 404"""
    proc = boot_router(tmp_path, fake_cfg())
    try:
        bare = httpx.get(f"{proc.base_url}/props", timeout=30.0)
        assert bare.status_code == 200, proc.tail_log()
        assert bare.json()["role"] == "router"
        assert bare.json()["models"] == ["FakeModel0-p2", "FakeModel1-p2"]
        unknown = httpx.get(f"{proc.base_url}/props", params={"model": "Nope"}, timeout=30.0)
        assert unknown.status_code == 404 and unknown.json()["error"]["code"] == "model_not_found"
        assert _instances(proc) == {}
    finally:
        proc.stop()


def test_unlisted_paths_and_missing_models_are_refused_before_any_load(tmp_path: Path) -> None:
    """An unknown URL is a 404, a listed one naming no model a 400; neither loads anything"""
    proc = boot_router(tmp_path, fake_cfg())
    try:
        body = {"model": "FakeModel0-p2", "messages": [{"role": "user", "content": "ping"}]}
        for method, path in (("POST", "/chat/completions"), ("POST", "/v1/tokenize"), ("POST", "/slots/0"),
                             ("POST", "/props"), ("GET", "/v1/chat/completions"), ("GET", "/metrics")):
            resp = httpx.request(method, f"{proc.base_url}{path}", json=body if method == "POST" else None,
                                 timeout=30.0)
            assert resp.status_code == 404, (method, path, resp.text)
            assert resp.json()["error"]["message"] == f"Invalid URL ({method} {path})"

        for payload in ({"messages": []}, [body], None):
            resp = httpx.post(f"{proc.base_url}/v1/chat/completions", json=payload, timeout=30.0)
            assert resp.status_code == 400, (payload, resp.text)
            assert resp.json()["error"]["code"] == "model_required"
        assert _instances(proc) == {}
    finally:
        proc.stop()


def test_health_is_the_routers(tmp_path: Path) -> None:
    """/health answers ok with nothing loaded, as llama-server's does"""
    proc = boot_router(tmp_path, fake_cfg())
    try:
        for path in ("/health", "/v1/health"):
            resp = httpx.get(f"{proc.base_url}{path}", timeout=10.0)
            assert resp.status_code == 200 and resp.json() == {"status": "ok"}, proc.tail_log()
        assert _instances(proc) == {}
    finally:
        proc.stop()
