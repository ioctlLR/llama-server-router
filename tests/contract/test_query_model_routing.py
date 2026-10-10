"""
A bodiless request that names its model in the query reaches that model's replica

Clients probe llama.cpp's GET /props?model=X for a model's runtime n_ctx (Hermes
for its active model, Zed for loaded ones). Before the router read the query,
the probe went to whichever replica was resident, and that llama-server, with
autoload on, loaded X itself: a second model on the resident's GPUs that the
router never accounted for.
"""

from pathlib import Path

import httpx
import pytest

from core.fake_boot import boot_router, fake_cfg

pytestmark = pytest.mark.contract


def test_props_probe_for_another_model_goes_through_the_scheduler(tmp_path: Path) -> None:
    """/props?model=X with another model resident swaps to X the router's way"""
    proc = boot_router(tmp_path, fake_cfg())
    try:
        chat = httpx.post(f"{proc.base_url}/v1/chat/completions",
                          json={"model": "FakeModel0-p2", "messages": [{"role": "user", "content": "ping"}]},
                          timeout=60.0)
        assert chat.status_code == 200, proc.tail_log()

        resp = httpx.get(f"{proc.base_url}/props", params={"model": "FakeModel1-p2"}, timeout=60.0)
        assert resp.status_code == 200, proc.tail_log()
        assert resp.json()["model_alias"] == "FakeModel1-p2"
        assert resp.json()["default_generation_settings"]["n_ctx"] == 1024

        instances = httpx.get(f"{proc.base_url}/router", timeout=10.0).json()["instances"]
        assert set(instances.values()) == {"FakeModel1-p2"}, instances
    finally:
        proc.stop()


def test_props_probe_for_an_unknown_model_is_a_404(tmp_path: Path) -> None:
    """An unconfigured model in the query gets the same 404 as one in a body"""
    proc = boot_router(tmp_path, fake_cfg())
    try:
        resp = httpx.get(f"{proc.base_url}/props", params={"model": "Nope"}, timeout=30.0)
        assert resp.status_code == 404, proc.tail_log()
        assert resp.json()["error"]["code"] == "model_not_found"
    finally:
        proc.stop()
