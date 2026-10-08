"""
OpenAI-shape endpoints over the fake llama-server

GET /v1/models/{model} (the row, field-for-field with the listing; OpenAI-style
404 when unknown) and STRICT_OPENAI_MODELS, which projects the public listing
down to OpenAI's declared fields while /api/show keeps the full internal row.
"""

import json

import httpx
import pytest
from pydantic import ConfigDict

from core.fake_boot import RouterProcess, boot_router, fake_cfg
from openai_spec import OpenAIModel

pytestmark = pytest.mark.contract


class StrictModel(OpenAIModel):
    """The vendored Model object with extras rejected — the strict-mode oracle"""

    model_config = ConfigDict(extra="forbid")


@pytest.fixture(scope="module")
def strict_router(tmp_path_factory: pytest.TempPathFactory):
    """
    A router with STRICT_OPENAI_MODELS on and a priced models.json

    The pricing overlay guarantees the rows would carry non-OpenAI fields if
    the projection were not applied.

    Yields:
        The running RouterProcess; stopped at module teardown
    """
    def patch(config_path, presets_path) -> None:
        (config_path.parent / "models.json").write_text(json.dumps({
            "FakeModel0-p2": {"pricing": {"input": 0.4, "output": 0.8},
                              "context_length": 2048, "param_tags": ["7B"]},
            "FakeModel1-p2": {},
        }))

    work_dir = tmp_path_factory.mktemp("strict-router")
    proc = boot_router(work_dir, fake_cfg(settings={"STRICT_OPENAI_MODELS": True}), patch)
    try:
        yield proc
    finally:
        proc.stop()


def test_single_model_matches_the_listing(fake_router: RouterProcess) -> None:
    """GET /v1/models/{id} returns the listing's row, field for field"""
    with httpx.Client(base_url=fake_router.base_url, timeout=30.0) as client:
        listing = client.get("/v1/models").json()["data"]
        row = client.get("/v1/models/FakeModel0-p2").json()
    assert row == next(d for d in listing if d["id"] == "FakeModel0-p2")
    assert row["context_length"] == 512  # internal field visible when not strict


def test_single_model_404_is_openai_shaped(fake_router: RouterProcess) -> None:
    """An unknown id gets OpenAI's error body, not the catch-all's"""
    resp = httpx.get(f"{fake_router.base_url}/v1/models/nope-not-a-model", timeout=30.0)
    assert resp.status_code == 404
    assert resp.json() == {
        "error": {
            "message": "The model `nope-not-a-model` does not exist",
            "type": "invalid_request_error",
            "param": "model",
            "code": "model_not_found",
        }
    }


def test_strict_listing_rows_carry_only_openai_fields(strict_router: RouterProcess) -> None:
    """With the flag on, every row validates against the vendored Model with extras forbidden"""
    resp = httpx.get(f"{strict_router.base_url}/v1/models", timeout=30.0)
    assert resp.status_code == 200
    body = resp.json()
    assert body["object"] == "list"
    ids = set()
    for row in body["data"]:
        StrictModel.model_validate(row)  # raises on any non-OpenAI field
        ids.add(row["id"])
    assert ids == {"FakeModel0-p2", "FakeModel1-p2"}


def test_strict_single_model_is_projected_too(strict_router: RouterProcess) -> None:
    """The projection covers the single-model route, not just the listing"""
    resp = httpx.get(f"{strict_router.base_url}/v1/models/FakeModel0-p2", timeout=30.0)
    assert resp.status_code == 200
    StrictModel.model_validate(resp.json())


def test_strict_leaves_internal_consumers_intact(strict_router: RouterProcess) -> None:
    """/api/show reads the unprojected report: context length and pricing survive"""
    with httpx.Client(base_url=strict_router.base_url, timeout=30.0) as client:
        show = client.post("/api/show", json={"model": "FakeModel0-p2"})
        dashboard = client.get("/router/models")
    assert show.status_code == 200
    assert show.json()["model_info"]["llama.context_length"] == 2048  # models.json wins
    assert dashboard.status_code == 200
    rows = {d["id"]: d for d in dashboard.json()["data"]}
    assert rows["FakeModel0-p2"]["status"]["value"] == "unloaded"