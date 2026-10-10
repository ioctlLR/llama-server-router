"""
All three /v1/models source paths, over the fake llama-server: addon, filter, synthesize

One builder (api_addon.build_models_report) serves every path, and every row on
every path leaves with the four fields OpenAI's Model object requires.
"""

import json
import time
from pathlib import Path

import httpx
import pytest

from core.fake_boot import RouterProcess, boot_router, fake_cfg
from llama_server import CREATED

pytestmark = pytest.mark.contract


def get_models(proc: RouterProcess) -> dict[str, dict]:
    """
    Fetches the router's /v1/models listing as {id: row}

    Args:
        proc (RouterProcess): the running router

    Returns:
        dict[str, dict]: the rows keyed by model id
    """
    resp = httpx.get(f"{proc.base_url}/v1/models", timeout=30.0)
    assert resp.status_code == 200, proc.tail_log()
    body = resp.json()
    assert body["object"] == "list"
    return {row["id"]: row for row in body["data"]}


def get_models_with_upstream(proc: RouterProcess, timeout: float = 20.0) -> dict[str, dict]:
    """
    Polls /v1/models until the rows carry the upstream stamp (llama.cpp owned_by)

    The idle metadata supervisor boots asynchronously after the router's API
    is ready, so the first listing can be the synthesized fallback; the proxy
    rows land within a second or two.

    Args:
        proc (RouterProcess)   : the running router
        timeout (float)        : seconds to wait for upstream-stamped rows

    Returns:
        dict[str, dict]: the rows keyed by model id, proxy-backed
    """
    deadline = time.monotonic() + timeout
    while True:
        rows = get_models(proc)
        if any(r.get("owned_by") == "llama.cpp" for r in rows.values()):
            return rows
        if time.monotonic() > deadline:
            raise AssertionError(f"no upstream-stamped rows within {timeout}s: {rows}\n{proc.tail_log()}")
        time.sleep(0.25)


def assert_openai_fields(rows: list[dict]) -> None:
    """Every row carries the four required OpenAI Model fields, typed"""
    for row in rows:
        assert isinstance(row["id"], str) and row["id"], row
        assert row["object"] == "model", row
        assert isinstance(row["created"], int), row
        assert isinstance(row["owned_by"], str) and row["owned_by"], row


def test_addon_path_prices_and_stamps_every_row(tmp_path: Path) -> None:
    """models.json present: pricing lands, context_length is config-owned, fields complete"""
    def patch(config_path: Path, presets_path: Path) -> None:
        (config_path.parent / "models.json").write_text(json.dumps({
            "FakeModel0-p2": {"pricing": {"input": 0.4, "output": 0.8}, "context_length": 2048},
            "FakeModel1-p2": {},
        }))

    proc = boot_router(tmp_path, fake_cfg(), patch)
    try:
        rows = get_models_with_upstream(proc)
        assert set(rows) == {"FakeModel0-p2", "FakeModel1-p2"}
        assert_openai_fields(list(rows.values()))
        priced = rows["FakeModel0-p2"]
        assert priced["pricing"]["prompt"] == "0.0000004"
        assert priced["context_length"] == 2048
        # upstream meta survives the addon overlay (idle supervisor proxy is live)
        assert priced["meta"]["arch"] == "llama"
        # the discovery fields follow context_length, not llama.cpp's own n_ctx
        assert priced["max_model_len"] == 2048
        assert priced["meta"]["n_ctx"] == 2048
    finally:
        proc.stop()


def test_filter_path_stamps_configured_models_without_upstream_rows(tmp_path: Path) -> None:
    """No models.json: upstream rows pass through, a configured model with no
    upstream row still leaves with created and owned_by"""
    def patch(config_path: Path, presets_path: Path) -> None:
        cfg = json.loads(config_path.read_text())
        cfg["LLM"]["Ghost-p2"] = {"num_instance": 1, "gpus": [0]}
        config_path.write_text(json.dumps(cfg))

    proc = boot_router(tmp_path, fake_cfg(), patch)
    try:
        rows = get_models_with_upstream(proc)
        assert set(rows) == {"FakeModel0-p2", "FakeModel1-p2", "Ghost-p2"}
        assert_openai_fields(list(rows.values()))
        ghost = rows["Ghost-p2"]
        assert ghost["owned_by"] == "llama-router"
        assert ghost["object"] == "model"
        # no preset window, so nothing to mirror
        assert "max_model_len" not in ghost and "meta" not in ghost
        # rows the fake does serve keep llama.cpp's own stamp and meta
        served = rows["FakeModel0-p2"]
        assert served["created"] == CREATED
        assert served["owned_by"] == "llama.cpp"
        assert served["context_length"] == 512  # per_slot_ctx: 1024 // 2 slots
        # llama.cpp's meta.n_ctx is the whole 1024 across both slots; clients get one slot's
        assert served["max_model_len"] == 512
        assert served["meta"]["n_ctx"] == 512
        assert served["meta"]["n_ctx_train"] == 1024
    finally:
        proc.stop()


def test_synthesize_path_stamps_rows_with_no_supervisor(tmp_path: Path) -> None:
    """No live supervisor at all: rows are synthesized from config + presets,
    and still carry the four required fields"""
    dead = tmp_path / "dead-llama-server.sh"
    dead.write_text("#!/bin/sh\nexit 1\n")
    dead.chmod(0o755)
    cfg = fake_cfg(llama_server=str(dead), settings={"HEALTH_CHECK_TIMEOUT": 2.0})
    proc = boot_router(tmp_path, cfg)
    try:
        rows = get_models(proc)
        assert set(rows) == {"FakeModel0-p2", "FakeModel1-p2"}
        assert_openai_fields(list(rows.values()))
        for row in rows.values():
            assert row["owned_by"] == "llama-router"
            assert row["context_length"] == 512  # per_slot_ctx: 1024 // 2 slots
            assert row["meta"] == {"n_ctx_train": 512, "n_ctx": 512}
            assert row["max_model_len"] == 512
    finally:
        proc.stop()