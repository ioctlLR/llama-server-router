"""
/v1/models has one path: config and files, never a process

Every configured model gets a complete row whether or not anything is loaded:
llama.cpp's rich meta from its weights' GGUF header, input modalities from its
mmproj's header, the per-slot context from its preset (or [openai]), and the
four fields OpenAI's Model object requires. Loading a model changes nothing in
the listing, since no replica is asked.
"""

from pathlib import Path

import httpx
import pytest

from core import tomlw
from core.fake_boot import RouterProcess, boot_router, fake_cfg
from core.gguf_files import write_mmproj, write_model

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


def assert_openai_fields(rows: list[dict]) -> None:
    """Every row carries the four required OpenAI Model fields, typed"""
    for row in rows:
        assert isinstance(row["id"], str) and row["id"], row
        assert row["object"] == "model", row
        assert isinstance(row["created"], int), row
        assert isinstance(row["owned_by"], str) and row["owned_by"], row


def real_weights(tmp_path: Path):
    """A boot patch pointing FakeModel0 at a tiny GGUF with an mmproj, FakeModel1 at one without"""
    weights = write_model(tmp_path / "weights.gguf")
    mmproj = write_mmproj(tmp_path / "mmproj.gguf", vision=True)

    def patch(_router_path: Path, models_dir: Path) -> None:
        def point(d: dict, with_mmproj: bool) -> None:
            d["args"]["model"] = str(weights)
            if with_mmproj:
                d["args"]["mmproj"] = str(mmproj)
        tomlw.edit(models_dir / "FakeModel0-p2.toml", lambda d: point(d, True))
        tomlw.edit(models_dir / "FakeModel1-p2.toml", lambda d: point(d, False))
    return patch


def test_rich_meta_for_every_row_with_nothing_loaded(tmp_path: Path) -> None:
    """Nothing loaded, no process running: every row still has llama.cpp's meta and its modalities"""
    proc = boot_router(tmp_path, fake_cfg(), real_weights(tmp_path))
    try:
        assert httpx.get(f"{proc.base_url}/router", timeout=10.0).json()["ports"] == []
        rows = get_models(proc)
        assert set(rows) == {"FakeModel0-p2", "FakeModel1-p2"}
        assert_openai_fields(list(rows.values()))
        for row in rows.values():
            meta = row["meta"]
            assert (meta["vocab_type"], meta["n_vocab"], meta["n_ctx_train"], meta["n_embd"], meta["n_params"],
                    meta["ftype"]) == (2, 6, 262144, 5120, 40, "Q5_K - Medium"), meta
            assert meta["size"] > 0
            assert row["context_length"] == 512  # per_slot_ctx: 1024 // 2 slots
            assert row["max_model_len"] == 512 and meta["n_ctx"] == 512
            assert row["owned_by"] == "llamacpp"
        assert rows["FakeModel0-p2"]["architecture"]["input_modalities"] == ["text", "image"]
        assert rows["FakeModel1-p2"]["architecture"]["input_modalities"] == ["text"]
        assert httpx.get(f"{proc.base_url}/router", timeout=10.0).json()["ports"] == [], "the listing spawned nothing"
    finally:
        proc.stop()


def test_listing_is_the_same_loaded_or_not(tmp_path: Path) -> None:
    """No replica is proxied: loading a model leaves its row exactly as it was"""
    proc = boot_router(tmp_path, fake_cfg(), real_weights(tmp_path))
    try:
        before = get_models(proc)
        r = httpx.post(f"{proc.base_url}/models/load", json={"model": "FakeModel0-p2"}, timeout=30.0)
        assert r.status_code == 200, proc.tail_log()
        assert get_models(proc) == before
    finally:
        proc.stop()


def test_openai_table_prices_but_the_preset_owns_context(tmp_path: Path) -> None:
    """[openai] lands its pricing as decimal strings; its context_length loses to the preset's, with a warning"""
    def patch(_router_path: Path, models_dir: Path) -> None:
        tomlw.edit(models_dir / "FakeModel0-p2.toml", lambda d: d.__setitem__(
            "openai", {"pricing": {"input": 0.4, "output": 0.8}, "context_length": 2048}))

    proc = boot_router(tmp_path, fake_cfg(), patch)
    try:
        rows = get_models(proc)
        assert_openai_fields(list(rows.values()))
        priced = rows["FakeModel0-p2"]
        assert priced["pricing"]["prompt"] == "0.0000004"
        assert priced["context_length"] == 512, "the preset's c / np, not [openai]"
        assert priced["max_model_len"] == 512 and priced["meta"]["n_ctx"] == 512
        assert "FakeModel0-p2.toml: [openai].context_length = 2048" in proc.tail_log(200)
    finally:
        proc.stop()


def test_model_with_no_preset_or_weights_still_gets_a_complete_row(tmp_path: Path) -> None:
    """A model with no weights file and no ctx-size leaves with created and owned_by"""
    def patch(_router_path: Path, models_dir: Path) -> None:
        tomlw.write(models_dir / "Ghost-p2.toml", {"engine": "llama", "gpus": [0], "args": {"np": 1}})

    proc = boot_router(tmp_path, fake_cfg(), patch)
    try:
        rows = get_models(proc)
        assert set(rows) == {"FakeModel0-p2", "FakeModel1-p2", "Ghost-p2"}
        assert_openai_fields(list(rows.values()))
        ghost = rows["Ghost-p2"]
        assert ghost["owned_by"] == "llamacpp" and ghost["object"] == "model"
        # no preset window and no readable weights: nothing to mirror, no meta
        assert "max_model_len" not in ghost and "meta" not in ghost and "context_length" not in ghost
    finally:
        proc.stop()
