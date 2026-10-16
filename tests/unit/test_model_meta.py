"""
/v1/models from the files: the GGUF facts every row carries, loaded or not

The reader keeps general.file_type, tokenizer.ggml.model, the token count,
<arch>.context_length and the element count; model_meta turns them into
llama.cpp's meta keys and reads input modalities from the mmproj's own header;
api_addon builds one row per configured model from that, the preset facts and
the [openai] table, with no process asked.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from api_addon import build_models_report
from config import load_config
from core import tomlw
from core.gguf_files import write_mmproj, write_model
from footprint.gguf_meta import read_gguf_meta
from model_meta import MetaCache

pytestmark = pytest.mark.unit


def configure(tmp_path: Path, models: dict[str, dict[str, Any]]) -> Any:
    (tmp_path / "models").mkdir(exist_ok=True)
    for mid, body in models.items():
        tomlw.write(tmp_path / "models" / f"{mid}.toml", body)
    tomlw.write(tmp_path / "router.toml", {
        "router": {"llm_base_port": 30000},
        "engines": {"vk": {"type": "llama.cpp", "binary": "/bin/llama-server", "defaults": {"np": 2}},
                    "strata": {"type": "strata", "venv": "/opt/strata/.venv"}},
    })
    return load_config(str(tmp_path / "router.toml"))


def test_reader_keeps_the_model_level_facts(tmp_path: Path) -> None:
    """file_type, tokenizer model, token count, context length and element count reach the result"""
    m = read_gguf_meta(write_model(tmp_path / "m.gguf"))
    assert (m.file_type, m.tokenizer_model, m.n_tokens, m.context_length) == (17, "gpt2", 6, 262144)
    assert m.n_params == 4 * 8 + 8


def test_every_row_carries_rich_meta_and_mmproj_modalities(tmp_path: Path) -> None:
    """A llama.cpp model with an mmproj reads as image input; Strata's vision key does the same"""
    weights = write_model(tmp_path / "m.gguf")
    proj = write_mmproj(tmp_path / "mmproj.gguf", vision=True, audio=True)
    strata_json = tmp_path / "s.json"
    strata_json.write_text(json.dumps({"model_name": "S", "vision": True, "args": ["--native", str(weights)]}))
    cfg = configure(tmp_path, {
        "V": {"engine": "vk", "args": {"model": str(weights), "mmproj": str(proj), "c": 8192}},
        "T": {"engine": "vk", "args": {"model": str(weights), "c": 400000, "kv-unified": True,
                                       "kv-unified-per-slot": 200000, "n-predict": 4096},
              "openai": {"max_output_tokens": 1000}},
        "S": {"engine": "strata", "config": str(strata_json), "openai": {"context_length": 32768}},
    })
    cache = MetaCache()
    rows = {r["id"]: r for r in build_models_report(
        cfg.models, {mid: cache.read(m) for mid, m in cfg.models.items()}, 1700000000)["data"]}
    assert list(rows) == ["S", "T", "V"], "file-name order"

    v = rows["V"]
    assert v["meta"] == {"vocab_type": 2, "n_vocab": 6, "n_ctx_train": 262144, "n_embd": 5120,
                         "n_params": 40, "size": v["meta"]["size"], "ftype": "Q5_K - Medium",
                         "n_ctx": 4096}
    assert v["meta"]["size"] > 0
    assert v["architecture"] == {"modality": "text+image+audio->text",
                                 "input_modalities": ["text", "image", "audio"], "output_modalities": ["text"]}
    assert (v["context_length"], v["max_model_len"]) == (4096, 4096), "c / np, np from the engine defaults"
    assert (v["object"], v["created"], v["owned_by"]) == ("model", 1700000000, "llamacpp")

    t = rows["T"]
    assert t["context_length"] == 200000, "kv-unified-per-slot over c / np"
    assert t["max_output_tokens"] == 4096, "the preset's n-predict over [openai]"
    assert t["architecture"]["input_modalities"] == ["text"]

    s = rows["S"]
    assert s["owned_by"] == "strata" and s["meta"]["n_vocab"] == 6, "Strata's --native file is read too"
    assert s["context_length"] == 32768 and s["meta"]["n_ctx"] == 32768
    assert s["architecture"]["input_modalities"] == ["text", "image"]


def test_openai_table_overlays_the_file_facts(tmp_path: Path) -> None:
    """[openai] wins: its context_length over the preset's, its architecture keys over the derived ones"""
    weights = write_model(tmp_path / "m.gguf")
    cfg = configure(tmp_path, {"M": {"engine": "vk", "args": {"model": str(weights), "c": 8192},
                                     "openai": {"context_length": 2048,
                                                "architecture": {"tokenizer": "Qwen3"},
                                                "pricing": {"input": 0.4}}}})
    row = build_models_report(cfg.models, {"M": MetaCache().read(cfg.models["M"])}, 1)["data"][0]
    assert row["context_length"] == 2048 and row["meta"]["n_ctx"] == 2048
    assert row["architecture"]["tokenizer"] == "Qwen3" and row["architecture"]["input_modalities"] == ["text"]
    assert row["pricing"]["prompt"] == "0.0000004"


def test_unreadable_weights_leave_the_row_without_meta(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """A missing file is logged once; the row keeps its context and the four OpenAI fields"""
    cfg = configure(tmp_path, {"M": {"engine": "vk", "args": {"model": str(tmp_path / "absent.gguf"), "c": 1024}}})
    cache = MetaCache()
    for _ in range(2):
        row = build_models_report(cfg.models, {"M": cache.read(cfg.models["M"])}, 1)["data"][0]
    assert capsys.readouterr().out.count("no weights metadata") == 1
    assert row["meta"] == {"n_ctx": 512} and row["context_length"] == 512
    assert {"id", "object", "created", "owned_by"} <= set(row)


def test_cache_rereads_a_changed_file(tmp_path: Path) -> None:
    """The header is read once per file version: a rewritten file is read again"""
    weights = write_model(tmp_path / "m.gguf", n_tokens=6)
    cfg = configure(tmp_path, {"M": {"engine": "vk", "args": {"model": str(weights)}}})
    cache = MetaCache()
    assert cache.read(cfg.models["M"]).meta["n_vocab"] == 6
    write_model(weights, n_tokens=9)
    assert cache.read(cfg.models["M"]).meta["n_vocab"] == 9
