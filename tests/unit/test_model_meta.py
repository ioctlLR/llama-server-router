"""
/v1/models from the files: the GGUF facts every row carries, loaded or not

The reader keeps general.file_type, tokenizer.ggml.model and .pre, the token
count, <arch>.context_length and the element count; model_meta turns them into
llama.cpp's meta keys and the tokenizer, and reads input modalities from the
mmproj's own header; api_addon builds one row per configured model from that,
the preset facts and the [openai] table, with no process asked. What is derived
wins; [openai] fills the rest.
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
    assert (m.file_type, m.tokenizer_model, m.tokenizer_pre, m.n_tokens, m.context_length) == (
        17, "gpt2", "qwen35", 6, 262144)
    assert m.n_params == 4 * 8 + 8


def test_every_row_carries_rich_meta_and_mmproj_modalities(tmp_path: Path) -> None:
    """A llama.cpp model with an mmproj reads as image input; Strata's vision key does the same"""
    weights = write_model(tmp_path / "m.gguf")
    proj = write_mmproj(tmp_path / "mmproj.gguf", vision=True, audio=True)
    strata_json = tmp_path / "s.json"
    strata_json.write_text(json.dumps({"model_name": "S", "vision": True,
                                       "args": ["--native", str(weights), "--max-context", "32768"]}))
    cfg = configure(tmp_path, {
        "V": {"engine": "vk", "args": {"model": str(weights), "mmproj": str(proj), "c": 8192}},
        "T": {"engine": "vk", "args": {"model": str(weights), "c": 400000, "kv-unified": True,
                                       "kv-unified-per-slot": 200000, "n-predict": 4096},
              "openai": {"max_output_tokens": 1000}},
        "S": {"engine": "strata", "config": str(strata_json)},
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
    assert v["architecture"] == {"modality": "text+image+audio->text", "input_modalities": ["text", "image", "audio"],
                                 "output_modalities": ["text"], "tokenizer": "qwen35"}
    assert (v["context_length"], v["max_model_len"]) == (4096, 4096), "c / np, np from the engine defaults"
    assert (v["object"], v["created"], v["owned_by"]) == ("model", 1700000000, "llamacpp")

    t = rows["T"]
    assert t["context_length"] == 200000, "kv-unified-per-slot over c / np"
    assert t["max_output_tokens"] == 4096, "the preset's n-predict over [openai]"
    assert t["architecture"]["input_modalities"] == ["text"]

    s = rows["S"]
    assert s["owned_by"] == "strata" and s["meta"]["n_vocab"] == 6, "Strata's --native file is read too"
    assert s["context_length"] == 32768 and s["meta"]["n_ctx"] == 32768, "Strata's --max-context"
    assert s["architecture"]["input_modalities"] == ["text", "image"]


def test_derived_fields_win_over_the_openai_table(tmp_path: Path) -> None:
    """The preset's context and the headers' modalities stand over [openai]; its tokenizer and pricing land"""
    weights = write_model(tmp_path / "m.gguf")
    cfg = configure(tmp_path, {"M": {"engine": "vk", "args": {"model": str(weights), "c": 8192},
                                     "openai": {"context_length": 2048,
                                                "architecture": {"tokenizer": "Qwen3", "input_modalities": ["text", "image"]},
                                                "pricing": {"input": 0.4}}}})
    row = build_models_report(cfg.models, {"M": MetaCache().read(cfg.models["M"])}, 1)["data"][0]
    assert row["context_length"] == 4096 and row["meta"]["n_ctx"] == 4096
    assert row["architecture"]["tokenizer"] == "Qwen3", "tokenizer stays an override"
    assert row["architecture"]["input_modalities"] == ["text"]
    assert row["pricing"]["prompt"] == "0.0000004"
    warned = cfg.warnings
    assert len(warned) == 2 and "[openai].context_length = 2048 is ignored" in warned[0]
    assert "[openai].architecture.input_modalities" in warned[1]


def test_window_is_capped_at_the_training_context(tmp_path: Path) -> None:
    """c / np above n_ctx_train reports n_ctx_train; rope-scaling = yarn lifts the cap; c unset is n_ctx_train / np"""
    weights = write_model(tmp_path / "m.gguf", n_ctx_train=32768)
    strata_json = tmp_path / "s.json"
    strata_json.write_text(json.dumps({"model_name": "S", "args": ["--native", str(weights), "--max-context", "65536"]}))
    cfg = configure(tmp_path, {
        "Big": {"engine": "vk", "args": {"model": str(weights), "c": 200000}},
        "Yarn": {"engine": "vk", "args": {"model": str(weights), "c": 200000, "rope-scaling": "yarn"}},
        "Unset": {"engine": "vk", "args": {"model": str(weights)}},
        "S": {"engine": "strata", "config": str(strata_json)},
    })
    cache = MetaCache()
    rows = {r["id"]: r for r in build_models_report(
        cfg.models, {mid: cache.read(m) for mid, m in cfg.models.items()}, 1)["data"]}
    assert rows["Big"]["context_length"] == 32768
    assert rows["Yarn"]["context_length"] == 100000
    assert rows["Unset"]["context_length"] == 16384
    assert rows["S"]["context_length"] == 32768


def test_openai_context_fills_in_when_nothing_is_derived(tmp_path: Path) -> None:
    """No c and an unreadable weights file: [openai].context_length is the row's"""
    cfg = configure(tmp_path, {"M": {"engine": "vk", "args": {"model": str(tmp_path / "absent.gguf")},
                                     "openai": {"context_length": 2048}}})
    row = build_models_report(cfg.models, {"M": MetaCache().read(cfg.models["M"])}, 1)["data"][0]
    assert row["context_length"] == 2048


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


QWEN_LIKE = (
    "{%- if tools %}<tools>{% for t in tools %}{{ t.function.name }}{% endfor %}</tools>{% endif %}"
    "{%- for m in messages %}<|{{ m.role }}|>{{ m.content }}"
    "{% for c in m.tool_calls or [] %}<tool_call>{{ c.function.name }}</tool_call>{% endfor %}\n{% endfor %}"
    "{%- if add_generation_prompt %}<|assistant|>"
    "{% if enable_thinking is defined and enable_thinking is false %}<think></think>{% endif %}{% endif %}")
PLAIN = "{% for m in messages %}{{ m.content }}{% endfor %}"
LLAMA_BASE = ["max_tokens", "stop", "temperature", "top_p", "top_k", "min_p", "frequency_penalty",
              "presence_penalty", "seed", "logit_bias", "logprobs", "top_logprobs", "response_format"]


def test_supported_parameters_come_from_the_engine_and_the_template(tmp_path: Path) -> None:
    """
    The engine's request keys, plus tools and reasoning when the template renders them

    [openai].parameters is ignored (and warned about) once a template was
    rendered; it stands only for a template the router cannot render (a
    builtin chat-template). jinja off leaves the engine's keys alone. A
    chat-template-file replaces the header's; Strata's pack template is its
    tokenizer directory's chat_template.jinja.
    """
    qwen = write_model(tmp_path / "qwen.gguf", chat_template=QWEN_LIKE)
    plain = write_model(tmp_path / "plain.gguf", chat_template=PLAIN)
    (tmp_path / "tmpl.jinja").write_text(QWEN_LIKE)
    (tmp_path / "pack").mkdir()
    (tmp_path / "pack" / "chat_template.jinja").write_text(QWEN_LIKE)
    strata_json = tmp_path / "s.json"
    strata_json.write_text(json.dumps({"model_name": "S", "tokenizer": str(tmp_path / "pack"),
                                       "args": ["--native", str(plain)]}))
    cfg = configure(tmp_path, {
        "Q": {"engine": "vk", "args": {"model": str(qwen)}, "openai": {"parameters": ["stop"]}},
        "P": {"engine": "vk", "args": {"model": str(plain)}},
        "F": {"engine": "vk", "args": {"model": str(plain), "chat-template-file": str(tmp_path / "tmpl.jinja")}},
        "N": {"engine": "vk", "args": {"model": str(qwen), "no-jinja": True}},
        "B": {"engine": "vk", "args": {"model": str(qwen), "chat-template": "chatml"},
              "openai": {"parameters": ["stop", "tools"]}},
        "S": {"engine": "strata", "config": str(strata_json)},
    })
    cache = MetaCache()
    rows = {r["id"]: r["supported_parameters"] for r in build_models_report(
        cfg.models, {mid: cache.read(m) for mid, m in cfg.models.items()}, 1)["data"]}
    full = [*LLAMA_BASE, "tools", "tool_choice", "reasoning", "reasoning_effort"]
    assert rows["Q"] == full, "derived over [openai].parameters"
    assert rows["P"] == LLAMA_BASE
    assert rows["F"] == full, "chat-template-file over the header's template"
    assert rows["N"] == LLAMA_BASE, "no jinja, no template features"
    assert rows["B"] == ["stop", "tools"], "a builtin template: [openai] stands"
    assert "repetition_penalty" in rows["S"] and "logprobs" not in rows["S"] and "tools" in rows["S"]
    assert any("Q.toml: [openai].parameters is ignored" in line for line in cfg.warnings)
    assert not any("B.toml" in line for line in cfg.warnings), "B's list is in use, not ignored"


def test_api_show_capabilities_follow_the_row(tmp_path: Path) -> None:
    """/api/show's tools and thinking come from the row's supported_parameters, vision from its modalities"""
    from ollama_compat import show_report

    qwen = write_model(tmp_path / "qwen.gguf", chat_template=QWEN_LIKE)
    plain = write_model(tmp_path / "plain.gguf", chat_template=PLAIN)
    cfg = configure(tmp_path, {"Q": {"engine": "vk", "args": {"model": str(qwen)}},
                               "P": {"engine": "vk", "args": {"model": str(plain)}}})
    cache = MetaCache()
    rows = {r["id"]: r for r in build_models_report(
        cfg.models, {mid: cache.read(m) for mid, m in cfg.models.items()}, 1)["data"]}
    assert show_report("Q", cfg.models_dict(), rows["Q"])["capabilities"] == ["completion", "tools", "thinking"]
    assert show_report("P", cfg.models_dict(), rows["P"])["capabilities"] == ["completion"]


def test_props_come_from_the_files_like_the_row(tmp_path: Path) -> None:
    """
    GET /props?model=X is built from X's files, loaded or not: the row's window, its modalities, the template source

    total_slots is one replica's np (absent when llama-server picks it), is_sleeping
    says whether a replica holds the model, and a chat-template-file's source
    stands over the header's.
    """
    from api_addon import props_report
    weights = write_model(tmp_path / "m.gguf", chat_template=PLAIN)
    proj = write_mmproj(tmp_path / "mmproj.gguf", vision=True, audio=False)
    (tmp_path / "tmpl.jinja").write_text(QWEN_LIKE)
    strata_json = tmp_path / "s.json"
    strata_json.write_text(json.dumps({"model_name": "S", "vision": True, "parallel": 4,
                                       "args": ["--native", str(weights), "--max-context", "32768"]}))
    cfg = configure(tmp_path, {
        "V": {"engine": "vk", "args": {"model": str(weights), "mmproj": str(proj), "c": 8192, "n-predict": 512}},
        "F": {"engine": "vk", "args": {"model": str(weights), "np": -1, "kv-unified-per-slot": 2048,
                                       "chat-template-file": str(tmp_path / "tmpl.jinja")}},
        "S": {"engine": "strata", "config": str(strata_json)},
    })
    cache = MetaCache()
    v = props_report(cfg.models["V"], cache.read(cfg.models["V"]), loaded=False)
    assert v["default_generation_settings"] == {"n_ctx": 4096, "params": {"n_predict": 512}}, "c / np, like the row"
    assert (v["model_alias"], v["model_path"], v["total_slots"]) == ("V", weights.name, 2), "the name, never the path"
    assert v["modalities"] == {"vision": True, "video": False, "audio": False}
    assert v["chat_template"] == PLAIN and v["is_sleeping"] is True
    assert v["model_ftype"] == "Q5_K - Medium"

    f = props_report(cfg.models["F"], cache.read(cfg.models["F"]), loaded=True)
    assert f["chat_template"] == QWEN_LIKE, "the template the engine renders"
    assert f["default_generation_settings"]["n_ctx"] == 2048, "kv-unified-per-slot"
    assert "total_slots" not in f, "np -1: llama-server picks the count"
    assert f["is_sleeping"] is False

    s = props_report(cfg.models["S"], cache.read(cfg.models["S"]), loaded=False)
    assert s["default_generation_settings"]["n_ctx"] == 32768 and s["total_slots"] == 4
    assert s["modalities"]["vision"] is True and s["model_path"] == weights.name
