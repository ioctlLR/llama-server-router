"""
Drives every fake llama-server endpoint with httpx, pinning the shapes the router reads

If one of these shapes drifts, the router-level contract tests downstream are
lying, so this file is the base of the pyramid.
"""

import json

import httpx
import pytest

from llama_server import CREATED

pytestmark = [pytest.mark.unit, pytest.mark.contract]


def test_health(fake_server: str) -> None:
    """The router's readiness probe gets its 200 with {"status": "ok"}"""
    resp = httpx.get(f"{fake_server}/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_models_load_lifecycle(fake_server: str) -> None:
    """Models start not loaded; /models/load flips the status the router polls for"""
    rows = httpx.get(f"{fake_server}/models").json()["data"]
    assert {row["id"] for row in rows} == {"FakeModel0", "FakeModel1"}
    assert all(row["status"]["value"] == "not loaded" for row in rows)

    assert httpx.post(f"{fake_server}/models/load", json={"model": "FakeModel0"}).status_code == 200
    row = next(r for r in httpx.get(f"{fake_server}/models").json()["data"] if r["id"] == "FakeModel0")
    assert row["status"] == {"value": "loaded", "exit_code": None, "failed": False}

    httpx.post(f"{fake_server}/models/unload", json={"model": "FakeModel0"})
    row = next(r for r in httpx.get(f"{fake_server}/models").json()["data"] if r["id"] == "FakeModel0")
    assert row["status"]["value"] == "not loaded"

    assert httpx.post(f"{fake_server}/models/load", json={"model": "Nope"}).status_code == 404


def test_v1_models_rows_carry_llama_meta(fake_server: str) -> None:
    """Every /v1/models row has the OpenAI fields plus the meta the router overlays"""
    body = httpx.get(f"{fake_server}/v1/models").json()
    assert body["object"] == "list"
    ids = {row["id"] for row in body["data"]}
    assert ids == {"FakeModel0", "FakeModel1"}
    for row in body["data"]:
        assert row["object"] == "model"
        assert row["created"] == CREATED
        assert row["owned_by"] == "llama.cpp"
        assert row["meta"]["arch"] == "llama"
        assert row["meta"]["n_ctx"] in (1024, 2048)


def test_chat_completion_needs_load_and_reports_usage(fake_server: str) -> None:
    """Chat is 400 until loaded, then a full completion with usage and timings"""
    not_loaded = httpx.post(f"{fake_server}/v1/chat/completions",
                            json={"model": "FakeModel0", "messages": [{"role": "user", "content": "hi"}]})
    assert not_loaded.status_code == 400

    httpx.post(f"{fake_server}/models/load", json={"model": "FakeModel0"})
    resp = httpx.post(f"{fake_server}/v1/chat/completions",
                      json={"model": "FakeModel0", "messages": [{"role": "user", "content": "hi"}]})
    assert resp.status_code == 200
    body = resp.json()
    assert body["object"] == "chat.completion"
    assert body["model"] == "FakeModel0"
    assert body["choices"][0]["message"]["content"] == "fake reply from FakeModel0"
    assert body["usage"]["total_tokens"] == 16
    # _token_counts reads timings.prompt_n / predicted_n / cache_n (and prompt_ms / predicted_ms) for the history DB
    assert (body["timings"]["prompt_n"], body["timings"]["predicted_n"], body["timings"]["cache_n"]) == (11, 5, 0)


def test_chat_completion_streams_sse(fake_server: str) -> None:
    """Streaming yields data: chunks, a final chunk with usage, then [DONE]"""
    httpx.post(f"{fake_server}/models/load", json={"model": "FakeModel1"})
    with httpx.stream("POST", f"{fake_server}/v1/chat/completions",
                      json={"model": "FakeModel1", "messages": [], "stream": True}) as resp:
        assert resp.status_code == 200
        lines = [line for line in "".join(resp.iter_text()).split("\n") if line.startswith("data: ")]

    assert lines[-1] == "data: [DONE]"
    chunks = [json.loads(line[6:]) for line in lines[:-1]]
    assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
    assert chunks[-1]["usage"]["completion_tokens"] == 5
    text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
    assert text == "fake reply from FakeModel1"


def test_props_and_metrics(fake_server: str) -> None:
    """/props, /metrics and /slots answer with llama.cpp's shapes; the last two want a loaded ?model=, as in router mode"""
    props = httpx.get(f"{fake_server}/props").json()
    assert props["capabilities"]["model"] is True
    assert props["n_ctx"] in (1024, 2048)

    assert httpx.get(f"{fake_server}/metrics").status_code == 400
    httpx.post(f"{fake_server}/models/unload", json={"model": "FakeModel1"})
    assert httpx.get(f"{fake_server}/slots", params={"model": "FakeModel1"}).status_code == 400
    httpx.post(f"{fake_server}/models/load", json={"model": "FakeModel1"})
    httpx.post(f"{fake_server}/v1/chat/completions", json={"model": "FakeModel1", "messages": []})
    metrics = httpx.get(f"{fake_server}/metrics", params={"model": "FakeModel1"})
    assert metrics.status_code == 200
    assert "# TYPE llamacpp:tokens_predicted_total counter" in metrics.text
    assert "llamacpp:requests_processing 0" in metrics.text
    slots = httpx.get(f"{fake_server}/slots", params={"model": "FakeModel1"}).json()
    assert slots[0]["is_processing"] is False and slots[0]["next_token"][0]["n_decoded"] == 5
