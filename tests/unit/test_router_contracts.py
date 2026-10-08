"""
Router-level contract tests: the real router over the fake llama-server, no GPU

These boot src/main.py as a subprocess (core.harness.RouterProcess) with
llama-server-executable pointed at the fake, and drive it exactly like a client:
the first request must trigger a model load and come back as a normal 200.
"""

import json

import httpx
import pytest

from core.harness import RouterProcess

pytestmark = pytest.mark.contract


def chat(base_url: str, model: str, **extra) -> httpx.Response:
    """
    Sends one chat completion through the router's public API

    Args:
        base_url (str)  : the router's API root
        model (str)     : model id to ask for
        **extra         : extra body keys (e.g. stream=True)

    Returns:
        httpx.Response: the router's answer (60s budget covers a cold load)
    """
    return httpx.post(
        f"{base_url}/v1/chat/completions",
        json={"model": model, "messages": [{"role": "user", "content": "ping"}],
              "max_tokens": 8, **extra},
        timeout=60.0,
    )


def test_chat_completions_loads_model_on_demand(fake_router: RouterProcess) -> None:
    """A request for an unloaded model loads it on the fake and returns 200"""
    resp = chat(fake_router.base_url, "FakeModel0-p2")
    assert resp.status_code == 200, fake_router.tail_log()
    body = resp.json()
    assert body["object"] == "chat.completion"
    assert body["model"] == "FakeModel0-p2"
    assert body["choices"][0]["message"]["content"] == "fake reply from FakeModel0-p2"
    assert body["usage"]["total_tokens"] == 16


def test_chat_completions_stream_passthrough(fake_router: RouterProcess) -> None:
    """Streaming requests get the replica's SSE chunks through the router intact"""
    with httpx.stream("POST", f"{fake_router.base_url}/v1/chat/completions",
                      json={"model": "FakeModel1-p2", "messages": [{"role": "user", "content": "ping"}],
                            "max_tokens": 8, "stream": True},
                      timeout=60.0) as resp:
        assert resp.status_code == 200, fake_router.tail_log()
        raw = "".join(resp.iter_text())

    lines = [line for line in raw.split("\n") if line.startswith("data: ")]
    assert lines[-1] == "data: [DONE]"
    chunks = [json.loads(line[6:]) for line in lines[:-1]]
    text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
    assert text == "fake reply from FakeModel1-p2"


def test_second_request_skips_the_swap(fake_router: RouterProcess) -> None:
    """The model loaded above stays resident: a repeat request is a plain 200"""
    resp = chat(fake_router.base_url, "FakeModel0-p2")
    assert resp.status_code == 200
    assert resp.json()["choices"][0]["message"]["content"] == "fake reply from FakeModel0-p2"