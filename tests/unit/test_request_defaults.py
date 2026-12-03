"""
The model's default reasoning effort is filled into a request that names none

`request_defaults.fill_reasoning_effort` returns the body to forward, or None
when the request goes as sent: it names an effort or a thinking switch of its
own (Strata's rule), the model has no default, or the path or body is not a
Chat Completions or Responses one.
"""

from __future__ import annotations

import pytest

from request_defaults import default_effort, fill_reasoning_effort

pytestmark = pytest.mark.unit

CFG = {"reasoning_effort": {"options": ["low", "medium", "xhigh"], "default": "xhigh"}}
MSG = [{"role": "user", "content": "hi"}]


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/chat/completions"])
def test_chat_without_an_effort_gets_the_default(path: str) -> None:
    body = {"model": "m", "messages": MSG}
    assert fill_reasoning_effort(path, body, CFG) == {"model": "m", "messages": MSG, "reasoning_effort": "xhigh"}
    assert "reasoning_effort" not in body, "the caller's body was mutated"


@pytest.mark.parametrize("own", [
    {"reasoning_effort": "low"},
    {"reasoning_effort": "none"},
    {"reasoning": {"effort": "low"}},
    {"chat_template_kwargs": {"enable_thinking": False}},
    {"chat_template_kwargs": {"reasoning_effort": "medium"}},
])
def test_chat_that_names_its_own_effort_or_switch_goes_as_sent(own: dict) -> None:
    assert fill_reasoning_effort("/v1/chat/completions", {"model": "m", "messages": MSG, **own}, CFG) is None


@pytest.mark.parametrize("empty", [{"reasoning_effort": None}, {"reasoning_effort": ""},
                                   {"chat_template_kwargs": {"other": 1}}])
def test_chat_with_an_empty_effort_or_unrelated_kwargs_gets_the_default(empty: dict) -> None:
    out = fill_reasoning_effort("/v1/chat/completions", {"model": "m", **empty}, CFG)
    assert out is not None and out["reasoning_effort"] == "xhigh"


@pytest.mark.parametrize("path", ["/v1/responses", "/responses"])
def test_responses_without_reasoning_gets_the_default_effort(path: str) -> None:
    assert fill_reasoning_effort(path, {"model": "m", "input": "hi"}, CFG)["reasoning"] == {"effort": "xhigh"}


def test_responses_keeps_its_reasoning_options_and_adds_the_effort() -> None:
    out = fill_reasoning_effort("/v1/responses", {"model": "m", "reasoning": {"summary": "auto"}}, CFG)
    assert out["reasoning"] == {"summary": "auto", "effort": "xhigh"}


def test_responses_with_its_own_effort_goes_as_sent() -> None:
    assert fill_reasoning_effort("/v1/responses", {"model": "m", "reasoning": {"effort": "low"}}, CFG) is None


@pytest.mark.parametrize("path", ["/v1/messages", "/v1/completions", "/props", "/v1/embeddings"])
def test_other_paths_go_as_sent(path: str) -> None:
    assert fill_reasoning_effort(path, {"model": "m"}, CFG) is None


@pytest.mark.parametrize("cfg", [None, {}, {"reasoning_effort": {"options": ["low"]}},
                                 {"reasoning_effort": {"options": ["low"], "default": None}}])
def test_a_model_with_no_default_fills_nothing(cfg: dict | None) -> None:
    assert default_effort(cfg) is None
    assert fill_reasoning_effort("/v1/chat/completions", {"model": "m"}, cfg) is None


@pytest.mark.parametrize("body", [None, [], "text", 3])
def test_a_body_that_is_not_an_object_goes_as_sent(body: object) -> None:
    assert fill_reasoning_effort("/v1/chat/completions", body, CFG) is None
