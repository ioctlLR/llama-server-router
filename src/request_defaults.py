"""
Fills a model's configured defaults into a request that leaves them out

`[openai].reasoning_effort.default` is what /v1/models advertises; this makes it
what a request gets when it names no effort of its own, instead of the chat
template's default. The rule for "names one of its own" is Strata's for its
shared default (serve/server.py): any effort or thinking switch the client set
wins, `chat_template_kwargs.enable_thinking` included, so a request that turns
thinking off is never handed an effort level.

Only Chat Completions and Responses bodies are touched; anything else (an
Anthropic /v1/messages body, whose `thinking` is a budget, not a level) reaches
the engine as sent.
"""

from __future__ import annotations

from typing import Any

CHAT_PATHS = frozenset({"/v1/chat/completions", "/chat/completions"})
RESPONSES_PATHS = frozenset({"/v1/responses", "/responses"})


def default_effort(model_cfg: dict[str, Any] | None) -> str | None:
    """
    The model's configured default effort

    Args:
        model_cfg: The model's [openai] table, as models_dict() hands it

    Returns:
        The default level, or None when the model sets none
    """
    effort = (model_cfg or {}).get("reasoning_effort")
    default = effort.get("default") if isinstance(effort, dict) else None
    return default if isinstance(default, str) and default else None


def _names_thinking(body: dict[str, Any]) -> bool:
    """True when the body sets an effort or a thinking switch itself (Strata's rule)"""
    ctk = body.get("chat_template_kwargs")
    ctk = ctk if isinstance(ctk, dict) else {}
    return bool(body.get("reasoning_effort")) or bool(body.get("reasoning")) \
        or "enable_thinking" in ctk or "reasoning_effort" in ctk


def fill_reasoning_effort(path: str, body: Any, model_cfg: dict[str, Any] | None) -> dict[str, Any] | None:
    """
    The body with the model's default effort filled in, or None when nothing changes

    Args:
        path: The request path, without its query
        body: The parsed JSON body
        model_cfg: The model's [openai] table

    Returns:
        A new body when the default was filled in; None when the request names
        its own, the model has no default, or the path or body is not one this fills
    """
    effort = default_effort(model_cfg)
    if effort is None or not isinstance(body, dict):
        return None
    if path in CHAT_PATHS:
        if _names_thinking(body):
            return None
        return {**body, "reasoning_effort": effort}
    if path in RESPONSES_PATHS:
        reasoning = body.get("reasoning")
        if reasoning is None:
            return {**body, "reasoning": {"effort": effort}}
        if isinstance(reasoning, dict) and not reasoning.get("effort"):
            return {**body, "reasoning": {**reasoning, "effort": effort}}
        return None
    return None
