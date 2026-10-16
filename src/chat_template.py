"""
What a model's chat template can carry, found by rendering it, for /v1/models

The engines decide a request's tools and reasoning by the chat template, so the
report asks the template too: it is rendered the way Hugging Face and Strata
render it (a sandboxed Jinja environment, trim_blocks, lstrip_blocks,
loopcontrols, tojson, raise_exception) with probe messages, and each capability
is read off the output, the way llama.cpp's common/jinja/caps.cpp and Strata's
serve/frontend.py probe theirs:

- tools: a tool definition's name reaches the prompt (OpenAI's
  {"type": "function", "function": {...}} shape, as llama.cpp passes it);
- tool_calls: an assistant message's tool call reaches the prompt (arguments as
  an object, then as a JSON string, as llama.cpp tries them);
- thinking_toggle: the generation prompt differs between enable_thinking true
  and false (Qwen's switch, which llama.cpp drives from reasoning_effort "none");
- reasoning_effort: the generation prompt differs between at least two
  reasoning_effort levels (gpt-oss reads it; a template may refuse the levels
  it does not know, so every standard one is tried);
- thinking: either of those, or a <think> block opened by the generation prompt
  (a model that always reasons).

These are what the template can render, not a promise the model follows. A
probe the template rejects (raise_exception, a missing key) turns that feature
off; a template that does not compile gives no caps at all, and the report then
falls back to the model's [openai].parameters.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import jinja2
from jinja2.sandbox import ImmutableSandboxedEnvironment


@dataclass(frozen=True)
class TemplateCaps:
    """The five things /v1/models reads from a chat template."""
    tools: bool = False
    tool_calls: bool = False
    thinking: bool = False
    thinking_toggle: bool = False
    reasoning_effort: bool = False


_USER = {"role": "user", "content": "router_probe_user"}
_EFFORTS = ("minimal", "low", "medium", "high", "xhigh", "max")
_TOOLS = [{"type": "function", "function": {
    "name": "router_probe_tool", "description": "router_probe_description",
    "parameters": {"type": "object", "properties": {"arg": {"type": "string", "description": "router_probe_arg"}},
                   "required": ["arg"]}}}]


def _environment() -> ImmutableSandboxedEnvironment:
    def raise_exception(message: str) -> None:
        raise jinja2.exceptions.TemplateError(message)

    def tojson(x: Any, ensure_ascii: bool = False, indent: int | None = None, separators: Any = None,
               sort_keys: bool = False) -> str:
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    env.globals["strftime_now"] = lambda fmt: datetime.now().strftime(fmt)
    return env


def _tool_call_messages(arguments: Any) -> list[dict[str, Any]]:
    return [_USER,
            {"role": "assistant", "content": "", "tool_calls": [{
                "id": "call00001", "type": "function",
                "function": {"name": "router_probe_call", "arguments": arguments}}]},
            {"role": "tool", "content": "router_probe_result", "tool_call_id": "call00001"},
            {"role": "assistant", "content": "router_probe_answer"},
            _USER]


def probe(source: str) -> TemplateCaps | None:
    """
    Renders a chat template with probe messages and reads its capabilities off the output

    Args:
        source (str): The template's Jinja source

    Returns:
        TemplateCaps, or None when the template does not compile
    """
    try:
        template = _environment().from_string(source)
    except jinja2.exceptions.TemplateError:
        return None

    def render(messages: list[dict[str, Any]], **kwargs: Any) -> str | None:
        try:
            return template.render(messages=messages, bos_token="", eos_token="", **kwargs)
        except Exception: # noqa: BLE001 - a template may fail any way; the feature is off, the rest still answer
            return None

    tool_prompt = render([_USER], tools=_TOOLS, add_generation_prompt=True) or ""
    calls = (render(_tool_call_messages({"arg": "router_probe_value"}), tools=_TOOLS)
             or render(_tool_call_messages('{"arg": "router_probe_value"}'), tools=_TOOLS) or "")
    on = render([_USER], add_generation_prompt=True, enable_thinking=True)
    off = render([_USER], add_generation_prompt=True, enable_thinking=False)
    # A template may accept only some levels and raise on the rest (Swift: low, medium, xhigh), so try them all
    levels = {render([_USER], add_generation_prompt=True, reasoning_effort=level) for level in _EFFORTS} - {None}
    toggle = on is not None and off is not None and on != off
    effort = len(levels) >= 2
    opens_think = on is not None and "<think>" in on.split("router_probe_user")[-1]
    return TemplateCaps(tools="router_probe_tool" in tool_prompt, tool_calls="router_probe_call" in calls,
                        thinking=toggle or effort or opens_think, thinking_toggle=toggle, reasoning_effort=effort)
