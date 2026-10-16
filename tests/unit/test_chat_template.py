"""
chat_template.probe: what a chat template can carry, read off its rendered output

The five caps /v1/models derives supported_parameters from: tools, tool calls,
thinking, an enable_thinking switch and reasoning_effort levels. A probe the
template refuses turns that feature off; a template that does not compile has
no caps at all.
"""

from __future__ import annotations

import pytest

from chat_template import TemplateCaps, probe

pytestmark = pytest.mark.unit

# Qwen-shaped: tools and tool calls rendered, an enable_thinking switch on the generation prompt
QWEN_LIKE = (
    "{%- if tools %}<tools>{% for t in tools %}{{ t.function.name }}{% endfor %}</tools>{% endif %}"
    "{%- for m in messages %}<|{{ m.role }}|>{{ m.content }}"
    "{% for c in m.tool_calls or [] %}<tool_call>{{ c.function.name }}</tool_call>{% endfor %}\n{% endfor %}"
    "{%- if add_generation_prompt %}<|assistant|>"
    "{% if enable_thinking is defined and enable_thinking is false %}<think></think>{% endif %}{% endif %}")
PLAIN = "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}{% if add_generation_prompt %}assistant:{% endif %}"
# gpt-oss-shaped: reads the level and refuses the ones it does not know
EFFORT = ("{% if reasoning_effort is defined and reasoning_effort not in ('low', 'medium', 'high') %}"
          "{{ raise_exception('unknown effort') }}{% endif %}Reasoning: {{ reasoning_effort | default('medium') }}\n"
          "{% for m in messages %}{{ m.content }}{% endfor %}")
ALWAYS_THINKS = "{% for m in messages %}{{ m.content }}{% endfor %}{% if add_generation_prompt %}<think>\n{% endif %}"
# Tool calls only as a JSON-string arguments field (the object probe raises)
STRING_ARGS = ("{% for m in messages %}{{ m.content }}{% for c in m.tool_calls or [] %}"
               "{% if c.function.arguments is not string %}{{ raise_exception('string arguments') }}{% endif %}"
               "{{ c.function.name }}{% endfor %}{% endfor %}")


@pytest.mark.parametrize("source, caps", [
    (QWEN_LIKE, TemplateCaps(tools=True, tool_calls=True, thinking=True, thinking_toggle=True)),
    (PLAIN, TemplateCaps()),
    (EFFORT, TemplateCaps(thinking=True, reasoning_effort=True)),
    (ALWAYS_THINKS, TemplateCaps(thinking=True)),
    (STRING_ARGS, TemplateCaps(tool_calls=True)),
])
def test_probe_reads_the_caps_off_the_output(source: str, caps: TemplateCaps) -> None:
    assert probe(source) == caps


def test_a_template_that_does_not_compile_has_no_caps() -> None:
    assert probe("{% for %}") is None
