"""
The route table: which engine endpoints the router serves, and on which engines

Pinned against llama.cpp 27c7a769d's tools/server/server.cpp and Strata's
serve/server.py; a path an engine does not serve is refused before any load.
"""

from pathlib import Path

import pytest

import routes
from config import load_config
from core import tomlw

pytestmark = pytest.mark.unit


def test_each_path_is_served_by_the_engines_that_implement_it(tmp_path: Path) -> None:
    """Chat, Responses and Anthropic Messages on both engines; the rest on llama.cpp only"""
    (tmp_path / "models").mkdir()
    tomlw.write(tmp_path / "models" / "L.toml", {"engine": "vk", "args": {"model": "/m.gguf", "np": 1}})
    strata_json = tmp_path / "s.json"
    strata_json.write_text('{"model_name": "S", "args": []}')
    tomlw.write(tmp_path / "models" / "S.toml", {"engine": "strata", "config": str(strata_json)})
    tomlw.write(tmp_path / "router.toml", {
        "router": {"llm_base_port": 30000},
        "engines": {"vk": {"type": "llama.cpp", "binary": "/bin/llama-server"},
                    "strata": {"type": "strata", "venv": "/opt/strata/.venv"}},
    })
    models = load_config(str(tmp_path / "router.toml")).models
    llama, strata = models["L"], models["S"]
    for path in ("/v1/chat/completions", "/v1/responses", "/v1/messages", "/v1/messages/count_tokens"):
        assert routes.serves(path, llama) and routes.serves(path, strata), path
    for path in ("/v1/completions", "/v1/embeddings", "/tokenize", "/completion"):
        assert routes.serves(path, llama) and not routes.serves(path, strata), path
    for path in ("/chat/completions", "/v1/tokenize", "/slots/0", "/props", "/lora-adapters", "/models"):
        assert not routes.serves(path, llama), f"{path} is not served"
