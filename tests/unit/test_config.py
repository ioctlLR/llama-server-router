"""
The typed config loader: config.json and models.json strict, the presets INI passthrough

An unknown key in a router-owned file is a startup error naming the key and the
file; the examples load and round-trip unchanged; the presets loader reads only
the keys the router uses and leaves every other key to llama.cpp.
"""

import json
from pathlib import Path

import pytest

from config import ConfigError, load_config, load_presets

pytestmark = pytest.mark.unit

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"

MINIMAL = {
    "LLM": {"M": {"num_instance": 1, "gpus": [0]}},
    "LLM-base-port": 30000,
    "llama-server-executable": "/bin/llama-server",
}


@pytest.fixture(autouse=True)
def _no_models_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """models.json is looked up beside config.json, not wherever the shell points"""
    monkeypatch.delenv("MODELS_CONFIG_PATH", raising=False)


def write(tmp_path: Path, config: dict, models: dict | None = None, presets: str = "") -> tuple[str, str]:
    """
    Writes a config.json (and optionally models.json) plus a presets INI

    Args:
        tmp_path (Path)         : scratch directory
        config (dict)           : config.json content
        models (dict | None)    : models.json content, omitted when None
        presets (str)           : presets INI text

    Returns:
        tuple[str, str]: the config.json and presets paths
    """
    (tmp_path / "config.json").write_text(json.dumps(config))
    if models is not None:
        (tmp_path / "models.json").write_text(json.dumps(models))
    (tmp_path / "presets.ini").write_text(presets)
    return str(tmp_path / "config.json"), str(tmp_path / "presets.ini")


def with_(base: dict, **patch) -> dict:
    """Deep-copies base and applies top-level overrides"""
    out = json.loads(json.dumps(base))
    out.update(patch)
    return out


def test_examples_load_and_round_trip() -> None:
    """examples/ validate, and dumping by alias gives back exactly the files' content"""
    loaded = load_config(str(EXAMPLES / "config.json"), str(EXAMPLES / "presets.ini"),
                         str(EXAMPLES / "models.json"))
    raw_config = json.loads((EXAMPLES / "config.json").read_text())
    raw_models = json.loads((EXAMPLES / "models.json").read_text())
    assert loaded.router.model_dump(by_alias=True, exclude_unset=True) == raw_config
    assert loaded.models_dict() == raw_models


def test_defaults_match_the_documented_ones(tmp_path: Path) -> None:
    """A config with no ROUTER section gets the documented defaults"""
    loaded = load_config(*write(tmp_path, MINIMAL))
    s = loaded.router.router
    assert (s.MAX_MODELS_PER_GPU, s.EVICTION_POLICY, s.QUEUE_HEAD_GRACE, s.QUEUE_FORCE_LOAD_TIMEOUT) == (1, "lru", 0.0, 300.0)
    assert s.EVICTION_COOLDOWN == 0.0 and s.VULKAN_DEVICES is None and s.STRICT_OPENAI_MODELS is False
    assert loaded.router.api_port == 8000
    assert loaded.models == {} and loaded.models_path is None


@pytest.mark.parametrize("config, where", [
    (with_(MINIMAL, **{"API-prot": 1}), "API-prot"),
    (with_(MINIMAL, ROUTER={"MAX_MODEL_PER_GPU": 2}), "ROUTER.MAX_MODEL_PER_GPU"),
    (with_(MINIMAL, LLM={"M": {"num_instance": 1, "gpu": [0]}}), "LLM.M.gpu"),
])
def test_unknown_config_key_names_key_and_file(tmp_path: Path, config: dict, where: str) -> None:
    """A misspelled key anywhere in config.json stops startup, naming the key and file"""
    paths = write(tmp_path, config)
    with pytest.raises(ConfigError) as err:
        load_config(*paths)
    assert str(tmp_path / "config.json") in str(err.value)
    assert f"{where}: unknown key" in str(err.value)


def test_unknown_models_key_names_key_and_file(tmp_path: Path) -> None:
    """A misspelled models.json key (the old 'cost' name included) stops startup"""
    paths = write(tmp_path, MINIMAL, models={"M": {"cost": {"input": 1}}})
    with pytest.raises(ConfigError) as err:
        load_config(*paths)
    assert str(tmp_path / "models.json") in str(err.value)
    assert "M.cost: unknown key" in str(err.value)


@pytest.mark.parametrize("config", [
    with_(MINIMAL, ROUTER={"EVICTION_POLICY": "mru"}),
    with_(MINIMAL, ROUTER={"VULKAN_DEVICES": [-1]}),
    with_(MINIMAL, LLM={"M": {"num_instance": 0}}),
    with_(MINIMAL, LLM={"M": {"gpus": "first"}}),
    with_(MINIMAL, LLM={"M": {"engine": "vllm"}}),
    with_(MINIMAL, LLM={"M": {"engine": "strata"}}),
    {k: v for k, v in MINIMAL.items() if k != "LLM-base-port"},
])
def test_invalid_config_values_are_startup_errors(tmp_path: Path, config: dict) -> None:
    """Bad values, a strata model with no strata-config, and a missing required key all fail"""
    with pytest.raises(ConfigError):
        load_config(*write(tmp_path, config))


@pytest.mark.parametrize("models", [
    {"M": {"reasoning_effort": {"options": ["turbo"]}}},
    {"M": {"reasoning_effort": {"options": ["low"], "default": "high"}}},
    {"M": {"pricing": {"input": -1}}},
    {"M": {"architecture": {"tokeniser": "x"}}},
])
def test_invalid_models_values_are_startup_errors(tmp_path: Path, models: dict) -> None:
    """models.json values that used to be warned about and dropped now fail startup"""
    with pytest.raises(ConfigError):
        load_config(*write(tmp_path, MINIMAL, models=models))


def test_unreadable_models_json_is_a_config_error(tmp_path: Path) -> None:
    """A models.json that exists but cannot be read stops startup cleanly, not with a traceback"""
    paths = write(tmp_path, MINIMAL)
    (tmp_path / "models.json").mkdir() # open() raises IsADirectoryError, an OSError, even as root
    with pytest.raises(ConfigError, match="models.json: cannot be read"):
        load_config(*paths)


def test_eviction_policy_is_case_insensitive(tmp_path: Path) -> None:
    """'LRU' keeps working, as the old lower() did"""
    loaded = load_config(*write(tmp_path, with_(MINIMAL, ROUTER={"EVICTION_POLICY": "FIFO"})))
    assert loaded.router.router.EVICTION_POLICY == "fifo"


def test_presets_read_router_keys_and_pass_the_rest(tmp_path: Path) -> None:
    """Per-model over [*], either spelling, unknown llama.cpp keys ignored without error"""
    presets = tmp_path / "presets.ini"
    presets.write_text(
        "[*]\nctx-size = 8192\nnp = 2\nsome-future-llama-flag = on\n\n"
        "[A]\nm = /models/a.gguf\nparallel = 4\ncram = 2048\n\n"
        "[B]\nc = 1000\nflash-attn = on\n"
    )
    facts = load_presets(str(presets), ["A", "B", "C"])
    assert facts["A"].model == "/models/a.gguf"
    assert (facts["A"].ctx_size, facts["A"].parallel, facts["A"].cram) == (8192, 4, 2048)
    assert facts["A"].context_window == 2048
    assert facts["B"].context_window == 500
    assert facts["C"].context_window == 4096


def test_missing_presets_file_is_not_an_error(tmp_path: Path) -> None:
    """llama-server owns the presets file; the router just has no facts without it"""
    facts = load_presets(str(tmp_path / "absent.ini"), ["A"])
    assert facts["A"].context_window is None
