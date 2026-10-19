"""
The typed config loader: router.toml and one models/<id>.toml per model

An unknown key in a router-owned table is a startup error naming the key and
the file; examples/ loads; a model's [args] pass through to llama.cpp except
for the keys the router reads, which are typed after the engine defaults merge
under them; a Strata model's engine JSON must serve the model's own id. An
engine's env may not carry the masks the router sets per replica, and a
reload's diff (diff_configs) names the models whose spawn changed.
"""

import json
import tomllib
from pathlib import Path
from typing import Any

import pytest

from config import ConfigError, RestartRequired, diff_configs, load_config, merge_args
from core import tomlw

pytestmark = pytest.mark.unit

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"

ROUTER: dict[str, Any] = {
    "router": {"llm_base_port": 30000},
    "engines": {"llama": {"type": "llama.cpp", "binary": "/bin/llama-server"},
                "strata": {"type": "strata", "venv": "/opt/strata/.venv"}},
}
MODEL: dict[str, Any] = {"engine": "llama", "gpus": [0], "args": {"model": "/m.gguf", "np": 1}}


@pytest.fixture(autouse=True)
def _no_models_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """models/ is looked up beside router.toml, not wherever the shell points"""
    monkeypatch.delenv("MODELS_DIR", raising=False)


def write(tmp_path: Path, router: dict[str, Any] = ROUTER, models: dict[str, dict[str, Any]] | None = None) -> str:
    """
    Writes a router.toml and a models/ directory

    Args:
        tmp_path (Path)         : scratch directory
        router (dict)           : router.toml content
        models (dict | None)    : model id -> its file's content (default: one model "M")

    Returns:
        str: the router.toml path (models/ is beside it)
    """
    (tmp_path / "models").mkdir(exist_ok=True)
    for mid, body in (models if models is not None else {"M": MODEL}).items():
        tomlw.write(tmp_path / "models" / f"{mid}.toml", body)
    return str(tomlw.write(tmp_path / "router.toml", router))


def with_(base: dict, path: str, value: Any) -> dict:
    """Deep-copies base and sets one dotted path (None deletes it)"""
    out = json.loads(json.dumps(base))
    *parents, last = path.split(".")
    node = out
    for key in parents:
        node = node.setdefault(key, {})
    if value is None:
        node.pop(last, None)
    else:
        node[last] = value
    return out


def test_examples_load_and_keep_their_openai_tables() -> None:
    """examples/ validate, and each model's [openai] comes back exactly as the file set it"""
    loaded = load_config(str(EXAMPLES / "router.toml"))
    assert set(loaded.models) == {p.stem for p in (EXAMPLES / "models").glob("*.toml")}
    for mid, entry in loaded.models_dict().items():
        with open(EXAMPLES / "models" / f"{mid}.toml", "rb") as f:
            assert entry == tomllib.load(f).get("openai", {}), mid


def test_defaults_match_the_documented_ones(tmp_path: Path) -> None:
    """A router.toml with only llm_base_port gets the documented defaults"""
    loaded = load_config(write(tmp_path))
    s = loaded.router
    assert (s.MAX_MODELS_PER_GPU, s.EVICTION_POLICY, s.QUEUE_HEAD_GRACE, s.QUEUE_FORCE_LOAD_TIMEOUT) == (1, "lru", 0.0, 300.0)
    assert s.EVICTION_COOLDOWN == 120.0 and s.EVICTION_GRACE == 5.0 and s.STRICT_OPENAI_MODELS is False and s.api_port == 8000
    m = loaded.models["M"]
    assert (m.engine, m.instances, m.gpus, m.is_strata) == ("llama", 1, [0], False)
    assert loaded.models_dict() == {"M": {}}


@pytest.mark.parametrize("router, where", [
    (with_(ROUTER, "router.MAX_MODEL_PER_GPU", 2), "router.MAX_MODEL_PER_GPU"),
    (with_(ROUTER, "routr", {}), "routr"),
    (with_(ROUTER, "engines.llama.binnary", "x"), "engines.llama.binnary"),
    (with_(ROUTER, "engines.strata.binary", "x"), "engines.strata.binary"),
])
def test_unknown_router_key_names_key_and_file(tmp_path: Path, router: dict, where: str) -> None:
    """A misspelled key anywhere in router.toml stops startup, naming the key and file"""
    path = write(tmp_path, router)
    with pytest.raises(ConfigError) as err:
        load_config(path)
    assert path in str(err.value)
    assert f"{where}: unknown key" in str(err.value)


@pytest.mark.parametrize("model, where", [
    (with_(MODEL, "gpu", [0]), "gpu"),
    (with_(MODEL, "openai.cost", {"input": 1}), "openai.cost"),
    (with_(MODEL, "openai.pricing.inptu", 1), "openai.pricing.inptu"),
])
def test_unknown_model_key_names_key_and_file(tmp_path: Path, model: dict, where: str) -> None:
    """A misspelled key in a model file (the old 'cost' name included) stops startup"""
    write(tmp_path, models={"M": model})
    with pytest.raises(ConfigError) as err:
        load_config(str(tmp_path / "router.toml"))
    assert str(tmp_path / "models" / "M.toml") in str(err.value)
    assert f"{where}: unknown key" in str(err.value)


@pytest.mark.parametrize("router", [
    with_(ROUTER, "router.EVICTION_POLICY", "mru"),
    with_(ROUTER, "router.llm_base_port", None),
    with_(ROUTER, "engines.llama.vulkan_devices", [-1]),
    with_(ROUTER, "engines.llama.type", "vllm"),
    with_(ROUTER, "engines.llama.defaults", {"jinja": [1, 2]}),
    with_(ROUTER, "engines.llama.defaults", {"chat-template": "a;b"}),
    {"router": {"llm_base_port": 30000}, "engines": {}},
])
def test_invalid_router_values_are_startup_errors(tmp_path: Path, router: dict) -> None:
    """Bad values, an unknown engine type, an unwritable default and no engine at all fail"""
    with pytest.raises(ConfigError):
        load_config(write(tmp_path, router))


@pytest.mark.parametrize("model, says", [
    (with_(MODEL, "instances", 0), "instances"),
    (with_(MODEL, "gpus", "first"), "gpus"),
    (with_(MODEL, "engine", "vllm"), "engine 'vllm' is not in router.toml"),
    (with_(MODEL, "config", "/s.json"), "config is for Strata engines"),
    ({"engine": "strata", "args": {"model": "/m"}}, "[args] is for llama.cpp engines"),
    ({"engine": "strata"}, "requires config"),
    (with_(MODEL, "args.c", "big"), "args.c: 'big' is not an integer"),
    (with_(MODEL, "args.ctx-size", 8192) | {"args": {"c": 4096, "ctx-size": 8192}}, "same llama.cpp option"),
    (with_(MODEL, "args.path", "/a#b"), "cannot carry"),
    (with_(MODEL, "args", {"bad key": 1}), "not a llama.cpp option name"),
    (with_(MODEL, "args", {"tensor-split": [1, 2]}), "args.tensor-split"),
    (with_(MODEL, "openai.reasoning_effort", {"options": ["turbo"]}), "reasoning_effort"),
    (with_(MODEL, "openai.reasoning_effort", {"options": ["low"], "default": "high"}), "reasoning_effort"),
    (with_(MODEL, "openai.pricing", {"input": -1}), "pricing"),
])
def test_invalid_model_values_are_startup_errors(tmp_path: Path, model: dict, says: str) -> None:
    """Bad values, engine/key mismatches and preset values the INI cannot carry fail, naming the file"""
    write(tmp_path, models={"M": model})
    with pytest.raises(ConfigError) as err:
        load_config(str(tmp_path / "router.toml"))
    assert str(tmp_path / "models" / "M.toml") in str(err.value)
    assert says in str(err.value)


def test_unreadable_or_missing_model_files_are_config_errors(tmp_path: Path) -> None:
    """A model file that is not TOML, an empty models/ and a missing one stop startup cleanly"""
    path = write(tmp_path)
    (tmp_path / "models" / "Broken.toml").write_text("engine = [unclosed\n")
    with pytest.raises(ConfigError, match="Broken.toml: not valid TOML"):
        load_config(path)
    (tmp_path / "models" / "Broken.toml").unlink()
    (tmp_path / "models" / "M.toml").unlink()
    with pytest.raises(ConfigError, match="no models/<id>.toml files"):
        load_config(path)
    with pytest.raises(ConfigError, match="the models directory does not exist"):
        load_config(path, str(tmp_path / "absent"))


def test_models_dir_env_and_file_stem_is_the_id(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """MODELS_DIR moves the model files; a dotted stem is the whole id"""
    path = write(tmp_path)
    other = tmp_path / "elsewhere"
    other.mkdir()
    tomlw.write(other / "Qwen3.8-27B.toml", MODEL)
    monkeypatch.setenv("MODELS_DIR", str(other))
    assert list(load_config(path).models) == ["Qwen3.8-27B"]


def test_eviction_policy_is_case_insensitive(tmp_path: Path) -> None:
    """'FIFO' keeps working, as the old lower() did"""
    loaded = load_config(write(tmp_path, with_(ROUTER, "router.EVICTION_POLICY", "FIFO")))
    assert loaded.router.EVICTION_POLICY == "fifo"


def test_args_merge_over_engine_defaults_and_pass_through(tmp_path: Path) -> None:
    """The model's [args] win over the engine defaults; unknown llama.cpp keys pass untouched"""
    router = with_(ROUTER, "engines.llama.defaults",
                   {"jinja": True, "ctx-size": 8192, "np": 2, "temp": 0.6, "some-future-flag": "on"})
    loaded = load_config(write(tmp_path, router, models={
        "A": {"engine": "llama", "args": {"m": "/a.gguf", "parallel": 4, "cram": 2048, "temp": 1.0}},
        "B": {"engine": "llama", "args": {"c": 1000, "flash-attn": "on"}},
        "C": {"engine": "llama"},
    }))
    a, b, c = (loaded.models[m] for m in "ABC")
    # the router's merged view: parallel replaces the defaults' np (one option, two spellings)
    assert a.merged_args() == {"jinja": True, "ctx-size": 8192, "temp": 1.0, "some-future-flag": "on",
                               "m": "/a.gguf", "parallel": 4, "cram": 2048}
    assert a.args == {"m": "/a.gguf", "parallel": 4, "cram": 2048, "temp": 1.0}, "[args] kept as written"
    assert (a.facts.model, a.facts.ctx_size, a.facts.parallel, a.facts.cram) == ("/a.gguf", 8192, 4, 2048)
    assert a.facts.context_window() == 2048
    assert b.facts.context_window() == 500 and "ctx-size" not in b.merged_args()
    assert c.facts.context_window() == 4096 and c.args == {}


def test_kv_unified_per_slot_is_the_context_window(tmp_path: Path) -> None:
    """Under --kv-unified the per-slot key is the window, not c / np"""
    loaded = load_config(write(tmp_path, models={"M": with_(MODEL, "args", {
        "c": 393216, "np": 2, "kv-unified": True, "kv-unified-per-slot": 200000})}))
    assert loaded.models["M"].facts.context_window() == 200000


@pytest.mark.parametrize("args, fix", [
    ({"c": 8192}, "np is unset"),
    ({"c": 8192, "np": -1}, "np is unset"),
    ({"c": 8192, "np": 2, "kvu": True}, "kv-unified shares one KV pool across the 2 slots"),
])
def test_a_unified_pool_needs_a_per_slot_window(tmp_path: Path, args: dict[str, Any], fix: str) -> None:
    """A KV pool shared by several slots leaves no per-request window, so the load refuses it"""
    with pytest.raises(ConfigError, match=fix):
        load_config(write(tmp_path, models={"M": with_(MODEL, "args", args)}))


def test_a_unified_pool_with_a_window_or_one_slot_loads(tmp_path: Path) -> None:
    """kv-unified-per-slot, np = 1 or no-kv-unified each settle the window"""
    loaded = load_config(write(tmp_path, models={
        "P": with_(MODEL, "args", {"c": 8192, "kv-unified-per-slot": 4096}),
        "O": with_(MODEL, "args", {"c": 8192, "np": 1, "kv-unified": True}),
        "N": with_(MODEL, "args", {"c": 8192, "np": 4, "kv-unified": True, "no-kvu": True}),
    }))
    assert [loaded.models[m].context_window() for m in "PON"] == [4096, 8192, 2048]


def test_overlay_warnings_name_the_ignored_openai_keys(tmp_path: Path) -> None:
    """context_length and the modality keys are listed; tokenizer is an override; max_output_tokens only under n-predict"""
    loaded = load_config(write(tmp_path, models={
        "M": with_(MODEL, "openai", {"context_length": 100, "max_output_tokens": 50,
                                     "architecture": {"modality": "text->text", "tokenizer": "Qwen3"}}),
        "N": with_(with_(MODEL, "args.n-predict", 10), "openai", {"max_output_tokens": 50}),
    }))
    warned = loaded.warnings
    assert len(warned) == 3, warned
    assert "M.toml: [openai].context_length = 100 is ignored" in warned[0]
    assert "[openai].architecture.modality" in warned[1]
    assert "N.toml: [openai].max_output_tokens = 50 is ignored" in warned[2] and "n-predict = 10" in warned[2]


def test_merge_args_drops_every_default_spelling_the_model_overrides() -> None:
    """ctk in the model removes cache-type-k from the defaults; unrelated keys stay"""
    assert merge_args({"cache-type-k": "q4_0", "ngl": 99}, {"ctk": "q8_0"}) == {"ngl": 99, "ctk": "q8_0"}


def strata_json(tmp_path: Path, model_name: str) -> Path:
    path = tmp_path / "flash.json"
    path.write_text(json.dumps({"model_name": model_name, "log": "/var/log/strata.log", "vision": True,
                                "args": ["--pack", "/p", "--native", "/n-00001-of-00002.gguf", "--spec", "4"]}))
    return path


def test_strata_model_reads_its_engine_json(tmp_path: Path) -> None:
    """A Strata model names its JSON; the loader reads its log, --native GGUF and vision key"""
    cfg = strata_json(tmp_path, "Flash")
    loaded = load_config(write(tmp_path, models={"Flash": {"engine": "strata", "gpus": [0], "config": str(cfg)}}))
    m = loaded.models["Flash"]
    assert m.is_strata and m.strata is not None and m.merged_args() == {} and m.defaults() == {}
    assert (m.strata.config, m.strata.log, m.strata.native, m.strata.vision) == (
        str(cfg), "/var/log/strata.log", "/n-00001-of-00002.gguf", True)
    assert len(m.strata.sha256) == 64


def test_strata_json_must_serve_the_model_id(tmp_path: Path) -> None:
    """Strata has no flag for the model name, so a JSON for another model is refused"""
    cfg = strata_json(tmp_path, "Other")
    with pytest.raises(ConfigError, match="serves model_name 'Other', not 'Flash'"):
        load_config(write(tmp_path, models={"Flash": {"engine": "strata", "config": str(cfg)}}))
    with pytest.raises(ConfigError, match="cannot be read as JSON"):
        load_config(write(tmp_path, models={"Flash": {"engine": "strata", "config": str(tmp_path / "absent.json")}}))


@pytest.mark.parametrize("stem", ["Qwen:Q4_K_M", "a]b", "a#b", "a b"])
def test_model_id_outside_the_safe_pattern_is_refused(tmp_path: Path, stem: str) -> None:
    """The id becomes a preset section name: ':' gets canonicalised by llama.cpp, ']' and '#' break the line"""
    write(tmp_path, models={stem: MODEL})
    with pytest.raises(ConfigError, match="may hold only letters, digits") as err:
        load_config(str(tmp_path / "router.toml"))
    assert stem in str(err.value)


@pytest.mark.parametrize("engine, key, vulkan", [
    ("llama", "CUDA_VISIBLE_DEVICES", None),
    ("llama", "HIP_VISIBLE_DEVICES", None),
    ("llama", "GGML_VK_VISIBLE_DEVICES", [0]),
    ("strata", "CUDA_VISIBLE_DEVICES", None),
])
def test_a_mask_key_in_engine_env_is_refused(tmp_path: Path, engine: str, key: str, vulkan: list | None) -> None:
    """The router sets these per replica, so an engine's env may not; the error names the key"""
    router = with_(ROUTER, f"engines.{engine}.env", {key: "1", "OTHER": "x"})
    if vulkan is not None:
        router = with_(router, f"engines.{engine}.vulkan_devices", vulkan)
    with pytest.raises(ConfigError) as err:
        load_config(write(tmp_path, router))
    assert f"engines.{engine}.env.{key}:" in str(err.value) and "router.toml" in str(err.value)
    assert "OTHER" not in str(err.value)


def test_engine_env_is_strings_and_the_vulkan_key_is_free_without_a_map(tmp_path: Path) -> None:
    """env values are strings; GGML_VK_VISIBLE_DEVICES is the engine's own when it has no vulkan_devices"""
    loaded = load_config(write(tmp_path, with_(ROUTER, "engines.llama.env", {"GGML_VK_VISIBLE_DEVICES": "1"})))
    assert loaded.engines["llama"].env == {"GGML_VK_VISIBLE_DEVICES": "1"}
    with pytest.raises(ConfigError) as err:
        load_config(write(tmp_path, with_(ROUTER, "engines.llama.env", {"N": 1})))
    assert "engines.llama.env.N" in str(err.value)


def _diff(tmp_path: Path, router: dict, models: dict, new_router: dict, new_models: dict):
    """The diff of rewriting the files in place, as an operator's edit does"""
    old = load_config(write(tmp_path, router, models))
    for path in (tmp_path / "models").glob("*.toml"):
        path.unlink()
    return diff_configs(old, load_config(write(tmp_path, new_router, new_models)))


def test_diff_names_the_models_whose_spawn_changed(tmp_path: Path) -> None:
    """Own file outside [openai], the engine entry, removal: affected; [openai] alone is not"""
    models = {"M": MODEL, "N": with_(MODEL, "gpus", [1]), "O": MODEL}
    new = {"M": with_(MODEL, "openai.context_length", 999), "N": with_(MODEL, "gpus", [0]), "P": MODEL}
    diff = _diff(tmp_path, ROUTER, models, ROUTER, new)
    assert diff.openai_only == {"M"} and diff.affected == {"N", "O"}
    assert diff.removed == {"O"} and diff.added == {"P"} and not diff.engines_changed


@pytest.mark.parametrize("path, value", [
    ("engines.llama.binary", "/bin/other"),
    ("engines.llama.defaults", {"ngl": 99}),
    ("engines.llama.vulkan_devices", [0]),
    ("engines.llama.env", {"FOO": "1"}),
])
def test_an_engine_edit_affects_every_model_on_it(tmp_path: Path, path: str, value: Any) -> None:
    """One engine edit affects every model on that engine and no other"""
    sj = strata_json(tmp_path, "S")
    models = {"M": MODEL, "N": MODEL, "S": {"engine": "strata", "config": str(sj)}}
    diff = _diff(tmp_path, ROUTER, models, with_(ROUTER, path, value), models)
    assert diff.affected == {"M", "N"} and diff.engines_changed == {"llama"}


def test_a_strata_json_edit_affects_its_model(tmp_path: Path) -> None:
    """The referenced JSON is hashed at load, so an edit to it alone counts"""
    sj = strata_json(tmp_path, "S")
    models = {"S": {"engine": "strata", "config": str(sj)}}
    old = load_config(write(tmp_path, ROUTER, models))
    sj.write_text(json.dumps({"model_name": "S", "args": ["--native", "/s.gguf"], "edited": True}))
    assert diff_configs(old, load_config(write(tmp_path, ROUTER, models))).affected == {"S"}


@pytest.mark.parametrize("key, value", [("api_port", 9), ("llm_base_port", 31000), ("NUM_GPUS", 4)])
def test_a_restart_only_key_refuses_the_reload_naming_it(tmp_path: Path, key: str, value: int) -> None:
    """api_port, llm_base_port and NUM_GPUS apply only at a restart; the tunables apply live"""
    old = load_config(write(tmp_path))
    with pytest.raises(RestartRequired) as err:
        diff_configs(old, load_config(write(tmp_path, with_(ROUTER, f"router.{key}", value))))
    assert key in str(err.value)
    live = load_config(write(tmp_path, with_(ROUTER, "router.MAX_MODELS_PER_GPU", 2)))
    assert not diff_configs(old, live).affected


@pytest.mark.parametrize("body,slots", [
    ({}, 1), ({"parallel": 1}, 1), ({"parallel": 0}, 1), ({"parallel": True}, 1), ({"parallel": "3"}, 1),
    ({"parallel": 3}, 3), ({"parallel": 12}, 8),
    ({"parallel": 12, "args": ["--batch-mtp"]}, 12), ({"parallel": 12, "env": {"STRATA_BATCH_MTP": "1"}}, 12),
    ({"parallel": 2, "args": ["--batch", "4"]}, 4), ({"parallel": 2, "args": ["--slots", "1"]}, 1),
])
def test_strata_slots_follow_the_engine(tmp_path: Path, body: dict, slots: int) -> None:
    """
    StrataRef.slots: serve/server.py parallel_args passes the JSON's parallel as --batch unless the args carry
    --batch / --slots, ignoring a value below 2 or not a whole number; the engine turns a batch below 2 off and caps
    one above 8 unless --batch-mtp (or STRATA_BATCH_MTP) lifts it.
    """
    (tmp_path / "s.json").write_text(json.dumps({"model_name": "S", **body}))
    (tmp_path / "models").mkdir()
    tomlw.write(tmp_path / "models" / "S.toml", {"engine": "strata", "config": str(tmp_path / "s.json")})
    tomlw.write(tmp_path / "router.toml", {"router": {"llm_base_port": 30000},
                                         "engines": {"strata": {"type": "strata", "venv": "/v"}}})
    assert load_config(str(tmp_path / "router.toml")).models["S"].strata.slots == slots


def test_strata_arg_reads_like_the_engine() -> None:
    """The last occurrence wins and next() takes whatever follows; numbers are read with C's atoi."""
    from config import c_atoi, strata_arg

    assert strata_arg(["--kv", "fp16", "--kv", "int8"], "--kv") == "int8"
    assert strata_arg(["--expert-cache", "--mtp", "/d"], "--expert-cache") == "--mtp"
    assert strata_arg(["--kv"], "--kv") is None
    assert strata_arg(["--batch", "2", "--slots", "5"], "--batch", "--slots") == "5"
    assert [c_atoi(v) for v in ("12", " 7x", "-1", "off", "")] == [12, 7, -1, 0, 0]
