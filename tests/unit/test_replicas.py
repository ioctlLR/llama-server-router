"""
Placement, the two replica arms, and the one scheduler state value

Placement turns config pins into GPU tuples and process masks (the Vulkan map
per engine); a replica's preset names its own model only; the Strata arm has no
incremental load; SchedulerState answers the questions the scheduler asks
(loaded models, ports, in-flight per GPU) from one value.
"""

import asyncio
import json
import os
import signal
from pathlib import Path
from typing import Any

import pytest

from config import ConfigError, LoadedConfig, load_config
from core import tomlw
from procs import ProcessGroup, SignalMode
from replicas import (LlamaCppReplica, Placement, SchedulerState, StrataReplica, detect_num_gpus, llama_command,
                      preset_ini, resolve_gpus, strata_command)

pytestmark = pytest.mark.unit


class StubChild:
    """A Child that is alive until signalled."""

    def __init__(self, pid: int) -> None:
        self.pid = pid
        self.returncode: int | None = None
        self.signals: list[tuple[int, bool]] = []

    def send_signal(self, sig: int, *, group: bool) -> None:
        self.signals.append((sig, group))
        self.returncode = -sig

    async def wait(self) -> int:
        while self.returncode is None:
            await asyncio.sleep(0)
        return self.returncode

    def stderr_tail(self) -> list[str]:
        return []


def group(pid: int, mode: SignalMode = SignalMode.LEADER) -> ProcessGroup:
    return ProcessGroup(StubChild(pid), mode, ["cmd"])


def config(tmp_path: Path, num_gpus: int = 2, vulkan: list[int] | None = None, **models: dict[str, Any]) -> LoadedConfig:
    """A loaded config: engine "vk" (llama.cpp, optional Vulkan map), "rocm" (llama.cpp) and "strata"."""
    vk: dict[str, Any] = {"type": "llama.cpp", "binary": "/bin/llama-server", "defaults": {"jinja": True}}
    if vulkan is not None:
        vk["vulkan_devices"] = vulkan
    (tmp_path / "models").mkdir(exist_ok=True)
    for mid, body in models.items():
        body = {"engine": "vk", **body}
        if body["engine"] != "strata":
            body["args"] = {"np": 1, **body.get("args", {})} # one slot unless the test says otherwise
        if body["engine"] == "strata":
            cfg = tmp_path / f"{mid}.json"
            cfg.write_text(json.dumps({"model_name": mid}))
            body["config"] = str(cfg)
        tomlw.write(tmp_path / "models" / f"{mid}.toml", body)
    tomlw.write(tmp_path / "router.toml", {
        "router": {"llm_base_port": 30000, "NUM_GPUS": num_gpus},
        "engines": {"vk": vk, "rocm": {"type": "llama.cpp", "binary": "/opt/rocm/llama-server"},
                    "strata": {"type": "strata", "venv": "/opt/strata/.venv"}},
    })
    return load_config(str(tmp_path / "router.toml"))


def test_resolve_gpus_shapes() -> None:
    assert resolve_gpus("m", None, 2) == (0,)
    assert resolve_gpus("m", [1, 0], 2) == (0, 1)
    assert resolve_gpus("m", -1, 3) == (0, 1, 2)
    assert resolve_gpus("m", "all", 2) == (0, 1)
    assert resolve_gpus("m", [7], 2) == (0,), "an out-of-range pin drops to GPU 0"


def test_placement_masks_and_vulkan_map(tmp_path: Path) -> None:
    cfg = config(tmp_path, A={"gpus": [1]}, B={"gpus": [0, 1]})
    place = Placement.from_config(cfg, detect_num_gpus(cfg))
    assert place.num_gpus == 2 and place.gpus_of("A") == (1,) and place.gpus_of("B") == (0, 1)
    assert place.gpus_of("unknown") == (0,) and place.gpus_of(None) == (0,)
    env = place.replica_env("A")
    assert env["CUDA_VISIBLE_DEVICES"] == "1" and env["HIP_VISIBLE_DEVICES"] == "1"
    assert env.get("GGML_VK_VISIBLE_DEVICES") == os.environ.get("GGML_VK_VISIBLE_DEVICES"), "no map: inherited"


def test_vulkan_map_is_per_engine(tmp_path: Path) -> None:
    """The engine's map masks its own models; a model on another engine inherits the variable"""
    cfg = config(tmp_path, num_gpus=1, vulkan=[1], A={"gpus": [0]}, R={"gpus": [0], "engine": "rocm"},
                 S={"gpus": [0], "engine": "strata"})
    place = Placement.from_config(cfg, 1)
    assert place.replica_env("A")["GGML_VK_VISIBLE_DEVICES"] == "1"
    inherited = os.environ.get("GGML_VK_VISIBLE_DEVICES")
    assert place.replica_env("R").get("GGML_VK_VISIBLE_DEVICES") == inherited
    assert place.replica_env("S").get("GGML_VK_VISIBLE_DEVICES") == inherited


def test_vulkan_map_must_cover_its_models(tmp_path: Path) -> None:
    short = config(tmp_path, vulkan=[0], A={"gpus": [1]})
    with pytest.raises(ConfigError, match="engines.vk.vulkan_devices"):
        Placement.from_config(short, 2)


def test_commands(tmp_path: Path) -> None:
    assert llama_command("/bin/ls", 30000, "/p.ini") == ["/bin/ls", "--host", "127.0.0.1", "--port", "30000",
                                                        "--models-preset", "/p.ini",
                                                        "--no-models-autoload", "--metrics"]
    cfg = config(tmp_path, S={"engine": "strata"})
    cmd = strata_command(cfg.models["S"], 30001, "0,1")
    assert cmd[0] == "/opt/strata/.venv/bin/python" and cmd[1] == "/opt/strata/serve/server.py"
    assert cmd[cmd.index("--config") + 1] == str(tmp_path / "S.json")
    assert cmd[cmd.index("--gpu") + 1] == "0,1" and cmd[cmd.index("--port") + 1] == "30001"


def test_preset_ini_names_one_model_under_the_engine_defaults(tmp_path: Path) -> None:
    """The engine defaults as [*], the model's [args] as its own section, nothing else"""
    cfg = config(tmp_path, **{"Qwen3.8-27B": {"args": {"model": "/m.gguf", "fa": "on", "kv-unified": True,
                                                       "temp": 1.0, "mmproj": ""}}})
    text = preset_ini(cfg.models["Qwen3.8-27B"])
    assert text.splitlines()[0].startswith("#")
    assert text.splitlines()[1:] == ["[*]", "jinja = true", "[Qwen3.8-27B]", "np = 1", "model = /m.gguf", "fa = on",
                                     "kv-unified = true", "temp = 1.0", "mmproj = "]


def test_preset_ini_lets_llama_cpp_merge_aliases_by_option(tmp_path: Path) -> None:
    """
    An option spelled one way in the defaults and another in [args] stays in two sections

    llama.cpp applies one section's keys in key-name order, so in a single merged
    section the defaults' ngl (sorting after n-gpu-layers) would beat the model's
    n-gpu-layers; across [*] and the model's section its cascade merges by option
    and the model's value wins, as it did with the shared presets.ini.
    """
    (tmp_path / "models").mkdir()
    tomlw.write(tmp_path / "models" / "M.toml", {"engine": "vk", "args": {"n-gpu-layers": 40, "flash-attn": "off", "np": 1}})
    tomlw.write(tmp_path / "router.toml", {"router": {"llm_base_port": 30000},
                                           "engines": {"vk": {"type": "llama.cpp", "binary": "/b",
                                                              "defaults": {"ngl": 99, "fa": "on"}}}})
    text = preset_ini(load_config(str(tmp_path / "router.toml")).models["M"])
    assert text.splitlines()[1:] == ["[*]", "ngl = 99", "fa = on", "[M]", "n-gpu-layers = 40", "flash-attn = off", "np = 1"]


def test_the_strata_arm_has_no_incremental_load() -> None:
    """The load operation exists on the llama.cpp arm only, so the Strata case cannot be forgotten at a call site"""
    assert StrataReplica.signal_mode is SignalMode.SESSION_GROUP
    assert LlamaCppReplica.signal_mode is SignalMode.LEADER
    assert not hasattr(StrataReplica, "load")


def test_scheduler_state_views(tmp_path: Path) -> None:
    cfg = config(tmp_path, A={"gpus": [0], "instances": 2}, C={"gpus": [1]}, S={"gpus": [1], "engine": "strata"})
    state = SchedulerState(Placement.from_config(cfg, 2))
    a0 = LlamaCppReplica(30000, "A", (0,), group(1), ready=True)
    a1 = LlamaCppReplica(30001, "A", (0,), group(2)) # spawned, not loaded yet
    s = StrataReplica(30002, "S", (1,), group(3, SignalMode.SESSION_GROUP), ready=True, inflight=2)
    state.replicas = {r.port: r for r in (a0, a1, s)}

    assert state.ports() == [30000, 30001, 30002]
    assert state.loaded_models() == {"A", "S"}
    assert state.model_ports("A") == [30000], "an unready replica does not serve"
    assert state.instances() == {30000: "A", 30002: "S"}
    assert state.inflight_on(1) == 2 and state.inflight_on(0) == 0
    assert state.alloc_ports(2, 30000) == [30003, 30004]

    # A dead replica drops out of every serving view but stays tracked until reaped.
    a0.proc.signal(signal.SIGKILL)
    assert state.loaded_models() == {"S"} and state.dead_replicas() == [a0]
    state.remove(30001)
    assert state.ports() == [30000, 30002]

    state.mark_loaded("A", 10.0)
    state.touch("A", 20.0)
    state.mark_loaded("S", 15.0)
    assert state.ages("lru") == {"A": 20.0, "S": 15.0}
    assert state.ages("fifo") == {"A": 10.0, "S": 15.0}
    state.forget("A")
    assert state.ages("lru") == {"S": 15.0}
    state.clear()
    assert not state.replicas and not state.reserved and not state.times
