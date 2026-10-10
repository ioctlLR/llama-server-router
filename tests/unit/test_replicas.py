"""
Placement, the two replica arms, and the one scheduler state value

Placement turns config pins into GPU tuples and process masks; the Strata arm
has no incremental load; SchedulerState answers the questions the scheduler
asks (loaded models, ports, in-flight per GPU, proxy source) from one value.
"""

import asyncio
import os
import signal

import pytest

from config import ConfigError, ModelCfg, RouterConfig
from procs import ProcessGroup, SignalMode
from replicas import (IdleSupervisor, LlamaCppReplica, Placement, SchedulerState, StrataReplica, detect_num_gpus,
                      idle_command, llama_command, resolve_gpus, strata_command)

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


def config(**llm) -> RouterConfig:
    return RouterConfig.model_validate({
        "LLM": llm, "LLM-base-port": 30000, "llama-server-executable": "/bin/llama-server",
        "ROUTER": {"NUM_GPUS": 2},
    })


def test_resolve_gpus_shapes() -> None:
    assert resolve_gpus("m", None, 2) == (0,)
    assert resolve_gpus("m", [1, 0], 2) == (0, 1)
    assert resolve_gpus("m", -1, 3) == (0, 1, 2)
    assert resolve_gpus("m", "all", 2) == (0, 1)
    assert resolve_gpus("m", [7], 2) == (0,), "an out-of-range pin drops to GPU 0"


def test_placement_masks_and_vulkan_map() -> None:
    cfg = config(A={"gpus": [1]}, B={"gpus": [0, 1]})
    place = Placement.from_config(cfg, detect_num_gpus(cfg))
    assert place.num_gpus == 2 and place.gpus_of("A") == (1,) and place.gpus_of("B") == (0, 1)
    assert place.gpus_of("unknown") == (0,) and place.gpus_of(None) == (0,)
    env = place.replica_env((1,))
    assert env["CUDA_VISIBLE_DEVICES"] == "1" and env["HIP_VISIBLE_DEVICES"] == "1"
    assert env.get("GGML_VK_VISIBLE_DEVICES") == os.environ.get("GGML_VK_VISIBLE_DEVICES"), "no map: inherited"
    idle = Placement.idle_env()
    assert idle["CUDA_VISIBLE_DEVICES"] == "" and idle["HIP_VISIBLE_DEVICES"] == "" and idle["GGML_VK_VISIBLE_DEVICES"] == ""

    mapped = RouterConfig.model_validate({
        "LLM": {"A": {"gpus": [0]}}, "LLM-base-port": 30000, "llama-server-executable": "x",
        "ROUTER": {"NUM_GPUS": 1, "VULKAN_DEVICES": [1]},
    })
    place = Placement.from_config(mapped, 1)
    assert place.replica_env((0,))["GGML_VK_VISIBLE_DEVICES"] == "1"

    short = RouterConfig.model_validate({
        "LLM": {"A": {"gpus": [1]}}, "LLM-base-port": 30000, "llama-server-executable": "x",
        "ROUTER": {"NUM_GPUS": 2, "VULKAN_DEVICES": [0]},
    })
    with pytest.raises(ConfigError, match="VULKAN_DEVICES"):
        Placement.from_config(short, 2)


def test_commands() -> None:
    assert llama_command("/bin/ls", 30000, "/p.ini") == ["/bin/ls", "--host", "0.0.0.0", "--port", "30000",
                                                        "--models-preset", "/p.ini",
                                                        "--no-models-autoload", "--metrics"]
    assert idle_command("/bin/ls", 29999, "/p.ini")[-2:] == ["--no-models-autoload", "--metrics"]
    cfg = ModelCfg.model_validate({"engine": "strata", "venv": "/opt/strata/.venv", "strata-config": "/opt/s.json"})
    cmd = strata_command(cfg, 30001, "0,1")
    assert cmd[0] == "/opt/strata/.venv/bin/python" and cmd[1] == "/opt/strata/serve/server.py"
    assert cmd[cmd.index("--gpu") + 1] == "0,1" and cmd[cmd.index("--port") + 1] == "30001"


def test_the_strata_arm_has_no_incremental_load() -> None:
    """The load operation exists on the llama.cpp arm only, so the Strata case cannot be forgotten at a call site"""
    assert StrataReplica.signal_mode is SignalMode.SESSION_GROUP
    assert LlamaCppReplica.signal_mode is SignalMode.LEADER
    assert not hasattr(StrataReplica, "load")


def test_scheduler_state_views() -> None:
    cfg = config(A={"gpus": [0], "num_instance": 2}, C={"gpus": [1]}, S={"gpus": [1], "engine": "strata", "strata-config": "/s.json"})
    state = SchedulerState(Placement.from_config(cfg, 2))
    a0 = LlamaCppReplica(30000, "A", (0,), group(1), ready=True)
    a1 = LlamaCppReplica(30001, "A", (0,), group(2)) # spawned, not loaded yet
    s = StrataReplica(30002, "S", (1,), group(3, SignalMode.SESSION_GROUP), ready=True, inflight=2)
    state.replicas = {r.port: r for r in (a0, a1, s)}
    state.idle = IdleSupervisor(29999, group(4))

    assert state.ports() == [30000, 30001, 30002]
    assert state.loaded_models() == {"A", "S"}
    assert state.model_ports("A") == [30000], "an unready replica does not serve"
    assert state.instances() == {30000: "A", 30002: "S"}
    assert state.inflight_on(1) == 2 and state.inflight_on(0) == 0
    assert state.alloc_ports(2, 30000) == [30003, 30004]
    assert state.proxy_port() == 30000, "a llama.cpp replica before the idle supervisor"

    # A dead replica drops out of every serving view but stays tracked until reaped.
    a0.proc.signal(signal.SIGKILL)
    assert state.loaded_models() == {"S"} and state.dead_replicas() == [a0]
    assert state.proxy_port() == 30001, "an unready-but-alive llama.cpp supervisor still serves /v1/models"
    state.remove(30001)
    assert state.proxy_port() == 29999, "else the idle supervisor"
    state.idle.proc.signal(signal.SIGTERM)
    assert state.proxy_port() is None, "a Strata replica is never a metadata source"

    state.mark_loaded("A", 10.0)
    state.touch("A", 20.0)
    state.mark_loaded("S", 15.0)
    assert state.ages("lru") == {"A": 20.0, "S": 15.0}
    assert state.ages("fifo") == {"A": 10.0, "S": 15.0}
    state.forget("A")
    assert state.ages("lru") == {"S": 15.0}
    state.clear()
    assert not state.replicas and state.idle is None and not state.times
