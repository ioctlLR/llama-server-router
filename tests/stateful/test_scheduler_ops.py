"""
The new scheduler module driven directly over the fake world

These pin what P2 changes about the operations (not the decisions): load
failures carry the worker's own error line, a cancel while a forward waits for
the GPU lock still gives the replica's slot back, a missing executable is a
readable failure, and stop() leaves nothing behind.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

import pytest

from config import load_config
from core.inproc import FakeWorld, write_inproc_configs
from replicas import Placement, detect_num_gpus
from scheduler import Scheduler, Status

pytestmark = pytest.mark.stateful

MODELS: dict[str, dict[str, Any]] = {
    "A": {"num_instance": 1, "gpus": [0]},
    "B": {"num_instance": 1, "gpus": [0]},
    "S": {"num_instance": 1, "gpus": [1], "engine": "strata"},
}


class Harness:
    def __init__(self, models: dict[str, dict[str, Any]] = MODELS, settings: dict[str, Any] | None = None) -> None:
        self.work_dir = Path(tempfile.mkdtemp(prefix="sched-"))
        self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)
        self.world = FakeWorld()
        config_path, presets_path = write_inproc_configs(self.work_dir, models, settings)
        loaded = load_config(str(config_path), str(presets_path))
        placement = Placement.from_config(loaded.router, detect_num_gpus(loaded.router))
        self.sched = Scheduler(loaded.router, str(presets_path), placement,
                               spawner=self.world.spawn, transport=self.world.transport)
        self.run(self.sched.start())

    def run(self, coro: Any) -> Any:
        return self.loop.run_until_complete(coro)

    def settle(self, seconds: float = 0.02) -> None:
        self.run(asyncio.sleep(seconds))

    def send(self, model: str, stream: bool = False) -> asyncio.Future:
        body = {"model": model, "messages": [{"role": "user", "content": "ping"}], "stream": stream}
        return self.run(self.sched.add_request({
            "path": "/v1/chat/completions", "method": "POST", "body": json.dumps(body),
            "headers": {"content-type": "application/json"}, "is_streaming": stream, "model": model,
        }))

    def wait_for(self, *futures: asyncio.Future, timeout: float = 10.0) -> None:
        async def go() -> None:
            await asyncio.wait_for(asyncio.gather(*futures, return_exceptions=True), timeout)
            while self.sched.inspect()["forwarding"]:
                await asyncio.sleep(0.005)
        self.run(go())

    def close(self) -> None:
        try:
            assert self.run(self.sched.stop()) is True
            assert not self.world.alive(), "children survived stop()"
            assert self.sched.status is Status.INACTIVE
        finally:
            pending = [t for t in asyncio.all_tasks(self.loop) if not t.done()]
            for task in pending:
                task.cancel()
            if pending:
                self.run(asyncio.gather(*pending, return_exceptions=True))
            self.loop.close()
            shutil.rmtree(self.work_dir, ignore_errors=True)


@pytest.fixture
def h() -> Harness:
    harness = Harness()
    try:
        yield harness
    finally:
        harness.close()


def test_load_unload_and_the_idle_supervisor(h: Harness) -> None:
    """start brings the idle supervisor; a load replaces it with a replica; unload brings it back"""
    view = h.sched.inspect()
    assert view["idle"]["alive"] and not view["replicas"]
    assert h.run(h.sched.load_model("A")) is True
    view = h.sched.inspect()
    assert not view["idle"]["alive"]
    assert [r["model"] for r in view["replicas"].values()] == ["A"]
    assert all(r["ready"] and r["alive"] for r in view["replicas"].values())
    assert h.sched.gpu_statuses() == {0: "idle", 1: "idle"}
    h.run(h.sched.unload_model("A"))
    view = h.sched.inspect()
    assert view["idle"]["alive"] and not view["replicas"]
    assert all(not g["writer"] and g["readers"] == 0 for g in view["gpus"].values())


def test_a_request_loads_serves_and_is_recorded(h: Harness) -> None:
    fut = h.send("A")
    h.wait_for(fut)
    assert fut.result().status_code == 200
    assert fut.result().json()["choices"][0]["message"]["content"] == "fake reply from A"
    assert h.sched.state.loaded_models() == {"A"}
    assert h.sched.state.times["A"].last_used is not None


def test_failed_load_reports_the_workers_error_line(h: Harness) -> None:
    """A worker flagged failed in /models surfaces its stderr line, not a guess at the cause"""
    h.world.fail_loads["B"] = "invalid device: Vulkan1"
    with pytest.raises(RuntimeError) as err:
        h.run(h.sched.load_model("B"))
    message = str(err.value)
    assert "invalid device: Vulkan1" in message
    assert "CUDA OOM" not in message
    assert "exit_code 1" in message
    view = h.sched.inspect()
    assert not any(g["writer"] for g in view["gpus"].values()), "the failed load released GPU 0"
    assert not view["replicas"] and view["idle"]["alive"]
    # One attempt only: a deterministic failure is not retried (START_RETRIES is 2 here).
    assert sum(1 for c in h.world.children.values() if c.kind == "llama") == 1


def test_strata_exit_before_healthy_reports_its_line(h: Harness) -> None:
    """Strata loads before it listens: an early exit is the load failing, with its own words"""
    h.world.die_on_spawn["S"] = (1, "ERROR expert cache: cudaMalloc failed, 31 GiB short, add --vram-reserve-mib")
    with pytest.raises(RuntimeError) as err:
        h.run(h.sched.load_model("S"))
    assert "cudaMalloc failed" in str(err.value) and "exited (code 1)" in str(err.value)
    assert sum(1 for c in h.world.children.values() if c.kind == "strata") == 1, "not retried"
    assert h.sched.gpu_statuses() == {0: "idle", 1: "idle"}


def test_missing_executable_is_a_readable_failure() -> None:
    """A spawner that cannot exec the command fails the load with the OS error, not an exception group"""
    h = Harness()
    try:
        async def no_such_binary(cmd, env, mode):
            raise FileNotFoundError(2, "No such file or directory", cmd[0])
        h.sched._spawner = no_such_binary
        with pytest.raises(RuntimeError, match="could not be spawned"):
            h.run(h.sched.load_model("A"))
        assert h.sched.inspect()["idle"]["alive"]
    finally:
        h.close()


def test_cancel_while_waiting_for_the_gpu_lock_frees_the_slot() -> None:
    """
    With two models allowed per GPU, a load of B holds GPU 0's writer while A keeps serving;
    a request for A dispatched meanwhile waits for the reader lock. Cancelling it there must
    still give A's replica its in-flight slot back, or GPU 0 reads "serving" forever and every
    later load on it is deferred until QUEUE_FORCE_LOAD_TIMEOUT. (The old forwarders leaked it.)
    """
    h = Harness(settings={"MAX_MODELS_PER_GPU": 2})
    try:
        first = h.send("A")
        h.wait_for(first)
        h.world.hold_load("B")
        op = h.loop.create_task(h.sched.load_model("B"))
        h.settle()
        assert h.sched.inspect()["gpus"][0]["writer"]
        waiting = h.send("A")
        h.settle()
        view = h.sched.inspect()
        port_a = next(p for p, r in view["replicas"].items() if r["model"] == "A")
        assert view["replicas"][port_a]["inflight"] == 1 and view["gpus"][0]["readers"] == 0
        h.sched.cancel_request(waiting)
        h.settle()
        h.world.release_load("B")
        h.run(asyncio.wait_for(op, 10.0))
        view = h.sched.inspect()
        assert view["replicas"][port_a]["inflight"] == 0, "the cancelled forward must release its slot"
        assert view["gpus"][0]["readers"] == 0 and not view["gpus"][0]["writer"]
        assert h.sched.gpu_statuses() == {0: "idle", 1: "idle"}
        assert h.sched.state.loaded_models() == {"A", "B"}
    finally:
        h.close()


def test_stop_cancels_a_submitted_load(h: Harness) -> None:
    """A load in flight when the router stops ends as 'Router is stopping', and nothing survives"""
    h.world.hold_load("A")
    op = h.loop.create_task(h.sched.load_model("A"))
    h.settle()
    assert h.sched.inspect()["gpus"][0]["writer"]
    assert h.run(h.sched.stop()) is True
    with pytest.raises(RuntimeError, match="stopping"):
        h.run(asyncio.wait_for(op, 5.0))
    assert not h.world.alive()
    h.run(h.sched.start()) # the fixture's close() stops it again
