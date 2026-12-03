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
from core.inproc import FakeClock, FakeWorld, write_inproc_configs
from replicas import Placement, detect_num_gpus
from scheduler import ModelLeased, Scheduler, Status

pytestmark = pytest.mark.stateful

MODELS: dict[str, dict[str, Any]] = {
    "A": {"instances": 1, "gpus": [0]},
    "B": {"instances": 1, "gpus": [0]},
    "C": {"instances": 1, "gpus": [1]},
    "S": {"instances": 1, "gpus": [1], "engine": "strata"},
}


class Harness:
    def __init__(self, models: dict[str, dict[str, Any]] = MODELS, settings: dict[str, Any] | None = None) -> None:
        self.work_dir = Path(tempfile.mkdtemp(prefix="sched-"))
        self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)
        self.world = FakeWorld()
        self.clock = FakeClock()
        router_path, models_dir = write_inproc_configs(self.work_dir, models, settings)
        loaded = load_config(str(router_path), str(models_dir))
        placement = Placement.from_config(loaded, detect_num_gpus(loaded))
        self.sched = Scheduler(loaded, placement,
                               spawner=self.world.spawn, transport=self.world.transport, clock=self.clock)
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


def test_load_unload_and_nothing_runs_unloaded(h: Harness) -> None:
    """start spawns nothing; a load spawns its replica; unload leaves no process at all"""
    view = h.sched.inspect()
    assert not view["replicas"] and not h.world.children, "nothing is spawned while nothing is loaded"
    assert h.run(h.sched.load_model("A")) is True
    view = h.sched.inspect()
    assert [r["model"] for r in view["replicas"].values()] == ["A"]
    assert all(r["ready"] and r["alive"] for r in view["replicas"].values())
    assert h.sched.gpu_statuses() == {0: "idle", 1: "idle"}
    h.run(h.sched.unload_model("A"))
    view = h.sched.inspect()
    assert not view["replicas"] and not h.world.alive()
    assert all(not g["writer"] and g["readers"] == 0 for g in view["gpus"].values())


def test_replica_preset_names_only_its_model(h: Harness) -> None:
    """A replica is handed a preset naming only its model: engine defaults as [*], its [args] as its section"""
    assert h.run(h.sched.load_model("A")) is True
    child = next(c for c in h.world.alive() if c.kind == "llama")
    preset = Path(child.cmd[child.cmd.index("--models-preset") + 1])
    assert preset.read_text().splitlines()[1:] == [
        "[*]", "jinja = true", "[A]", "model = /models/A.gguf", "c = 1024", "np = 2"]
    assert "--no-models-autoload" in child.cmd
    assert set(child.app.state.presets) == {"A"}
    h.run(h.sched.stop())
    assert not preset.exists() and not preset.parent.exists(), "stop() removes the generated presets"
    h.run(h.sched.start())


def test_modelless_request_with_nothing_loaded_asks_for_a_model(h: Harness) -> None:
    """No idle supervisor answers a request naming no model: it fails with 'specify a model'"""
    fut = send_modelless(h)
    h.wait_for(fut, timeout=5.0)
    assert isinstance(fut.exception(), RuntimeError) and "specify a model" in str(fut.exception())
    assert not h.world.children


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
    assert not view["replicas"] and not h.world.alive()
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
        assert not h.sched.inspect()["replicas"]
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


def test_concurrent_loads_on_disjoint_gpus_get_distinct_ports(h: Harness) -> None:
    """Two loads running at once (disjoint leases) must not be handed the same replica port"""
    ops = [h.loop.create_task(h.sched.load_model("A")), h.loop.create_task(h.sched.load_model("C"))]
    h.run(asyncio.wait_for(asyncio.gather(*ops), 10.0))
    view = h.sched.inspect()
    assert sorted(r["model"] for r in view["replicas"].values()) == ["A", "C"]
    assert len(view["replicas"]) == 2 and not h.sched.state.reserved
    assert all(c.port in view["replicas"] for c in h.world.alive())


def test_a_load_on_an_inactive_router_starts_the_owner(h: Harness) -> None:
    """A /models/load after /router/stop spawns replicas the owner tracks, not orphans"""
    assert h.run(h.sched.stop()) is True
    assert h.sched.status is Status.INACTIVE
    assert h.run(h.sched.load_model("A")) is True
    assert h.sched.status is Status.IDLE and h.sched._tg is not None
    assert h.sched.state.loaded_models() == {"A"}


def test_requests_and_loads_during_stop_are_refused_not_lost(h: Harness) -> None:
    """While stopping, a new load is refused and a new request fails at once instead of being wiped"""
    h.world.hold_chat("A")
    first = h.send("A")
    h.settle()
    assert h.sched.inspect()["forwarding"] == 1
    stop = h.loop.create_task(h.sched.stop())
    h.run(asyncio.sleep(0)) # one tick: stop() has begun and is waiting on the owner's cancellation
    assert h.sched.status is Status.STOPPING
    with pytest.raises(RuntimeError, match="stopping"):
        h.run(h.sched.load_model("B"))
    late = h.send("B")
    assert late.done() and isinstance(late.exception(), RuntimeError)
    h.run(asyncio.wait_for(stop, 10.0))
    # The non-streaming forward cancelled by stop() answered its future instead of leaving it pending.
    assert first.done() and isinstance(first.exception(), RuntimeError)
    h.run(h.sched.start())


def test_in_flight_request_at_stop_gets_an_answer_but_an_abandoned_one_stays_quiet(h: Harness) -> None:
    """A client that left (cancel_request) gets no exception set; a stop() cancel does answer"""
    h.world.hold_chat("A")
    gone = h.send("A")
    h.run(asyncio.wait_for(h.world.chats_parked("A"), 10.0))
    forward = h.sched._forwards[gone]
    h.sched.cancel_request(gone)
    h.run(asyncio.wait_for(asyncio.wait({forward}), 10.0)) # its cleanup has run, however slow the loop
    assert not gone.done(), "an abandoned future is left alone (nobody reads it)"
    view = h.sched.inspect()
    assert view["forwarding"] == 0
    assert all(r["inflight"] == 0 for r in view["replicas"].values()) and view["gpus"][0]["readers"] == 0


def test_a_client_gone_while_its_model_loads_is_not_forwarded(h: Harness) -> None:
    """
    A request whose model the scheduler loads inline is in neither the queue nor the forwards
    until the load returns, so cancel_request used to find nothing and the request was forwarded
    after the load, generating for nobody on a slot and GPU 0's reader. The load itself goes on.
    Found making the test above deterministic: its 20 ms settle sometimes ended mid-load.
    """
    h.world.hold_load("A")
    h.world.hold_chat("A")
    gone = h.send("A")
    h.run(asyncio.wait_for(h.world.loads_parked("A"), 10.0))
    view = h.sched.inspect()
    assert view["queued"] == 0 and view["forwarding"] == 0, "popped for the load, not dispatched"
    h.sched.cancel_request(gone)
    h.world.release_load("A")
    after = h.send("A") # add_request waits out the inline load (it holds the request lock)
    h.run(asyncio.wait_for(h.world.chats_parked("A"), 10.0))
    assert set(h.sched._forwards) == {after}, "only the request whose client stayed is forwarded"
    h.world.release_chat("A")
    h.wait_for(after)
    assert after.result().status_code == 200
    assert not gone.done(), "an abandoned future is left alone (nobody reads it)"
    view = h.sched.inspect()
    assert all(r["inflight"] == 0 for r in view["replicas"].values()) and view["gpus"][0]["readers"] == 0


def test_submit_then_stop_in_the_same_iteration_does_not_hang(h: Harness) -> None:
    """A runner cancelled before its first step still settles the waiter with 'Router is stopping'"""
    op = h.loop.create_task(h.sched.load_model("A"))
    stop = h.loop.create_task(h.sched.stop())
    h.run(asyncio.wait_for(stop, 10.0))
    with pytest.raises(RuntimeError, match="stopping"):
        h.run(asyncio.wait_for(op, 5.0))
    assert not h.world.alive()
    h.run(h.sched.start())


def test_stop_right_after_start_leaves_nothing(h: Harness) -> None:
    """A stop() racing start() leaves no child and an inactive scheduler"""
    assert h.run(h.sched.stop()) is True
    start = h.loop.create_task(h.sched.start())
    stop = h.loop.create_task(h.sched.stop())
    h.run(asyncio.wait_for(asyncio.gather(start, stop, return_exceptions=True), 10.0))
    h.settle()
    assert not h.world.alive(), [c.kind for c in h.world.alive()]
    assert not h.sched.state.replicas
    h.run(h.sched.start())


def test_unknown_model_request_fails_without_evicting(h: Harness) -> None:
    """A request for a model not in config fails with ValueError and plans nothing"""
    first = h.send("A")
    h.wait_for(first)
    bad = h.run(h.sched.add_request({"path": "/v1/chat/completions", "method": "POST", "body": "{}",
                                     "headers": {}, "is_streaming": False, "model": "Nope"}))
    h.wait_for(bad)
    assert isinstance(bad.exception(), ValueError)
    assert h.sched.state.loaded_models() == {"A"}, "GPU 0's resident must not have been evicted"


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


def send_modelless(h: Harness) -> asyncio.Future:
    """A chat completion whose body names no model"""
    body = {"messages": [{"role": "user", "content": "ping"}], "stream": False}
    return h.run(h.sched.add_request({
        "path": "/v1/chat/completions", "method": "POST", "body": json.dumps(body),
        "headers": {"content-type": "application/json"}, "is_streaming": False,
    }))


def test_modelless_request_during_a_load_takes_no_reader(h: Harness) -> None:
    """
    With only a loading replica tracked, a request naming no model has nowhere ready to go.
    It used to be sent to the loading replica holding a shared lease on every GPU: GPU 0's
    reader with nothing in flight there, and GPU 1's waiting on the load's writer, so any
    load or unload on GPU 0 waited out an unrelated load. Found by the two-per-GPU machine.
    """
    h.world.hold_load("C")
    op = h.loop.create_task(h.sched.load_model("C"))
    h.settle()
    assert h.sched.inspect()["gpus"][1]["writer"]
    fut = send_modelless(h)
    h.settle()
    view = h.sched.inspect()
    assert fut.done() and "specify a model" in str(fut.exception())
    assert view["gpus"][0]["readers"] == 0 and view["gpus"][1]["readers"] == 0
    assert all(r["inflight"] == 0 for r in view["replicas"].values())
    h.world.release_load("C")
    h.run(asyncio.wait_for(op, 10.0))
    assert h.sched.state.loaded_models() == {"C"}


def test_modelless_request_goes_to_a_ready_replica_on_its_own_gpus(h: Harness) -> None:
    """
    A request naming no model is served by a ready replica and leases only its GPUs. A's
    load is held so its replica takes the lower port; the old pick (least busy, then lowest
    port, ready or not) chose it and waited on GPU 0's writer until A finished loading.
    """
    h.world.hold_load("A")
    op = h.loop.create_task(h.sched.load_model("A"))
    h.settle()
    assert h.run(h.sched.load_model("C")) is True
    view = h.sched.inspect()
    port_a = next(p for p, r in view["replicas"].items() if r["model"] in (None, "A"))
    port_c = next(p for p, r in view["replicas"].items() if r["model"] == "C")
    assert port_a < port_c and view["gpus"][0]["writer"]
    fut = send_modelless(h)
    h.wait_for(fut, timeout=5.0)
    assert fut.done() and fut.exception() is None, "served while A is still loading"
    view = h.sched.inspect()
    assert view["gpus"][0]["readers"] == 0 and view["gpus"][1]["readers"] == 0
    h.world.release_load("A")
    h.run(asyncio.wait_for(op, 10.0))



# P2.7: the pinned set is a hard input to the eviction planner, and the one conflict rule reads it

def test_planner_evicts_unpinned_first_and_names_a_conflict_only_when_it_must() -> None:
    """Two residents allowed on GPU 0: a pinned model is passed over even when it is the oldest"""
    h = Harness(models={**MODELS, "E": {"instances": 1, "gpus": [0]}}, settings={"MAX_MODELS_PER_GPU": 2})
    try:
        for model in ("A", "B"):
            assert h.run(h.sched.load_model(model)) is True
        h.sched.state.touch("A", 1.0) # A is the oldest by last use: lru picks it
        h.sched.state.touch("B", 2.0)
        resident = h.sched.state.loaded_models()
        assert resident == {"A", "B"}
        assert h.sched._plan_evictions("E", resident) == {"A"}
        assert h.sched._plan_evictions("E", resident, {"A"}) == {"B"}, "the pinned model went first"
        assert h.sched.lease_conflicts("E", resident, {"A"}) == set(), "an unpinned resident frees the room"
        assert h.sched.lease_conflicts("E", resident, {"A", "B"}) == {"A"}
        assert h.sched.lease_conflicts("A", resident, {"B"}) == set(), "a resident model evicts nothing"
        assert h.sched.lease_conflicts("C", resident, {"A", "B"}) == set(), "other GPUs are untouched"
        # A lease reserves its model's place whether or not it is loaded.
        assert h.sched.lease_conflicts("E", set(), {"A", "B"}) == {"A"}
        assert h.sched.lease_conflicts("E", set(), {"A"}) == set()
        h.run(h.sched.acquire_lease("A", "esa:a", 60.0))
        h.run(h.sched.acquire_lease("B", "esa:b", 60.0))
        with pytest.raises(ModelLeased) as err:
            h.run(h.sched.load_model("E"))
        assert {c["holder"] for c in err.value.conflicts} == {"esa:a"}
        assert h.sched.state.loaded_models() == {"A", "B"}
    finally:
        h.close()


def test_strata_slots_are_the_engines(h: Harness) -> None:
    """model_snapshot's slots for a Strata model come from StrataRef.slots: a JSON without parallel runs one at a time."""
    assert h.sched._slots("S") == 1
    assert h.sched._slots("A") == 2 # np 2 x 1 instance
