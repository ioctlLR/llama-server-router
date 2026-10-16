"""
Stateful tests over the scheduler: load / evict / crash / cancel in any order

Hypothesis drives the real LLMRouter in-process (core.inproc) through random
sequences of requests, cancels, explicit loads and unloads, replica crashes,
held loads, held generations and failed loads, and checks after every step the
invariants the scheduler's prose promises:

- a GPU is marked swapping exactly while a load or unload holds its exclusive
  lock, so no GPU stays "swapping" after its operation ends;
- a shared lease on a GPU belongs to a request in flight on a replica pinned to
  that GPU: no lease without a lock, no lock without a request;
- a replica that has ports but is not yet hosting its model exists only under a
  load's exclusive lock: no model has ports without a lease;
- every child the router spawned is one it still tracks (no orphans), masked to
  its model's GPUs, and signalled the way it was spawned (session group for
  Strata, leader only for llama.cpp); a llama.cpp child was handed a preset
  naming its own model and no other (engine defaults as [*], its [args] as its
  section);
- once everything is released and drained, no lock, lease, swap or request is
  left behind, nothing at all runs while no model is loaded, and router.stop()
  leaves no child alive.

The explicit tests at the bottom pin the sequences the plan calls out: a client
that cancels while its model is loading, a crash that reloads on the next
request, and a Strata replica killed as a process group.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

import pytest
from hypothesis import HealthCheck, event, settings
from hypothesis import strategies as st
from hypothesis.stateful import Bundle, RuleBasedStateMachine, consumes, invariant, rule

from core.inproc import FakeWorld, LoadEventChecks, Snapshot, snapshot, write_inproc_configs
from router import LLMRouter

pytestmark = pytest.mark.stateful

# Two GPUs, one resident model per GPU. A has two replicas; D spans both GPUs
# (so loading it evicts on both); S runs on Strata (own session, no /models/load).
MODELS: dict[str, dict[str, Any]] = {
    "A": {"instances": 2, "gpus": [0]},
    "B": {"instances": 1, "gpus": [0]},
    "C": {"instances": 1, "gpus": [1]},
    "D": {"instances": 1, "gpus": [0, 1]},
    "S": {"instances": 1, "gpus": [1], "engine": "strata"},
}
MODEL_IDS = sorted(MODELS)
SETTLE = 0.015 # seconds the loop runs after a step; polls are 1 ms
QUIET_TIMEOUT = 10.0


class Req:
    """A request the machine sent: its model and the future add_request returned"""

    def __init__(self, model: str | None, stream: bool, future: asyncio.Future) -> None:
        self.model = model
        self.stream = stream
        self.future = future
        self.abandoned = False # cancel_request was called: the client left and nothing resolves the future

    def __repr__(self) -> str:
        return f"Req({self.model}, stream={self.stream}, done={self.future.done()})"


class InprocRouter:
    """
    One in-process router over a fresh fake world, on its own event loop

    Shared by the state machine and the explicit tests below.
    """

    def __init__(self, models: dict[str, dict[str, Any]] = MODELS,
                 settings_overrides: dict[str, Any] | None = None) -> None:
        self.work_dir = Path(tempfile.mkdtemp(prefix="inproc-router-"))
        self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)
        self.world = FakeWorld()
        router_path, models_dir = write_inproc_configs(self.work_dir, models, settings_overrides)
        self.router = LLMRouter(str(router_path), str(models_dir),
                                spawner=self.world.spawn, transport=self.world.transport)
        self.router._history_db_path = str(self.work_dir / "history.db")
        self.run(self.router.start())

    def run(self, coro: Any) -> Any:
        return self.loop.run_until_complete(coro)

    def settle(self, seconds: float = SETTLE) -> None:
        self.run(asyncio.sleep(seconds))

    def send(self, model: str | None, stream: bool = False) -> Req:
        body: dict[str, Any] = {"messages": [{"role": "user", "content": "ping"}], "stream": stream}
        envelope: dict[str, Any] = {
            "path": "/v1/chat/completions", "method": "POST", "body": json.dumps(body),
            "headers": {"content-type": "application/json"}, "is_streaming": stream,
        }
        if model is not None:
            body["model"] = model
            envelope["body"] = json.dumps(body)
            envelope["model"] = model
        future = self.run(self.router.add_request(envelope))
        return Req(model, stream, future)

    def crash(self, port: int) -> None:
        self.world.by_port[port].crash()
        self.reconciled_since_crash = False

    def snapshot(self) -> Snapshot:
        return snapshot(self.router)

    def close(self, reqs: list[Req] = ()) -> None:
        try:
            self.run(self.router.stop())
            for req in reqs:
                if req.future.done() and not req.future.cancelled():
                    req.future.exception()
            assert not self.world.alive(), f"children survived stop(): {[c.pid for c in self.world.alive()]}"
        finally:
            pending = [t for t in asyncio.all_tasks(self.loop) if not t.done()]
            for task in pending:
                task.cancel()
            if pending:
                self.run(asyncio.gather(*pending, return_exceptions=True))
            self.loop.close()
            shutil.rmtree(self.work_dir, ignore_errors=True)


def wait_quiet(ctx: InprocRouter, ops: list[asyncio.Task], reqs: list[Req]) -> Snapshot:
    """
    Runs the loop until every operation, request and lock has settled

    Raises:
        AssertionError: If the router is still busy after QUIET_TIMEOUT (a hang)
    """
    async def until_quiet() -> Snapshot:
        deadline = asyncio.get_event_loop().time() + QUIET_TIMEOUT
        while True:
            snap = snapshot(ctx.router)
            if (all(t.done() for t in ops) and all(r.future.done() or r.abandoned for r in reqs)
                    and snap.queued == 0 and snap.forwarding == 0
                    and not any(g.writer or g.readers for g in snap.gpus.values())):
                return snap
            assert asyncio.get_event_loop().time() < deadline, f"router never went quiet: {snap}"
            await asyncio.sleep(0.01)

    snap = ctx.run(until_quiet())
    # Retrieve outcomes, so a failed load or request is not an unraised-exception warning.
    for task in ops:
        if not task.cancelled():
            task.exception()
    for req in reqs:
        if req.future.done() and not req.future.cancelled():
            req.future.exception()
    return snap


def check_invariants(ctx: InprocRouter) -> None:
    """The invariants that hold at every instant the loop is parked"""
    router = ctx.router
    snap = ctx.snapshot()
    model_gpus: dict[str, list[int]] = router.model_gpus

    # Swapping is the exclusive lock, held and released together.
    for g, view in snap.gpus.items():
        assert view.swapping == view.writer, f"gpu {g}: swapping={view.swapping} writer={view.writer}"
        assert view.readers >= 0

    # A shared lease belongs to a request in flight on a replica pinned to that GPU.
    for g, view in snap.gpus.items():
        inflight = sum(r.inflight for r in snap.replicas.values()
                       if r.model is not None and g in model_gpus[r.model])
        assert view.readers <= inflight, f"gpu {g}: {view.readers} readers for {inflight} in flight"

    # A replica with ports but no model yet is a load in progress under its lock.
    for port, rep in snap.replicas.items():
        if rep.model is None:
            assert any(v.writer for v in snap.gpus.values()), f"port {port} spawned with no load in progress"
            child = ctx.world.by_port[port]
            if child.model is not None:
                for g in model_gpus[child.model]:
                    assert snap.gpus[g].writer, f"port {port} loading {child.model} without gpu {g} locked"

    # No orphans: every live child is a tracked replica.
    tracked = {r.pid for r in snap.replicas.values()}
    for child in ctx.world.alive():
        assert child.pid in tracked, f"live {child.kind} pid {child.pid} on port {child.port} is untracked"

    # Each child carries the mask of the model it hosts and the signalling mode it was spawned with,
    # and a llama.cpp child knows one model only: the preset it was handed holds the engine
    # defaults as [*] and one model section, never a second model or one merged section.
    for child in ctx.world.children.values():
        assert child.session == (child.kind == "strata")
        if child.kind == "llama":
            preset = child.cmd[child.cmd.index("--models-preset") + 1]
            headers = [line for line in Path(preset).read_text().splitlines() if line.startswith("[")]
            assert headers[:-1] in ([], ["[*]"]) and headers[-1] != "[*]", f"pid {child.pid} preset sections {headers}"
            named = set(child.app.state.presets)
            assert len(named) == 1, f"pid {child.pid} was handed a preset naming {sorted(named)}"
            if child.model is not None:
                assert named == {child.model}, f"pid {child.pid} hosts {child.model} from a preset for {named}"
        if child.model is not None:
            mask = ",".join(str(g) for g in model_gpus[child.model])
            assert child.env["CUDA_VISIBLE_DEVICES"] == mask and child.env["HIP_VISIBLE_DEVICES"] == mask
            if child.kind == "strata":
                assert child.cmd[child.cmd.index("--gpu") + 1] == mask


class SchedulerMachine(RuleBasedStateMachine):
    requests: Bundle[Req] = Bundle("requests")
    SETTINGS: dict[str, Any] = {}

    def __init__(self) -> None:
        super().__init__()
        self.ctx = InprocRouter(settings_overrides=self.SETTINGS)
        self.ops: list[asyncio.Task] = []
        self.reqs: list[Req] = []
        # P3.5-2: the loads rows this sequence records are part of the state the machine checks
        self.recorder = LoadEventChecks(self.ctx.router, self.ctx.world, self.ctx.loop)

    @rule(target=requests, model=st.one_of(st.sampled_from(MODEL_IDS), st.none()), stream=st.booleans())
    def send_request(self, model: str | None, stream: bool) -> Req:
        req = self.ctx.send(model, stream)
        self.reqs.append(req)
        self.ctx.settle()
        return req

    @rule(req=consumes(requests))
    def cancel_request(self, req: Req) -> None:
        self.ctx.router.cancel_request(req.future)
        req.abandoned = True
        self.ctx.settle()

    @rule(model=st.sampled_from(MODEL_IDS))
    def api_load(self, model: str) -> None:
        self.ops.append(self.ctx.loop.create_task(self.ctx.router.load_model(model)))
        self.ctx.settle()

    @rule(model=st.sampled_from(MODEL_IDS))
    def api_unload(self, model: str) -> None:
        self.ops.append(self.ctx.loop.create_task(self.ctx.router.unload_model(model)))
        self.ctx.settle()

    @rule(data=st.data())
    def crash_replica(self, data: st.DataObject) -> None:
        live = sorted(c.port for c in self.ctx.world.alive())
        if not live:
            return
        self.ctx.crash(data.draw(st.sampled_from(live)))
        self.ctx.settle()

    @rule(model=st.sampled_from(MODEL_IDS), hold=st.booleans())
    def gate_load(self, model: str, hold: bool) -> None:
        if hold:
            self.ctx.world.hold_load(model)
        else:
            self.ctx.world.release_load(model)
        self.ctx.settle()

    @rule(model=st.sampled_from(MODEL_IDS), hold=st.booleans())
    def gate_chat(self, model: str, hold: bool) -> None:
        if hold:
            self.ctx.world.hold_chat(model)
        else:
            self.ctx.world.release_chat(model)
        self.ctx.settle()

    @rule(model=st.sampled_from(MODEL_IDS), fail=st.booleans())
    def failing_load(self, model: str, fail: bool) -> None:
        if fail:
            self.ctx.world.fail_loads[model] = "invalid device: Vulkan1"
        else:
            self.ctx.world.fail_loads.pop(model, None)

    @rule()
    def drain(self) -> None:
        """Releases everything and checks nothing is left behind once the router is quiet"""
        self.ctx.world.release_all()
        snap = wait_quiet(self.ctx, self.ops, self.reqs)
        assert all(r.inflight == 0 for r in snap.replicas.values()), snap
        assert not any(g.swapping for g in snap.gpus.values()), snap
        loaded = self.ctx.run(self.ctx.router.get_loaded_models()) # reaps dead replicas, as /router/models does
        snap = self.ctx.snapshot()
        assert all(r.alive and r.model is not None for r in snap.replicas.values()), snap
        if not loaded:
            # With nothing loaded, no engine process runs at all (P2.5: no idle supervisor).
            alive = [(c.kind, c.port) for c in self.ctx.world.alive()]
            assert not alive, f"nothing loaded but children alive: {alive}"
        self.recorder.check_resident_times() # times tracks residents, once everything has settled
        self.ops.clear()
        event(f"loaded after drain: {len(loaded)}")

    @invariant()
    def always(self) -> None:
        check_invariants(self.ctx)
        self.recorder.check()

    def teardown(self) -> None:
        spawned = list(self.ctx.world.children.values())
        event(f"replicas spawned: {min(len(spawned), 6)}")
        event(f"replicas killed by the router: {min(sum(1 for c in spawned if c.signals), 6)}")
        event(f"crashed: {min(sum(1 for c in spawned if c.returncode == 137), 3)}")
        for op in self.ops:
            if op.done() and not op.cancelled():
                op.exception() # a load that failed before any drain retrieved it is not an unraised-exception warning
        self.ctx.close(self.reqs)


class TwoPerGpuMachine(SchedulerMachine):
    """The same rules with two residents allowed per GPU, so loads and generations overlap on one GPU"""
    SETTINGS = {"MAX_MODELS_PER_GPU": 2}


MACHINE_SETTINGS = settings(
    max_examples=40, stateful_step_count=25, deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)
TestSchedulerInvariants = SchedulerMachine.TestCase
TestSchedulerInvariants.settings = MACHINE_SETTINGS
TestTwoPerGpuInvariants = TwoPerGpuMachine.TestCase
TestTwoPerGpuInvariants.settings = MACHINE_SETTINGS


# Explicit sequences the plan names.

@pytest.fixture
def ctx() -> InprocRouter:
    router = InprocRouter()
    try:
        yield router
    finally:
        router.close()


def test_cancel_while_model_is_loading(ctx: InprocRouter) -> None:
    """A client leaving mid-load does not leak a lease, a lock or a swap; the load still lands"""
    ctx.world.hold_load("B")
    req = ctx.send("B")
    ctx.settle()
    snap = ctx.snapshot()
    assert snap.gpus[0].writer and snap.gpus[0].swapping, "the load should hold GPU 0"
    assert any(r.model is None or r.model == "B" for r in snap.replicas.values())

    ctx.router.cancel_request(req.future)
    req.abandoned = True
    ctx.settle()
    check_invariants(ctx)
    ctx.world.release_load("B")
    snap = wait_quiet(ctx, [], [req])
    check_invariants(ctx)
    assert not req.future.done(), "not forwarded after the load: its client left"
    assert not snap.gpus[0].writer and not snap.gpus[0].swapping
    assert {r.model for r in snap.replicas.values()} == {"B"}
    assert all(r.inflight == 0 for r in snap.replicas.values())


def test_cancel_in_flight_frees_the_lease(ctx: InprocRouter) -> None:
    """A dropped client mid-generation releases the replica slot and the reader lock"""
    ctx.world.hold_chat("A")
    req = ctx.send("A", stream=True)
    wait_until = lambda: ctx.snapshot().gpus[0].readers == 1
    for _ in range(200):
        ctx.settle()
        if wait_until():
            break
    assert wait_until(), ctx.snapshot()
    ctx.router.cancel_request(req.future)
    snap = wait_quiet(ctx, [], [req])
    assert snap.gpus[0].readers == 0
    assert all(r.inflight == 0 for r in snap.replicas.values())
    check_invariants(ctx)


def test_crashed_replica_reloads_on_next_request(ctx: InprocRouter) -> None:
    """A dead replica is reaped and its model comes back on the next request"""
    first = ctx.send("C")
    wait_quiet(ctx, [], [first])
    port = next(iter(ctx.router.model_ports("C")))
    ctx.crash(port)
    second = ctx.send("C")
    snap = wait_quiet(ctx, [], [second])
    assert second.future.result().status_code == 200
    assert port not in snap.replicas or snap.replicas[port].alive
    assert {r.model for r in snap.replicas.values() if r.alive} == {"C"}
    check_invariants(ctx)


def test_failed_load_fails_the_request_and_frees_the_gpu(ctx: InprocRouter) -> None:
    """A worker that dies loading fails the request fast and leaves the GPU idle, not swapping"""
    ctx.world.fail_loads["B"] = "invalid device: Vulkan1"
    req = ctx.send("B")
    snap = wait_quiet(ctx, [], [req])
    with pytest.raises(RuntimeError):
        req.future.result()
    assert not snap.gpus[0].writer and not snap.gpus[0].swapping
    assert "B" not in {r.model for r in snap.replicas.values()}
    check_invariants(ctx)


def test_strata_replica_is_signalled_as_a_group(ctx: InprocRouter) -> None:
    """A Strata child is spawned in its own session and killed through killpg, never by pid alone"""
    req = ctx.send("S")
    wait_quiet(ctx, [], [req])
    child = next(c for c in ctx.world.alive() if c.kind == "strata")
    assert child.session
    op = ctx.loop.create_task(ctx.router.unload_model("S"))
    wait_quiet(ctx, [op], [])
    assert not child.alive and child.signals, "the Strata replica was not signalled"
    check_invariants(ctx)
