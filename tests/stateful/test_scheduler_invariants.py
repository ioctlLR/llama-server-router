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
  leaves no child alive;
- every live replica's command, preset and environment are what the current
  config would spawn it with (P2.6): a config reload, which edits a model's
  [openai] or [args], its gpus or instances, the engine env, a Strata JSON, or
  removes and restores a model file, never leaves a replica running from the
  config it replaced, and a refused reload (a bad file, a restart-only key, a
  mask key in an engine env) changes nothing; a reload whose new config makes a
  resident model's load fail rolls back to the config it replaced.

The explicit tests at the bottom pin the sequences the plan calls out: a client
that cancels while its model is loading, a crash that reloads on the next
request, a Strata replica killed as a process group, and the P2.6 reloads (an
[openai]-only edit loads nothing, an [args] edit reloads that model only, a bad
file changes nothing, a removed model's queued request fails as unknown).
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

from core import tomlw
from core.inproc import FakeClock, FakeWorld, LoadEventChecks, Snapshot, snapshot, write_inproc_configs, write_inproc_model
from config import ConfigError, RestartRequired
from replicas import llama_command, preset_ini, strata_command
from router import LLMRouter
from scheduler import UnknownModel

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
        self.clock = FakeClock()
        self.models = models
        router_path, models_dir = write_inproc_configs(self.work_dir, models, settings_overrides)
        self.router_path, self.models_dir = router_path, models_dir
        self.router = LLMRouter(str(router_path), str(models_dir),
                                spawner=self.world.spawn, transport=self.world.transport, clock=self.clock)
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

    # config edits, applied by reload()

    def model_file(self, model: str) -> Path:
        return self.models_dir / f"{model}.toml"

    def edit_model(self, model: str, change: Any) -> None:
        tomlw.edit(self.model_file(model), change)

    def edit_router(self, change: Any) -> None:
        tomlw.edit(self.router_path, change)

    def strata_json(self, model: str) -> Path:
        return self.work_dir / "strata" / f"{model}.json"

    def restore_model(self, model: str) -> None:
        write_inproc_model(self.work_dir, model, self.models[model])

    def reload(self) -> asyncio.Task:
        return self.loop.create_task(self.router.reload())

    def refused_reload(self) -> ConfigError:
        """
        Runs router.reload() up to its first await, which a refused reload never reaches

        Driven by hand, not on the loop, so nothing else runs while it reads and validates.
        """
        coro = self.router.reload()
        try:
            coro.send(None)
        except ConfigError as exc:
            return exc
        coro.close()
        raise AssertionError("the reload was not refused before it waited on anything")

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

    # Each child was spawned with the signalling mode its engine needs, and a llama.cpp child knows
    # one model only: the preset it was handed holds the engine defaults as [*] and one model
    # section, never a second model or one merged section.
    for child in ctx.world.children.values():
        assert child.session == (child.kind == "strata")
        if child.kind == "llama":
            named = set(child.app.state.presets)
            assert len(named) == 1, f"pid {child.pid} was handed a preset naming {sorted(named)}"
            if child.model is not None:
                assert named == {child.model}, f"pid {child.pid} hosts {child.model} from a preset for {named}"

    # Every live child runs from the current config (a reload swaps it only once the replicas it
    # affects are gone): the command, the preset and the environment, mask included, are exactly
    # what a spawn of its model would get now. A live child of a model the config no longer has
    # is a replica the reload left behind.
    config = router.config
    for child in ctx.world.alive():
        model = child.model if child.kind == "strata" else next(iter(child.app.state.presets))
        assert model in config.models, f"live pid {child.pid} serves {model}, which the config no longer has"
        cfg = config.models[model]
        mask = ",".join(str(g) for g in model_gpus[model])
        if child.kind == "llama":
            preset = child.cmd[child.cmd.index("--models-preset") + 1]
            assert child.cmd == llama_command(cfg.engine_cfg.binary, child.port, preset), f"pid {child.pid} {child.cmd}"
            assert Path(preset).read_text() == preset_ini(cfg), f"pid {child.pid} runs a preset the config replaced"
        else:
            assert child.cmd == strata_command(cfg, child.port, mask), f"pid {child.pid} {child.cmd}"
        assert child.env == router.placement.replica_env(model), f"pid {child.pid} env is not its model's now"
        assert child.env["CUDA_VISIBLE_DEVICES"] == mask and child.env["HIP_VISIBLE_DEVICES"] == mask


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
        # (reload, model, its fake-fail token, first pid it could spawn, world lines injected for model meanwhile)
        self.failing: list[tuple[asyncio.Task, str, str, int, set[str]]] = []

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
            for item in self.failing:
                if item[1] == model:
                    item[4].add("invalid device: Vulkan1")
        else:
            self.ctx.world.fail_loads.pop(model, None)

    @rule(kind=st.sampled_from(["openai", "args", "gpus", "instances", "engine_env", "strata_json",
                                "remove", "restore"]),
          model=st.sampled_from(MODEL_IDS), value=st.integers(1, 3))
    def reload_config(self, kind: str, model: str, value: int) -> None:
        """Edits the config on disk and reloads it (the edit lands whatever the router is doing)"""
        ctx = self.ctx
        path = ctx.model_file(model)
        strata = self.ctx.models[model].get("engine") == "strata"
        if kind == "remove":
            if not path.exists() or len(list(ctx.models_dir.glob("*.toml"))) <= 1:
                return
            path.unlink()
        elif kind == "restore":
            if path.exists():
                return
            ctx.restore_model(model)
        elif not path.exists():
            return
        elif kind == "openai":
            ctx.edit_model(model, lambda d: d.setdefault("openai", {}).__setitem__("max_output_tokens", 1000 * value))
        elif kind == "args" and not strata:
            ctx.edit_model(model, lambda d: d["args"].__setitem__("fake-note", value))
        elif kind in ("args", "strata_json") and strata:
            ctx.strata_json(model).write_text(json.dumps(
                {"model_name": model, "args": ["--native", f"/models/{model}.gguf"], "note": value}))
        elif kind == "strata_json":
            return
        elif kind == "gpus":
            ctx.edit_model(model, lambda d: d.__setitem__("gpus", [[0], [1], [0, 1]][value - 1]))
        elif kind == "instances":
            ctx.edit_model(model, lambda d: d.__setitem__("instances", value))
        elif kind == "engine_env":
            engine = "strata" if strata else "llama" # the model picks which engine's env is edited
            ctx.edit_router(lambda d: d["engines"][engine].setdefault("env", {}).__setitem__(
                "ROUTER_TEST_ENGINE_ENV", str(value)))
        self.ops.append(ctx.reload())
        event(f"reload: {kind}")
        self.ctx.settle()

    @rule(kind=st.sampled_from(["unknown_key", "restart_only", "mask_in_env"]), model=st.sampled_from(MODEL_IDS))
    def refused_reload(self, kind: str, model: str) -> None:
        """A reload the loader refuses leaves the running config, and every replica, as they were"""
        ctx = self.ctx
        target = ctx.model_file(model) if kind == "unknown_key" else ctx.router_path
        if not target.exists():
            return
        original = target.read_bytes()
        before = ctx.router.config
        if kind == "unknown_key":
            ctx.edit_model(model, lambda d: d.__setitem__("instance", 2))
        elif kind == "restart_only":
            ctx.edit_router(lambda d: d["router"].__setitem__("llm_base_port", d["router"]["llm_base_port"] + 1))
        else:
            ctx.edit_router(lambda d: d["engines"]["llama"].setdefault("env", {}).__setitem__(
                "CUDA_VISIBLE_DEVICES", "1"))
        try:
            exc = ctx.refused_reload()
        finally:
            target.write_bytes(original)
        assert isinstance(exc, RestartRequired) == (kind == "restart_only"), exc
        assert ctx.router.config is before, "a refused reload swapped the config"

    @rule(model=st.sampled_from([m for m in MODEL_IDS if MODELS[m].get("engine") != "strata"]))
    def failing_reload(self, model: str) -> None:
        """A reload whose new config fails the model's load (the preset's fake-fail); the file is put back after it read it"""
        ctx = self.ctx
        path = ctx.model_file(model)
        if not path.exists():
            return
        original = path.read_bytes()
        token = f"invalid device: Vulkan{len(self.failing) + 9}"
        ctx.edit_model(model, lambda d: d["args"].__setitem__("fake-fail", token))
        injected = {ctx.world.fail_loads[model]} if model in ctx.world.fail_loads else set()
        first_pid = ctx.world._next_pid
        op = ctx.reload()
        self.ops.append(op)
        self.failing.append((op, model, token, first_pid, injected))
        ctx.settle()
        path.write_bytes(original)

    def check_rollbacks(self) -> None:
        """A rolled-back reload leaves the config it replaced, never the one carrying its failing edit"""
        for item in list(self.failing):
            op, model, token, first_pid, injected = item
            if not op.done():
                continue
            self.failing.remove(item)
            if op.cancelled() or op.exception() is not None:
                continue
            result = op.result()
            if model in result.unloaded:
                assert result.rolled_back and model in result.failed, f"{model} failed its reload: {result}"
                reason = result.failed[model]
                if token not in reason:
                    # A world failure (failing_load) outranks the preset's fake-fail, so its line is the
                    # reason; the reload must still have spawned the model from the preset carrying token.
                    assert any(line in reason for line in injected), result.failed
                    assert any(c.pid >= first_pid and c.app.state.presets.get(model, {}).get("fail") == token
                               for c in self.ctx.world.children.values()), \
                        f"{model}'s reload never spawned it from its new preset"
            if result.rolled_back:
                kept = result.config.models.get(model)
                assert kept is None or kept.args.get("fake-fail") != token, "the rollback kept the failing config"
                event("reload: rolled back")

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
        self.check_rollbacks()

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


# P2.6: config reload

def _live_pids(ctx: InprocRouter, model: str) -> set[int]:
    return {c.pid for c in ctx.world.alive()
            if (c.model if c.kind == "strata" else next(iter(c.app.state.presets))) == model}


def _loaded(ctx: InprocRouter, *models: str) -> None:
    reqs = [ctx.send(m) for m in models]
    wait_quiet(ctx, [], reqs)
    assert {m for m in models} <= ctx.run(ctx.router.get_loaded_models())


def test_reload_openai_only_edit_loads_nothing(ctx: InprocRouter) -> None:
    """An [openai]-only edit applies at once: no unload, no spawn, no load row, the report changes"""
    _loaded(ctx, "A", "C")
    pids, spawned = {c.pid for c in ctx.world.alive()}, len(ctx.world.children)
    rows = len(ctx.run(ctx.router.get_loads()))
    ctx.edit_model("A", lambda d: d.setdefault("openai", {}).__setitem__("max_output_tokens", 4242))
    op = ctx.reload()
    wait_quiet(ctx, [op], [])
    result = op.result()
    assert result.diff.openai_only == {"A"} and not result.diff.affected
    assert result.unloaded == () and result.reloaded == ()
    assert {c.pid for c in ctx.world.alive()} == pids and len(ctx.world.children) == spawned
    assert not any(c.signals for c in ctx.world.children.values())
    assert len(ctx.run(ctx.router.get_loads())) == rows, "an [openai] edit recorded a load"
    report = {m["id"]: m for m in ctx.run(ctx.router.models_report())["data"]}
    assert report["A"]["max_output_tokens"] == 4242
    check_invariants(ctx)


def test_reload_args_edit_reloads_that_model_only(ctx: InprocRouter) -> None:
    """An [args] edit unloads and reloads that model, from the new preset; the others keep running"""
    _loaded(ctx, "A", "C")
    old_a, old_c = _live_pids(ctx, "A"), _live_pids(ctx, "C")
    ctx.edit_model("A", lambda d: d["args"].__setitem__("fake-note", 7))
    op = ctx.reload()
    wait_quiet(ctx, [op], [])
    result = op.result()
    assert result.diff.affected == {"A"} and result.unloaded == ("A",) and result.reloaded == ("A",)
    assert _live_pids(ctx, "C") == old_c and not any(ctx.world.children[p].signals for p in old_c)
    new_a = _live_pids(ctx, "A")
    assert len(new_a) == 2 and not new_a & old_a
    assert all(not ctx.world.children[p].alive for p in old_a)
    for pid in new_a:
        child = ctx.world.children[pid]
        assert "fake-note = 7" in Path(child.cmd[child.cmd.index("--models-preset") + 1]).read_text()
    rows = ctx.run(ctx.router.get_loads())
    assert [(r["model"], r["trigger"], r["outcome"]) for r in rows][0] == ("A", "reload", "ok")
    assert [r["model"] for r in rows if r["trigger"] == "reload"] == ["A"]
    check_invariants(ctx)


def test_reload_waits_out_in_flight_work_on_an_affected_model(ctx: InprocRouter) -> None:
    """The config swaps only once the affected model's in-flight request is done and its replicas are gone"""
    _loaded(ctx, "C")
    before = ctx.router.config
    ctx.world.hold_chat("C")
    req = ctx.send("C")
    ctx.run(ctx.world.chats_parked("C"))
    ctx.edit_model("C", lambda d: d["args"].__setitem__("fake-note", 1))
    op = ctx.reload()
    ctx.settle()
    assert not op.done() and ctx.router.config is before, "the reload swapped under an in-flight request"
    assert _live_pids(ctx, "C"), "the in-flight replica was killed, not drained"
    check_invariants(ctx)
    ctx.world.release_chat("C")
    wait_quiet(ctx, [op], [req])
    assert req.future.result().status_code == 200
    assert op.result().reloaded == ("C",) and ctx.router.config is not before
    check_invariants(ctx)


def test_reload_refuses_a_bad_file_and_changes_nothing(ctx: InprocRouter) -> None:
    """An invalid model file is refused naming it; the running config and every replica stay"""
    _loaded(ctx, "A")
    before, pids = ctx.router.config, {c.pid for c in ctx.world.alive()}
    ctx.model_file("C").write_text("engine = \"llama\"\ninstances = \"two\"\n")
    exc = ctx.refused_reload()
    assert "C.toml" in str(exc) and "instances" in str(exc)
    assert ctx.router.config is before and {c.pid for c in ctx.world.alive()} == pids
    assert not any(c.signals for c in ctx.world.children.values())
    ctx.restore_model("C")
    op = ctx.reload()
    wait_quiet(ctx, [op], [])
    assert op.result().diff.affected == frozenset() and {c.pid for c in ctx.world.alive()} == pids
    check_invariants(ctx)


def test_reload_refuses_a_restart_only_key(ctx: InprocRouter) -> None:
    """A changed llm_base_port is refused, naming the key"""
    ctx.edit_router(lambda d: d["router"].__setitem__("llm_base_port", 31000))
    exc = ctx.refused_reload()
    assert isinstance(exc, RestartRequired) and "llm_base_port" in str(exc)


def test_removed_model_unloads_and_its_queued_request_fails_as_unknown(ctx: InprocRouter) -> None:
    """A removed model's replicas go and are not reloaded; a request queued for it fails as unknown"""
    _loaded(ctx, "A")
    ctx.world.hold_chat("A")
    busy = ctx.send("A")
    ctx.run(ctx.world.chats_parked("A"))
    queued = ctx.send("B") # same GPU as A, so it waits behind A's generation
    ctx.settle()
    assert not queued.future.done()
    ctx.model_file("A").unlink()
    ctx.model_file("B").unlink()
    op = ctx.reload()
    ctx.settle()
    ctx.world.release_chat("A")
    wait_quiet(ctx, [op], [busy, queued])
    result = op.result()
    assert result.diff.removed == {"A", "B"} and result.unloaded == ("A",) and result.reloaded == ()
    assert busy.future.result().status_code == 200, "the in-flight request was cut, not drained"
    with pytest.raises(UnknownModel):
        queued.future.result()
    assert not _live_pids(ctx, "A") and "A" not in ctx.router.config.models
    with pytest.raises(UnknownModel):
        ctx.run(ctx.router.load_model("B"))
    check_invariants(ctx)


def test_restored_model_loads_on_first_request(ctx: InprocRouter) -> None:
    """A model file added by a reload is not loaded until it is asked for"""
    ctx.model_file("C").unlink()
    wait_quiet(ctx, [ctx.reload()], [])
    ctx.restore_model("C")
    op = ctx.reload()
    wait_quiet(ctx, [op], [])
    assert op.result().diff.added == {"C"} and not ctx.world.alive()
    req = ctx.send("C")
    wait_quiet(ctx, [], [req])
    assert req.future.result().status_code == 200 and _live_pids(ctx, "C")
    check_invariants(ctx)


def test_engine_env_edit_reloads_every_model_on_the_engine(ctx: InprocRouter) -> None:
    """An engine env edit affects every model on that engine (not Strata); the new env reaches the replicas"""
    _loaded(ctx, "A", "S")
    strata = _live_pids(ctx, "S")
    ctx.edit_router(lambda d: d["engines"]["llama"].__setitem__("env", {"ROUTER_TEST_ENGINE_ENV": "on"}))
    op = ctx.reload()
    wait_quiet(ctx, [op], [])
    result = op.result()
    assert result.diff.affected == {"A", "B", "C", "D"} and result.reloaded == ("A",)
    assert _live_pids(ctx, "S") == strata
    assert all(ctx.world.children[p].env["ROUTER_TEST_ENGINE_ENV"] == "on" for p in _live_pids(ctx, "A"))
    check_invariants(ctx)


def test_strata_json_edit_reloads_the_strata_model(ctx: InprocRouter) -> None:
    """An edit to a Strata model's engine JSON (hashed at load) counts as a change to the model"""
    _loaded(ctx, "S")
    old = _live_pids(ctx, "S")
    ctx.strata_json("S").write_text(json.dumps({"model_name": "S", "args": ["--native", "/models/S.gguf"], "x": 1}))
    op = ctx.reload()
    wait_quiet(ctx, [op], [])
    assert op.result().reloaded == ("S",) and not _live_pids(ctx, "S") & old
    check_invariants(ctx)


def test_strata_engine_env_reaches_its_replica(ctx: InprocRouter) -> None:
    """A Strata engine's env is on serve/server.py's environment, and editing it reloads only Strata models"""
    _loaded(ctx, "A", "S")
    llama = _live_pids(ctx, "A")
    ctx.edit_router(lambda d: d["engines"]["strata"].__setitem__("env", {"ROUTER_TEST_ENGINE_ENV": "strata"}))
    op = ctx.reload()
    wait_quiet(ctx, [op], [])
    assert op.result().diff.affected == {"S"} and op.result().reloaded == ("S",)
    assert _live_pids(ctx, "A") == llama
    assert all(ctx.world.children[p].env["ROUTER_TEST_ENGINE_ENV"] == "strata" for p in _live_pids(ctx, "S"))
    check_invariants(ctx)


def test_reload_rolls_back_when_a_reloaded_model_fails(ctx: InprocRouter) -> None:
    """A resident model failing on its new config puts the whole previous config back and reloads it"""
    _loaded(ctx, "A", "C")
    before, old_c = ctx.router.config, _live_pids(ctx, "C")
    ctx.edit_model("A", lambda d: d["args"].__setitem__("fake-fail", "invalid device: Vulkan7"))
    ctx.edit_model("C", lambda d: d.setdefault("openai", {}).__setitem__("max_output_tokens", 4242))
    op = ctx.reload()
    wait_quiet(ctx, [op], [])
    result = op.result()
    assert result.rolled_back and result.failed.keys() == {"A"}
    assert "invalid device: Vulkan7" in result.failed["A"], result.failed
    assert result.restored == ("A",) and result.rollback_failed == {}
    assert ctx.router.config is before and result.config is before, "the previous config is not the one running"
    for pid in _live_pids(ctx, "A"):
        child = ctx.world.children[pid]
        assert "fake-fail" not in Path(child.cmd[child.cmd.index("--models-preset") + 1]).read_text()
    assert _live_pids(ctx, "C") == old_c, "an unaffected model was touched by the rollback"
    report = {m["id"]: m for m in ctx.run(ctx.router.models_report())["data"]}
    assert report["C"].get("max_output_tokens") != 4242, "the rolled-back reload's [openai] edit stayed"
    rows = [(r["model"], r["trigger"], r["outcome"]) for r in reversed(ctx.run(ctx.router.get_loads()))]
    assert rows[-2:] == [("A", "reload", "failed"), ("A", "reload", "ok")], rows
    check_invariants(ctx)


def test_reload_rollback_keeps_the_previous_config_when_it_fails_too(ctx: InprocRouter) -> None:
    """A model failing on both configs is reported in rollback_failed, and the previous config still stays"""
    _loaded(ctx, "A")
    before = ctx.router.config
    ctx.edit_model("A", lambda d: d["args"].__setitem__("fake-note", 1))
    ctx.world.fail_loads["A"] = "invalid device: Vulkan8" # whatever the config, A's worker dies loading
    op = ctx.reload()
    wait_quiet(ctx, [op], [])
    result = op.result()
    assert result.rolled_back and result.restored == ()
    assert "Vulkan8" in result.failed["A"] and "Vulkan8" in result.rollback_failed["A"]
    assert ctx.router.config is before and not _live_pids(ctx, "A")
    check_invariants(ctx)


def test_rollback_stops_an_added_model_a_request_loaded(ctx: InprocRouter) -> None:
    """A model only the new config has, loaded by a request while the reload's loads run, goes with the rollback"""
    ctx.model_file("C").unlink()
    wait_quiet(ctx, [ctx.reload()], [])
    _loaded(ctx, "A")
    ctx.restore_model("C")
    ctx.edit_model("A", lambda d: d["args"].__setitem__("fake-note", 1))
    ctx.world.hold_load("A") # the reload's load of A parks on the new config
    parked = ctx.world.parked.get(("load", "A"), 0)
    op = ctx.reload()
    ctx.run(ctx.world.loads_parked("A", parked + 1))
    assert "C" in ctx.router.config.models
    req = ctx.send("C") # GPU 1, free: it loads under the new config while A's reload is parked
    for _ in range(1000):
        ctx.settle(0.002)
        if req.future.done():
            break
    assert req.future.result().status_code == 200 and _live_pids(ctx, "C")
    for pid in _live_pids(ctx, "A"):
        ctx.world.children[pid].crash() # A's new-config workers die loading: the reload fails
    ctx.world.release_load("A")
    wait_quiet(ctx, [op], [req])
    result = op.result()
    assert result.rolled_back and "A" in result.failed and result.restored == ("A",), result
    assert "C" not in ctx.router.config.models and not _live_pids(ctx, "C"), "the added model outlived the rollback"
    check_invariants(ctx)
