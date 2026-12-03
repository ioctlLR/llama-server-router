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
  resident model's load fail rolls back to the config it replaced;
- model leases (P2.7), acquired, renewed, released, queued, used by requests
  carrying their header (which keep them alive while in flight) and expired with
  the clock moved by hand (core.inproc.FakeClock), and forced past by explicit
  loads and unloads: no leased model is evicted (a ready replica of a model a lease
  pinned across the step is never killed by the router, and every kill of a ready
  replica passed the eviction gate); no two granted leases conflict; an expired
  lease is not honored (the pinned set is the live granted leases, by the clock);
  a queued lease is granted once nothing conflicts with it (no granted lease and
  no lease queued ahead of it, by the scheduler's one conflict rule), or, with
  load, once no protection holds its load back;
- P2.9's protections, with an eviction cooldown and grace on (ProtectionMachine,
  time passing on the virtual loop as well as jumping): a swap never evicts a
  protected model unless an override let it (a forced load the sequence made, the
  force-load timeout, a reload); no protection outlives its deadline or its
  grace, so no load waits on one protection longer than EVICTION_COOLDOWN; and a
  drain still finishes, so a deferred load is never stranded.

The explicit tests at the bottom pin the sequences the plan calls out: a client
that cancels while its model is loading, a crash that reloads on the next
request, a Strata replica killed as a process group, the P2.6 reloads (an
[openai]-only edit loads nothing, an [args] edit reloads that model only, a bad
file changes nothing, a removed model's queued request fails as unknown), and
the P2.7 lease rules (a non-holder's 409, force-load never evicting a pinned
model, the FIFO lease queue, expiry, revocation by force, reload and stop).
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
from hypothesis.stateful import Bundle, RuleBasedStateMachine, consumes, invariant, multiple, rule

from core import tomlw
from core.inproc import FakeClock, FakeWorld, LoadEventChecks, Snapshot, snapshot, write_inproc_configs, write_inproc_model
from core.vtime import VirtualLoop, inline_aiosqlite
from config import ConfigError, RestartRequired
from replicas import llama_command, preset_ini, strata_command
from router import LLMRouter
from scheduler import GpuReleased, ModelLeased, RouterStopping, Status, UnknownModel, WorkerDied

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
        # Virtual time, no worker threads: the same choices always reach the same scheduler state
        self.loop = VirtualLoop()
        asyncio.set_event_loop(self.loop)
        self._inline_db = inline_aiosqlite()
        self._inline_db.__enter__()
        self.world = FakeWorld()
        self.clock = FakeClock(self.loop.time, tick=1e-6)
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
            self._inline_db.__exit__(None, None, None)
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
        assert child.env == router.scheduler.replica_env(model), f"pid {child.pid} env is not its model's now"
        assert child.env["CUDA_VISIBLE_DEVICES"] == mask and child.env["HIP_VISIBLE_DEVICES"] == mask
    # Every child wants the router's key and every call the router makes carries it.
    for child in ctx.world.children.values():
        assert not child.app.state.unauthorized, f"pid {child.pid} refused {child.app.state.unauthorized} for want of the key"


def check_lease_invariants(ctx: InprocRouter) -> None:
    """The lease invariants that hold at every instant the loop is parked (P2.7)"""
    sched = ctx.router.scheduler
    view = sched.inspect()
    leases = view["leases"]
    now = ctx.clock()
    granted = [l for l in leases if l["state"] == "granted" and l["live"]]
    # A revoke, and only a revoke, says what did it (the holder switches on revoked_by).
    assert all((l["state"] == "revoked") == (l["revoked_by"] is not None) for l in leases), leases
    # An expired lease is not honored: the pinned set is exactly the live granted leases, read on the clock.
    assert set(view["pinned"]) == {l["model"] for l in granted}, (view["pinned"], leases)
    assert all(l["expires_at"] > now or l["active"] for l in granted), "a lease past its TTL is honored"
    # No two granted leases conflict: none of their models would be evicted by loading another.
    held = {l["model"] for l in granted}
    for lease in granted:
        hit = sched.lease_conflicts(lease["model"], set(), held)
        assert not hit, f"granted lease on {lease['model']} conflicts with granted {sorted(hit)}: {leases}"
    # A queued lease is granted once nothing conflicts with it: what is still queued is held back,
    # in FIFO order, by a granted lease or one queued ahead of it (or, while a reload runs, by a model
    # the reload brings back).
    held |= set(view["reload_holds"])
    for lease in [l for l in leases if l["state"] == "queued" and l["live"]]:
        hit = sched.lease_conflicts(lease["model"], set(), held)
        # P2.9: a lease with load also queues while a protection holds its load back. A crash ends a
        # protection unseen until something reaps (lazily, by design): the sweeper's next pass, at most
        # LEASE_SWEEP_S later, grants it, so a model with a dead, unreaped replica still counts here.
        dead = {r["model"] for r in view["replicas"].values() if not r["alive"]}
        protected = lease["load"] and set(lease["protected_by"]) & (set(view["protected"]) | dead)
        assert hit or protected, f"queued lease on {lease['model']} conflicts with nothing and was not granted: {leases}"
        held.add(lease["model"])


def check_protection_invariants(ctx: InprocRouter) -> None:
    """No protection outlives its deadline or its grace (P2.9)"""
    sched = ctx.router.scheduler
    view = sched.inspect()
    now = ctx.clock()
    cooldown = sched.settings.EVICTION_COOLDOWN
    if cooldown <= 0:
        assert not view["protected"], view["protected"]
        return
    for model, p in view["protected"].items():
        assert p["until"] is None or now < p["until"] + 1e-3, f"{model} protected past its deadline: {p}"
        assert p["idle_until"] is None or now < p["idle_until"] + 1e-3, f"{model} protected past its grace: {p}"
        assert p["idle_until"] is None or p["idle_until"] <= now + sched.settings.EVICTION_GRACE + 1e-3, p
        # A load that has wanted its room for EVICTION_COOLDOWN no longer waits on it.
        wanted = view["room_wanted"].get(model)
        assert wanted is None or now - wanted < cooldown + 1e-3, f"{model} held a load back {now - wanted:.1f}s"


class SchedulerMachine(RuleBasedStateMachine):
    requests: Bundle[Req] = Bundle("requests")
    leases: Bundle[str] = Bundle("leases")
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
        # P2.7: lease id -> the pids of its model's ready replicas at the last check
        self.leased_pids: dict[str, set[int]] = {}
        self.holders = 0
        self.open_lease_requests: list[tuple[str, bool]] = [] # (lease id, counted): requests carrying its header
        self.gate_violations: list[str] = []
        self.forced: set[str] = set() # P2.9: the models this sequence force-loaded (an override of a protection)
        self._watch_evictions()

    def _watch_evictions(self) -> None:
        """Every kill of a ready replica must have passed the eviction gate, which never lets a pinned model by"""
        sched = self.ctx.router.scheduler
        orig_gate, orig_kill = sched._clear_to_evict, sched._kill_replica

        def gate(models: Any, *, force: bool, why: str, **kw: Any) -> None:
            # P2.9: a swap (a load's eviction) passes a protected model only under an override the
            # scheduler named at its gate, and a forced load's override is one this sequence asked for.
            if why.startswith("a forced load of "):
                protected = set(sched.protected_models()) & set(models)
                over = sched._overriding
                if protected:
                    if over is None or not protected <= over[2]:
                        self.gate_violations.append(f"swap evicted protected {sorted(protected)} ({why})")
                    elif over[0] == "a forced load" and over[1] not in self.forced:
                        self.gate_violations.append(f"forced override of {sorted(protected)} nobody asked for")
            # **kw: the gate's later keywords (f6dea37's `by`); a TypeError here is swallowed by the
            # router's load path, so every evicting load failed quietly while this wrapper lagged
            orig_gate(models, force=force, why=why, **kw)
            pinned = set(models) & sched._pinned()
            if pinned:
                self.gate_violations.append(f"eviction of {sorted(pinned)} passed the gate while pinned")

        async def kill(port: int) -> bool:
            replica = sched.state.replicas.get(port)
            if (replica is not None and replica.ready and sched.status is not Status.STOPPING
                    and replica.model not in sched.state.evicting):
                self.gate_violations.append(f"ready replica of {replica.model} on {port} killed without the gate")
            return await orig_kill(port)

        sched._clear_to_evict = gate
        sched._kill_replica = kill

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

    @rule(model=st.sampled_from(MODEL_IDS), force=st.booleans())
    def api_load(self, model: str, force: bool) -> None:
        if force:
            self.forced.add(model)
        self.ops.append(self.ctx.loop.create_task(self.ctx.router.load_model(model, force=force)))
        self.ctx.settle()

    @rule(model=st.sampled_from(MODEL_IDS), force=st.booleans())
    def api_unload(self, model: str, force: bool) -> None:
        self.ops.append(self.ctx.loop.create_task(self.ctx.router.unload_model(model, force=force)))
        self.ctx.settle()

    # P2.7: leases. TTLs are far above the real time a sequence takes, so only advance_clock expires them.

    @rule(target=leases, model=st.sampled_from(MODEL_IDS), queue=st.booleans(), load=st.booleans(),
          ttl=st.sampled_from([60.0, 300.0]))
    def acquire_lease(self, model: str, queue: bool, load: bool, ttl: float) -> Any:
        if model not in self.ctx.router.config.models:
            return multiple() # removed by a reload
        self.holders += 1
        if self.ctx.router.gpu_released:
            with pytest.raises((GpuReleased, RouterStopping)): # RouterStopping: the release's stop still runs
                self.ctx.run(self.ctx.router.acquire_lease(model, f"holder-{self.holders}", ttl, queue=queue, load=load))
            event("lease: refused, GPUs released")
            return multiple()
        outcome = self.ctx.run(self.ctx.router.acquire_lease(model, f"holder-{self.holders}", ttl,
                                                             queue=queue, load=load))
        self.ctx.settle()
        if outcome.lease is None:
            assert outcome.conflicts and not queue, outcome
            event("lease: refused")
            return multiple()
        event(f"lease: {outcome.lease.state.value}")
        return outcome.lease.id

    @rule(lease=leases, used=st.booleans())
    def renew_lease(self, lease: str, used: bool) -> None:
        self.ctx.router.renew_lease(lease, used=used)
        self.ctx.settle()

    @rule(lease=leases)
    def lease_request_starts(self, lease: str) -> None:
        """A request carrying the lease's X-Router-Lease header arrives (the middleware's half)"""
        self.open_lease_requests.append((lease, self.ctx.router.lease_request_started(lease)))
        self.ctx.settle()

    @rule(data=st.data())
    def lease_request_ends(self, data: st.DataObject) -> None:
        if not self.open_lease_requests:
            return
        lease, counted = self.open_lease_requests.pop(data.draw(st.integers(0, len(self.open_lease_requests) - 1)))
        self.ctx.router.lease_request_ended(lease, counted)
        self.ctx.settle()

    @rule(lease=consumes(leases))
    def release_lease(self, lease: str) -> None:
        self.ctx.router.release_lease(lease)
        self.ctx.settle()

    @rule(seconds=st.sampled_from([5.0, 70.0, 400.0]))
    def advance_clock(self, seconds: float) -> None:
        """Time passes with no renewal: leases past their TTL expire, and the queue moves"""
        self.ctx.clock.advance(seconds)
        self.ctx.router.scheduler.poke_leases()
        self.ctx.settle()

    @rule(data=st.data())
    def crash_replica(self, data: st.DataObject) -> None:
        live = sorted(c.port for c in self.ctx.world.alive())
        if not live:
            return
        self.ctx.crash(data.draw(st.sampled_from(live)))
        self.ctx.settle()

    @rule(data=st.data())
    def crash_worker(self, data: st.DataObject) -> None:
        """A llama.cpp worker dies behind its live supervisor: found by the next request that reaches it"""
        live = sorted(c.port for c in self.ctx.world.alive() if c.kind == "llama")
        if live:
            self.ctx.world.crash_worker(data.draw(st.sampled_from(live)))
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
            if model in result.unloaded and model not in result.leased:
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

    def check_leased_replicas(self) -> None:
        """No leased model is evicted: a ready replica of a model pinned across the step died only by a crash"""
        view = self.ctx.router.scheduler.inspect()
        ready = {}
        for r in view["replicas"].values():
            if r["ready"] and r["alive"]:
                ready.setdefault(r["model"], set()).add(r["pid"])
        live = {l["id"]: l["model"] for l in view["leases"] if l["state"] == "granted" and l["live"]}
        for lease_id, pids in self.leased_pids.items():
            if lease_id not in live:
                continue # it ended (released, expired, revoked by force, a reload or a stop) during the step
            for pid in pids:
                child = self.ctx.world.children[pid]
                assert child.alive or not child.signals, \
                    f"the router killed pid {pid} of {live[lease_id]} while lease {lease_id[:6]} pinned it"
        self.leased_pids = {lease_id: set(ready.get(model, ())) for lease_id, model in live.items()}
        assert not self.gate_violations, self.gate_violations

    @invariant()
    def always(self) -> None:
        check_invariants(self.ctx)
        check_lease_invariants(self.ctx)
        check_protection_invariants(self.ctx)
        self.check_leased_replicas()
        self.recorder.check()
        self.check_rollbacks()

    def teardown(self) -> None:
        spawned = list(self.ctx.world.children.values())
        event(f"replicas spawned: {min(len(spawned), 6)}")
        event(f"replicas killed by the router: {min(sum(1 for c in spawned if c.signals), 6)}")
        event(f"crashed: {min(sum(1 for c in spawned if c.returncode == 137), 3)}")
        try:
            self.ctx.close(self.reqs)
        finally:
            for op in self.ops:
                if op.done() and not op.cancelled():
                    op.exception() # a load that failed (or that stop() ended) is not an unraised-exception warning


class TwoPerGpuMachine(SchedulerMachine):
    """The same rules with two residents allowed per GPU, so loads and generations overlap on one GPU"""
    SETTINGS = {"MAX_MODELS_PER_GPU": 2}


class ProtectionMachine(SchedulerMachine):
    """
    The same rules with P2.9's protections on, and time passing on the loop (graces and deadlines lapse by themselves)

    Short enough that a drain (wait_quiet's QUIET_TIMEOUT of virtual time)
    outlasts any one protection: a deferred load that never ran would fail it.
    """
    SETTINGS = {"EVICTION_COOLDOWN": 6.0, "EVICTION_GRACE": 2.0}

    @rule(seconds=st.sampled_from([0.5, 1.5, 3.0, 7.0]))
    def let_time_pass(self, seconds: float) -> None:
        self.ctx.settle(seconds)

    @rule(target=SchedulerMachine.requests,
          pair=st.sampled_from([("A", "B"), ("B", "A"), ("C", "S"), ("S", "C"), ("A", "D"), ("D", "C")]),
          gap=st.sampled_from([0.0, 1.0]))
    def alternate(self, pair: tuple[str, str], gap: float) -> Any:
        """Two users on models that share a GPU, one right after the other: the second waits on the first's grace"""
        first = self.ctx.send(pair[0])
        self.ctx.settle(gap or SETTLE)
        second = self.ctx.send(pair[1])
        self.reqs += [first, second]
        self.ctx.settle()
        return multiple(first, second)

    @invariant()
    def count_protections(self) -> None:
        view = self.ctx.router.scheduler.inspect()
        if view["protected"]:
            event("protection: some model protected")
        if view["waiting_on_protection"]:
            event("protection: a load held back")


class ReleaseMachine(SchedulerMachine):
    """The same rules with outside GPU use toggled in between (its own machine, so the others keep their loads)"""

    def __init__(self) -> None:
        super().__init__()
        self.releases: list[asyncio.Task] = [] # release_gpus calls, each a stop and a start

    @rule(on=st.booleans())
    def release_gpus(self, on: bool) -> None:
        """Outside GPU use: release unloads everything and refuses every load and lease until reclaimed"""
        if on:
            self.releases.append(self.ctx.loop.create_task(self.ctx.router.release_gpus()))
        else:
            self.ctx.router.reclaim_gpus()
        self.ctx.settle()

    @invariant()
    def check_released(self) -> None:
        """Once a release has finished, while still released: no child runs and no lease is granted"""
        if not self.ctx.router.gpu_released or not self.releases or not all(t.done() for t in self.releases):
            return
        alive = [(c.kind, c.port) for c in self.ctx.world.alive()]
        assert not alive, f"GPUs released but children alive: {alive}"
        granted = [l["model"] for l in self.ctx.router.scheduler.inspect()["leases"] if l["state"] == "granted"]
        assert not granted, f"GPUs released but leases granted on {granted}"
        event("released: checked")


MACHINE_SETTINGS = settings(
    max_examples=40, stateful_step_count=25, deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)
TestSchedulerInvariants = SchedulerMachine.TestCase
TestSchedulerInvariants.settings = MACHINE_SETTINGS
TestTwoPerGpuInvariants = TwoPerGpuMachine.TestCase
TestTwoPerGpuInvariants.settings = MACHINE_SETTINGS
TestProtectionInvariants = ProtectionMachine.TestCase
TestProtectionInvariants.settings = MACHINE_SETTINGS
TestReleaseInvariants = ReleaseMachine.TestCase
TestReleaseInvariants.settings = MACHINE_SETTINGS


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


@pytest.mark.parametrize("stream", [False, True])
def test_worker_crash_behind_live_supervisor(ctx: InprocRouter, stream: bool) -> None:
    """A worker dying under a request (supervisor up) fails that request with the worker's reason,
    the replica is reaped, and the next request reloads the model as reload_after_crash"""
    recorder = LoadEventChecks(ctx.router, ctx.world, ctx.loop)
    wait_quiet(ctx, [], [ctx.send("C")])
    port = next(iter(ctx.router.model_ports("C")))
    supervisor = ctx.world.by_port[port]
    ctx.world.hold_chat("C")
    req = ctx.send("C", stream=stream)
    ctx.run(ctx.world.chats_parked("C"))
    assert ctx.world.crash_worker(port) == "C"
    wait_quiet(ctx, [], [req])
    if stream:
        queue = req.future.result()
        items = []
        while not queue.empty():
            items.append(queue.get_nowait())
        assert items[-1] is None and isinstance(items[-2], WorkerDied), items
        err = items[-2]
    else:
        with pytest.raises(WorkerDied) as info:
            req.future.result()
        err = info.value
    assert "exit_code 139" in str(err) and "Failed to read connection" in str(err), err
    second = ctx.send("C")
    wait_quiet(ctx, [], [second])
    assert second.future.result().status_code == 200
    assert not supervisor.alive, "the dead worker's supervisor was not reaped"
    assert [r["trigger"] for r in recorder.rows][-1] == "reload_after_crash", recorder.rows
    recorder.check()
    check_invariants(ctx)


def test_worker_crash_fails_every_request_in_flight(ctx: InprocRouter) -> None:
    """Every request in flight on the dead worker's replica gets its reason, not only the first to look"""
    wait_quiet(ctx, [], [ctx.send("C")])
    ctx.world.hold_chat("C")
    reqs = [ctx.send("C", stream=True), ctx.send("C", stream=True), ctx.send("C")]
    ctx.run(ctx.world.chats_parked("C", 3))
    ctx.world.crash_worker(next(iter(ctx.router.model_ports("C"))))
    wait_quiet(ctx, [], reqs)
    for req in reqs[:2]:
        queue = req.future.result()
        items = [queue.get_nowait() for _ in range(queue.qsize())]
        assert items[-1] is None and isinstance(items[-2], WorkerDied), items
    with pytest.raises(WorkerDied):
        reqs[2].future.result()
    check_invariants(ctx)


def test_idle_worker_crash_fails_one_request_then_recovers(ctx: InprocRouter) -> None:
    """With no request in flight, the next one meets the supervisor's 'not loaded': it fails with the
    worker's reason (not the 400), and the one after is served from a fresh replica"""
    wait_quiet(ctx, [], [ctx.send("C")])
    ctx.world.crash_worker(next(iter(ctx.router.model_ports("C"))))
    first = ctx.send("C")
    wait_quiet(ctx, [], [first])
    with pytest.raises(WorkerDied):
        first.future.result()
    second = ctx.send("C")
    wait_quiet(ctx, [], [second])
    assert second.future.result().status_code == 200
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


def test_unload_after_one_replica_crashed_leaves_none_tracked(ctx: InprocRouter) -> None:
    """An unload reaps first: a crashed sibling of the replicas it kills is not left tracked behind an ok row"""
    recorder = LoadEventChecks(ctx.router, ctx.world, ctx.loop)
    wait_quiet(ctx, [], [ctx.send("A")])
    ctx.crash(sorted(ctx.router.model_ports("A"))[0])
    op = ctx.loop.create_task(ctx.router.unload_model("A"))
    wait_quiet(ctx, [op], [])
    recorder.check()
    assert not ctx.router.scheduler.state.replicas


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


# P2.7: model leases

def _lease(ctx: InprocRouter, model: str, holder: str, ttl: float = 60.0, **kw: Any) -> Any:
    outcome = ctx.run(ctx.router.acquire_lease(model, holder, ttl, **kw))
    ctx.settle()
    return outcome


def _lease_state(ctx: InprocRouter, lease: Any) -> str:
    return ctx.router.lease_view(lease)["state"]


def test_lease_with_load_loads_with_trigger_lease(ctx: InprocRouter) -> None:
    """A grant with load is the owner's _load(m, "lease"): one loads row with trigger lease"""
    outcome = _lease(ctx, "C", "esa:a", load=True)
    assert outcome.lease is not None and _lease_state(ctx, outcome.lease) == "granted"
    wait_quiet(ctx, [], [])
    assert "C" in ctx.run(ctx.router.get_loaded_models())
    assert ctx.router.lease_view(outcome.lease)["model_state"] == "ready"
    rows = ctx.run(ctx.router.get_loads())
    assert [(r["model"], r["trigger"], r["outcome"]) for r in rows] == [("C", "lease", "ok")]
    check_invariants(ctx)
    check_lease_invariants(ctx)


def test_non_holder_request_fails_409_and_never_holds_the_queue(ctx: InprocRouter) -> None:
    """A request whose load would evict a leased model fails when its load would be planned; the queue moves on"""
    _loaded(ctx, "A")
    lease = _lease(ctx, "A", "esa:holder").lease
    ctx.world.hold_chat("A")
    busy = ctx.send("A")
    ctx.run(ctx.world.chats_parked("A"))
    blocked = ctx.send("B") # same GPU: it would evict A
    behind = ctx.send("A") # queued after it: under QUEUE_HEAD_GRACE = 0 a held head would block it
    ctx.settle()
    with pytest.raises(ModelLeased) as err:
        blocked.future.result()
    assert [(c["holder"], c["model"]) for c in err.value.conflicts] == [("esa:holder", "A")]
    assert {"age_s", "idle_s", "inflight", "waiters"} <= set(err.value.conflicts[0])
    ctx.world.release_chat("A")
    wait_quiet(ctx, [], [busy, behind])
    assert behind.future.result().status_code == 200 and busy.future.result().status_code == 200
    assert not ctx.run(ctx.router.get_loads(model="B")), "a refused request loaded nothing"
    assert _lease_state(ctx, lease) == "granted"
    check_invariants(ctx)
    check_lease_invariants(ctx)


def test_force_load_timeout_never_evicts_a_pinned_model() -> None:
    """A starving head past QUEUE_FORCE_LOAD_TIMEOUT gets the 409 instead of force-loading past a lease"""
    ctx = InprocRouter(settings_overrides={"QUEUE_FORCE_LOAD_TIMEOUT": 100.0})
    try:
        _loaded(ctx, "A")
        pids = _live_pids(ctx, "A")
        ctx.world.hold_chat("A")
        busy = ctx.send("A")
        ctx.run(ctx.world.chats_parked("A"))
        starving = ctx.send("B") # deferred: A's GPU is serving
        ctx.settle()
        assert not starving.future.done()
        _lease(ctx, "A", "esa:holder")
        ctx.clock.advance(200.0) # past the force-load timeout (a 60 s lease, so renew it)
        ctx.router.renew_lease(next(iter(ctx.router.scheduler.leases.by_id)))
        ctx.router.scheduler._wake.set()
        ctx.settle()
        with pytest.raises(ModelLeased):
            starving.future.result()
        assert _live_pids(ctx, "A") == pids and not any(ctx.world.children[p].signals for p in pids)
        ctx.world.release_chat("A")
        wait_quiet(ctx, [], [busy])
        check_invariants(ctx)
        check_lease_invariants(ctx)
    finally:
        ctx.close()


def test_explicit_load_and_unload_answer_409_and_force_revokes(ctx: InprocRouter) -> None:
    _loaded(ctx, "A")
    lease = _lease(ctx, "A", "esa:holder").lease
    with pytest.raises(ModelLeased):
        ctx.run(ctx.router.load_model("B"))
    with pytest.raises(ModelLeased):
        ctx.run(ctx.router.unload_model("A"))
    assert "A" in ctx.run(ctx.router.get_loaded_models())
    assert not ctx.run(ctx.router.get_loads(model="B")), "a refused explicit load recorded a row"
    assert ctx.run(ctx.router.load_model("B", force=True)) is True
    view = ctx.router.lease_view(lease)
    assert view["state"] == "revoked" and "forced load of B" in view["reason"] and view["revoked_by"] == "force"
    assert ctx.run(ctx.router.get_loaded_models()) == {"B"}
    second = _lease(ctx, "B", "esa:other").lease
    ctx.run(ctx.router.unload_model("B", force=True))
    assert _lease_state(ctx, second) == "revoked" and not ctx.run(ctx.router.get_loaded_models())
    assert ctx.router.lease_view(second)["revoked_by"] == "force"
    check_invariants(ctx)
    check_lease_invariants(ctx)


def test_lease_queue_is_fifo(ctx: InprocRouter) -> None:
    """A queued lease is granted once nothing granted or queued ahead conflicts; a newer one never jumps it"""
    first = _lease(ctx, "A", "esa:1").lease
    waiting = _lease(ctx, "B", "esa:2", queue=True).lease # GPU 0, held back by A
    shared = _lease(ctx, "A", "esa:3", queue=True).lease # A is granted, but B waits ahead of it
    other_gpu = _lease(ctx, "C", "esa:4", queue=True).lease # GPU 1: nothing in its way
    assert [_lease_state(ctx, l) for l in (first, waiting, shared, other_gpu)] == \
        ["granted", "queued", "queued", "granted"]
    assert ctx.router.lease_view(waiting)["ahead"] == [{"holder": "esa:1", "model": "A"}]
    assert [(w["holder"], w["model"]) for w in ctx.router.wanted_by(first)] == [("esa:2", "B")]
    refused = _lease(ctx, "D", "esa:5") # spans both GPUs: conflicts with A and C
    assert refused.lease is None and {c["model"] for c in refused.conflicts} >= {"A", "C"}
    ctx.router.release_lease(first.id)
    assert [_lease_state(ctx, l) for l in (waiting, shared)] == ["granted", "queued"]
    ctx.router.release_lease(waiting.id)
    assert _lease_state(ctx, shared) == "granted"
    check_lease_invariants(ctx)


def test_expiry_and_polling(ctx: InprocRouter) -> None:
    """An unrenewed granted lease and an unpolled queued one expire on the clock; a renewed one does not"""
    held = _lease(ctx, "A", "esa:held", ttl=60.0).lease
    renewed = _lease(ctx, "C", "esa:renewed", ttl=60.0).lease
    queued = _lease(ctx, "B", "esa:queued", ttl=30.0, queue=True).lease
    ctx.clock.advance(40.0)
    ctx.router.renew_lease(renewed.id)
    ctx.router.scheduler.poke_leases()
    ctx.settle()
    assert [_lease_state(ctx, l) for l in (held, renewed, queued)] == ["granted", "granted", "expired"]
    ctx.clock.advance(40.0) # held is 80 s old with a 60 s TTL; renewed was renewed 40 s ago
    assert "A" not in ctx.router.inspect()["pinned"], "an expired lease is honored before the sweep marks it"
    ctx.router.scheduler.poke_leases()
    ctx.settle()
    assert [_lease_state(ctx, l) for l in (held, renewed)] == ["expired", "granted"]
    check_lease_invariants(ctx)


def test_expired_lease_does_not_stop_a_load(ctx: InprocRouter) -> None:
    """Past its TTL a lease pins nothing: the next load evicts its model, swept or not"""
    _loaded(ctx, "A")
    _lease(ctx, "A", "esa:gone", ttl=60.0)
    ctx.clock.advance(61.0)
    req = ctx.send("B")
    wait_quiet(ctx, [], [req])
    assert req.future.result().status_code == 200 and ctx.run(ctx.router.get_loaded_models()) == {"B"}
    check_invariants(ctx)
    check_lease_invariants(ctx)


def test_long_poll_returns_on_grant(ctx: InprocRouter) -> None:
    first = _lease(ctx, "A", "esa:1").lease
    queued = _lease(ctx, "B", "esa:2", queue=True).lease
    poll = ctx.loop.create_task(ctx.router.wait_lease(queued.id, 30.0))
    ctx.settle()
    assert not poll.done()
    ctx.router.release_lease(first.id)
    ctx.run(asyncio.wait_for(poll, 5.0))
    assert poll.result() is queued and _lease_state(ctx, queued) == "granted"


def test_reload_revokes_leases_on_affected_models_only(ctx: InprocRouter) -> None:
    """A reload revokes the leases on the models it reloads, also when it then rolls back"""
    _loaded(ctx, "A", "C")
    on_a = _lease(ctx, "A", "esa:a").lease
    on_c = _lease(ctx, "C", "esa:c").lease
    ctx.edit_model("A", lambda d: d["args"].__setitem__("fake-note", 3))
    op = ctx.reload()
    wait_quiet(ctx, [op], [])
    assert op.result().reloaded == ("A",)
    assert _lease_state(ctx, on_a) == "revoked" and "config reload" in ctx.router.lease_view(on_a)["reason"]
    assert ctx.router.lease_view(on_a)["revoked_by"] == "reload"
    assert _lease_state(ctx, on_c) == "granted"
    again = _lease(ctx, "A", "esa:a2").lease
    ctx.edit_model("A", lambda d: d["args"].__setitem__("fake-fail", "invalid device: Vulkan5"))
    op = ctx.reload()
    wait_quiet(ctx, [op], [])
    assert op.result().rolled_back
    assert _lease_state(ctx, again) == "revoked", "a rolled-back reload leaves its revocations"
    assert ctx.router.lease_view(again)["revoked_by"] == "reload"
    check_invariants(ctx)
    check_lease_invariants(ctx)


def test_stop_revokes_every_lease(ctx: InprocRouter) -> None:
    lease = _lease(ctx, "A", "esa:a", load=True).lease
    queued = _lease(ctx, "B", "esa:b", queue=True).lease
    wait_quiet(ctx, [], [])
    ctx.run(ctx.router.stop())
    assert [_lease_state(ctx, l) for l in (lease, queued)] == ["revoked", "revoked"]
    assert [ctx.router.lease_view(l)["revoked_by"] for l in (lease, queued)] == ["stop", "stop"]
    assert not ctx.world.alive()
    ctx.run(ctx.router.start())


def test_router_edit_revokes_the_later_of_two_conflicting_grants() -> None:
    """A [router] edit that makes two granted leases conflict revokes the later one, saying so"""
    ctx = InprocRouter(settings_overrides={"MAX_MODELS_PER_GPU": 2})
    try:
        first = _lease(ctx, "A", "esa:a").lease
        later = _lease(ctx, "B", "esa:b").lease # GPU 0 too: fine at two per GPU
        assert [_lease_state(ctx, l) for l in (first, later)] == ["granted", "granted"]
        ctx.edit_router(lambda d: d["router"].__setitem__("MAX_MODELS_PER_GPU", 1))
        op = ctx.reload()
        wait_quiet(ctx, [op], [])
        assert [_lease_state(ctx, l) for l in (first, later)] == ["granted", "revoked"]
        assert ctx.router.lease_view(later)["revoked_by"] == "conflict"
        check_lease_invariants(ctx)
    finally:
        ctx.close()


def test_router_snapshot_reports_models_and_the_lease_queue(ctx: InprocRouter) -> None:
    _loaded(ctx, "A")
    _lease(ctx, "A", "esa:a")
    _lease(ctx, "B", "esa:b", queue=True)
    ctx.world.hold_chat("A")
    busy = ctx.send("A")
    ctx.run(ctx.world.chats_parked("A"))
    snap = ctx.router.model_snapshot()
    assert set(snap["models"]) == {"A", "B"} # resident or leased
    a = snap["models"]["A"]
    assert a["inflight"] == 1 and a["slots"] == 4 and a["queued"] == 0 # np 2 x 2 instances
    assert isinstance(a["idle_s"], float)
    assert [(l["holder"], l["state"]) for l in a["leases"]] == [("esa:a", "granted")]
    assert snap["models"]["B"]["idle_s"] is None and snap["models"]["B"]["inflight"] == 0
    assert [(q["holder"], q["model"], q["position"]) for q in snap["lease_queue"]] == [("esa:b", "B", 1)]
    assert snap["lease_queue"][0]["waiting_for"] == ["A"]
    ctx.world.release_chat("A")
    wait_quiet(ctx, [], [busy])


def test_reload_brings_its_model_back_before_the_lease_queue_moves(ctx: InprocRouter) -> None:
    """Revoking a reloaded model's lease does not hand its place to a queued lease until the reload ends"""
    on_b = _lease(ctx, "B", "esa:b").lease
    waiting = _lease(ctx, "A", "esa:a", queue=True).lease # GPU 0: held back by B's lease
    _loaded(ctx, "B")
    ctx.edit_model("B", lambda d: d["args"].__setitem__("fake-note", 4))
    op = ctx.reload()
    wait_quiet(ctx, [op], [])
    result = op.result()
    assert result.reloaded == ("B",) and not result.rolled_back and not result.leased, result
    assert _lease_state(ctx, on_b) == "revoked" and _lease_state(ctx, waiting) == "granted"
    assert "B" in ctx.run(ctx.router.get_loaded_models())
    check_invariants(ctx)
    check_lease_invariants(ctx)


# P2.7 review: each fix pinned by the sequence that broke it

def test_open_poll_keeps_its_lease_alive(ctx: InprocRouter) -> None:
    """A long-poll longer than the TTL renews while it waits: the lease is still granted when it returns"""
    lease = _lease(ctx, "A", "esa:poller", ttl=0.2).lease
    started = ctx.loop.time()
    result = ctx.run(ctx.router.wait_lease(lease.id, 0.6))
    assert ctx.loop.time() - started >= 0.55, "the poll returned early: the lease changed state under it"
    assert result is lease and _lease_state(ctx, lease) == "granted"


def test_cancelled_poll_renews_nothing(ctx: InprocRouter) -> None:
    """A poll whose client left (cancelled) stops renewing, so its lease expires on time"""
    lease = _lease(ctx, "A", "esa:gone", ttl=0.3).lease
    poll = ctx.loop.create_task(ctx.router.wait_lease(lease.id, 5.0))
    ctx.settle(0.05)
    poll.cancel()
    ctx.settle(0.5)
    assert _lease_state(ctx, lease) == "expired"


def test_lease_granted_while_its_model_is_evicted_loads_it_back() -> None:
    """A load: true lease on a model past the eviction gate (still has replicas) loads it once the eviction ends"""
    ctx = InprocRouter(settings_overrides={"GRACEFUL_KILL_TIMEOUT": 1.0})
    try:
        _loaded(ctx, "A")
        for pid in _live_pids(ctx, "A"):
            ctx.world.children[pid].slow_term = 0.2 # its kill takes a while: A sits in state.evicting
        op = ctx.loop.create_task(ctx.router.load_model("B"))
        for _ in range(500):
            ctx.settle(0.002)
            if "A" in ctx.router.scheduler.state.evicting:
                break
        assert "A" in ctx.router.scheduler.state.evicting and "A" in ctx.router.scheduler.state.loaded_models()
        lease = _lease(ctx, "A", "esa:back", load=True).lease
        assert ctx.router.lease_view(lease)["model_state"] == "loading"
        wait_quiet(ctx, [op], [])
        assert ctx.run(ctx.router.get_loaded_models()) == {"A"}, "the lease's model never loaded back"
        rows = [(r["model"], r["trigger"], r["outcome"]) for r in ctx.run(ctx.router.get_loads())]
        assert rows[0] == ("A", "lease", "ok"), rows
        check_invariants(ctx)
        check_lease_invariants(ctx)
    finally:
        ctx.close()


class _PokeOnClear:
    """The sweeper's poke event, with one clock jump and poke landing at its next clear() (the race)"""

    def __init__(self, ctx: InprocRouter, event: asyncio.Event, jump: float) -> None:
        self.ctx, self.event, self.jump = ctx, event, jump

    def __getattr__(self, name: str) -> Any:
        return getattr(self.event, name)

    def clear(self) -> None:
        if self.jump:
            self.ctx.clock.advance(self.jump)
            self.jump = 0.0
            self.event.set() # the poke that lands while the sweeper is between sweep and nap
        self.event.clear()


def test_sweeper_does_not_lose_a_poke(ctx: InprocRouter) -> None:
    """A poke that lands around the sweep still has the next sweep run at once, not a whole nap later"""
    lease = _lease(ctx, "A", "esa:expiring", ttl=60.0).lease
    sched = ctx.router.scheduler
    ctx.settle(0.05) # the sweeper is napping
    sched._lease_poke = _PokeOnClear(ctx, sched._lease_poke, 61.0)
    sched._lease_poke.event.set() # wake it: its next clear() jumps the clock past the TTL
    ctx.settle(0.2) # well under LEASE_SWEEP_S
    assert lease.state.value == "expired", "the sweep after the poke waited out a whole nap"


def test_request_in_flight_keeps_its_lease_alive(ctx: InprocRouter) -> None:
    """A request carrying the header holds its lease past the TTL; the TTL counts again from its end"""
    lease = _lease(ctx, "A", "esa:streaming", ttl=60.0).lease
    counted = ctx.router.lease_request_started(lease.id)
    assert counted
    ctx.clock.advance(120.0) # a generation twice the TTL
    ctx.router.scheduler.poke_leases()
    ctx.settle()
    assert _lease_state(ctx, lease) == "granted" and "A" in ctx.router.inspect()["pinned"]
    ctx.router.lease_request_ended(lease.id, counted)
    ctx.clock.advance(30.0)
    ctx.settle()
    assert _lease_state(ctx, lease) == "granted", "the TTL did not restart at the request's end"
    ctx.clock.advance(31.0)
    ctx.router.scheduler.poke_leases()
    ctx.settle()
    assert _lease_state(ctx, lease) == "expired"
    check_lease_invariants(ctx)


def test_lease_load_drops_once_its_lease_ended(ctx: InprocRouter) -> None:
    """A lease's load that waited for the GPUs past its lease plans nothing, evicts nothing, records nothing"""
    _loaded(ctx, "A")
    ctx.world.hold_chat("A")
    busy = ctx.send("A")
    ctx.run(ctx.world.chats_parked("A"))
    lease = _lease(ctx, "B", "esa:gone", load=True).lease # granted: A is not leased; its load waits for GPU 0
    assert _lease_state(ctx, lease) == "granted"
    ctx.router.release_lease(lease.id)
    ctx.world.release_chat("A")
    wait_quiet(ctx, [], [busy])
    assert ctx.run(ctx.router.get_loaded_models()) == {"A"}, "the load ran for a lease that had ended"
    assert not ctx.run(ctx.router.get_loads(model="B")), "a dropped lease load recorded a row"
    check_invariants(ctx)


def test_views_are_read_only(ctx: InprocRouter) -> None:
    """GET /router's snapshot and the listing read the clock; neither grants nor marks"""
    first = _lease(ctx, "A", "esa:1", ttl=60.0).lease
    queued = _lease(ctx, "B", "esa:2", ttl=600.0, queue=True).lease
    ctx.clock.advance(61.0) # first is past its TTL; the sweeper has not run yet
    snap = ctx.router.model_snapshot()
    listing = {l["holder"]: l["state"] for l in ctx.router.lease_listing()}
    assert listing == {"esa:1": "expired", "esa:2": "queued"}
    assert [q["holder"] for q in snap["lease_queue"]] == ["esa:2"] and "A" not in snap["models"]
    assert first.state.value == "granted" and queued.state.value == "queued", "a read swept the leases"
    ctx.router.scheduler.poke_leases()
    ctx.settle()
    assert first.state.value == "expired" and queued.state.value == "granted"


# P2.9: protections (two models sharing GPU 0, a 30 s cooldown and a 10 s grace; time passes on the virtual loop)

P29_MODELS: dict[str, dict[str, Any]] = {"X": {"instances": 1, "gpus": [0]}, "Y": {"instances": 1, "gpus": [0]}}
P29 = {"EVICTION_COOLDOWN": 30.0, "EVICTION_GRACE": 10.0}


@pytest.fixture
def pctx() -> InprocRouter:
    router = InprocRouter(P29_MODELS, P29)
    try:
        yield router
    finally:
        router.close()


def _until(ctx: InprocRouter, check: Any, limit: float = 5.0) -> None:
    """Runs the loop (virtual time) until check() holds"""
    async def wait() -> None:
        deadline = ctx.loop.time() + limit
        while not check():
            assert ctx.loop.time() < deadline, f"timed out after {limit}s: {ctx.router.scheduler.inspect()}"
            await asyncio.sleep(0.01)
    ctx.run(wait())


def _served(ctx: InprocRouter, model: str) -> Req:
    req = ctx.send(model)
    _until(ctx, req.future.done)
    assert req.future.result().status_code == 200
    return req


def _row(ctx: InprocRouter, model: str) -> dict[str, Any]:
    return ctx.run(ctx.router.status_report(stats=False))["models"][model]


def _resident(ctx: InprocRouter) -> set[str]:
    return ctx.router.scheduler.state.ready_models()


def _send_with(ctx: InprocRouter, model: str, **extra: Any) -> Req:
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": "ping"}]})
    envelope = {"path": "/v1/chat/completions", "method": "POST", "body": body,
                "headers": {"content-type": "application/json"}, "is_streaming": False, "model": model, **extra}
    return Req(model, False, ctx.run(ctx.router.add_request(envelope)))


def test_protections_are_off_at_cooldown_zero() -> None:
    """With EVICTION_COOLDOWN at 0 a swap happens at once, however recently the resident served"""
    ctx = InprocRouter(P29_MODELS)
    try:
        _served(ctx, "X")
        _served(ctx, "Y")
        assert _resident(ctx) == {"Y"} and "protected" not in _row(ctx, "Y")
    finally:
        ctx.close()


def test_grace_keeps_a_resident_across_a_gap_and_its_queue_drains_first(pctx: InprocRouter) -> None:
    """An agent's gap shorter than the grace keeps its model; its next turn goes ahead of the waiting load"""
    _served(pctx, "X")
    pctx.settle(3.0) # a tool call
    y = pctx.send("Y")
    pctx.settle(0.5)
    assert not y.future.done() and _resident(pctx) == {"X"}
    row = _row(pctx, "X")
    assert row["protected"]["reason"] == "grace" and row["protected"]["until"] is not None
    assert _row(pctx, "Y")["waiting_for"] == ["X"]
    _served(pctx, "X") # the next turn, behind Y in the queue, is served first
    ended = pctx.clock()
    assert not y.future.done() and _resident(pctx) == {"X"}
    _until(pctx, y.future.done, limit=15.0)
    waited = pctx.clock() - ended
    assert P29["EVICTION_GRACE"] - 0.5 <= waited <= P29["EVICTION_GRACE"] + 1.0, waited
    assert _resident(pctx) == {"Y"}
    held = pctx.router.scheduler.held_idle_seconds()["X"]
    assert held >= P29["EVICTION_GRACE"] - 0.5, held # the GPU held X idle while Y waited


def test_the_deadline_bounds_the_wait_on_a_busy_model(pctx: InprocRouter) -> None:
    """A model with demand all the time is protected only until EVICTION_COOLDOWN after a load first wanted its room"""
    pctx.world.hold_chat("X")
    x = pctx.send("X")
    pctx.settle(0.5)
    y = pctx.send("Y")
    pctx.settle(25.0)
    assert not y.future.done() and _row(pctx, "X")["protected"]["reason"] == "grace"
    pctx.settle(6.0) # past the deadline: no longer protected, but its request still drains first
    assert "protected" not in _row(pctx, "X") and "waiting_for" not in _row(pctx, "Y")
    assert not y.future.done()
    pctx.world.release_chat("X")
    _until(pctx, y.future.done)
    assert x.future.done() and _resident(pctx) == {"Y"}


def test_a_model_swapped_back_within_the_window_gets_a_cooldown(pctx: InprocRouter) -> None:
    """Evicted by a swap and loaded again within EVICTION_COOLDOWN: its deadline runs from when it is ready"""
    _served(pctx, "X")
    pctx.settle(11.0) # X's grace lapses
    _served(pctx, "Y") # swaps X out
    x = pctx.send("X") # waits out Y's grace, then swaps X back within the window
    _until(pctx, x.future.done, limit=15.0)
    ready = pctx.clock()
    row = _row(pctx, "X")
    assert row["protected"]["reason"] == "cooldown", row
    assert abs(row["protected"]["until"] - (ready + P29["EVICTION_COOLDOWN"])) < 1.0, row
    pctx.world.hold_chat("X")
    pctx.send("X") # demand all along
    pctx.settle(20.0)
    y = pctx.send("Y") # a grace's deadline would run 30 s from here; the cooldown's runs from ready
    pctx.settle(5.0)
    assert _row(pctx, "Y")["waiting_for"] == ["X"]
    pctx.settle(6.0)
    assert "protected" not in _row(pctx, "X") and not y.future.done() # its request still drains first
    pctx.world.release_chat("X")
    _until(pctx, y.future.done)
    assert _resident(pctx) == {"Y"}


def test_an_explicit_unload_overrides_a_protection(pctx: InprocRouter) -> None:
    _served(pctx, "X")
    y = pctx.send("Y")
    pctx.settle(1.0)
    assert not y.future.done() and "protected" in _row(pctx, "X")
    op = pctx.loop.create_task(pctx.router.unload_model("X"))
    _until(pctx, lambda: op.done() and y.future.done(), limit=1.0)
    op.result()
    assert _resident(pctx) == {"Y"}


def test_an_explicit_load_waits_and_a_forced_one_overrides(pctx: InprocRouter) -> None:
    _served(pctx, "X")
    op = pctx.loop.create_task(pctx.router.load_model("Y"))
    pctx.settle(1.0)
    assert not op.done() and _resident(pctx) == {"X"}
    row = _row(pctx, "Y")
    assert row["state"] == "loading" and row["waiting_for"] == ["X"], row
    _until(pctx, op.done, limit=15.0) # X's grace lapses
    assert op.result() is True and _resident(pctx) == {"Y"}
    _served(pctx, "X") # Y never served a request, so nothing protects it
    forced = pctx.loop.create_task(pctx.router.load_model("Y", force=True))
    _until(pctx, forced.done, limit=1.0)
    assert forced.result() is True and _resident(pctx) == {"Y"}


def test_a_lease_ending_ends_the_grace(pctx: InprocRouter) -> None:
    """The last lease on a model released, with no demand outside it: its grace ends at once"""
    lease = pctx.run(pctx.router.acquire_lease("X", "agent", 60.0)).lease
    req = _send_with(pctx, "X", lease=lease.id)
    _until(pctx, req.future.done)
    assert "protected" in _row(pctx, "X")
    pctx.router.release_lease(lease.id)
    assert "protected" not in _row(pctx, "X")
    _served(pctx, "Y") # at once: nothing protects X
    assert _resident(pctx) == {"Y"}


def test_demand_outside_the_lease_keeps_the_grace(pctx: InprocRouter) -> None:
    """Another client used the model within the grace: the lease's holder is done, that client may not be"""
    lease = pctx.run(pctx.router.acquire_lease("X", "agent", 60.0, key="esa")).lease
    _until(pctx, _send_with(pctx, "X", lease=lease.id).future.done)
    _until(pctx, _send_with(pctx, "X", key="esa").future.done) # the lease's own key: not outside
    pctx.router.release_lease(lease.id)
    assert "protected" not in _row(pctx, "X")
    lease = pctx.run(pctx.router.acquire_lease("X", "agent", 60.0)).lease
    _until(pctx, _send_with(pctx, "X", lease=lease.id).future.done)
    _served(pctx, "X") # someone else
    pctx.router.release_lease(lease.id)
    assert _row(pctx, "X")["protected"]["reason"] == "grace"


def test_a_queued_lease_with_load_waits_for_the_protection(pctx: InprocRouter) -> None:
    _served(pctx, "X")
    lease = pctx.run(pctx.router.acquire_lease("Y", "agent", 60.0, queue=True, load=True)).lease
    pctx.settle(0.5)
    assert lease.state.value == "queued"
    assert {"holder": "protection", "model": "X"} in pctx.router.lease_view(lease)["ahead"]
    entry = pctx.router.model_snapshot()["lease_queue"][0]
    assert entry["waiting_for"] == ["X"] and entry["protected"] == ["X"]
    _until(pctx, lambda: lease.state.value == "granted" and _resident(pctx) == {"Y"}, limit=15.0)


def test_a_reload_lowering_the_cooldown_applies_at_once(pctx: InprocRouter) -> None:
    _served(pctx, "X")
    y = pctx.send("Y")
    pctx.settle(1.0)
    assert not y.future.done()
    pctx.edit_router(lambda d: d["router"].__setitem__("EVICTION_COOLDOWN", 0.0))
    op = pctx.reload()
    _until(pctx, lambda: op.done() and y.future.done(), limit=2.0)
    assert _resident(pctx) == {"Y"}


def test_a_queued_lease_waits_no_longer_than_the_deadline(pctx: InprocRouter) -> None:
    """A busy protected model holds a lease's load back for EVICTION_COOLDOWN, not for as long as its demand lasts"""
    pctx.world.hold_chat("X")
    x = pctx.send("X")
    pctx.settle(0.5)
    lease = pctx.run(pctx.router.acquire_lease("Y", "agent", 300.0, queue=True, load=True)).lease
    for _ in range(5): # demand all along, and the sweeper re-reading the queue at every step
        pctx.settle(5.0)
        pctx.router.scheduler.poke_leases()
        assert lease.state.value == "queued"
    pctx.settle(6.0) # past the deadline
    assert lease.state.value == "granted" and "protected" not in _row(pctx, "X")
    pctx.world.release_chat("X")
    _until(pctx, lambda: x.future.done() and _resident(pctx) == {"Y"})
