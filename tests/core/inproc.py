"""
Runs the real LLMRouter in-process with its children and their HTTP faked

Every llama-server (or Strata server) the router would spawn becomes a FakeChild:
an in-process copy of tests/fake/llama_server.py's FastAPI app on the port the
router asked for, reached through an httpx transport keyed by port, with a pid,
an exit code, a signal log and a stderr tail the router can read back. The
world records how each child was spawned (command, env, session flag) and lets a
test crash a child, hold a load or a generation open, or make a load fail, so
the scheduler's load / evict / crash / cancel paths run in milliseconds with no
sockets and no GPU.

The seam is the two primitives the scheduler takes at construction: its
procs.Spawner (FakeWorld.spawn) and its httpx transport (FakeWorld.transport).
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import contextvars
import json
import signal
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI

from core import tomlw
from llama_server import create_app
from procs import SignalMode

FAKE_LLAMA_SERVER = "/fake/bin/llama-server"
FAKE_VENV = "/fake/venv"

# Everything polls at 1 ms, kills are instant and nothing waits a wall-clock minute.
FAST_SETTINGS: dict[str, Any] = {
    "MAX_MODELS_PER_GPU": 1,
    "EVICTION_POLICY": "lru",
    "QUEUE_HEAD_GRACE": 0.0,
    "QUEUE_FORCE_LOAD_TIMEOUT": 86400.0,
    # Short budgets: a Hypothesis sequence that holds a load gate and never releases it should
    # time the load out in seconds, not spend 10 s per retry; nothing legitimate here takes 2 s.
    "HEALTH_CHECK_INTERVAL": 0.001,
    "HEALTH_CHECK_TIMEOUT": 2.0,
    "LOAD_POLL_INTERVAL": 0.001,
    "LOAD_POLL_TIMEOUT": 2.0,
    "UNLOAD_POLL_INTERVAL": 0.001,
    "UNLOAD_POLL_TIMEOUT": 2.0,
    "START_RETRIES": 2,
    "GRACEFUL_KILL_TIMEOUT": 0.0,
    "NUM_GPUS": 2,
    # P2.9 off: the suites that test protections turn it on; the rest pin swap-at-once ordering.
    "EVICTION_COOLDOWN": 0.0,
    "EVICTION_GRACE": 0.0,
}


class FakeClock:
    """
    The scheduler's wall clock, which a test can move forward without sleeping

    It reads the real time plus an offset that only grows, so every interval the
    scheduler measures (a load's total_s, a request's wait) still advances with
    the loop, and advance() jumps a TTL or a queue timeout at once.
    """

    def __init__(self, now: Callable[[], float] = time.time, tick: float = 0.0) -> None:
        self.now = now # a virtual loop's time(), for a run that must not depend on the host's speed
        self.tick = tick # each read costs this long: virtual time stands still while code runs
        self.offset = 0.0

    def __call__(self) -> float:
        self.offset += self.tick
        return self.now() + self.offset

    def advance(self, seconds: float) -> None:
        assert seconds >= 0, "the clock never goes back"
        self.offset += seconds


def write_inproc_configs(work_dir: Path, models: dict[str, dict[str, Any]],
                         settings: dict[str, Any] | None = None, base_port: int = 30000) -> tuple[Path, Path]:
    """
    Writes a router.toml and models/<id>.toml for an in-process router

    Two engines: "llama" (the fake llama-server) and "strata". A llama.cpp
    model gets `model = /models/<id>.gguf`, `c = 1024`, `np = 2` in [args]
    (an entry's own "args" are merged over them); a Strata model gets an
    engine JSON in work_dir/strata/<id>.json whose model_name is its id.

    Args:
        work_dir (Path)                 : directory to write into
        models (dict)                   : model id -> {"instances", "gpus", "engine": "strata" (optional), "args"}
        settings (dict | None)          : [router] overrides on top of FAST_SETTINGS
        base_port (int)                 : llm_base_port (fake ports, nothing binds them)

    Returns:
        tuple[Path, Path]: (router.toml, models directory)
    """
    merged = dict(FAST_SETTINGS)
    merged.update(settings or {})
    models_dir = work_dir / "models"
    for mid, entry in models.items():
        write_inproc_model(work_dir, mid, entry)
    router_path = tomlw.write(work_dir / "router.toml", {
        "router": {"api_port": 0, "llm_base_port": base_port, **merged},
        "engines": {
            "llama": {"type": "llama.cpp", "binary": FAKE_LLAMA_SERVER, "defaults": {"jinja": True}},
            "strata": {"type": "strata", "venv": FAKE_VENV},
        },
    })
    return router_path, models_dir


def write_inproc_model(work_dir: Path, mid: str, entry: dict[str, Any]) -> Path:
    """
    Writes one models/<id>.toml (and a Strata model's engine JSON) the way write_inproc_configs does

    Args:
        work_dir (Path)     : the directory write_inproc_configs wrote into
        mid (str)           : the model id
        entry (dict)        : {"instances", "gpus", "engine": "strata" (optional), "args"}

    Returns:
        Path: the model file
    """
    models_dir = work_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    body: dict[str, Any] = {"instances": int(entry.get("instances", 1))}
    if "gpus" in entry:
        body["gpus"] = entry["gpus"]
    if entry.get("engine") == "strata":
        strata_dir = work_dir / "strata"
        strata_dir.mkdir(exist_ok=True)
        json_path = strata_dir / f"{mid}.json"
        json_path.write_text(json.dumps({"model_name": mid, "args": ["--native", f"/models/{mid}.gguf"]}))
        body = {"engine": "strata", **body, "config": str(json_path)}
    else:
        args = {"model": f"/models/{mid}.gguf", "c": 1024, "np": 2, **entry.get("args", {})}
        body = {"engine": "llama", **body, "args": args}
    return tomlw.write(models_dir / f"{mid}.toml", body)


def _flag(cmd: list[str], name: str) -> str | None:
    """The value following a `--name` flag in a command line, or None"""
    for i, arg in enumerate(cmd):
        if arg == name and i + 1 < len(cmd):
            return cmd[i + 1]
    return None


@dataclass
class FakeChild:
    """
    One spawned child, as procs.Child: its app, how it was spawned, whether it still runs

    kind is "llama" (a replica supervisor) or "strata". model is known at spawn
    for strata, and from the first /models/load for llama; None until then.
    """
    pid: int
    port: int
    kind: str
    cmd: list[str]
    env: dict[str, str]
    session: bool
    app: FastAPI
    model: str | None = None
    returncode: int | None = None
    signals: list[int] = field(default_factory=list)
    stderr: list[str] = field(default_factory=list)
    exited: asyncio.Event = field(default_factory=asyncio.Event)
    # Seconds a SIGTERM is ignored before the child exits; None (the default) dies at once.
    # A llama-server with a context to tear down does not exit on the spot, and one can sit
    # out the whole kill grace and die only on the SIGKILL.
    slow_term: float | None = None

    @property
    def alive(self) -> bool:
        return self.returncode is None

    def send_signal(self, sig: int, *, group: bool) -> None:
        """
        A signal ends the child at once (like a llama-server with nothing to flush)

        group=True is os.killpg: only a child spawned in its own session may be
        signalled that way; a dead child raises ProcessLookupError like the OS.
        """
        if group:
            assert self.session, f"killpg({self.pid}) on a child spawned without start_new_session"
        if self.returncode is not None:
            raise ProcessLookupError(self.pid)
        self.signals.append(sig)
        if sig == signal.SIGTERM and self.slow_term is not None:
            asyncio.get_running_loop().call_later(self.slow_term, self._exit, -int(sig))
            return
        self._exit(-int(sig))

    async def wait(self) -> int:
        await self.exited.wait()
        assert self.returncode is not None
        return self.returncode

    def stderr_tail(self) -> list[str]:
        return list(self.stderr)

    def crash(self, code: int = 137) -> None:
        """The child dies on its own (OOM-killed, segfault): the router finds out by polling"""
        if self.returncode is None:
            self._exit(code)

    def _exit(self, code: int) -> None:
        if self.returncode is not None:
            return # a SIGKILL escalation or a crash already settled the exit
        self.returncode = code
        self.exited.set()


class FakeWorld:
    """
    The process table and network the faked router lives in

    spawn is the procs.Spawner, transport the httpx transport that reaches the
    children. load_gates, chat_gates and fail_loads are shared by every child's
    app, so holding model M's load holds it on whichever replica the router
    loads it into.
    """

    def __init__(self) -> None:
        self.children: dict[int, FakeChild] = {} # pid -> child, every child ever spawned
        self.by_port: dict[int, FakeChild] = {} # port -> the child that holds it now
        self.load_gates: dict[str, asyncio.Event] = {}
        self.chat_gates: dict[str, asyncio.Event] = {}
        self.fail_loads: dict[str, str] = {}
        # model -> (exit code, stderr line): the next child spawned for it dies at once, before it listens
        self.die_on_spawn: dict[str, tuple[int, str]] = {}
        # ("load" | "chat", model) -> how many loads / completions have reached its held gate, ever
        self.parked: dict[tuple[str, str], int] = {}
        self._parked_changed = asyncio.Event()
        self.transport = PortTransport(self)
        self._next_pid = 1000

    # process table

    def alive(self) -> list[FakeChild]:
        return [c for c in self.children.values() if c.alive]

    def strata_child_for(self, model: str) -> FakeChild | None:
        """The live Strata child hosting model, if any"""
        for child in self.alive():
            if child.kind == "strata" and child.model == model:
                return child
        return None

    async def spawn(self, cmd: list[str], env: dict[str, str], mode: SignalMode) -> FakeChild:
        """
        The procs.Spawner: a fake child for the command the router built

        Raises:
            AssertionError: If a live child already holds the requested port
        """
        # A real spawn yields several times before the process exists; yield once here so a
        # scheduler that only claims a port after the spawn returns is caught by the assertion.
        await asyncio.sleep(0)
        port = int(_flag(cmd, "--port") or 0)
        holder = self.by_port.get(port)
        assert holder is None or not holder.alive, f"port {port} already held by live pid {holder.pid}"
        env = dict(env)
        model: str | None = None
        if _flag(cmd, "--engine") == "strata":
            kind = "strata"
            model = Path(_flag(cmd, "--config") or "").stem
            app = create_app(None, api_key=env.get("STRATA_API_KEY"), engine="strata")
            app.state.presets = {model: {"c": 1024, "model": f"/models/{model}.gguf", "fail": None, "np": 1}}
            app.state.loaded.add(model)
        else:
            kind = "llama"
            app = create_app(_flag(cmd, "--models-preset"), autoload="--no-models-autoload" not in cmd,
                             api_key=env.get("LLAMA_API_KEY"))
        app.state.load_gates = self.load_gates
        app.state.chat_gates = self.chat_gates
        # The world's injected failures first, then the preset's own fake-fail (what a config edit sets).
        app.state.fail_loads = collections.ChainMap(self.fail_loads, dict(app.state.fail_loads))
        app.state.on_parked = self._on_parked
        pid = self._next_pid
        self._next_pid += 1
        child = FakeChild(pid=pid, port=port, kind=kind, cmd=list(cmd), env=env,
                          session=mode is SignalMode.SESSION_GROUP, app=app, model=model)
        app.state.log = child.stderr.append
        self.children[pid] = child
        self.by_port[port] = child
        if model is not None and model in self.die_on_spawn:
            code, line = self.die_on_spawn.pop(model)
            child.stderr.append(line)
            child.crash(code)
        return child

    # injection

    # A gate present in the dict is always closed (release pops it), so a second hold must
    # keep the Event a pending load or generation is already waiting on, not replace it.

    def hold_load(self, model: str) -> None:
        """Keeps model 'loading' on any replica until release_load"""
        self.load_gates.setdefault(model, asyncio.Event())

    def release_load(self, model: str) -> None:
        gate = self.load_gates.pop(model, None)
        if gate is not None:
            gate.set()

    def hold_chat(self, model: str) -> None:
        """Keeps every completion for model pending until release_chat"""
        self.chat_gates.setdefault(model, asyncio.Event())

    def release_chat(self, model: str) -> None:
        gate = self.chat_gates.pop(model, None)
        if gate is not None:
            gate.set()

    # Waiting on these replaces sleeping "long enough": a test acts once the router is
    # provably at the point it means, however slowly the loop got there.

    def _on_parked(self, gate: str, model: str) -> None:
        self.parked[(gate, model)] = self.parked.get((gate, model), 0) + 1
        self._parked_changed.set()

    async def _until_parked(self, gate: str, model: str, count: int) -> None:
        while self.parked.get((gate, model), 0) < count:
            self._parked_changed.clear()
            await self._parked_changed.wait()

    async def loads_parked(self, model: str, count: int = 1) -> None:
        """
        Returns once count loads of model have reached its held load gate

        The load that parked there holds its GPUs' writers, has its replica
        spawned and is polling /models for the model to come up.
        """
        await self._until_parked("load", model, count)

    async def chats_parked(self, model: str, count: int = 1) -> None:
        """
        Returns once count completions for model have reached its held chat gate

        A forward parked there has been dispatched, holds its replica's slot and
        its GPU readers, and is waiting on the generation: in flight.
        """
        await self._until_parked("chat", model, count)

    def crash_worker(self, port: int, code: int = 139) -> str | None:
        """
        The worker behind the llama.cpp supervisor on port dies (a segfault); the supervisor stays up

        /models then shows its model failed, requests get "model is not loaded",
        and its held completions end the way router mode ends them. Returns the
        model, None if the port hosts no loaded llama.cpp model.
        """
        child = self.by_port.get(port)
        if child is None or not child.alive or child.kind != "llama" or child.model not in child.app.state.loaded:
            return None
        child.app.state.loaded.discard(child.model)
        child.app.state.failed[child.model] = code
        child.stderr.append("srv  log_server_r: http client error: Failed to read connection")
        # Wake its parked completions so they see the death (other replicas' ones simply finish).
        self.release_chat(child.model)
        return child.model

    def release_all(self) -> None:
        for model in list(self.load_gates):
            self.release_load(model)
        for model in list(self.chat_gates):
            self.release_chat(model)
        self.fail_loads.clear()


class PortTransport(httpx.AsyncBaseTransport):
    """
    Routes a request to the live child on its port, in-process through ASGI

    A dead or absent port refuses the connection; a child that dies while it is
    handling a request resets it, the way a killed server closes its sockets.
    """

    def __init__(self, world: FakeWorld) -> None:
        self.world = world

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        child = self.world.by_port.get(request.url.port or 0)
        if child is None or not child.alive:
            raise httpx.ConnectError("connection refused", request=request)
        if request.url.path == "/models/load" and child.model is None:
            with contextlib.suppress(ValueError):
                child.model = json.loads(request.content or b"{}").get("model")
        app_call = asyncio.ensure_future(httpx.ASGITransport(app=child.app).handle_async_request(request))
        died = asyncio.ensure_future(child.exited.wait())
        try:
            done, _ = await asyncio.wait({app_call, died}, return_when=asyncio.FIRST_COMPLETED)
            if app_call in done:
                return app_call.result()
            raise httpx.ReadError("connection reset by peer", request=request)
        finally:
            died.cancel()
            if not app_call.done():
                app_call.cancel()


# What the invariants read. Built from the router's own inspect().

@dataclass(frozen=True)
class GpuView:
    readers: int
    writer: bool
    swapping: bool


@dataclass(frozen=True)
class ReplicaView:
    port: int
    pid: int
    model: str | None # None while the replica is spawned but not yet hosting its model
    inflight: int
    alive: bool


@dataclass(frozen=True)
class Snapshot:
    gpus: dict[int, GpuView]
    replicas: dict[int, ReplicaView]
    queued: int
    forwarding: int
    status: str
    running: bool


def snapshot(router: Any) -> Snapshot:
    """
    Reads the scheduler's state as the invariants see it

    Args:
        router (LLMRouter): the in-process router

    Returns:
        Snapshot: per-GPU lock and swap state, per-port replica state, the queue
    """
    view = router.inspect()
    statuses = router.gpu_statuses()
    gpus = {
        g: GpuView(readers=v["readers"], writer=v["writer"], swapping=statuses.get(g) == "swapping")
        for g, v in view["gpus"].items()
    }
    replicas = {
        port: ReplicaView(port=port, pid=r["pid"], model=r["model"] if r["ready"] else None,
                          inflight=r["inflight"], alive=r["alive"])
        for port, r in view["replicas"].items()
    }
    return Snapshot(
        gpus=gpus,
        replicas=replicas,
        queued=view["queued"],
        forwarding=view["forwarding"],
        status=view["status"],
        running=view["running"],
    )


# ---------------------------------------------------------------------------
# The loads-table invariants (P3.5-2)
#
# tests/stateful/test_loads_recording.py pins each recorder rule on a hand-built
# sequence; this checks the class of them under any sequence the Hypothesis
# machine produces, on the rows the recorder itself wrote.

_current_load: contextvars.ContextVar["LoadFacts | None"] = \
    contextvars.ContextVar("load_under_recording", default=None)


@dataclass
class LoadFacts:
    """What one load did, as the recorder's own seams report it"""
    model: str
    caller: str
    plan: Any = None                      # the plan the load ran under (None = never planned)
    crashed_at_plan: bool = False         # state.crashed when the plan was taken
    loaded_at_plan: bool = False          # the model resident when the plan was taken
    consumed_at_plan: float = 0.0         # last consume of the crash mark, in loop time
    spawns: int = 0                       # children this load spawned
    spawns_at_read: int | None = None     # spawns before the residency read ran
    rows: int = 0                         # rows this load recorded
    unloads: list[dict[str, Any]] = field(default_factory=list)  # the unloads rows its evictions wrote
    result: str | None = None             # None while the load is still running


class LoadEventChecks:
    """
    The recorder invariants, read off the rows the scheduler wrote

    Wraps the seams the load-event recorder uses — the load entry, its plan, the
    residency read, the spawn, the row sink, the reap that observes a crash, and
    the state calls that consume the crash mark — and enforces, per row:

      accounting  one row per load that planned work; none for an already-resident
                  no-op, for a refused submit, for a load of an unconfigured model, for
                  one a lease refused (ModelLeased, before any work) or for a lease's
                  load whose lease ended while it waited (LeaseEnded, before any plan)
      trigger     "reload_after_crash" only for a model whose last ready replica died
                  a death the router did not signal (a crash), unconsumed since: a
                  settled reload, an eviction, an unload and a stop all consume it
      evicted     a non-ok row names only models with no ready replica at the write
      timings     the row's spawn_s/load_s pair is one replica's and fits inside
                  total_s; load_s is null wherever spawn_s is; both null when no
                  spawn attempt ran (a lease wait is not a spawn); load_s null for
                  Strata, which loads before it listens; wait_s is always measured,
                  all of total_s for a load that never got its lease; evict_s is
                  null exactly when the load started no eviction; wait, evictions
                  and the spawn pair together fit total_s
      unloads     every kill writes one unloads row with a known trigger and outcome,
                  kill_s measured; a swap row is written inside the load of the model
                  it names in evicted_for and has no wait of its own, an unload or
                  reload row has its wait and no evicted_for; an ok row leaves no
                  replica of its model tracked; a load's evicted list is the swap
                  rows its evictions wrote that stop() did not cut short (all of
                  them, for an ok load)
      residency   cache_resident_bytes/cache_total_bytes are read before the load's
                  first spawn, i.e. at decision time
      shape       engine and gpus describe the model the row is for

    and, at a quiescent point (check_resident_times): state.times names only models
    with a tracked replica, so a crash of a model's last replica leaves no record of
    it as loaded, and the crash mark — not a times entry — carries the reload trigger.

    Violations accumulate; check() raises. Row rules run at the write, so a row that
    lies is caught before the sequence moves on.
    """

    def __init__(self, router: Any, world: FakeWorld, loop: asyncio.AbstractEventLoop) -> None:
        self.router = router
        self.world = world
        self.loop = loop
        self.violations: list[str] = []
        self.loads: list[LoadFacts] = []
        self.rows: list[dict[str, Any]] = []
        self.unload_rows: list[dict[str, Any]] = []
        self.deaths: list[tuple[float, str, bool, str]] = []  # (loop time, model, ready, crash|kill)
        self.consumed: dict[str, float] = {}                  # model -> last mark consume
        self.attach()

    # ---- wiring

    def attach(self) -> None:
        sched = self.router.scheduler
        orig_load = sched._load

        async def load(model_id: str, trigger: str = "explicit", **kwargs: Any) -> bool:
            facts = LoadFacts(model=model_id, caller=trigger)
            self.loads.append(facts)
            token = _current_load.set(facts)
            try:
                result = await orig_load(model_id, trigger, **kwargs)
                facts.result = "ok"
                return result
            except asyncio.CancelledError:
                facts.result = "cancelled"
                raise
            except Exception as exc:
                facts.result = f"raised {type(exc).__name__}"
                raise
            finally:
                _current_load.reset(token)

        sched._load = load

        orig_lock = sched._lock_for_load

        async def lock(model_id: str, *args: Any, **kwargs: Any) -> Any:
            plan, lease = await orig_lock(model_id, *args, **kwargs)
            facts = _current_load.get()
            if facts is not None and facts.plan is None:
                facts.plan = plan
                facts.crashed_at_plan = model_id in sched.state.crashed
                facts.loaded_at_plan = model_id in sched.state.loaded_models()
                facts.consumed_at_plan = self.consumed.get(model_id, 0.0)
            return plan, lease

        sched._lock_for_load = lock

        orig_cache = sched._cache_bytes_of

        def cache_bytes(model_id: str) -> tuple[int, int]:
            facts = _current_load.get()
            if facts is not None and facts.spawns_at_read is None:
                facts.spawns_at_read = facts.spawns
            return orig_cache(model_id) if orig_cache is not None else (0, 0)

        sched._cache_bytes_of = cache_bytes

        orig_spawn = sched._spawner

        async def spawn(cmd: list[str], env: dict[str, str], mode: Any) -> Any:
            facts = _current_load.get()
            if facts is not None:
                facts.spawns += 1
            return await orig_spawn(cmd, env, mode)

        sched._spawner = spawn

        orig_sink = sched._record_load

        async def sink(event: dict[str, Any]) -> None:
            facts = _current_load.get()
            if facts is not None:
                facts.rows += 1
            self.rows.append(dict(event))
            self.check_row(event, facts)
            if orig_sink is not None:
                await orig_sink(event)

        sched._record_load = sink

        orig_unload_sink = sched._record_unload

        async def unload_sink(event: dict[str, Any]) -> None:
            facts = _current_load.get()
            if facts is not None and event["trigger"] == "swap":
                facts.unloads.append(dict(event))
            self.unload_rows.append(dict(event))
            self.check_unload_row(event, facts)
            if orig_unload_sink is not None:
                await orig_unload_sink(event)

        sched._record_unload = unload_sink

        for name in ("forget", "mark_loaded"):  # the two calls that consume a crash mark
            orig_state = getattr(sched.state, name)

            def consume(*args: Any, _o=orig_state, _n=name) -> Any:
                self.consumed[args[0]] = self.loop.time()
                return _o(*args)

            setattr(sched.state, name, consume)

        orig_reap = sched.reap_dead

        def reap() -> None:
            for replica in sched.state.dead_replicas():
                child = self.world.by_port.get(replica.port)
                # A child the router signalled is a kill (an eviction, an unload, a stop);
                # one that died with no signal is a crash, which is what the trigger names.
                kind = "crash" if child is not None and not child.signals else "kill"
                self.deaths.append((self.loop.time(), replica.model, replica.ready, kind))
            orig_reap()

        sched.reap_dead = reap

        orig_stop = self.router.stop

        async def stop() -> bool:
            result = await orig_stop()
            now = self.loop.time()
            for mid in self.router.config.models:
                self.consumed[mid] = now  # stop() clears the state, marks included
            return result

        self.router.stop = stop

    # ---- rules

    def bad(self, msg: str) -> None:
        self.violations.append(msg)

    def check_row(self, ev: dict[str, Any], facts: LoadFacts | None) -> None:
        model = ev["model"]
        if facts is None:
            self.bad(f"row for {model} was written outside a load")
            return
        if facts.rows > 1:
            self.bad(f"{model}: load recorded {facts.rows} rows (one load, one row)")
        plan = facts.plan
        cfg = self.router.config.models.get(model)
        if cfg is None:
            self.bad(f"{model}: a row was recorded for a model that is not configured")
            return
        if ev["engine"] != ("strata" if cfg.is_strata else "llama.cpp"):
            self.bad(f"{model}: engine {ev['engine']}")
        if list(ev["gpus"]) != list(self.router.placement.gpus_of(model)):
            self.bad(f"{model}: gpus {ev['gpus']} is not the model's placement")
        if plan is not None and list(ev["gpus"]) != list(plan.gpus):
            self.bad(f"{model}: gpus {ev['gpus']} is not the plan's")

        if ev["trigger"] == "reload_after_crash":
            if plan is None or model in plan.loaded:
                self.bad(f"{model}: reload_after_crash for a model the plan found resident")
            if not facts.crashed_at_plan:
                self.bad(f"{model}: reload_after_crash with no crash mark at the plan")
            since = facts.consumed_at_plan
            if not any(d[1] == model and d[2] and d[3] == "crash" and d[0] > since for d in self.deaths):
                self.bad(f"{model}: reload_after_crash with no crash of a ready replica since its "
                         f"last consume (unload, eviction, settled reload or stop)")
        elif facts.crashed_at_plan and plan is not None and model not in plan.loaded:
            self.bad(f"{model}: trigger {ev['trigger']} for a model that lost every replica to a crash")

        if ev["outcome"] == "ok" and plan is not None and ev["evicted"] != sorted(plan.evict):
            self.bad(f"{model} ok: evicted {ev['evicted']} is not what the load evicted {sorted(plan.evict)}")
        if ev["outcome"] != "ok":
            resident = self.router.scheduler.state.loaded_models()
            for gone in ev["evicted"]:
                if gone in resident:
                    self.bad(f"{model} {ev['outcome']}: evicted {gone} is still resident at the write")

        spawn_s, load_s, total_s = ev["spawn_s"], ev["load_s"], ev["total_s"]
        if not (isinstance(total_s, (int, float)) and total_s > 0):
            self.bad(f"{model}: total_s {total_s}")
        if spawn_s is not None and total_s and spawn_s > total_s + 1e-6:
            self.bad(f"{model}: spawn_s {spawn_s} exceeds total_s {total_s}")
        if load_s is not None:
            if spawn_s is None:
                self.bad(f"{model}: load_s {load_s} with spawn_s null")
            elif spawn_s + load_s > total_s + 1e-6:
                self.bad(f"{model}: spawn_s {spawn_s} + load_s {load_s} exceeds total_s {total_s}")
        if ev["engine"] == "strata" and load_s is not None:
            self.bad(f"{model}: a Strata row has load_s {load_s} (it loads before it listens)")
        if ev["outcome"] == "ok":
            if spawn_s is None:
                self.bad(f"{model} ok: spawn_s null for a load that settled a replica")
            if ev["engine"] == "llama.cpp" and load_s is None:
                self.bad(f"{model} ok: load_s null for a llama.cpp load that settled a replica")
        wait_s, evict_s = ev["wait_s"], ev["evict_s"]
        if not (isinstance(wait_s, (int, float)) and wait_s >= 0):
            self.bad(f"{model}: wait_s {wait_s}")
        elif plan is None and wait_s != total_s:
            self.bad(f"{model}: wait_s {wait_s} for a load that never got its lease is not total_s {total_s}")
        elif total_s and wait_s + (evict_s or 0.0) + (spawn_s or 0.0) + (load_s or 0.0) > total_s + 1e-6:
            self.bad(f"{model}: wait_s {wait_s} + evict_s {evict_s} + spawn_s {spawn_s} + load_s {load_s} "
                     f"exceeds total_s {total_s}")
        if evict_s is not None and not evict_s >= 0:
            self.bad(f"{model}: evict_s {evict_s}")
        if ev["evicted"] and evict_s is None:
            self.bad(f"{model}: evicted {ev['evicted']} with evict_s null")
        if evict_s is not None and (plan is None or not plan.evict):
            self.bad(f"{model}: evict_s {evict_s} for a load that planned no eviction")
        # A kill that raised still counts as evicted (the load moves on); one stop() cut short does not.
        swapped = sorted(r["model"] for r in facts.unloads if r["outcome"] != "cancelled")
        if ev["outcome"] == "ok" and ev["evicted"] != swapped:
            self.bad(f"{model} ok: evicted {ev['evicted']} is not its swap unloads {swapped}")
        elif not set(ev["evicted"]) <= set(swapped):
            self.bad(f"{model} {ev['outcome']}: evicted {ev['evicted']} beyond its swap unloads {swapped}")

        if ev["outcome"] == "cancelled" and ev["error"] is not None:
            self.bad(f"{model} cancelled: carries error {ev['error']!r}")
        if ev["outcome"] == "failed" and not ev["error"]:
            self.bad(f"{model} failed: no reason recorded")

        if facts.spawns_at_read is None:
            if ev["outcome"] == "ok":
                self.bad(f"{model} ok: the residency pair was never read for a load that planned work")
        elif facts.spawns_at_read > 0:
            self.bad(f"{model}: the residency pair was read after {facts.spawns_at_read} "
                     f"spawn(s) of this load, not at decision time")

    def check_unload_row(self, ev: dict[str, Any], facts: LoadFacts | None) -> None:
        model, trigger = ev["model"], ev["trigger"]
        if trigger not in ("swap", "unload", "reload"):
            self.bad(f"{model}: unload trigger {trigger!r}")
        if ev["outcome"] not in ("ok", "failed", "cancelled"):
            self.bad(f"{model}: unload outcome {ev['outcome']!r}")
        if not (isinstance(ev["kill_s"], (int, float)) and ev["kill_s"] >= 0):
            self.bad(f"{model}: kill_s {ev['kill_s']}")
        if ev["replicas"] < 1:
            self.bad(f"{model}: an unload row for {ev['replicas']} replicas")
        if trigger == "swap":
            if facts is None or facts.model != ev["evicted_for"]:
                self.bad(f"{model}: swap row evicted_for {ev['evicted_for']} written outside that model's load")
            if ev["wait_s"] is not None:
                self.bad(f"{model}: swap row has wait_s {ev['wait_s']} (its load's row has it)")
        else:
            if ev["evicted_for"] is not None:
                self.bad(f"{model}: {trigger} row names evicted_for {ev['evicted_for']}")
            if not (isinstance(ev["wait_s"], (int, float)) and ev["wait_s"] >= 0):
                self.bad(f"{model}: {trigger} row wait_s {ev['wait_s']}")
        if ev["outcome"] == "ok":
            left = [r.port for r in self.router.scheduler.state.replicas.values() if r.model == model]
            if left:
                self.bad(f"{model}: ok {trigger} row with replicas {left} still tracked")

    def check(self) -> None:
        """The invariants that hold at every instant, including a load in flight"""
        for facts in self.loads:
            if facts.result is None:
                continue  # still running: its row has not been written
            planned = facts.plan is not None and not facts.plan.already_resident
            if facts.result in ("raised ValueError", "raised UnknownModel"):
                planned = False  # an unconfigured model plans nothing and records nothing
            if facts.result == "raised ModelLeased":
                planned = False  # refused by a lease before any eviction or spawn: no load, no row
            if planned and facts.rows != 1:
                self.bad(f"{model_name(facts)}: recorded {facts.rows} rows for a load that planned work")
            if not planned and facts.rows != 0:
                self.bad(f"{model_name(facts)}: recorded {facts.rows} rows for a load that planned nothing")
        if self.violations:
            seen, uniq = set(), []
            for v in self.violations:
                if v not in seen:
                    seen.add(v)
                    uniq.append(v)
            self.violations.clear()
            raise AssertionError("loads recorder: " + "; ".join(uniq))

    def check_resident_times(self) -> None:
        """At a quiet point, state.times names only models with a tracked replica"""
        state = self.router.scheduler.state
        tracked = {r.model for r in state.replicas.values()}
        stale = sorted(set(state.times) - tracked)
        assert not stale, f"times describes model(s) {stale} with no tracked replica at a quiet router"


def model_name(facts: LoadFacts) -> str:
    return f"{facts.model} ({facts.caller}, {facts.result})"
