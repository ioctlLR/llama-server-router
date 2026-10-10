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
import contextlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI

from llama_server import create_app
from procs import SignalMode

FAKE_LLAMA_SERVER = "/fake/bin/llama-server"
FAKE_VENV = "/fake/venv"
STRATA_CONFIG_DIR = "/fake/strata"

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
}


def strata_config_path(model_id: str) -> str:
    """The fake strata-config path a model's config names; the fake reads the model id back off it"""
    return f"{STRATA_CONFIG_DIR}/{model_id}.json"


def write_inproc_configs(work_dir: Path, models: dict[str, dict[str, Any]],
                         settings: dict[str, Any] | None = None, base_port: int = 30000) -> tuple[Path, Path]:
    """
    Writes a config.json and presets.ini for an in-process router

    Args:
        work_dir (Path)                 : directory to write into
        models (dict)                   : model id -> its LLM entry (num_instance, gpus, engine, ...)
        settings (dict | None)          : ROUTER overrides on top of FAST_SETTINGS
        base_port (int)                 : LLM-base-port (fake ports, nothing binds them)

    Returns:
        tuple[Path, Path]: (config.json, presets.ini)
    """
    merged = dict(FAST_SETTINGS)
    merged.update(settings or {})
    llm: dict[str, Any] = {}
    for mid, entry in models.items():
        entry = dict(entry)
        if entry.get("engine") == "strata":
            entry.setdefault("venv", FAKE_VENV)
            entry.setdefault("strata-config", strata_config_path(mid))
        llm[mid] = entry
    config = {
        "LLM": llm,
        "ROUTER": merged,
        "API-port": 0,
        "LLM-base-port": base_port,
        "llama-server-executable": FAKE_LLAMA_SERVER,
    }
    config_path = work_dir / "config.json"
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    lines = ["[*]", "jinja = true"]
    for mid, entry in models.items():
        if entry.get("engine") == "strata":
            continue
        lines += ["", f"[{mid}]", f"model = /models/{mid}.gguf", "c = 1024", "np = 2"]
    presets_path = work_dir / "presets.ini"
    presets_path.write_text("\n".join(lines) + "\n")
    return config_path, presets_path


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

    kind is "llama" (a replica supervisor), "idle" (the metadata supervisor) or
    "strata". model is known at spawn for strata, and from the first
    /models/load for llama; None until then.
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
            app = create_app(None)
            app.state.presets = {model: {"c": 1024, "model": f"/models/{model}.gguf", "fail": None}}
            app.state.loaded.add(model)
        else:
            # Replicas and the idle supervisor share an argv; only the idle one sees no device.
            kind = "idle" if env.get("CUDA_VISIBLE_DEVICES") == "" else "llama"
            app = create_app(_flag(cmd, "--models-preset"), autoload="--no-models-autoload" not in cmd)
        app.state.load_gates = self.load_gates
        app.state.chat_gates = self.chat_gates
        app.state.fail_loads = self.fail_loads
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
    idle_port: int
    idle_pid: int | None
    idle_alive: bool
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
        Snapshot: per-GPU lock and swap state, per-port replica state, the idle supervisor, the queue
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
        idle_port=view["idle"]["port"],
        idle_pid=view["idle"]["pid"],
        idle_alive=view["idle"]["alive"],
        queued=view["queued"],
        forwarding=view["forwarding"],
        status=view["status"],
        running=view["running"],
    )
