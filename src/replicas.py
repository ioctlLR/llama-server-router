"""
What a replica is: its engine arm, its placement, and the process behind it

A replica is one engine process hosting exactly one model on a fixed set of
GPUs. The two engines differ in ways the scheduler must not have to remember
at each call site, so they are two types:

- LlamaCppReplica: a llama-server multi-model supervisor started bare, healthy
  before any weights load; the model is loaded into it afterwards (the
  incremental load, which only this arm has) and llama.cpp flags a worker that
  dies loading inside /models. Signalled by pid.
- StrataReplica: Strata's serve/server.py, which loads its one model before it
  listens (health covers the load; an early exit is the load failure), re-sets
  the GPU mask itself from --gpu, and spawns the engine as a child, so it runs
  in its own session and is signalled as a process group.

Placement is the router's GPU accounting: the config's `gpus` is the single
source of truth for both the per-GPU residency count and the mask each process
gets (CUDA_VISIBLE_DEVICES / HIP_VISIBLE_DEVICES, and GGML_VK_VISIBLE_DEVICES
through the ROUTER.VULKAN_DEVICES map, since Vulkan numbers devices its own
way). The idle metadata supervisor gets every mask empty: a llama-server that
sees no device loads no weights and holds no VRAM, but still serves /v1/models
and /props for the whole preset.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any, ClassVar, Literal

import httpx

from config import ConfigError, ModelCfg, RouterConfig
from procs import Exited, Probed, ProcessGroup, SignalMode, TimedOut, await_probe

ClientFactory = Callable[..., httpx.AsyncClient]


@dataclass(frozen=True)
class LoadFailure:
    """
    Why a replica did not come up hosting its model

    fatal marks a deterministic failure (the worker died or rejected the load),
    which a retry would hit again; a transient stall is retried.
    """
    reason: str
    fatal: bool


def worker_said(proc: ProcessGroup) -> str:
    """The worker's own error line, or a pointer to the logs when it wrote none."""
    return proc.last_error_line() or "no error line on its stderr (check the llama-server logs)"


def detect_num_gpus(config: RouterConfig) -> int:
    """
    The GPU count: ROUTER.NUM_GPUS, else NVML, else the highest explicit pin + 1, else 1

    Args:
        config (RouterConfig): the loaded config.json

    Returns:
        int: how many GPUs the router accounts for
    """
    configured = config.router.NUM_GPUS
    if configured:
        return max(1, int(configured))
    try:
        import pynvml
        pynvml.nvmlInit()
        n = pynvml.nvmlDeviceGetCount()
        if n > 0:
            return n
    except Exception:
        pass
    max_pin = 0
    for mcfg in config.LLM.values():
        raw = mcfg.gpus
        for v in raw if isinstance(raw, list) else [raw]:
            if isinstance(v, int) and v > max_pin:
                max_pin = v
    return max_pin + 1


def resolve_gpus(model_id: str, raw: list[int | str] | int | str | None, num_gpus: int) -> tuple[int, ...]:
    """
    Normalizes a model's "gpus" field to a sorted tuple of valid GPU ids

    None maps to (0,); -1 / "all" / "*" to every GPU. Out-of-range and invalid
    ids are logged and dropped; none left means (0,).

    Args:
        model_id (str)  : the model (for the log line)
        raw             : the config value
        num_gpus (int)  : the detected GPU count

    Returns:
        tuple[int, ...]: the GPUs the model is pinned to
    """
    if raw is None:
        return (0,)
    items: Iterable[int | str] = raw if isinstance(raw, list) else [raw]
    ids: set[int] = set()
    for v in items:
        if isinstance(v, str) and v.strip().lower() in ("all", "*"):
            return tuple(range(num_gpus))
        try:
            i = int(v)
        except (TypeError, ValueError):
            print(f"[ROUTER] {model_id}: invalid gpu id {v!r}, ignoring", flush=True)
            continue
        if i == -1:
            return tuple(range(num_gpus))
        if 0 <= i < num_gpus:
            ids.add(i)
        else:
            print(f"[ROUTER] {model_id}: gpu id {i} out of range (num_gpus={num_gpus}), ignoring", flush=True)
    if not ids:
        print(f"[ROUTER] {model_id}: no valid gpu ids, defaulting to [0]", flush=True)
        return (0,)
    return tuple(sorted(ids))


@dataclass(frozen=True)
class Placement:
    """
    Where every configured model lives, and how that becomes a process's device mask

    Computed once from config (P5 makes it scheduler-owned state); every
    accounting and masking decision reads it through here.
    """
    num_gpus: int
    model_gpus: dict[str, tuple[int, ...]]
    vulkan_devices: tuple[int, ...] | None # router GPU i -> Vulkan index; None leaves GGML_VK_VISIBLE_DEVICES inherited

    @classmethod
    def from_config(cls, config: RouterConfig, num_gpus: int) -> Placement:
        """
        Resolves every model's pins and checks the Vulkan map covers them

        Raises:
            ConfigError: If ROUTER.VULKAN_DEVICES has no entry for a pinned GPU
        """
        model_gpus = {mid: resolve_gpus(mid, mcfg.gpus, num_gpus) for mid, mcfg in config.LLM.items()}
        raw = config.router.VULKAN_DEVICES
        if raw is not None:
            for mid, gpus in model_gpus.items():
                missing = [g for g in gpus if g >= len(raw)]
                if missing:
                    raise ConfigError(f"ROUTER.VULKAN_DEVICES {raw!r} has no entry for GPU(s) {missing} pinned by {mid}")
        return cls(num_gpus=num_gpus, model_gpus=model_gpus,
                   vulkan_devices=tuple(raw) if raw is not None else None)

    def gpus_of(self, model_id: str | None) -> tuple[int, ...]:
        """A model's pins; an unknown or absent model touches GPU 0 only (as the old accounting did)."""
        if model_id is None:
            return (0,)
        return self.model_gpus.get(model_id, (0,))

    def all_gpus(self) -> tuple[int, ...]:
        return tuple(range(self.num_gpus))

    @staticmethod
    def cuda_mask(gpus: Iterable[int]) -> str:
        return ",".join(str(g) for g in gpus)

    def vulkan_mask(self, gpus: Iterable[int]) -> str | None:
        """GGML_VK_VISIBLE_DEVICES for these GPUs, or None when no map is configured."""
        if self.vulkan_devices is None:
            return None
        return ",".join(str(self.vulkan_devices[g]) for g in gpus)

    def replica_env(self, gpus: Iterable[int]) -> dict[str, str]:
        """
        The environment for a replica pinned to gpus

        Both CUDA and HIP masks are set so the mask is backend-agnostic; ggml
        reserves a context and buffers on every visible device, so masking
        keeps that overhead off co-resident models' GPUs and devices renumber
        from 0 inside the process (which is why presets carry no `device` key).
        """
        gpus = tuple(gpus)
        env = dict(os.environ)
        mask = self.cuda_mask(gpus)
        env["CUDA_VISIBLE_DEVICES"] = mask
        env["HIP_VISIBLE_DEVICES"] = mask
        vk = self.vulkan_mask(gpus)
        if vk is not None:
            env["GGML_VK_VISIBLE_DEVICES"] = vk
        return env

    @staticmethod
    def idle_env() -> dict[str, str]:
        """No visible device on any backend: a pure metadata daemon."""
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["HIP_VISIBLE_DEVICES"] = ""
        env["GGML_VK_VISIBLE_DEVICES"] = "" # Vulkan ignores the CUDA/HIP mask; empty hides every device, no map needed
        return env


def llama_command(exe: str, port: int, presets_path: str) -> list[str]:
    """
    A bare llama-server multi-model supervisor on port, serving the whole preset

    It autoloads nothing: the router loads the one model through POST /models/load.
    With autoload on, any request naming another preset model (a client's
    `GET /props?model=X` probe) made the supervisor load X itself, on this
    replica's GPUs and outside the router's accounting.
    """
    return [exe, "--host", "0.0.0.0", "--port", str(port), "--models-preset", presets_path,
            "--no-models-autoload", "--metrics"]


def idle_command(exe: str, port: int, presets_path: str) -> list[str]:
    """The idle metadata supervisor: a replica's argv; its empty device env is what makes it idle."""
    return llama_command(exe, port, presets_path)


def strata_command(cfg: ModelCfg, port: int, mask: str) -> list[str]:
    """
    Strata's serve/server.py under the venv's python, told its port and GPUs

    Strata re-sets the device mask itself from --gpu, so it is handed the same
    GPUs the environment masks.
    """
    venv = cfg.venv
    python = os.path.join(venv, "bin", "python") if venv else "python3"
    server = cfg.strata_server or os.path.join(os.path.dirname(os.path.normpath(venv or ".")), "serve", "server.py")
    return [python, server, "--engine", "strata", "--config", str(cfg.strata_config),
            "--host", "127.0.0.1", "--port", str(port), "--gpu", mask]


@dataclass(eq=False)
class LlamaCppReplica:
    """A llama-server supervisor hosting one model; ready once that model is loaded into it."""
    engine: ClassVar[Literal["llama.cpp"]] = "llama.cpp"
    signal_mode: ClassVar[SignalMode] = SignalMode.LEADER

    port: int
    model: str
    gpus: tuple[int, ...]
    proc: ProcessGroup
    inflight: int = 0 # requests being forwarded to it right now
    ready: bool = False # the model is loaded and the replica may serve

    @property
    def alive(self) -> bool:
        return self.proc.alive

    async def load(self, client: ClientFactory, poll_interval: float, timeout: float) -> LoadFailure | None:
        """
        The incremental load: POST /models/load, then poll /models until "loaded"

        llama-server's supervisor stays healthy when a worker dies loading
        (typically CUDA OOM, or a stale `device` key under the mask) and only
        flags it inside /models as "failed": true / "exit_code"; the supervisor
        itself exiting, or a 4xx/5xx on the POST, are the other two fatal
        shapes. Each reports the worker's own last error line.

        Args:
            client (ClientFactory)  : builds the httpx client (the test seam)
            poll_interval (float)   : seconds between /models polls
            timeout (float)         : LOAD_POLL_TIMEOUT, applied to the POST and again to the polling
                                      (so a load may take up to twice this before it is reported stalled)

        Returns:
            None once loaded, else the LoadFailure
        """
        base = f"http://0.0.0.0:{self.port}"
        try:
            async with client() as http:
                resp = await http.post(f"{base}/models/load", json={"model": self.model}, timeout=timeout)
        except Exception as exc:
            return LoadFailure(f"load request to port {self.port} failed: {exc}", fatal=False)
        if resp.status_code >= 400:
            return LoadFailure(f"{self.model} load rejected by worker on port {self.port} "
                               f"(HTTP {resp.status_code}): {resp.text[:200]}", fatal=True)

        async def probe() -> dict[str, Any] | None:
            try:
                status = (await fetch_model_reports(client, self.port)).get(self.model, {})
            except Exception:
                return None
            if status.get("value") == "loaded":
                return status
            if status.get("failed") or (status.get("exit_code") not in (None, 0)):
                return status
            return None

        match await await_probe(self.proc, probe, poll_interval, timeout):
            case Probed(value=status) if status.get("value") == "loaded":
                return None
            case Probed(value=status):
                return LoadFailure(f"{self.model} worker on port {self.port} failed to load "
                                   f"(exit_code {status.get('exit_code')}): {worker_said(self.proc)}", fatal=True)
            case Exited(code=code):
                return LoadFailure(f"{self.model} worker on port {self.port} exited (code {code}) during load: "
                                   f"{worker_said(self.proc)}", fatal=True)
            case _:
                return LoadFailure(f"timed out after {timeout}s waiting for {self.model} to load on port {self.port}",
                                   fatal=False)


async def fetch_model_reports(client: ClientFactory, port: int) -> dict[str, dict[str, Any]]:
    """
    Queries a llama-server supervisor for the status object of every model it knows

    Args:
        client (ClientFactory)  : builds the httpx client
        port (int)              : the supervisor's port

    Returns:
        {model_id: status} with the "value" / "failed" / "exit_code" fields the load poll reads
    """
    async with client() as http:
        resp = await http.get(f"http://0.0.0.0:{port}/models", timeout=5.0)
        resp.raise_for_status()
        data = resp.json()
        return {m.get("id"): (m.get("status") or {}) for m in data.get("data", [])}


@dataclass(eq=False)
class StrataReplica:
    """
    A Strata server hosting its one model; ready as soon as it is healthy

    There is no incremental load: the process loaded before it listened, so
    this arm has no load operation to call, and nothing to unload short of
    terminating the group.
    """
    engine: ClassVar[Literal["strata"]] = "strata"
    signal_mode: ClassVar[SignalMode] = SignalMode.SESSION_GROUP

    port: int
    model: str
    gpus: tuple[int, ...]
    proc: ProcessGroup
    inflight: int = 0
    ready: bool = False

    @property
    def alive(self) -> bool:
        return self.proc.alive


Replica = LlamaCppReplica | StrataReplica


@dataclass(eq=False)
class IdleSupervisor:
    """
    The bare metadata supervisor, alive only while zero replicas are loaded

    Tracked apart from the replicas on purpose: it hosts no model and holds no
    GPU, so it must never count as a loaded replica, never be picked to serve,
    and never be evicted as one. It exists so /v1/models can proxy a real
    llama.cpp process for the whole preset when nothing else is up.
    """
    port: int
    proc: ProcessGroup

    @property
    def alive(self) -> bool:
        return self.proc.alive


@dataclass
class ModelTimes:
    """When a model last loaded and was last asked for; the eviction policies' inputs."""
    loaded_at: float | None = None
    last_used: float | None = None


@dataclass
class SchedulerState:
    """
    The one value every scheduling decision reads and every operation writes

    Replaces the eight structures that had to agree by hand (processes,
    _group_pids, _idle_proc, port_model, inflight, model_gpus, model_loaded_at,
    model_last_used): a replica carries its own model, GPUs, in-flight count,
    readiness and process (with its signalling mode); the idle supervisor is
    its own field; placement is read-only topology; times are per resident model
    (a crash of a model's last replica drops its entry).
    """
    placement: Placement
    replicas: dict[int, Replica] = field(default_factory=dict) # port -> replica, from spawn until kill or reap
    reserved: set[int] = field(default_factory=set) # ports handed to a load whose spawn has not registered yet
    idle: IdleSupervisor | None = None
    times: dict[str, ModelTimes] = field(default_factory=dict)
    # Models whose last departure was a crash, marked by reap where the crash is observed and
    # dropped by a settled reload, an eviction or an unload: the recorded trigger reads this
    # marker, never the presence of a times entry (which a late touch can resurrect).
    crashed: set[str] = field(default_factory=set)

    # replicas

    def ports(self) -> list[int]:
        """Every tracked port, ready or not, sorted."""
        return sorted(self.replicas)

    def serving_replicas(self) -> list[Replica]:
        """Replicas that are ready and alive, by port."""
        return [r for _, r in sorted(self.replicas.items()) if r.ready and r.alive]

    def loaded_models(self) -> set[str]:
        """Models with at least one ready, live replica."""
        return {r.model for r in self.serving_replicas()}

    def model_ports(self, model_id: str) -> list[int]:
        """The sorted ports of a model's ready, live replicas."""
        return [r.port for r in self.serving_replicas() if r.model == model_id]

    def instances(self) -> dict[int, str]:
        """port -> model, for every ready replica (dead-but-unreaped included, as /router always showed)."""
        return {port: r.model for port, r in sorted(self.replicas.items()) if r.ready}

    def dead_replicas(self) -> list[Replica]:
        return [r for r in self.replicas.values() if not r.alive]

    def remove(self, port: int) -> Replica | None:
        return self.replicas.pop(port, None)

    def alloc_ports(self, n: int, base_port: int) -> list[int]:
        """
        The n lowest ports at or above base_port that no replica holds and no load has reserved

        The ports are reserved here, at once, because the spawn that will hold
        them yields before it registers its replica, and a concurrent load on
        other GPUs must not be handed the same ports in between. The spawner
        releases a reservation when its replica registers or its spawn fails.
        """
        ports: list[int] = []
        used = set(self.replicas) | self.reserved
        p = base_port
        while len(ports) < n:
            if p not in used:
                ports.append(p)
                used.add(p)
            p += 1
        self.reserved.update(ports)
        return ports

    def inflight_on(self, gpu: int) -> int:
        """Requests in flight on ready, live replicas pinned to gpu."""
        return sum(r.inflight for r in self.serving_replicas() if gpu in r.gpus)

    def proxy_port(self) -> int | None:
        """
        A live llama.cpp supervisor to proxy metadata from

        A real replica first (it also carries rich per-model meta; a Strata
        replica only knows its own model under its own name), else the idle
        supervisor, else None.
        """
        for port, r in sorted(self.replicas.items()):
            if r.alive and isinstance(r, LlamaCppReplica):
                return port
        if self.idle is not None and self.idle.alive:
            return self.idle.port
        return None

    # model times

    def touch(self, model_id: str, now: float) -> None:
        self.times.setdefault(model_id, ModelTimes()).last_used = now

    def mark_loaded(self, model_id: str, now: float) -> None:
        times = self.times.setdefault(model_id, ModelTimes())
        times.loaded_at = now
        times.last_used = now
        self.crashed.discard(model_id) # a settled reload consumes the crash mark

    def forget(self, model_id: str) -> None:
        self.times.pop(model_id, None)
        self.crashed.discard(model_id) # an eviction or an unload is not a crash

    def ages(self, policy: Literal["lru", "fifo"]) -> dict[str, float]:
        """model -> the timestamp the eviction policy ranks by (missing means 0, oldest)."""
        out: dict[str, float] = {}
        for mid, t in self.times.items():
            stamp = t.last_used if policy == "lru" else t.loaded_at
            if stamp is not None:
                out[mid] = stamp
        return out

    def clear(self) -> None:
        """Forgets every replica, the idle supervisor and all times (after they were killed)."""
        self.replicas.clear()
        self.reserved.clear()
        self.idle = None
        self.times.clear()
        self.crashed.clear()
