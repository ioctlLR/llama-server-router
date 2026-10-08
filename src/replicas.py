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
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import ClassVar, Literal

from config import ConfigError, ModelCfg, RouterConfig
from procs import ProcessGroup, SignalMode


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
    """A bare llama-server multi-model supervisor on port, serving the whole preset."""
    return [exe, "--host", "0.0.0.0", "--port", str(port), "--models-preset", presets_path, "--metrics"]


def idle_command(exe: str, port: int, presets_path: str) -> list[str]:
    """The idle metadata supervisor: the bare supervisor that autoloads nothing."""
    return llama_command(exe, port, presets_path)[:-1] + ["--no-models-autoload", "--metrics"]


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
    its own field; placement is read-only topology; times are per model.
    """
    placement: Placement
    replicas: dict[int, Replica] = field(default_factory=dict) # port -> replica, from spawn until kill or reap
    idle: IdleSupervisor | None = None
    times: dict[str, ModelTimes] = field(default_factory=dict)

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
        """The n lowest ports at or above base_port that no tracked replica holds."""
        ports: list[int] = []
        used = set(self.replicas)
        p = base_port
        while len(ports) < n:
            if p not in used:
                ports.append(p)
                used.add(p)
            p += 1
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

    def forget(self, model_id: str) -> None:
        self.times.pop(model_id, None)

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
        self.idle = None
        self.times.clear()
