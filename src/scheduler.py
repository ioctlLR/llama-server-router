"""
The scheduler: one owner task over one state value

Everything that places, serves, loads, evicts or kills reads SchedulerState and
runs as a task of the scheduler's TaskGroup, so stop() cancels all of it at
once and nothing outlives the owner. Operations submitted from outside (the
/models/load and /models/unload routes) join the same group through _submit.

The decisions are the ones the README describes, unchanged by this module:

- The queue is served cache-hit first: a request whose model is resident is
  dispatched as a concurrent reader on that model's GPUs. A head-of-queue
  request for a non-resident model holds the queue once it has waited
  QUEUE_HEAD_GRACE (default 0, so arrival order is absolute), its load is
  deferred while its GPUs are serving or swapping, and QUEUE_FORCE_LOAD_TIMEOUT
  force-loads past a busy GPU as the last resort.
- Residency is per GPU, capped at MAX_MODELS_PER_GPU; a load evicts only on
  the GPUs it needs, oldest first by last use (lru) or load time (fifo),
  residents with queued demand last. A load's exclusive lease covers its own
  GPUs plus the whole span of every resident it may evict.
- A GPU is "swapping" exactly while a load or unload holds its exclusive
  lease, "serving" while a ready replica pinned to it has a request in flight,
  else "idle". Readers starve writers per GPU.
- Nothing runs but replicas: with no model loaded, no engine process is alive.
  Each llama.cpp replica is handed a preset INI naming its model alone ([*] + its section),
  generated into a temp directory the scheduler removes on stop().
- A config reload (_reload) is one operation of the owner: it unloads the
  models whose spawn changed under their GPUs' exclusive lease, swaps the
  config while still holding it, then reloads those still configured, so no
  live replica ever runs from a config other than the current one. If one of
  them fails to come back, the same steps swap the previous config back.
- Model leases (P2.7) are owner-held state too (self.leases). Live granted
  leases are the pinned set, a hard input to _plan_evictions, and one rule,
  lease_conflicts, says what conflicts with it: a load whose plan would evict
  a pinned model. That rule refuses a request (409 model_leased, when the
  loop would plan its load, so it never becomes the head that holds the
  queue), an explicit load or unload (unless forced, which revokes), the
  force-load timeout, and orders the FIFO lease queue. Every eviction passes
  _clear_to_evict, synchronously before its kills. Expiry is a task of the
  owner's group; a lease past its TTL is never honored, swept or not.
- Protections (P2.9, off while EVICTION_COOLDOWN is 0): a swap may not evict
  a protected model. A resident is protected while it has demand (requests
  queued for it or in flight on it) and for EVICTION_GRACE seconds after; a
  model swapped out and loaded again within EVICTION_COOLDOWN is protected the
  same way from when it is ready (a cooldown). No load waits on one protection
  longer than EVICTION_COOLDOWN, and a lease ending with no demand outside it
  ends the grace. A protection is read from the state on the clock
  (protection()), never stored, and one gate (_settle_protections, beside the
  lease gate) checks every swap's evictions: a request's load is deferred while
  the protected model's queue drains ahead of it, an explicit or lease load
  waits, and a forced load, the force-load timeout and a reload override it.
"""

from __future__ import annotations

import asyncio
import json
import secrets
import signal
import tempfile
import time
from collections.abc import Awaitable, Callable, Coroutine, Iterable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, NamedTuple, NotRequired, TypedDict

import httpx

from config import API_KEY_VARS, ConfigDiff, LlamaCppEngine, LoadedConfig, ModelCfg, diff_configs
from leases import LIVE, Lease, LeaseState, LeaseTable, RevokedBy
from pathlib import Path

from procs import Exited, Probed, ProcessGroup, Spawner, await_probe, asyncio_spawner
from replicas import (LlamaCppReplica, LoadFailure, Placement, Replica, SchedulerState, StrataReplica, llama_command,
                      preset_ini, strata_command, worker_said)
from rwlock import GpuLease, GpuLocks

PLAN_RETRIES = 8 # times a load re-plans when the residents it must lock changed while it waited for the lock
LEASE_SWEEP_S = 1.0 # the longest the lease sweeper naps between expiry checks


# INACTIVE/STARTING/STOPPING/ERROR are router-wide lifecycle states; IDLE/SERVING/SWAPPING are per GPU.
class Status(Enum):
    INACTIVE = "inactive" # not running
    STARTING = "starting" # during start()
    IDLE     = "idle"     # running, nothing in flight
    SERVING  = "serving"  # actively forwarding a generation
    SWAPPING = "swapping" # loading or unloading a model (the two are merged)
    STOPPING = "stopping" # during stop()
    ERROR    = "error"    # error


class RouterStopping(RuntimeError):
    """An operation or request refused, or ended, because the router is stopping."""


class UnknownModel(ValueError):
    """A request or load names a model the current config does not have (never configured, or removed by a reload)."""


class LeaseEnded(RuntimeError):
    """A grant's load dropped under the GPUs' lease: no live lease wants its model any more (no load, no row)."""


class WorkerDied(RuntimeError):
    """A llama.cpp worker died under a request behind its live supervisor; the message is the worker's reason."""


class GpuReleased(RuntimeError):
    """A load or lease refused while the GPUs are released for outside use (POST /router/release, until /router/reclaim)."""


class ModelProtected(RuntimeError):
    """A swap's eviction of a protected model, refused at the gate: the load waits or is deferred (P2.9)"""

    def __init__(self, model_id: str, blockers: dict[str, Protection]) -> None:
        super().__init__(f"loading {model_id} would evict protected {', '.join(sorted(blockers))}")
        self.blockers = blockers


@dataclass(frozen=True)
class Protection:
    """
    Why a swap may not evict a model now (P2.9)

    reason is "cooldown" (it was swapped out and came back within
    EVICTION_COOLDOWN) or "grace"; until is its deadline (None while no load
    waits on a grace), idle_until when its grace lapses (None while it has demand).
    """
    model: str
    reason: str
    until: float | None
    idle_until: float | None

    def view(self) -> dict[str, Any]:
        r = lambda t: round(t, 3) if t is not None else None
        return {"reason": self.reason, "until": r(self.until), "idle_until": r(self.idle_until)}


@dataclass(frozen=True)
class RoomWant:
    """One load waiting for room: the model it loads, the residents it would evict, the protected ones among them"""
    waiting: str
    evict: frozenset[str]
    blockers: frozenset[str] = frozenset()


HEAD = "head" # the queue head's RoomWant token (an explicit load's is an object(), a lease's the Lease)


class ModelLeased(RuntimeError):
    """
    A request, load or unload refused because it would evict a model a live lease pins (409 model_leased)

    conflicts is the contract's list: one entry per lease in the way
    (holder, model, state, age_s, idle_s, inflight, waiters).
    """

    def __init__(self, message: str, conflicts: list[dict[str, Any]]) -> None:
        super().__init__(message)
        self.conflicts = conflicts


@dataclass(frozen=True)
class LeaseOutcome:
    """What POST /router/leases did: the lease (granted or queued), or None and the conflicts (409)"""
    lease: Lease | None
    conflicts: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class ReloadResult:
    """
    What one config reload did

    diff is what changed; unloaded the affected models that were resident,
    reloaded those of them still configured that came back (trigger "reload"),
    failed the ones whose reload raised, with the worker's reason. A failure
    rolls the reload back: then config is the previous one again, restored
    the models that came back on it and rollback_failed those that did not.
    config is the config the reload left in place. leased are the models a
    live lease kept from coming back (ModelLeased: a lease's place, not the
    config's fault, so no rollback).
    """
    diff: ConfigDiff
    unloaded: tuple[str, ...]
    reloaded: tuple[str, ...]
    failed: dict[str, str]
    config: LoadedConfig
    rolled_back: bool = False
    restored: tuple[str, ...] = ()
    rollback_failed: dict[str, str] = field(default_factory=dict)
    leased: dict[str, str] = field(default_factory=dict)


class Envelope(TypedDict):
    """A request handed to add_request and forwarded to a replica."""
    path: str
    method: str
    body: str | bytes
    headers: dict[str, str]
    # add_request pops is_streaming, and model is set only when known.
    is_streaming: NotRequired[bool]
    model: NotRequired[str]
    key: NotRequired[str] # the name of the router API key it came with (P2.8-3), recorded in history
    lease: NotRequired[str] # the X-Router-Lease it carried, never forwarded: P2.9's done signal tells its demand apart


# Streaming futures resolve with a queue of chunks then a None sentinel, non-streaming with a Response.
StreamQueue = asyncio.Queue[bytes | Exception | None]
ForwardResult = httpx.Response | StreamQueue

# A client's credentials for the router, never forwarded: the engines take the router's key only.
CLIENT_AUTH_HEADERS = frozenset({"authorization", "x-api-key"})
# (model, request_time, response_time, prompt_n, predicted_n, cache_n, prompt_ms, predicted_ms, *, key_name)
HistorySink = Callable[..., Awaitable[None]]
RecordLoadSink = Callable[[dict[str, Any]], Awaitable[None]]
RecordUnloadSink = Callable[[dict[str, Any]], Awaitable[None]]
CacheBytesProvider = Callable[[str], tuple[int, int]]


@dataclass(eq=False)
class Pending:
    """One queued request, and once dispatched, where it went."""
    request: Envelope
    future: asyncio.Future[ForwardResult]
    is_streaming: bool
    request_time: float
    port: int | None = None
    gpus: tuple[int, ...] = ()
    replica: Replica | None = None # the replica the in-flight slot was taken on
    dropped: bool = False # its client left while the scheduler loaded its model inline

    @property
    def model(self) -> str | None:
        return self.request.get("model")


@dataclass(frozen=True)
class LoadPlan:
    """
    What a load of one model will do, computed from the state under the lock

    affected is what the exclusive lease must cover; the precondition for
    acting on a plan is that the lease held covers the plan's affected set.
    """
    model: str
    gpus: tuple[int, ...]
    affected: tuple[int, ...]
    loaded: frozenset[str]
    evict: frozenset[str]
    have: tuple[int, ...] # ports already serving the model
    target: int # instances

    @property
    def already_resident(self) -> bool:
        return self.model in self.loaded and len(self.have) >= self.target

    @property
    def needed(self) -> int:
        return self.target - len(self.have)


class TokenCounts(NamedTuple):
    """One reply's token counts and, when the engine timed them, its prefill and decode milliseconds"""
    prompt_n: int
    predicted_n: int
    cache_n: int
    prompt_ms: float | None
    predicted_ms: float | None


def _ms(value: Any) -> float | None:
    """A timings duration in ms, None unless it is a positive number."""
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0 else None


def _token_counts(data: dict[str, Any]) -> TokenCounts:
    """
    Reads the processed, generated and reused token counts out of one reply

    llama.cpp reports timings.prompt_n net of the prefix it reused from the prompt
    cache, so the usage fallback subtracts the cached tokens to keep one meaning
    for the stored column. prompt_ms and predicted_ms are the engine's own prefill
    and decode times (both engines send llama.cpp's timings); usage has none.

    Args:
        data (dict): A parsed chat completion reply, or the final SSE chunk of one

    Returns:
        The counts, all zero (and both times None) when neither block is present
    """
    timings = data.get("timings") or {}
    usage = data.get("usage") or {}
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    cache_n = int(timings.get("cache_n", cached) or 0)
    prompt_n = int(timings.get("prompt_n", max(int(usage.get("prompt_tokens", 0)) - cache_n, 0)) or 0)
    predicted_n = int(timings.get("predicted_n", usage.get("completion_tokens", 0)) or 0)
    return TokenCounts(prompt_n, predicted_n, cache_n, _ms(timings.get("prompt_ms")), _ms(timings.get("predicted_ms")))


class Scheduler:
    """
    Process supervisor and request scheduler over one SchedulerState

    Args:
        config (LoadedConfig)       : router.toml and the model files, validated
        placement (Placement)       : every model's GPUs and the masks
        spawner (Spawner)           : the process factory (asyncio_spawner in production)
        transport (AsyncBaseTransport | None): the httpx transport to reach children (None = network)
        record_history (HistorySink | None) : receives (model, request_time, response_time, prompt_n, predicted_n, cache_n,
                                              prompt_ms, predicted_ms)
        record_load (RecordLoadSink | None) : receives one dict per load the scheduler performs
        record_unload (RecordUnloadSink | None) : receives one dict per model whose replicas the scheduler kills
            (a swap's eviction, an explicit unload, a reload's swap-out; not stop() or a crash)
        model_cache_bytes (CacheBytesProvider | None) : model -> (resident, total) page-cache bytes of its files
        clock (Callable[[], float]) : the wall clock every timestamp and wait is read from (tests advance a fake one)
        on_swap (Callable[[frozenset[str]], None] | None) : called with the swapped models' set at the config
            swap itself (after the kills, under the lease), forward and rollback alike
    """

    def __init__(self, config: LoadedConfig, placement: Placement, *,
                 spawner: Spawner = asyncio_spawner, transport: httpx.AsyncBaseTransport | None = None,
                 record_history: HistorySink | None = None,
                 record_load: RecordLoadSink | None = None,
                 record_unload: RecordUnloadSink | None = None,
                 model_cache_bytes: CacheBytesProvider | None = None,
                 clock: Callable[[], float] = time.time,
                 on_swap: Callable[[frozenset[str]], None] | None = None) -> None:
        self.config = config
        self.settings = config.router
        self.placement = placement
        self.state = SchedulerState(placement)
        self.locks = GpuLocks(placement.num_gpus)
        self.status: Status = Status.INACTIVE
        self.gpu_released = False # outside GPU use: _load refuses every load; here, not in state, so stop() keeps it
        self._preset_dir: tempfile.TemporaryDirectory[str] | None = None # the replicas' generated presets
        self._spawner = spawner
        self._transport = transport
        self._record_history = record_history
        self._record_load = record_load
        self._record_unload = record_unload
        self._cache_bytes_of = model_cache_bytes
        self._clock = clock
        self._on_swap = on_swap
        self._queue: list[Pending] = []
        self._wake = asyncio.Event()
        self._request_lock = asyncio.Lock()
        self._forwards: dict[asyncio.Future[ForwardResult], asyncio.Task[None]] = {}
        self._abandoned: set[asyncio.Future[ForwardResult]] = set() # futures whose client left (cancel_request)
        self._loading_for: Pending | None = None # the request popped for the inline load in progress
        self._running = False
        self._run_task: asyncio.Task[None] | None = None
        self._tg: asyncio.TaskGroup | None = None
        self._owner_ready = asyncio.Event()
        self._reload_lock = asyncio.Lock() # one reload at a time, each diffed against the config the last one left
        self.leases = LeaseTable() # P2.7: in memory only
        self._lease_poke = asyncio.Event() # wakes the sweeper (a release, a stop, a test moving the clock)
        self._reload_holds: frozenset[str] = frozenset() # models a reload brings back: the lease queue waits for them
        # P2.9: the loads waiting for room (token -> RoomWant), the protected models holding one back
        # (since when, the idle seconds held so far, the start of the idle stretch running), the
        # requests seen per model (time, key, lease) for the done signal, and what wakes a waiter.
        self._room_wants: dict[object, RoomWant] = {}
        self._held_since: dict[str, float] = {}
        self._held_idle: dict[str, float] = {}
        self._held_idle_mark: dict[str, float] = {}
        self.held_idle_total: dict[str, float] = {} # per model, the finished protections' held-idle seconds
        self._recent_demand: dict[str, list[tuple[float, str | None, str | None]]] = {}
        self._protection_changed = asyncio.Event()
        self._overriding: tuple[str, str, frozenset[str]] | None = None # (why, loading, models) at the gate, for tests
        # The engines' API key, drawn per start and never written anywhere: every replica is spawned
        # wanting it (replica_env) and only this scheduler's clients send it, so nothing else on the
        # host can reach a replica past the route table, the leases and the queue.
        self.api_key = secrets.token_urlsafe(32)

    # Plumbing

    def client(self, **kwargs: Any) -> httpx.AsyncClient:
        """An httpx client over the configured transport (the test seam), sending the engines' key."""
        if self._transport is not None:
            kwargs.setdefault("transport", self._transport)
        kwargs.setdefault("headers", {"Authorization": f"Bearer {self.api_key}"})
        return httpx.AsyncClient(**kwargs)

    def replica_env(self, model_id: str) -> dict[str, str]:
        """A replica's environment: its placement's (masked to its GPUs) plus the engines' key."""
        env = self.placement.replica_env(model_id)
        env.update({var: self.api_key for var in API_KEY_VARS})
        return env

    def _model_cfg(self, model_id: str) -> ModelCfg:
        return self.config.models[model_id]

    def _write_preset(self, cfg: ModelCfg, port: int) -> str:
        """
        Writes the preset INI (engine defaults as [*], the model's own section) a llama.cpp replica of cfg on port is started with

        One temp directory per running router, created on first use and removed
        by stop() (and at interpreter exit, should stop never run). A file per
        port, so a rewrite never touches a preset a live process already read.
        """
        if self._preset_dir is None:
            self._preset_dir = tempfile.TemporaryDirectory(prefix="llama-router-presets-")
        path = Path(self._preset_dir.name) / f"{port}-{cfg.id}.ini"
        path.write_text(preset_ini(cfg))
        return str(path)

    async def _submit(self, coro: Coroutine[Any, Any, Any]) -> Any:
        """
        Runs an operation as a task of the owner's group and waits for it

        Every child the router spawns must belong to the owner, so an operation
        on an inactive router starts the owner first instead of running inline,
        and one arriving while the router stops is refused. The waiter is
        shielded, so a caller going away does not cancel a load half-way; the
        group being cancelled (stop()) surfaces as "Router is stopping", also
        when the runner was cancelled before it ever ran.
        """
        if self.status is Status.STOPPING:
            coro.close()
            raise RouterStopping("Router is stopping")
        if self._tg is None:
            await self.start()
            if self._running:
                await self._owner_ready.wait()
        if self._tg is None:
            coro.close()
            raise RuntimeError("Router is not running")
        outcome: asyncio.Future[Any] = asyncio.get_event_loop().create_future()
        started = False

        async def runner() -> None:
            # A task of the group must not raise, or the group would cancel the owner.
            nonlocal started
            started = True
            try:
                outcome.set_result(await coro)
            except asyncio.CancelledError:
                if not outcome.done():
                    outcome.cancel()
                raise
            except Exception as exc:
                outcome.set_exception(exc)

        def finished(task: asyncio.Task[None]) -> None:
            # Cancelled before its first step: the body never ran, so settle the waiter here.
            if not started:
                coro.close()
            if task.cancelled() and not outcome.done():
                outcome.cancel()

        try:
            task = self._tg.create_task(runner())
        except RuntimeError:
            coro.close()
            raise RouterStopping("Router is stopping") from None
        task.add_done_callback(finished)
        try:
            return await asyncio.shield(outcome)
        except asyncio.CancelledError:
            if outcome.cancelled():
                raise RouterStopping("Router is stopping") from None
            raise

    # Lifecycle

    async def start(self) -> None:
        """Starts the owner task; replicas spawn on demand at first request."""
        if self.status not in (Status.INACTIVE, Status.ERROR):
            return
        self.status = Status.STARTING
        self._running = True
        self._owner_ready.clear()
        self._run_task = asyncio.create_task(self.run(), name="scheduler")
        # Wait for the owner, or for its end: a stop() racing this start can cancel the owner
        # before its first step, and then nothing would ever set the ready event.
        ready = asyncio.ensure_future(self._owner_ready.wait())
        try:
            await asyncio.wait({ready, self._run_task}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            ready.cancel()
        if not self._running or self._tg is None:
            return
        self.status = Status.IDLE

    async def run(self) -> None:
        """The owner task: every forward, load and unload runs in its group."""
        async with asyncio.TaskGroup() as tg:
            self._tg = tg
            self._owner_ready.set()
            tg.create_task(self._lease_sweeper())
            try:
                await self._loop()
            finally:
                self._tg = None

    async def stop(self) -> bool:
        """
        Kills every child and resets the state; True if every kill succeeded

        Cancels the owner (and with it every forward and submitted operation),
        rejects queued futures, stops every replica and removes the generated presets.
        """
        self.status = Status.STOPPING
        self._running = False
        self._wake.set()
        # Stopping kills every replica, so it revokes every lease first (like force): the holders' polls see why.
        self.revoke_leases({l.model for l in self.leases.live(self._clock())}, "the router stopped", RevokedBy.STOP)
        self._lease_poke.set()
        if self._run_task is not None and not self._run_task.done():
            self._run_task.cancel()
            try:
                await self._run_task
            except (asyncio.CancelledError, Exception):
                pass
        self._run_task = None
        self._forwards.clear()
        results = await asyncio.gather(*[self._kill_replica(port) for port in self.state.ports()],
                                       return_exceptions=True)
        # Nothing joins the queue while STOPPING, so this is every request that never dispatched.
        for entry in self._queue:
            if not entry.future.done():
                entry.future.set_exception(RouterStopping("Router is stopping"))
        self.state.clear()
        self._queue.clear()
        self._room_wants.clear()
        self._held_since.clear()
        self._held_idle.clear()
        self._held_idle_mark.clear()
        self._recent_demand.clear()
        if self._preset_dir is not None:
            self._preset_dir.cleanup()
            self._preset_dir = None
        self.locks = GpuLocks(self.placement.num_gpus)
        self._request_lock = asyncio.Lock()
        self._wake = asyncio.Event()
        ok = all(r is True for r in results)
        self.status = Status.INACTIVE if ok else Status.ERROR
        return ok

    # Per-GPU status

    def gpu_status(self, gpu: int) -> Status:
        """swapping (an exclusive lease is held) > serving (a ready replica on it has work) > idle."""
        if self.locks.writer_held(gpu):
            return Status.SWAPPING
        if self.state.inflight_on(gpu) > 0:
            return Status.SERVING
        return Status.IDLE

    def _gpus_busy(self, gpus: Iterable[int]) -> bool:
        return any(self.gpu_status(g) is not Status.IDLE for g in gpus)

    def gpu_statuses(self) -> dict[int, str]:
        """Per-GPU status map; a lifecycle state applies to every GPU."""
        if self.status in (Status.INACTIVE, Status.STARTING, Status.STOPPING, Status.ERROR):
            return {g: self.status.value for g in range(self.placement.num_gpus)}
        return {g: self.gpu_status(g).value for g in range(self.placement.num_gpus)}

    def overall_status(self) -> Status:
        """Lifecycle states pass through; while running, the busiest GPU wins."""
        if self.status in (Status.INACTIVE, Status.STARTING, Status.STOPPING, Status.ERROR):
            return self.status
        per = [self.gpu_status(g) for g in range(self.placement.num_gpus)]
        if any(s is Status.SWAPPING for s in per):
            return Status.SWAPPING
        if any(s is Status.SERVING for s in per):
            return Status.SERVING
        return Status.IDLE

    # Replica pool

    def reap_dead(self) -> None:
        """Drops replicas whose process exited; the model reloads on its next request."""
        for replica in self.state.dead_replicas():
            print(f"[ROUTER] replica on port {replica.port} (model {replica.model}) died, reaping", flush=True)
            # The model's other replicas, ready or not: a crash mid top-up leaves its not-yet-ready
            # siblings, and the times entry must survive them.
            others = [r for r in self.state.replicas.values()
                      if r.model == replica.model and r.port != replica.port]
            if replica.ready:
                self.state.crashed.add(replica.model) # a crash is a fact, marked where it is observed
            if not others:
                # The model's last departure: times tracks residents only, so it drops with the
                # replica. Popped, not forgotten — the crash mark, not the times entry, carries
                # the reload trigger.
                self.state.times.pop(replica.model, None)
                self.state.drop_protection(replica.model)
            replica.proc.signal(signal.SIGKILL) # an orphaned Strata engine would still hold VRAM
            self.state.remove(replica.port)
            self._bump_protection() # a crash ends its model's protection: the waiters and the lease queue look again

    async def _start_replica(self, port: int, model_id: str) -> Replica | LoadFailure:
        """
        Spawns one replica for model_id on port and waits for /health

        The replica is tracked from the moment it is spawned, so it is killed
        with everything else on stop() whatever happens next.
        """
        print(f"[ROUTER] starting instance for {model_id} at port {port}...", flush=True)
        cfg = self._model_cfg(model_id)
        gpus = self.placement.gpus_of(model_id)
        env = self.replica_env(model_id)
        if cfg.is_strata:
            cmd = strata_command(cfg, port, Placement.cuda_mask(gpus))
            mode = StrataReplica.signal_mode
            timeout = self.settings.HEALTH_CHECK_TIMEOUT + self.settings.LOAD_POLL_TIMEOUT
        else:
            assert isinstance(cfg.engine_cfg, LlamaCppEngine)
            cmd = llama_command(cfg.engine_cfg.binary, port, self._write_preset(cfg, port))
            mode = LlamaCppReplica.signal_mode
            timeout = self.settings.HEALTH_CHECK_TIMEOUT
        try:
            proc = await ProcessGroup.spawn(cmd, env, mode, self._spawner)
        except OSError as exc:
            failure = LoadFailure(f"{model_id} could not be spawned ({cmd[0]}): {exc}", fatal=True)
            print(f"[ROUTER] {failure.reason}", flush=True)
            return failure
        replica: Replica = (StrataReplica if cfg.is_strata else LlamaCppReplica)(port, model_id, gpus, proc)
        self.state.replicas[port] = replica
        self.state.reserved.discard(port)

        async def healthy() -> bool | None:
            try:
                async with self.client() as http:
                    resp = await http.get(f"http://127.0.0.1:{port}/health", timeout=2.0)
                return True if resp.status_code == 200 and resp.json().get("status") == "ok" else None
            except (httpx.HTTPError, ValueError):
                return None

        try:
            match await await_probe(proc, healthy, self.settings.HEALTH_CHECK_INTERVAL, timeout):
                case Probed():
                    return replica
                case Exited(code=code):
                    failure = LoadFailure(
                        f"{model_id} {cmd[0]} on port {port} exited (code {code}) before becoming healthy: "
                        f"{worker_said(proc)}",
                        # Strata loads during startup, so an exit here is the load failing (e.g. OOM).
                        fatal=cfg.is_strata)
                    print(f"[ROUTER] {failure.reason}; aborting start", flush=True)
                case _:
                    failure = LoadFailure(f"{model_id} {cmd[0]} on port {port} never became healthy within {timeout}s",
                                          fatal=False)
                    print(f"[ROUTER] {failure.reason}; killing", flush=True)
        except BaseException:
            # Cancelled (stop, or a sibling spawn failing) mid-probe: the process must not outlive its tracking.
            await self._discard(replica)
            raise
        await self._discard(replica)
        return failure

    async def _discard(self, replica: Replica) -> None:
        """Kills a replica that never became ready and drops it from the state."""
        replica.proc.signal(signal.SIGKILL)
        await asyncio.shield(replica.proc.wait())
        replica.proc.signal(signal.SIGKILL) # sweep whatever a session leader left behind
        if self.state.replicas.get(replica.port) is replica:
            self.state.remove(replica.port)

    async def _spawn_replica(self, port: int, model_id: str) -> tuple[LoadFailure | None, float, float | None]:
        """
        Spawns and loads one replica hosting exactly model_id, retrying a transient stall

        Returns:
            (failure, spawn_s, load_s): None once the replica is ready. spawn_s is
            spawn to listening over the whole attempt window (retries included) and
            load_s the load POST to ready of the attempt that settled it (None for
            Strata, which loads before it listens, and when no load ever ran).
        """
        t0 = self._clock()
        failure: LoadFailure | None = None
        spawn_s = 0.0
        load_s: float | None = None
        for _attempt in range(self.settings.START_RETRIES):
            started = await self._start_replica(port, model_id)
            spawn_s = self._clock() - t0
            if isinstance(started, LoadFailure):
                failure = started
                if failure.fatal:
                    break
                continue
            replica = started
            # Only the llama.cpp arm has a load step: Strata loaded its one model before going healthy,
            # so its spawn window already covers the load and the row's load_s stays null.
            if isinstance(replica, LlamaCppReplica):
                load_t0 = self._clock()
                failure = await replica.load(self.client, self.settings.LOAD_POLL_INTERVAL, self.settings.LOAD_POLL_TIMEOUT)
                # No ready means no load_s: a failed load's window is not a duration-to-ready.
                load_s = self._clock() - load_t0 if failure is None else None
            else:
                failure = None
            if failure is None:
                replica.ready = True
                print(f"[ROUTER] replica for {model_id} up on port {port} (pid {replica.proc.pid})", flush=True)
                return None, spawn_s, load_s
            print(f"[ROUTER] {failure.reason}", flush=True)
            # A deterministic load failure hits the same wall on retry, so only retry a transient stall.
            fatal = failure.fatal or not replica.alive
            await self._kill_replica(port)
            if fatal:
                break
        return failure, spawn_s, load_s

    async def _kill_replica(self, port: int) -> bool:
        """Terminates the replica at port (SIGTERM, grace, SIGKILL) and drops it; False if none or on error."""
        print(f"[ROUTER] killing instance at port {port}...", flush=True)
        replica = self.state.replicas.get(port)
        if replica is None:
            return False
        try:
            await replica.proc.terminate(self.settings.GRACEFUL_KILL_TIMEOUT)
            self.state.remove(port)
            return True
        except Exception:
            return False

    # Load / unload

    def _plan_evictions(self, model_id: str, loaded: set[str], pinned: Iterable[str] = frozenset()) -> set[str]:
        """
        Which residents must go so model_id fits under MAX_MODELS_PER_GPU on each of its GPUs

        Oldest first per GPU (last request for lru, load time for fifo),
        residents with queued demand later, protected models (P2.9) later still,
        pinned (leased) models last; models on other GPUs untouched. The plan
        may still name a pinned model when nothing else frees the room:
        lease_conflicts reads that as a conflict, and a protected one the
        protection gate reads as a wait.
        """
        age = self.state.ages(self.settings.EVICTION_POLICY)
        queued = {entry.model for entry in self._queue}
        pinned = frozenset(pinned)
        protected = set(self._protected(loaded, self._clock())) if self.settings.EVICTION_COOLDOWN > 0 else set()
        evict: set[str] = set()
        for gpu in self.placement.gpus_of(model_id):
            residents = [m for m in loaded
                         if m != model_id and m not in evict and gpu in self.placement.gpus_of(m)]
            overflow = len(residents) - (self.settings.MAX_MODELS_PER_GPU - 1)
            if overflow > 0:
                residents.sort(key=lambda m: (m in pinned, m in protected, m in queued, age.get(m, 0.0)))
                evict.update(residents[:overflow])
        return evict

    def lease_conflicts(self, model_id: str, resident: Iterable[str], pinned: Iterable[str]) -> set[str]:
        """
        The one conflict rule: the pinned models a load of model_id would evict

        A pinned model counts as resident whether it is loaded or not, so a
        lease reserves its model's place (a lease granted without load, or on a
        model that crashed, still keeps the room). A model already in resident
        evicts nothing. Every lease decision asks this: a request's or an
        explicit load's conflicts (resident = the loaded models, pinned = the
        live granted leases), and two leases' (resident = nothing, pinned = the
        leases ahead), so P4's planner replaces it by replacing _plan_evictions.

        Returns:
            The pinned models in the way (empty: no conflict)
        """
        resident = set(resident)
        pinned = frozenset(pinned)
        if model_id in resident or not pinned:
            return set()
        return self._plan_evictions(model_id, resident | pinned, pinned) & pinned

    def _load_affected_gpus(self, model_id: str, loaded: set[str]) -> tuple[int, ...]:
        """Its own GPUs plus the full span of every resident sharing one of them (an eviction frees those too)."""
        target = set(self.placement.gpus_of(model_id))
        affected = set(target)
        for m in loaded:
            if m != model_id and target & set(self.placement.gpus_of(m)):
                affected.update(self.placement.gpus_of(m))
        return tuple(sorted(affected))

    def _plan_load(self, model_id: str) -> LoadPlan:
        """The load plan against the current state (reaped first)."""
        self.reap_dead()
        loaded = self.state.loaded_models()
        have = tuple(self.state.model_ports(model_id))
        evict = self._plan_evictions(model_id, loaded, self._pinned()) if model_id not in loaded else set()
        return LoadPlan(model=model_id, gpus=self.placement.gpus_of(model_id),
                        affected=self._load_affected_gpus(model_id, loaded), loaded=frozenset(loaded),
                        evict=frozenset(evict), have=have, target=self._model_cfg(model_id).instances)

    async def _lock_for_load(self, model_id: str,
                             still_wanted: Callable[[], bool] | None = None) -> tuple[LoadPlan, GpuLease]:
        """
        Takes the exclusive lease a load needs and returns the plan it was checked against

        A concurrent load may have added a resident spanning more GPUs while we
        waited, in which case the lease no longer covers everything an eviction
        would free; the precondition is re-checked under the lease and the plan
        rebuilt, a bounded number of times.

        still_wanted, when given, is asked once the lease is held, before any
        plan: a lease's load whose lease ended while it waited plans nothing.

        Raises:
            RuntimeError: If the residents kept changing PLAN_RETRIES times
            LeaseEnded: If still_wanted answers False
        """
        for _attempt in range(PLAN_RETRIES):
            affected = self._plan_load(model_id).affected
            lease = await self.locks.exclusive(affected)
            if model_id not in self.config.models:
                # A reload removed the model while this load waited for its GPUs.
                await lease.release()
                raise UnknownModel(f"[LOAD/UNLOAD ERROR] Model [{model_id}] is no longer configured")
            if still_wanted is not None and not still_wanted():
                await lease.release()
                raise LeaseEnded(f"no live lease pins {model_id} any more")
            plan = self._plan_load(model_id)
            if set(plan.affected) <= set(lease.gpus):
                return plan, lease
            await lease.release()
        raise RuntimeError(f"[LOAD/UNLOAD ERROR] could not settle the GPUs a load of {model_id} must lock")

    async def load_model(self, model_id: str, force: bool = False, key: str | None = None) -> bool:
        """
        Makes model_id resident: evicts per-GPU overflow, spawns its instances; key names the caller's API key in its row

        Raises:
            ValueError: If model_id is not configured
            ModelLeased: If the load would evict a leased model and force is not set (force revokes those leases)
            RuntimeError: If no replica could be started

        A load that would evict a protected model (P2.9) waits until the
        protection ends; force overrides it.
        """
        return await self._submit(self._load_when_room(model_id, "explicit", force=force, key=key))

    async def _load_when_room(self, model_id: str, trigger: str, *, force: bool = False,
                              still_wanted: Callable[[], bool] | None = None, key: str | None = None,
                              token: object | None = None) -> bool:
        """
        An explicit or a lease's load: waits, holding nothing, while its swap would evict a protected model

        The wait is registered as a RoomWant for the whole call, so the
        protections' deadline runs from the first moment it wanted the room,
        across a retry when a protection came back between the wait and the
        gate (ModelProtected). The model reads "loading" while it waits. force
        overrides the protections, as it revokes leases. A lease's load passes
        the lease as token: it takes over the RoomWant its queued lease held,
        deadline and all.

        Raises:
            LeaseEnded: If still_wanted answers False while it waits
        """
        if force or model_id not in self.config.models:
            return await self._load(model_id, trigger, force=force, still_wanted=still_wanted, key=key,
                                    override="a forced load" if force else None)
        token = object() if token is None else token
        self.state.begin_loading(model_id)
        try:
            while True:
                await self._wait_for_room(model_id, token, still_wanted)
                try:
                    return await self._load(model_id, trigger, still_wanted=still_wanted, key=key)
                except ModelProtected:
                    continue
        finally:
            self.state.end_loading(model_id)
            self._drop_want(token)

    async def _wait_for_room(self, model_id: str, token: object, still_wanted: Callable[[], bool] | None) -> None:
        """Returns once a load of model_id would evict no protected model (or it is a lease conflict, which _load refuses)."""
        logged = False
        while True:
            if model_id not in self.config.models:
                return # _load answers UnknownModel
            if still_wanted is not None and not still_wanted():
                raise LeaseEnded(f"no live lease pins {model_id} any more")
            now = self._clock()
            self.reap_dead()
            loaded = self.state.loaded_models()
            pinned = self._pinned()
            if model_id in loaded or self.lease_conflicts(model_id, loaded, pinned):
                return
            blockers = self._want_room(token, model_id, self._plan_evictions(model_id, loaded, pinned), now)
            if not blockers:
                return
            if not logged:
                print(f"[ROUTER] load of {model_id} waits: {', '.join(sorted(blockers))} protected", flush=True)
                logged = True
            await self._protection_wait(now)

    async def _load(self, model_id: str, trigger: str = "explicit", *, force: bool = False,
                    still_wanted: Callable[[], bool] | None = None, key: str | None = None,
                    override: str | None = None) -> bool:
        """
        Loads model_id and records it (one loads row) through the record callback

        trigger is the caller's reason ("explicit" for /models/load, "request" for
        the queue, "reload" for a config reload bringing back a model whose spawn
        changed, "lease" for a lease granted with load); a model that was resident
        and lost every replica to a crash reloads as "reload_after_crash" whatever
        the caller asked for. A no-op load of an already resident model records
        nothing, and neither does one refused as ModelLeased: the conflict is
        checked under the GPUs' lease before any work, and again just before the
        evictions (a lease granted during the residency read wins, unless forced).
        A swap that would evict a protected model (P2.9) is refused there too,
        unless override names why it may (a forced load, the force-load
        timeout, a reload), also without a row.

        Raises:
            ValueError: If model_id is not configured
            GpuReleased: If the GPUs are released for outside use
            ModelLeased: If it would evict a model a live lease pins, and force is not set
            ModelProtected: If it would evict a protected model and override is None
            RuntimeError: If no replica could be started
        """
        # Guarded here, not only in load_model: the loop's inline load must not plan (and
        # evict) for a model that is not configured, whatever handed add_request the request.
        if model_id not in self.config.models:
            raise UnknownModel(f"[LOAD/UNLOAD ERROR] Model [{model_id}] not present in list {list(self.config.models)}")
        if self.gpu_released:
            raise GpuReleased(f"the GPUs are released for outside use; {model_id} loads once they are reclaimed")
        started = self._clock()
        plan: LoadPlan | None = None
        lease: GpuLease | None = None
        effective = trigger
        cache = (0, 0)
        # (spawn_s, load_s, settled) per spawn attempt, taken at record time so a cancel or a
        # failure inside the spawn block still carries the windows the attempts measured.
        timings: list[tuple[float, float | None, bool]] = []
        evicted_done: list[str] = [] # the evictions as they complete, not the plan (a cancel may land mid-eviction)
        waited: float | None = None # decision to the GPUs' lease held: the queue this load sat in, not its cost
        evict_s: float | None = None # the evictions' kills, from the first SIGTERM to the last exit (or the cancel)
        recorded = False # the ok row, once its write has started: a cancel that follows records nothing
        self.state.begin_loading(model_id)
        try:
            plan, lease = await self._lock_for_load(model_id, still_wanted)
            waited = self._clock() - started
            print(f"[ROUTER] initiate loading of model: {model_id} (gpus {list(lease.gpus)})...", flush=True)
            if plan.already_resident:
                self.state.touch(model_id, self._clock())
                print(f"[ROUTER] models: {model_id} already present in memory", flush=True)
                return True
            self._settle_lease_conflicts(model_id, plan, force)

            effective = self._effective_trigger(model_id, plan, trigger)
            # Read at decision time, before the spawn: the residency this load starts from. Off the
            # event loop: resident_bytes mmaps and mincores every weight byte, so a multi-GiB model
            # would otherwise stall every forward on every GPU for the read's duration, inside this
            # load's exclusive lease. The provider is a pure syscall + byte count, safe in a thread.
            cache = await asyncio.to_thread(self._model_cache_bytes, model_id)

            # 1) evict per-GPU overflow (none when topping up lost replicas)
            if model_id not in plan.loaded:
                print(f"[ROUTER] models: {set(plan.loaded) or '{}'} present in memory, evicting {set(plan.evict) or 'nothing'} "
                      f"(gpus={list(plan.gpus)}, cap={self.settings.MAX_MODELS_PER_GPU}/gpu, policy={self.settings.EVICTION_POLICY})",
                      flush=True)
                # Again after the residency read's await: a lease granted meanwhile wins, unless forced.
                self._settle_lease_conflicts(model_id, plan, force)
                self._settle_protections(model_id, plan, override)
                if plan.evict:
                    # One task per evicted model, its kills and its forget together, so the row
                    # records the evictions as they complete: a cancel mid-eviction records only
                    # the models that actually left VRAM, not the whole plan.
                    ports_by_model = {mid: list(self.state.model_ports(mid)) for mid in plan.evict}

                    async def evict(mid: str) -> None:
                        await self._kill_model(mid, ports_by_model[mid], "swap", evicted_for=model_id, key=key)
                        self.state.forget(mid)
                        self.state.swapped_out[mid] = self._clock() # a reload within EVICTION_COOLDOWN is a cooldown
                        evicted_done.append(mid)

                    try:
                        self._clear_to_evict(plan.evict, force=force, why=f"a forced load of {model_id}", by=RevokedBy.FORCE)
                    finally:
                        self._overriding = None
                    evict_t0 = self._clock()
                    try:
                        async with asyncio.TaskGroup() as tg:
                            for mid in plan.evict:
                                tg.create_task(evict(mid))
                    finally:
                        evict_s = self._clock() - evict_t0
                        self.state.evicting.difference_update(plan.evict)

            # 2) spawn missing replicas, one process per replica
            failures: list[LoadFailure] = []
            if plan.needed > 0:
                # alloc_ports reserves the ports, so a concurrent load on other GPUs cannot be
                # handed the same ones while these spawns are still in flight.
                ports = self.state.alloc_ports(plan.needed, self.settings.llm_base_port)

                async def spawn(port: int) -> None:
                    try:
                        failure, s, l = await self._spawn_replica(port, model_id)
                        timings.append((s, l, failure is None))
                        if failure is not None:
                            failures.append(failure)
                    finally:
                        self.state.reserved.discard(port)

                async with asyncio.TaskGroup() as tg:
                    for port in ports:
                        tg.create_task(spawn(port))
                up = plan.needed - len(failures)
                if up == 0:
                    reason = failures[-1].reason if failures else "no replica became healthy"
                    raise RuntimeError(f"[LOAD/UNLOAD ERROR] Failed to start any replica for {model_id}: {reason}")
                if up < plan.needed:
                    print(f"[ROUTER] only {up}/{plan.needed} new replicas for {model_id} came up", flush=True)

            # Settle from the state, not from the load's own count: a replica can die between the
            # moment it became ready and this line (the /router poll reaps every second), and a
            # load that ends with the model holding no replica must not write a times entry for
            # it, nor consume the crash mark that carries the reload trigger.
            self.reap_dead()
            if model_id in self.state.loaded_models():
                self.state.mark_loaded(model_id, self._clock())
                if model_id not in plan.loaded:
                    self._mark_cooldown(model_id)
            print(f"[LOAD/UNLOAD SUCCESS] Successfully loaded {model_id}", flush=True)
            print(f"[LOAD CONFIRMATION] Loaded models: {self.state.loaded_models()}", flush=True)
            recorded = True
            await self._record_load_event(self._load_event(model_id, plan, effective, cache, started, timings,
                                                           "ok", None, evicted_done, key,
                                                               wait_s=waited, evict_s=evict_s))
            return True
        except asyncio.CancelledError:
            # stop() cancelled this load: the row still lands, before stop() returns — unless the ok
            # row already did, so one load never records two rows (a cancel inside the ok write
            # settles that write, then the cancel re-raises into this handler).
            if not recorded and model_id in self.config.models:
                await self._record_load_event(self._load_event(model_id, plan, effective, cache, started, timings,
                                                               "cancelled", None, evicted_done, key,
                                                               wait_s=waited, evict_s=evict_s))
            raise
        except Exception as exc:
            if plan is None and isinstance(exc, (UnknownModel, LeaseEnded)):
                raise # removed by a reload, or no lease wants it, before it planned anything: no load, no row
            if isinstance(exc, (ModelLeased, ModelProtected)):
                raise # refused before any eviction or spawn: no load happened, no row
            await self._record_load_event(self._load_event(model_id, plan, effective, cache, started, timings,
                                                           "failed", str(exc), evicted_done, key,
                                                               wait_s=waited, evict_s=evict_s))
            raise
        finally:
            self.state.end_loading(model_id)
            if lease is not None:
                await asyncio.shield(lease.release())
            self._wake.set()
            self._bump_protection()

    def _settle_lease_conflicts(self, model_id: str, plan: LoadPlan, force: bool) -> None:
        """
        Refuses a load whose plan would evict a pinned model, or, forced, revokes the leases in the way

        The plan stays valid once they are revoked: pinning only orders the
        eviction candidates, it never changes how much room the load needs.

        Raises:
            ModelLeased: If a live lease is in the way and force is not set
        """
        pinned = self._pinned()
        hit = self.lease_conflicts(model_id, plan.loaded, pinned) | (set(plan.evict) & pinned)
        if not hit:
            return
        if not force:
            raise self._model_leased(f"loading {model_id} would evict", hit)
        self.revoke_leases(hit, f"a forced load of {model_id}", RevokedBy.FORCE)

    def _clear_to_evict(self, models: Iterable[str], *, force: bool, why: str, by: RevokedBy) -> None:
        """
        The gate every eviction of a model passes, synchronously before its replicas are killed

        A model a live granted lease pins is not evicted: the operation fails as
        ModelLeased, or, forced (an operator's force, a reload), revokes every
        lease on it first (stop() revokes every lease itself, then kills). The
        models stay in state.evicting until the caller's kills end, so a lease granted
        on one meanwhile reserves its place and the model loads back on the
        holder's next request.

        Raises:
            ModelLeased: If one of models is pinned and force is not set
        """
        models = set(models)
        hit = models & self._pinned()
        if hit:
            if not force:
                raise self._model_leased("unloading would evict", hit)
            self.revoke_leases(hit, why, by)
        self.state.evicting |= models

    # Protections (P2.9)

    def _demand(self, model_id: str) -> bool:
        """Requests in flight on the model's replicas, or queued for it."""
        return self._model_inflight(model_id) > 0 or any(e.model == model_id for e in self._queue)

    def protection(self, model_id: str, now: float | None = None) -> Protection | None:
        """
        What protects model_id from a swap now, or None

        Off while EVICTION_COOLDOWN is 0. A ready model is protected while it
        has demand and for EVICTION_GRACE after its demand last went to zero,
        unless its last lease ended since with no demand outside it (done_at).
        The deadline ends it whatever the demand: EVICTION_COOLDOWN after a
        cooldown reload became ready, or after a load first wanted its room,
        whichever comes first. A cooldown nobody waited through is over at its
        own deadline, and the model is a plain resident from then. Computed on
        the clock with the current settings, so a lowered knob shortens what runs.
        """
        cooldown = self.settings.EVICTION_COOLDOWN
        if cooldown <= 0 or model_id not in self.state.ready_models():
            return None
        now = self._clock() if now is None else now
        ready_at = self.state.cooldown_ready.get(model_id)
        wanted = self.state.room_wanted.get(model_id)
        if ready_at is not None and now >= ready_at + cooldown:
            if wanted is not None and wanted < ready_at + cooldown:
                return None # the load waiting since the cooldown waited it out
            ready_at = None
        ends = [t + cooldown for t in (ready_at, wanted) if t is not None]
        until = min(ends) if ends else None
        if until is not None and now >= until:
            return None
        reason = "cooldown" if ready_at is not None else "grace"
        if self._demand(model_id):
            return Protection(model_id, reason, until, None)
        idle = self.state.idle_since.get(model_id)
        done = self.state.done_at.get(model_id)
        if idle is None or (done is not None and done >= idle):
            return None
        idle_until = idle + self.settings.EVICTION_GRACE
        if now >= idle_until:
            return None
        return Protection(model_id, reason, until, idle_until)

    def _protected(self, models: Iterable[str], now: float) -> dict[str, Protection]:
        found = {m: self.protection(m, now) for m in models}
        return {m: p for m, p in found.items() if p is not None}

    def protected_models(self) -> dict[str, Protection]:
        """Every protected model now."""
        return self._protected(self.state.ready_models(), self._clock())

    def _why_unprotected(self, model_id: str, now: float) -> str:
        """The log's reason a protection that held a load back is gone."""
        if model_id not in self.state.ready_models():
            return "no longer resident"
        if self.protection(model_id, now) is not None:
            return "nothing waits for its room"
        if self.settings.EVICTION_COOLDOWN <= 0:
            return "EVICTION_COOLDOWN is 0"
        if self._demand(model_id):
            return "its deadline passed"
        idle, done = self.state.idle_since.get(model_id), self.state.done_at.get(model_id)
        if idle is not None and done is not None and done >= idle:
            return "its last lease ended"
        if idle is not None and now >= idle + self.settings.EVICTION_GRACE:
            return "its grace lapsed"
        return "its deadline passed"

    def _protection_ends(self, now: float) -> float | None:
        """The next moment a protection may lapse on its own (a deadline or a grace), for the waiters' timers."""
        times: list[float] = []
        for p in self._protected(self.state.ready_models(), now).values():
            times += [t for t in (p.until, p.idle_until) if t is not None and t > now]
        return min(times) if times else None

    def _mark_cooldown(self, model_id: str) -> None:
        """A load just made model_id ready: a cooldown if a swap evicted it within EVICTION_COOLDOWN."""
        now = self._clock()
        self.state.room_wanted.pop(model_id, None) # a stale wait from before its eviction
        out = self.state.swapped_out.get(model_id)
        cooldown = self.settings.EVICTION_COOLDOWN
        if out is not None and cooldown > 0 and now - out <= cooldown:
            self.state.cooldown_ready[model_id] = now
            print(f"[ROUTER] protection: {model_id} came back {now - out:.1f}s after its swap, "
                  f"cooldown for {cooldown:g}s", flush=True)

    def _want_room(self, token: object, waiting: str, evict: Iterable[str], now: float) -> dict[str, Protection]:
        """
        Registers a load waiting for room (or drops it, with nothing to evict); the protected models in its way

        Registered first, so a load that starts waiting starts the deadline of
        the residents it needs gone (room_wanted) before their protection is read.
        """
        evict = frozenset(evict)
        if not evict:
            self._drop_want(token)
            return {}
        prev = self._room_wants.get(token)
        self._room_wants[token] = RoomWant(waiting, evict, prev.blockers & evict if prev is not None else frozenset())
        self._sync_wants(now)
        blockers = self._protected(evict, now)
        self._room_wants[token] = RoomWant(waiting, evict, frozenset(blockers))
        self._sync_wants(now)
        return blockers

    def _drop_want(self, token: object) -> None:
        if self._room_wants.pop(token, None) is not None:
            self._sync_wants(self._clock())

    def _sync_wants(self, now: float) -> None:
        """room_wanted follows the residents some load wants gone; the held set the ones a protection holds."""
        wants = list(self._room_wants.values())
        wanted = set().union(*(w.evict for w in wants)) & self.state.ready_models()
        held = set().union(*(w.blockers for w in wants))
        for m in wanted:
            self.state.room_wanted.setdefault(m, now)
        for m in [m for m in self.state.room_wanted if m not in wanted]:
            del self.state.room_wanted[m]
        for m in sorted(held - self._held_since.keys()):
            self._start_held(m, now)
        for m in [m for m in self._held_since if m not in held]:
            self._end_held(m, now)

    def _start_held(self, model_id: str, now: float) -> None:
        self._held_since[model_id] = now
        self._held_idle[model_id] = 0.0
        if self._model_inflight(model_id) == 0:
            self._held_idle_mark[model_id] = now
        p = self.protection(model_id, now)
        waiting = sorted({w.waiting for w in self._room_wants.values() if model_id in w.blockers})
        until = f", until +{p.until - now:.1f}s" if p is not None and p.until is not None else ""
        print(f"[ROUTER] protection: {model_id} ({p.reason if p else '?'}{until}) holds its room against "
              f"{', '.join(waiting)}", flush=True)

    def _accrue_idle(self, model_id: str, now: float) -> None:
        mark = self._held_idle_mark.pop(model_id, None)
        if mark is not None:
            self._held_idle[model_id] = self._held_idle.get(model_id, 0.0) + max(0.0, now - mark)

    def _end_held(self, model_id: str, now: float) -> None:
        self._accrue_idle(model_id, now)
        since = self._held_since.pop(model_id)
        idle = self._held_idle.pop(model_id, 0.0)
        self.held_idle_total[model_id] = self.held_idle_total.get(model_id, 0.0) + idle
        print(f"[ROUTER] protection: {model_id} ended ({self._why_unprotected(model_id, now)}), "
              f"held {now - since:.1f}s, {idle:.1f}s of it idle", flush=True)

    def held_idle_seconds(self) -> dict[str, float]:
        """Per model, the seconds a protection of it held a load back while it had nothing in flight (running ones included)."""
        now = self._clock()
        out = dict(self.held_idle_total)
        for m, idle in self._held_idle.items():
            mark = self._held_idle_mark.get(m)
            out[m] = out.get(m, 0.0) + idle + (max(0.0, now - mark) if mark is not None else 0.0)
        return out

    def waiting_on_protection(self) -> dict[str, list[str]]:
        """model -> the protected models its waiting load (a request, an explicit load, a lease's) is held back by."""
        out: dict[str, set[str]] = {}
        for w in self._room_wants.values():
            if w.blockers:
                out.setdefault(w.waiting, set()).update(w.blockers)
        return {m: sorted(b) for m, b in out.items()}

    async def _protection_wait(self, now: float) -> None:
        """Naps until something may have changed a protection: a bump, or the next deadline or grace."""
        changed = self._protection_changed
        ends = self._protection_ends(now)
        try:
            await asyncio.wait_for(changed.wait(), None if ends is None else max(ends - now, 0.001))
        except TimeoutError:
            pass

    def _bump_protection(self) -> None:
        """Wakes every waiter to re-read the protections (demand ended, a load or lease ended, the clock moved)."""
        old, self._protection_changed = self._protection_changed, asyncio.Event()
        old.set()
        if any(l.protected_by for l in self.leases.queued(self._clock())):
            self._lease_poke.set()

    def _settle_protections(self, model_id: str, plan: LoadPlan, override: str | None) -> None:
        """
        The protection gate, beside the lease gate: a swap may not evict a protected model

        Raises:
            ModelProtected: If one of the evictions is protected and nothing overrides it
        """
        if model_id in plan.loaded or not plan.evict:
            return
        blockers = self._protected(plan.evict, self._clock())
        if not blockers:
            return
        if override is None:
            raise ModelProtected(model_id, blockers)
        self._overriding = (override, model_id, frozenset(blockers))
        for m, p in sorted(blockers.items()):
            print(f"[ROUTER] protection: {m} ({p.reason}) overridden by {override} of {model_id}", flush=True)

    def _note_demand(self, model_id: str | None, request: Envelope, now: float) -> None:
        """Remembers a request's arrival or end for the done signal, keeping EVICTION_GRACE's worth."""
        if model_id is None or self.settings.EVICTION_COOLDOWN <= 0:
            return
        seen = self._recent_demand.setdefault(model_id, [])
        horizon = now - self.settings.EVICTION_GRACE
        seen[:] = [e for e in seen if e[0] >= horizon]
        seen.append((now, request.get("key"), request.get("lease")))

    def _lease_done(self, lease: Lease, now: float) -> None:
        """
        A lease ended (released or expired): its client is done with the model, unless someone else is

        The model's grace ends at once when this was its last live lease and
        no request outside the lease (one that neither carried it nor came
        from its key) was seen within EVICTION_GRACE.
        """
        model_id = lease.model
        if model_id not in self.state.ready_models() or self.leases.on({model_id}, now):
            return
        horizon = now - self.settings.EVICTION_GRACE
        outside = [e for e in self._recent_demand.get(model_id, ())
                   if e[0] >= horizon and e[2] != lease.id and (lease.key is None or e[1] != lease.key)]
        if outside:
            return
        self.state.done_at[model_id] = now
        print(f"[ROUTER] protection: {model_id}'s last lease ended ({lease.holder}), its grace ends", flush=True)
        self._bump_protection()

    # Load-event recording (the loads table lives in the router's history DB)

    def _effective_trigger(self, model_id: str, plan: LoadPlan | None, trigger: str) -> str:
        """
        The recorded trigger for this load

        A model that was resident and lost every replica to a crash reloads
        because of the crash: reaping marks it in state.crashed, while an
        eviction, an unload and a settled reload all drop the mark. The marker
        decides, never the presence of a times entry — a touch that lands in a
        load's finally can resurrect times for a model that no longer is loaded,
        and a load that follows no crash must not read as a crash reload.
        """
        if plan is not None and model_id not in plan.loaded and model_id in self.state.crashed:
            return "reload_after_crash"
        return trigger

    def _model_cache_bytes(self, model_id: str) -> tuple[int, int]:
        """The page-cache residency of the model's files now (P3.5-1), read at decision time."""
        if self._cache_bytes_of is None:
            return 0, 0
        try:
            return self._cache_bytes_of(model_id)
        except Exception:
            return 0, 0

    def _load_event(self, model_id: str, plan: LoadPlan | None, trigger: str,
                    cache: tuple[int, int], started: float,
                    timings: list[tuple[float, float | None, bool]],
                    outcome: str, error: str | None, evicted: list[str], key: str | None = None, *,
                    wait_s: float | None = None, evict_s: float | None = None) -> dict[str, Any]:
        """
        One loads row: the load's trigger, outcome, timings and starting residency

        total_s runs from the decision to ready (or to the failure or cancel) and
        holds, in order, wait_s (the wait for the GPUs' exclusive lease: the
        in-flight work it drained, the loads ahead of it), the residency read,
        evict_s (the evictions' kills, null when it evicted nothing) and the
        spawn window. A load that never got its lease waited the whole time, so
        its wait_s is total_s. The cost of a load is total_s - wait_s; spawn_s +
        load_s is the engine's part of it.

        The row's spawn_s/load_s pair is one replica's, chosen here so every outcome
        carries it (a cancel or a failure inside the spawn block throws no measured
        window away): the settled replica that settled the load (the longest
        spawn-to-ready) whenever one settled, so the pair fits inside total_s and a
        replica that never settled cannot lend its wider stall; only when nothing
        settled does the widest window stand in, in the failed row where load_s is
        null by design. No attempt at all (a cancel during the lease wait) leaves
        both null — a lease wait is not a spawn.
        """
        spawn_s: float | None = None
        load_s: float | None = None
        if timings:
            settled = [t for t in timings if t[2]]
            spawn_s, load_s, _ = max(settled if settled else timings, key=lambda t: t[0] + (t[1] or 0.0))
        total_s = self._clock() - started
        return {
            "ts": started,
            "model": model_id,
            "engine": "strata" if self._model_cfg(model_id).is_strata else "llama.cpp",
            "gpus": list(plan.gpus) if plan is not None else list(self.placement.gpus_of(model_id)),
            "trigger": trigger,
            "outcome": outcome,
            "error": error,
            "evicted": sorted(evicted),
            "spawn_s": spawn_s,
            "load_s": load_s,
            "wait_s": total_s if plan is None else wait_s,
            "evict_s": evict_s,
            "total_s": total_s,
            "cache_resident_bytes": cache[0],
            "cache_total_bytes": cache[1],
            "key_name": key, # the API key that asked for it: an explicit load's caller, a lease's taker
        }

    async def _record_load_event(self, event: dict[str, Any]) -> None:
        """
        Hands one load event to the record callback, letting the write land even if
        this task is cancelled (a load cancelled by stop() still records its row)

        The cancel is re-raised after the write settles: the load must surface the
        cancellation (a stopping router answers no success), and the row is one per
        load, so the caller records again only if nothing was written yet.
        """
        await self._record_event(self._record_load, event, "load")

    async def _record_event(self, sink: RecordLoadSink | None, event: dict[str, Any], what: str) -> None:
        """Hands event to sink, the write landing even if this task is cancelled (see _record_load_event)."""
        if sink is None:
            return
        task = asyncio.ensure_future(sink(event))
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            # A cancel interrupted the wait; the detached write keeps running and must
            # settle before the owner's group (and stop) completes.
            while not task.done():
                await asyncio.sleep(0)
            raise
        except Exception as exc:
            print(f"[ROUTER] failed to record {what} event: {exc}", flush=True)

    async def _kill_model(self, model_id: str, ports: Iterable[int], trigger: str, *, evicted_for: str | None = None,
                          key: str | None = None, wait_s: float | None = None) -> None:
        """
        Kills model_id's replicas at ports together and records one unloads row

        trigger is why: "swap" (evicted for evicted_for's load), "unload" (/models/unload)
        or "reload" (a config reload's swap-out). kill_s runs from the first
        SIGTERM to the last replica's exit, so it includes any wait out the kill
        grace before a SIGKILL; wait_s is the caller's wait for the GPUs' lease
        (null for a swap, whose load row carries it). The outcome is "failed" when
        a kill raised (the replica stays tracked) and "cancelled" when stop()
        cut the kills short; that row is written before stop() returns.
        """
        ports = list(ports)
        # Read off the replicas, not the config: a reload's rollback swaps out models the running config lacks.
        replicas = [r for r in (self.state.replicas.get(p) for p in ports) if r is not None]
        engine = "strata" if any(isinstance(r, StrataReplica) for r in replicas) else "llama.cpp"
        gpus = list(replicas[0].gpus) if replicas else []
        t0 = self._clock()
        outcome = "cancelled"
        try:
            async with asyncio.TaskGroup() as tg:
                kills = [tg.create_task(self._kill_replica(port)) for port in ports]
            outcome = "ok" if all(k.result() for k in kills) else "failed"
        finally:
            await self._record_event(self._record_unload, {
                "ts": t0,
                "model": model_id,
                "engine": engine,
                "gpus": gpus,
                "trigger": trigger,
                "evicted_for": evicted_for,
                "outcome": outcome,
                "replicas": len(ports),
                "wait_s": wait_s,
                "kill_s": self._clock() - t0,
                "key_name": key,
            }, "unload")

    async def unload_model(self, model_id: str, force: bool = False, key: str | None = None) -> None:
        """
        Unloads a model by terminating all of its replicas; key names the caller's API key in its row

        Raises:
            ModelLeased: If a live lease pins it and force is not set (force revokes its leases)
        """
        await self._submit(self._unload(model_id, force, key))

    async def _unload(self, model_id: str, force: bool = False, key: str | None = None) -> None:
        if not force and model_id in self._pinned():
            raise self._model_leased("unloading would evict", {model_id}) # before waiting out its in-flight work
        gpus = self.placement.gpus_of(model_id)
        asked = self._clock()
        lease = await self.locks.exclusive(gpus)
        waited = self._clock() - asked
        print(f"[ROUTER] initiate unloading of model: {model_id} (gpus {list(gpus)})...", flush=True)
        try:
            self.reap_dead() # a crashed sibling is dropped here, or the unload would leave it tracked
            ports = self.state.model_ports(model_id)
            if (p := self.protection(model_id)) is not None:
                print(f"[ROUTER] protection: {model_id} ({p.reason}) overridden by an explicit unload", flush=True)
            self._clear_to_evict({model_id}, force=force, why=f"a forced unload of {model_id}", by=RevokedBy.FORCE)
            try:
                if ports:
                    await self._kill_model(model_id, ports, "unload", key=key, wait_s=waited)
            finally:
                self.state.evicting.discard(model_id)
            self.state.forget(model_id)
            print(f"[UNLOAD SUCCESS] Successfully unloaded {model_id}", flush=True)
            print(f"[UNLOAD CONFIRMATION] Currently loaded models: {self.state.loaded_models()}", flush=True)
        finally:
            await asyncio.shield(lease.release())
            self._wake.set()
            self._bump_protection()

    # Config reload

    async def reload(self, config: LoadedConfig, placement: Placement) -> ReloadResult:
        """
        Applies a validated config: unloads what it affects, swaps, reloads (see _reload)

        Raises:
            RestartRequired: If it changes a restart-only [router] key
            RouterStopping: If the router is stopping
        """
        return await self._submit(self._reload(config, placement))

    async def _reload(self, config: LoadedConfig, placement: Placement) -> ReloadResult:
        """
        One reload, as an operation of the owner: it applies fully, or the running config stays

        Diffed against the config the previous reload left (reloads queue on
        _reload_lock). The affected models are swapped out (_swap_config) and
        those that were resident and are still configured loaded again, one at a
        time, with trigger "reload". A queued request can take the GPUs first, in
        which case its load (trigger "request") brings the model back and the
        reload's own finds it resident.

        If any of them fails to come back, the new config is the likeliest cause,
        and leaving it in place would fail every client of that model until the
        files are fixed: the reload rolls back. Everything the new config may have
        running (the affected models, and the added ones a request may have
        loaded meanwhile) is swapped out again, the previous config and placement
        swapped back in, and the models that were resident loaded from it, also
        with trigger "reload". The previous config stays even if one of those
        fails too. Only affected models that were resident are tested this way:
        one that was not shows a bad config on its first request.
        """
        async with self._reload_lock:
            previous, previous_placement = self.config, self.placement
            diff = diff_configs(previous, config)
            # The leases on diff.affected go first, before the swap below waits on the GPUs (a lease
            # renews, so waiting it out could block a reload forever). A reload that then rolls back
            # leaves them revoked: the holders were told, and must ask again. Until the reload ends the
            # lease queue does not grant past the models it brings back, or a revoked lease's waiter
            # would take the place the reload is reloading into.
            self._reload_holds = frozenset(diff.affected & self.state.loaded_models())
            try:
                self.revoke_leases(diff.affected, "a config reload of its model", RevokedBy.RELOAD)
                unloaded = await self._swap_config(diff.affected, config, placement)
                self._reload_holds = frozenset(unloaded)
                print(f"[ROUTER] reload applied: affected {sorted(diff.affected)}, removed {sorted(diff.removed)}, "
                      f"added {sorted(diff.added)}, [openai] only {sorted(diff.openai_only)}", flush=True)
                reloaded, failed, leased = await self._reload_models(unloaded)
                if not failed:
                    return ReloadResult(diff=diff, unloaded=unloaded, reloaded=reloaded, failed=failed, config=config,
                                        leased=leased)
                print(f"[ROUTER] reload: {sorted(failed)} did not come back, rolling back to the previous config",
                      flush=True)
                await self._swap_config(diff.affected | diff.added, previous, previous_placement)
                self._reload_holds = frozenset(unloaded)
                restored, rollback_failed, rollback_leased = await self._reload_models(unloaded)
                if rollback_failed:
                    print(f"[ROUTER] reload rollback: {sorted(rollback_failed)} did not come back on the previous "
                          "config either; it stays", flush=True)
                return ReloadResult(diff=diff, unloaded=unloaded, reloaded=reloaded, failed=failed, config=previous,
                                    rolled_back=True, restored=restored, rollback_failed=rollback_failed,
                                    leased={**leased, **rollback_leased})
            finally:
                self._reload_holds = frozenset()
                self.sweep_leases()

    async def _swap_config(self, models: Iterable[str], config: LoadedConfig, placement: Placement) -> tuple[str, ...]:
        """
        Stops every replica of models and swaps config in, under their GPUs' exclusive lease

        The GPUs are those of the models the running config places (where their
        replicas are), so taking them waits out the in-flight work exactly as an
        unload does, and a load of one of them that started first finishes and is
        then stopped. The swap happens while the lease is held, so a load queued
        meanwhile plans against the incoming config once it gets the GPUs (a model
        that config lacks fails as unknown there), and no live replica ever runs
        from a config other than the current one.

        Returns:
            The models that were resident when the lease was taken, sorted
        """
        models = frozenset(models)
        gpus = sorted({g for mid in models if mid in self.config.models for g in self.placement.gpus_of(mid)})
        asked = self._clock()
        lease = await self.locks.exclusive(gpus) if gpus else None
        waited = self._clock() - asked
        try:
            self.reap_dead()
            resident = tuple(sorted(models & self.state.loaded_models()))
            ports = [p for p, r in self.state.replicas.items() if r.model in models]
            # Any lease taken on them while the reload waited for the GPUs goes too (a rollback's included),
            # and the queue keeps off what is resident now, which the reload brings back.
            self._reload_holds |= frozenset(resident)
            self.revoke_leases(models, "a config reload of its model", RevokedBy.RELOAD)
            self._clear_to_evict(models, force=True, why="a config reload of its model", by=RevokedBy.RELOAD)
            try:
                if ports:
                    print(f"[ROUTER] reload: unloading {list(resident)} (gpus {gpus})", flush=True)
                    by_model: dict[str, list[int]] = {}
                    for port in ports:
                        by_model.setdefault(self.state.replicas[port].model, []).append(port)
                    async with asyncio.TaskGroup() as tg:
                        for mid, mports in by_model.items():
                            tg.create_task(self._kill_model(mid, mports, "reload", wait_s=waited))
            finally:
                self.state.evicting.difference_update(models)
            for mid in models:
                self.state.forget(mid)
            self.config = config
            self.settings = config.router
            self.placement = placement
            self.state.placement = placement
            if self._on_swap is not None:
                try:
                    self._on_swap(models)
                except Exception as exc: # the swap stands; a hook failure only loses the hook's state
                    print(f"[ROUTER] reload: on_swap failed: {exc!r}", flush=True)
            # A [router] edit (MAX_MODELS_PER_GPU) can make two granted leases conflict: the later goes.
            self._revoke_conflicting_grants()
        finally:
            if lease is not None:
                await asyncio.shield(lease.release())
            self._wake.set()
        return resident

    async def _reload_models(self, models: Iterable[str]) -> tuple[tuple[str, ...], dict[str, str], dict[str, str]]:
        """
        Loads each of models the current config still has (trigger "reload")

        Returns:
            (loaded, failed, leased): failed and leased map a model to its reason;
            leased are the ones a live lease refused (not the config's fault)
        """
        loaded: list[str] = []
        failed: dict[str, str] = {}
        leased: dict[str, str] = {}
        for mid in models:
            if mid not in self.config.models:
                continue # removed: stays unloaded
            try:
                await self._load(mid, "reload", override="a config reload")
                loaded.append(mid)
            except ModelLeased as exc:
                print(f"[ROUTER] reload: {mid} stays unloaded: {exc}", flush=True)
                leased[mid] = str(exc)
            except Exception as exc:
                print(f"[ROUTER] reload: {mid} did not come back: {exc}", flush=True)
                failed[mid] = str(exc)
        return tuple(loaded), failed, leased

    # Leases (P2.7)

    def _pinned(self) -> frozenset[str]:
        """The models live granted leases pin, read against the clock: an expired lease never pins."""
        return self.leases.pinned(self._clock())

    def _model_leased(self, what: str, models: Iterable[str]) -> ModelLeased:
        """The 409 for an operation that would evict models, naming the leases that pin them."""
        conflicts = self._conflict_entries(models, (LeaseState.GRANTED,))
        holders = ", ".join(sorted({f"{c['holder']} ({c['model']})" for c in conflicts})) or "a lease"
        return ModelLeased(f"{what} {', '.join(sorted(models))}, leased by {holders}", conflicts)

    def _conflict_entries(self, models: Iterable[str], states: Iterable[LeaseState] = LIVE) -> list[dict[str, Any]]:
        """The contract's conflicts list: the live leases (in states) on models, oldest first."""
        now = self._clock()
        wanted, states = set(models), set(states)
        queued = self.leases.queued(now)
        return [{"holder": l.holder, "model": l.model, "state": l.state.value,
                 "age_s": round(l.age_s(now), 3), "idle_s": round(now - l.last_used, 3),
                 "inflight": self._model_inflight(l.model),
                 "waiters": sum(1 for q in queued if l.model in q.blocked_by)}
                for l in self.leases.live(now) if l.model in wanted and l.state in states]

    def _model_inflight(self, model_id: str) -> int:
        return sum(r.inflight for r in self.state.serving_replicas() if r.model == model_id)

    def model_state(self, model_id: str) -> str:
        """ready (resident), loading (a load of it runs or waits for its GPUs), else unloaded."""
        if model_id in self.state.ready_models():
            return "ready"
        if self.state.loading.get(model_id) or any(l.load_pending for l in self.leases.on({model_id}, self._clock())):
            return "loading"
        return "unloaded"

    def sweep_leases(self) -> None:
        """
        Expires leases past their TTL, forgets long-ended ones, and grants the queue in FIFO order

        A queued lease is granted once nothing conflicts with it: no granted
        lease, and no lease queued ahead of it (a newer lease never jumps an
        older one it conflicts with, but one on other GPUs may pass it). Runs
        on every lease operation and from the sweeper, so it is idempotent.
        """
        now = self._clock()
        for lease in self.leases.expire(now):
            self._lease_done(lease, now)
        self.leases.prune(now)
        pinned = self.leases.pinned(now)
        held = set(pinned) | self._reload_holds
        # P2.9: a lease with load whose load a protection holds back stays queued, and waits for room
        # like a request does. Each lease replaces only its own RoomWant, and the ones no sweep refreshed
        # (granted, ended) go at the end: dropping them all first would restart the deadlines they hold.
        loaded = self.state.loaded_models()
        refreshed: set[Lease] = set()
        for queued in self.leases.queued(now):
            if queued.model not in self.config.models:
                self.leases.end(queued, LeaseState.REVOKED, now, "its model is no longer configured", RevokedBy.RELOAD)
                continue
            hit = self.lease_conflicts(queued.model, set(), held)
            blockers: dict[str, Protection] = {}
            if not hit and queued.load and queued.model not in loaded:
                blockers = self._want_room(queued, queued.model, self._plan_evictions(queued.model, loaded, pinned), now)
                refreshed.add(queued)
            queued.protected_by = frozenset(blockers)
            if hit or blockers:
                queued.blocked_by = frozenset(hit)
            else:
                self._grant(queued, now)
            held.add(queued.model)
        # A granted lease's load keeps its RoomWant (load_pending): _load_when_room takes it over.
        for token in [t for t in self._room_wants if isinstance(t, Lease) and not t.load_pending
                      and (t not in refreshed or not t.protected_by)]:
            del self._room_wants[token]
        self._sync_wants(now)

    def _grant(self, lease: Lease, now: float) -> None:
        """Grants a lease: it pins its model from now, with a fresh TTL, and loads it if asked to."""
        lease.state = LeaseState.GRANTED
        lease.granted_at = now
        lease.blocked_by = frozenset()
        lease.protected_by = frozenset()
        lease.renew(now)
        self.leases.bump()
        print(f"[ROUTER] lease granted: {lease.holder} on {lease.model} (ttl {lease.ttl_s:g}s)", flush=True)
        self._wake.set() # a queued request may now conflict with the new pin
        # A model past the eviction gate still has its replicas, but not for long: it is not ready.
        if lease.load and lease.model not in self.state.ready_models() and self._tg is not None:
            lease.load_pending = True # "loading" from the grant on, before the task first runs
            self._tg.create_task(self._lease_load(lease))

    async def _lease_load(self, lease: Lease) -> None:
        """
        A grant's load, as a task of the owner, recorded with trigger lease; a failure only logs

        It loads only for a lease: once it holds the GPUs it checks that a live
        granted lease still pins the model (this one may have been released,
        expired or revoked while it waited), else it plans nothing and records no row.
        """
        model_id = lease.model
        try:
            await self._load_when_room(model_id, "lease", still_wanted=lambda: model_id in self._pinned(), key=lease.key,
                                       token=lease)
        except asyncio.CancelledError:
            raise
        except LeaseEnded:
            print(f"[ROUTER] lease load of {model_id} dropped: no live lease wants it any more", flush=True)
        except Exception as exc:
            print(f"[ROUTER] lease load of {model_id} failed: {exc}", flush=True)
        finally:
            lease.load_pending = False

    def revoke_leases(self, models: Iterable[str], why: str, by: RevokedBy) -> list[Lease]:
        """Revokes every live lease on models (an operator's force, a reload, a stop), saying which; the ones it ended."""
        now = self._clock()
        gone = self.leases.on(models, now)
        for lease in gone:
            self.leases.end(lease, LeaseState.REVOKED, now, why, by)
            print(f"[ROUTER] lease revoked: {lease.holder} on {lease.model} ({why})", flush=True)
        if gone:
            self.sweep_leases()
        return gone

    def _revoke_conflicting_grants(self) -> None:
        """Keeps the granted leases conflict-free under the current config: the earlier grant wins."""
        now = self._clock()
        held: set[str] = set()
        for lease in self.leases.granted(now):
            if lease.model not in self.config.models or self.lease_conflicts(lease.model, set(), held):
                self.leases.end(lease, LeaseState.REVOKED, now, "a config reload made it conflict", RevokedBy.CONFLICT)
                print(f"[ROUTER] lease revoked: {lease.holder} on {lease.model} (conflicts after a reload)", flush=True)
            else:
                held.add(lease.model)
        self.sweep_leases()

    async def acquire_lease(self, model_id: str, holder: str, ttl_s: float, *,
                            queue: bool = False, load: bool = False, key: str | None = None) -> LeaseOutcome:
        """
        POST /router/leases: grants a lease on model_id, queues it, or names what is in the way

        It conflicts with the granted leases and those queued ahead of it, by
        lease_conflicts with every one of their models taken as resident (and,
        while a reload runs, the models it brings back, named "config reload"). A
        lease granted with load loads its model as a task of the owner
        (_load(m, "lease")); the reply does not wait for it.

        Raises:
            UnknownModel: If model_id is not configured
            RouterStopping: If the router is stopping
        """
        if model_id not in self.config.models:
            raise UnknownModel(f"The model `{model_id}` does not exist")
        if self.status is Status.STOPPING:
            raise RouterStopping("Router is stopping")
        if self.gpu_released:
            raise GpuReleased("the GPUs are released for outside use: no lease until they are reclaimed")
        if not self._running:
            await self.start()
        self.sweep_leases()
        now = self._clock()
        ahead = set(self.leases.pinned(now)) | {q.model for q in self.leases.queued(now)} | self._reload_holds
        hit = self.lease_conflicts(model_id, set(), ahead)
        if hit and not queue:
            conflicts = self._conflict_entries(hit)
            leased = {c["model"] for c in conflicts}
            conflicts += [{"holder": "config reload", "model": m, "state": "reloading", "age_s": 0.0, "idle_s": 0.0,
                           "inflight": self._model_inflight(m), "waiters": 0}
                          for m in sorted(hit & self._reload_holds - leased)]
            return LeaseOutcome(None, conflicts)
        lease = self.leases.new(model_id, holder, ttl_s, load, now, key=key)
        print(f"[ROUTER] lease asked: {holder} on {model_id} (ttl {ttl_s:g}s, queue={queue}, load={load})", flush=True)
        self.sweep_leases() # grants it unless something conflicts, else it waits its turn
        return LeaseOutcome(lease)

    def renew_lease(self, lease_id: str, *, used: bool = False) -> Lease | None:
        """
        Extends a live lease by its TTL; the lease (whatever its state), or None for an unknown id

        used marks a request that carried the lease's X-Router-Lease header, the
        moment idle_s counts from; an explicit renew or a poll only keeps it alive.
        Renewing never grants anything, so it does not sweep.
        """
        lease = self.leases.get(lease_id)
        if lease is None:
            return None
        now = self._clock()
        if lease.live(now):
            lease.renew(now)
            if used:
                lease.last_used = now
        return lease

    def lease_request_started(self, lease_id: str) -> bool:
        """
        A request carrying the lease's header arrived: renews it and keeps it alive while the request runs

        Returns:
            True if it counted (the lease is live), so lease_request_ended is owed
        """
        lease = self.renew_lease(lease_id, used=True)
        if lease is None or not lease.live(self._clock()):
            return False
        lease.active += 1
        return True

    def lease_request_ended(self, lease_id: str, counted: bool) -> None:
        """Its reply ended (or its client left): the TTL counts again from now."""
        lease = self.renew_lease(lease_id, used=True) # first: it is live while the request still counts
        if lease is not None and counted:
            lease.active = max(0, lease.active - 1)
        self.poke_leases() # its next deadline moved

    async def wait_lease(self, lease_id: str, wait: float) -> Lease | None:
        """
        The long-poll: returns once the lease's state changes or wait seconds pass

        A poll is a sign of life, so it renews like a renew does (a queued lease
        neither polled nor renewed within its TTL expires): as it starts, at
        least every half TTL while it waits, and as it returns. A cancelled poll
        (its client left) renews nothing more.
        """
        lease = self.renew_lease(lease_id)
        if lease is None:
            return None
        before = lease.state
        loop = asyncio.get_running_loop()
        deadline = loop.time() + max(0.0, wait)
        while lease.state is before:
            remaining = deadline - loop.time()
            if remaining <= 0:
                break
            changed = self.leases.changed
            try:
                await asyncio.wait_for(changed.wait(), min(remaining, lease.ttl_s / 2))
            except TimeoutError:
                pass
            self.renew_lease(lease_id)
        return self.renew_lease(lease_id) or lease

    def release_lease(self, lease_id: str) -> Lease | None:
        """DELETE: ends the lease and forgets its id (a second DELETE is unknown); None for an unknown id."""
        self.sweep_leases()
        lease = self.leases.get(lease_id)
        if lease is None:
            return None
        if lease.state in LIVE:
            now = self._clock()
            self.leases.end(lease, LeaseState.RELEASED, now)
            print(f"[ROUTER] lease released: {lease.holder} on {lease.model}", flush=True)
            self._lease_done(lease, now)
        del self.leases.by_id[lease_id]
        self.sweep_leases()
        return lease

    def lease_view(self, lease: Lease) -> dict[str, Any]:
        """
        One lease as its holder sees it (the id included: the holder has it)

        granted adds model_state; queued adds position (1 = next) and ahead
        (the leases it waits for); revoked adds reason and revoked_by. Read-only, on the clock.
        """
        now = self._clock()
        state = lease.view_state(now)
        view: dict[str, Any] = {"id": lease.id, "model": lease.model, "holder": lease.holder, "state": state.value,
                                "ttl_s": lease.ttl_s, "expires_at": lease.expires_at}
        if lease.key is not None:
            view["key"] = lease.key
        if state is LeaseState.GRANTED:
            view["model_state"] = self.model_state(lease.model)
        elif state is LeaseState.QUEUED:
            queue = self.leases.queued(now)
            view["position"] = next((i + 1 for i, q in enumerate(queue) if q is lease), len(queue))
            view["ahead"] = [{"holder": l.holder, "model": l.model}
                             for l in self.leases.live(now) if l.seq < lease.seq and l.model in lease.blocked_by]
            view["ahead"] += [{"holder": "protection", "model": m} for m in sorted(lease.protected_by)]
        if lease.reason is not None:
            view["reason"] = lease.reason
        if lease.revoked_by is not None:
            view["revoked_by"] = lease.revoked_by.value
        return view

    def wanted_by(self, lease: Lease) -> list[dict[str, Any]]:
        """The queued leases a granted lease holds back: the contention signal its holder yields on."""
        now = self._clock()
        if lease.state is not LeaseState.GRANTED or not lease.live(now):
            return []
        return [{"holder": q.holder, "model": q.model, "queued_s": round(now - q.created, 3)}
                for q in self.leases.queued(now) if lease.model in q.blocked_by]

    def lease_listing(self) -> list[dict[str, Any]]:
        """GET /router/leases: every lease the router still knows, ids redacted (the id is the bearer secret); read-only."""
        now = self._clock()
        return [{"id": "redacted", "holder": l.holder, "model": l.model, "state": l.view_state(now).value,
                 "age_s": round(l.age_s(now), 3), "idle_s": round(now - l.last_used, 3),
                 "expires_at": l.expires_at, **({"key": l.key} if l.key else {}),
                 **({"reason": l.reason} if l.reason else {}),
                 **({"revoked_by": l.revoked_by.value} if l.revoked_by else {})}
                for l in sorted(self.leases.by_id.values(), key=lambda l: l.seq)]

    def _slots(self, model_id: str) -> int | None:
        """
        The model's generation slots across its instances: np x instances

        From the preset's np, or a Strata model's slots by the engine's own
        rule (StrataRef.slots: its JSON's parallel or --batch, 1 below 2,
        capped at 8). None when llama-server picks the count (np unset or
        -1): the router does not ask the replica for it.
        """
        cfg = self.config.models.get(model_id)
        if cfg is None:
            return None
        per = cfg.strata.slots if cfg.strata is not None else (None if cfg.facts.auto_slots else cfg.facts.parallel)
        return per * cfg.instances if per else None

    def model_slots(self, model_id: str) -> int | None:
        """The model's configured generation slots across its instances (None when llama-server picks)."""
        return self._slots(model_id)

    def queued_by_model(self) -> dict[str | None, int]:
        """How many queued requests wait for each model (None: a request naming none)."""
        counts: dict[str | None, int] = {}
        for e in self._queue:
            counts[e.model] = counts.get(e.model, 0) + 1
        return counts

    def model_snapshot(self) -> dict[str, Any]:
        """
        The per-model view (/router's models and lease_queue), built in one place

        One entry per model that is resident or has a live lease: inflight
        (requests on its ready replicas), slots (_slots), queued (requests
        waiting in the queue for it), idle_s (since its last request, null if
        none while resident), leases (holder, state, age_s, idle_s), and
        protected (P2.9's reason, until, idle_until) while a protection holds.
        lease_queue is the live lease queue, first in first, with what each one
        waits for (protected: the models a protection holds it back on).
        Read-only (GET /router is polled): it reads the leases on the clock and
        never grants; waiting_for is as the last sweep left it.
        """
        now = self._clock()
        live = self.leases.live(now)
        names = self.state.loaded_models() | {l.model for l in live}
        models: dict[str, Any] = {}
        for mid in sorted(names):
            times = self.state.times.get(mid)
            models[mid] = {
                "inflight": self._model_inflight(mid),
                "slots": self._slots(mid),
                "queued": sum(1 for e in self._queue if e.model == mid),
                "idle_s": round(now - times.last_used, 3) if times is not None and times.last_used is not None else None,
                "leases": [{"holder": l.holder, "state": l.state.value, "age_s": round(l.age_s(now), 3),
                            "idle_s": round(now - l.last_used, 3)} for l in live if l.model == mid],
            }
            if (p := self.protection(mid, now)) is not None:
                models[mid]["protected"] = p.view()
        lease_queue = [{"holder": q.holder, "model": q.model, "state": q.state.value, "position": i + 1,
                        "queued_s": round(now - q.created, 3), "waiting_for": sorted(q.blocked_by | q.protected_by),
                        **({"protected": sorted(q.protected_by)} if q.protected_by else {})}
                       for i, q in enumerate(self.leases.queued(now))]
        return {"models": models, "lease_queue": lease_queue}

    async def _lease_sweeper(self) -> None:
        """The expiry task of the owner's group: sweeps at each lease deadline (at most LEASE_SWEEP_S apart)."""
        while self._running:
            self._lease_poke.clear() # before the sweep: a poke during it must wake the next nap
            try:
                self.sweep_leases()
            except Exception as exc: # a task of the group must not raise
                print(f"[ROUTER] lease sweep failed: {exc}", flush=True)
            now = self._clock()
            deadline = min((t for t in (self.leases.next_deadline(), self._protection_ends(now)) if t is not None),
                           default=None)
            nap = LEASE_SWEEP_S if deadline is None else min(max(deadline - now, 0.01), LEASE_SWEEP_S)
            try:
                await asyncio.wait_for(self._lease_poke.wait(), nap)
            except TimeoutError:
                pass

    def poke_leases(self) -> None:
        """Runs the sweeper now (the clock moved, or a lease ended), and has the loop and the waiters look again."""
        self._lease_poke.set()
        self._wake.set()
        self._bump_protection()

    # Requests

    async def add_request(self, request: Envelope) -> asyncio.Future[ForwardResult]:
        """
        Enqueues a request; the future resolves with the response or the stream queue

        Starts the scheduler if it is not running. The serving port is chosen
        at dispatch, once the model is resident.
        """
        future: asyncio.Future[ForwardResult] = asyncio.get_event_loop().create_future()
        is_streaming = bool(request.pop("is_streaming", False))
        if self.status is Status.STOPPING:
            # Nothing joins the queue mid-stop, or it would be wiped unanswered.
            future.set_exception(RouterStopping("Router is stopping"))
            return future
        if not self._running:
            await self.start()
        async with self._request_lock:
            now = self._clock()
            self._queue.append(Pending(request=request, future=future, is_streaming=is_streaming, request_time=now))
            self._note_demand(request.get("model"), request, now)
            self._wake.set()
        self._bump_protection() # queued demand protects its model
        return future

    def cancel_request(self, future: asyncio.Future[ForwardResult]) -> None:
        """
        Drops a request whose client has gone away, queued or in flight

        An in-flight forward is cancelled, which closes the upstream socket and
        frees the replica's slot; a queued request is removed.
        """
        task = self._forwards.pop(future, None)
        if task is not None:
            if not task.done():
                print("[ROUTER] client gone, cancelling in-flight request", flush=True)
                self._abandoned.add(future)
                task.cancel()
            return
        if self._loading_for is not None and self._loading_for.future is future:
            # Popped for an inline load of its model: in neither the queue nor the forwards yet.
            # The load still runs (it may serve others); the request is not forwarded after it.
            print("[ROUTER] client gone while its model loads, dropping the request", flush=True)
            self._loading_for.dropped = True
            return
        if any(entry.future is future for entry in self._queue) and self._tg is not None:
            self._tg.create_task(self._drop_queued(future))

    async def _drop_queued(self, future: asyncio.Future[ForwardResult]) -> None:
        async with self._request_lock:
            for i, entry in enumerate(self._queue):
                if entry.future is future:
                    self._queue.pop(i)
                    print(f"[ROUTER] client gone, dropped queued request for {entry.model}", flush=True)
                    break

    async def _loop(self) -> None:
        """
        Picks queued requests and dispatches forwards; loads inline when it must

        Prefers requests whose model is already loaded (cache hits), but only
        until the head of the queue has waited QUEUE_HEAD_GRACE for a model that
        is not resident. Past that the head holds the queue and the swap happens
        as soon as the in-flight work drains, with QUEUE_FORCE_LOAD_TIMEOUT as
        the last resort behind it.

        A head whose swap would evict a protected model (P2.9) never holds the
        queue: the protected model's requests are served ahead of it, and its
        load is deferred until the protection ends (the loop wakes at the next
        deadline or grace by itself) or the force-load timeout overrides it.
        """
        assert self._tg is not None
        while self._running:
            ends = self._protection_ends(self._clock())
            if ends is None:
                await self._wake.wait()
            else:
                try:
                    await asyncio.wait_for(self._wake.wait(), max(ends - self._clock(), 0.001))
                except TimeoutError:
                    pass
            if not self._running:
                break
            settings = self.settings # per pass: a reload swaps the tunables

            async with self._request_lock:
                if not self._queue:
                    self._wake.clear()
                    self._drop_want(HEAD)
                    continue
                # Clear the wake flag before reading GPU state, so a racing release still re-wakes us.
                self._wake.clear()
                self.reap_dead()
                loaded = self.state.loaded_models()
                head = self._queue[0]
                head_model = head.model
                if head_model is not None and head_model not in self.config.models:
                    # Removed by a reload while it queued: it fails as unknown, never deferred on GPU 0.
                    self._queue.pop(0)
                    if not head.future.done():
                        head.future.set_exception(UnknownModel(f"The model `{head_model}` does not exist"))
                    self._wake.set()
                    continue
                head_wait = self._clock() - head.request_time
                blocked = head_model is not None and head_model not in loaded
                if blocked:
                    # Its load would be planned now: a load that would evict a leased model fails here,
                    # so a lease-blocked request never becomes the head that holds the queue, and the
                    # force-load timeout below never overrides a lease.
                    hit = self.lease_conflicts(head_model, loaded, self._pinned()) # type: ignore[arg-type]
                    if hit:
                        self._queue.pop(0)
                        if not head.future.done():
                            head.future.set_exception(self._model_leased(f"loading {head_model} would evict", hit))
                        self._wake.set()
                        continue
                starved = blocked and head_wait >= settings.QUEUE_FORCE_LOAD_TIMEOUT
                # P2.9: the head wants its swap's evictions gone from now (their deadline runs), and a
                # protected one among them holds its load back, short of the force-load timeout.
                protected: dict[str, Protection] = {}
                if blocked:
                    evict = self._plan_evictions(head_model, loaded, self._pinned()) # type: ignore[arg-type]
                    protected = self._want_room(HEAD, head_model, evict, self._clock()) # type: ignore[arg-type]
                    if starved:
                        protected = {}
                else:
                    self._drop_want(HEAD)
                # Once a blocked head has waited its grace it holds the queue, so later requests
                # for the resident model stop jumping it. At a grace of 0 arrival order is absolute.
                # A protection wins over arrival order: the protected model's queue drains first.
                holding = blocked and not protected and head_wait >= settings.QUEUE_HEAD_GRACE
                chosen: int | None = None
                if not holding:
                    # The first request whose model is resident, or that names no model.
                    for i, entry in enumerate(self._queue):
                        if entry.model is None or entry.model in loaded:
                            chosen = i
                            break
                if chosen is not None:
                    entry = self._queue.pop(chosen)
                else:
                    if protected:
                        continue # deferred while the protection lasts; the loop wakes when it may end
                    # Defer the head model's load while its GPUs are busy serving or swapping.
                    head_gpus = self.placement.gpus_of(head_model) if head_model is not None else self.placement.all_gpus()
                    if not starved and self._gpus_busy(head_gpus):
                        print(f"[ROUTER] deferring load of {head_model}: gpus {list(head_gpus)} busy", flush=True)
                        continue
                    if starved:
                        print(f"[ROUTER] head-of-queue request for {head_model} waited "
                              f">{settings.QUEUE_FORCE_LOAD_TIMEOUT}s, force-loading", flush=True)
                    entry = self._queue.pop(0)
                    self._loading_for = entry
                    try:
                        await self._load(entry.model, "request", # type: ignore[arg-type]  (a None model is never blocked)
                                         override="QUEUE_FORCE_LOAD_TIMEOUT" if starved else None)
                    except ModelProtected:
                        # A protection came back while the load waited for the GPUs (new demand for the
                        # resident): the request is the head again, deferred like any other pass.
                        if not entry.future.done() and not entry.dropped:
                            self._queue.insert(0, entry)
                        self._wake.set()
                        continue
                    except asyncio.CancelledError:
                        # stop() cancelled the owner mid-load: this entry is in neither the queue nor the forwards.
                        if not entry.future.done() and not entry.dropped:
                            entry.future.set_exception(RouterStopping("Router is stopping"))
                        raise
                    except Exception as exc:
                        print(f"[ROUTER] failed to load {entry.model}: {exc}", flush=True)
                        if not entry.future.done() and not entry.dropped:
                            entry.future.set_exception(exc)
                        self._wake.set() # re-check the remaining queue
                        continue
                    finally:
                        self._loading_for = None
                # Re-arm so the next iteration pipelines instead of blocking on the wake flag.
                if self._queue:
                    self._wake.set()
                if entry.dropped:
                    continue # an abandoned future is left alone, like a cancelled forward's
                if entry.model is not None:
                    # Only a loaded model gets a times entry: an inline load returns while its
                    # finally still runs, so a concurrent unload may forget the model in that
                    # window, and a touch here would resurrect times for a model with no replica.
                    if entry.model in self.state.loaded_models():
                        self.state.touch(entry.model, self._clock())
                    candidates = [r for r in self.state.serving_replicas() if r.model == entry.model]
                else:
                    # A model-less request goes to any ready replica. Never to one still loading:
                    # it is not serving yet, and its lease would span GPUs it holds nothing on.
                    candidates = self.state.serving_replicas()
                if not candidates:
                    err = RuntimeError(
                        f"no llama-server replica available for model {entry.model!r}"
                        if entry.model is not None else
                        "no llama-server instance ready; specify a model to load one")
                    if not entry.future.done():
                        entry.future.set_exception(err)
                    continue
                # The least-busy replica, holding its own GPU pins as a shared reader.
                replica = min(candidates, key=lambda r: (r.inflight, r.port))
                self._accrue_idle(replica.model, self._clock()) # demand is back: a held protection stops idling
                entry.replica = replica
                entry.port = replica.port
                entry.gpus = replica.gpus
                replica.inflight += 1

            # Dispatch forwarding as a task of the group, tracked so a dead client can cancel it.
            if entry.is_streaming:
                queue: StreamQueue = asyncio.Queue()
                entry.future.set_result(queue)
                task = self._tg.create_task(self._forward_streaming(entry, queue))
            else:
                task = self._tg.create_task(self._forward(entry))
            self._forwards[entry.future] = task

    def _release_slot(self, entry: Pending) -> None:
        """
        Gives back the in-flight slot on the replica the request was dispatched to

        By object, not by port: a port is reused after a crash, and a late
        finishing forward must not decrement whatever replica holds it now.
        """
        if entry.replica is not None:
            entry.replica.inflight = max(0, entry.replica.inflight - 1)
            model_id = entry.replica.model
            now = self._clock()
            self._note_demand(model_id, entry.request, now)
            if self._model_inflight(model_id) == 0:
                # Its demand went to zero (unless more is queued): the grace counts from here (P2.9).
                self.state.idle_since[model_id] = now
                if model_id in self._held_since:
                    self._held_idle_mark[model_id] = now
            self._bump_protection()
        # A freed GPU may unblock a load the scheduler deferred.
        self._wake.set()

    def _resolve_cancelled(self, entry: Pending) -> None:
        """A forward cancelled by stop() (not by its own client leaving) still answers its future."""
        if entry.future in self._abandoned:
            self._abandoned.discard(entry.future)
            return
        if not entry.future.done():
            entry.future.set_exception(RouterStopping("Router is stopping"))

    async def _record(self, data: dict[str, Any] | None, entry: Pending) -> None:
        if not data or self._record_history is None:
            return
        try:
            n = _token_counts(data)
            if n.prompt_n or n.predicted_n or n.cache_n:
                await self._record_history(entry.model or "unknown", entry.request_time, self._clock(), *n,
                                           key_name=entry.request.get("key"))
        except Exception:
            pass

    @staticmethod
    def _upstream(entry: Pending) -> tuple[str, str, bytes | str | None, dict[str, str]]:
        req = entry.request
        body = req.get("body")
        content = body if isinstance(body, (bytes, str)) else json.dumps(body) if body else None
        # The client's own key, if it sent one, is not the engines': the client's default header carries that.
        headers = {k: v for k, v in req.get("headers", {}).items() if k.lower() not in CLIENT_AUTH_HEADERS}
        return (req.get("method", "POST").upper(), f"http://127.0.0.1:{entry.port}{req.get('path', '/v1/chat/completions')}",
                content, headers)

    async def _worker_died(self, entry: Pending) -> WorkerDied | None:
        """
        A forward failed: was it its llama.cpp worker dying behind the live supervisor?

        Marks the replica dead, so the loop's next reap drops it and the model
        reloads on its next request (as "reload_after_crash"). Every request the
        death failed gets its reason, even after the reap. A model being evicted
        is skipped: its supervisor going away is the router's doing, as is a
        supervisor that exited (the process-exit path's to report).
        """
        replica = entry.replica
        if not isinstance(replica, LlamaCppReplica):
            return None
        if replica.death is None and (not replica.proc.alive or replica.model in self.state.evicting):
            return None
        known = replica.death is not None
        reason = await replica.worker_gone(self.client)
        if reason is None:
            return None
        if not known:
            print(f"[ROUTER] {reason}; reaping", flush=True)
            self._wake.set()
        return WorkerDied(reason)

    @staticmethod
    def _upstream_timeout(read: float) -> httpx.Timeout:
        """A forward's timeouts: only the read is long (an engine is silent while it prefills or generates)"""
        return httpx.Timeout(connect=10.0, read=read, write=60.0, pool=10.0)

    async def _forward(self, entry: Pending) -> None:
        """
        Forwards a non-streaming request and resolves its future with the Response

        The shared lease is taken inside the try, so a cancel while waiting for
        a writer still releases the port's in-flight count. The lease release
        is shielded: a cancel interrupting it would leak a reader, and readers
        starve writers.
        """
        lease: GpuLease | None = None
        last_data: dict[str, Any] | None = None
        try:
            lease = await self.locks.shared(entry.gpus)
            method, url, content, headers = self._upstream(entry)
            try:
                async with self.client() as http:
                    resp = await http.request(method, url, content=content, headers=headers,
                                              timeout=self._upstream_timeout(self.settings.UPSTREAM_READ_TIMEOUT))
            except httpx.HTTPError as exc:
                raise await self._worker_died(entry) or exc
            if resp.status_code >= 400 and (died := await self._worker_died(entry)):
                raise died
            entry.future.set_result(resp)
            try:
                last_data = resp.json()
            except Exception:
                last_data = None
        except asyncio.CancelledError:
            self._resolve_cancelled(entry)
            raise
        except Exception as exc:
            if not entry.future.done():
                entry.future.set_exception(exc)
        finally:
            self._forwards.pop(entry.future, None)
            self._release_slot(entry)
            if lease is not None:
                await asyncio.shield(lease.release())
            await self._record(last_data, entry)

    async def _forward_streaming(self, entry: Pending, queue: StreamQueue) -> None:
        """
        Forwards a streaming request, pushing chunks then a None sentinel; history from the last timings chunk

        A stream that fails, or ends without its [DONE], asks whether the worker
        died; if it did, the queue gets that as an exception before the sentinel.
        """
        lease: GpuLease | None = None
        last_data: dict[str, Any] | None = None
        try:
            lease = await self.locks.shared(entry.gpus)
            method, url, content, headers = self._upstream(entry)
            done = False
            try:
                async with self.client() as http:
                    async with http.stream(method, url, content=content, headers=headers,
                                           timeout=self._upstream_timeout(self.settings.UPSTREAM_STREAM_READ_TIMEOUT)) as resp:
                        if resp.status_code >= 400 and (died := await self._worker_died(entry)):
                            raise died
                        async for chunk in resp.aiter_bytes():
                            await queue.put(chunk)
                            # shortcut: a [DONE] split across two chunks is missed, which costs one /models probe
                            done = done or b"data: [DONE]" in chunk
                            for line in chunk.decode("utf-8", errors="ignore").split("\n"):
                                if line.startswith("data: ") and line.strip() != "data: [DONE]":
                                    try:
                                        last_data = json.loads(line[6:])
                                    except (json.JSONDecodeError, ValueError):
                                        pass
            except httpx.HTTPError as exc:
                raise await self._worker_died(entry) or exc
            # The supervisor closes the stream cleanly when its worker dies mid-generation.
            if not done and (died := await self._worker_died(entry)):
                raise died
        except asyncio.CancelledError:
            self._abandoned.discard(entry.future) # the stream's None sentinel is its answer
            raise
        except Exception as exc:
            await queue.put(exc)
        finally:
            self._forwards.pop(entry.future, None)
            queue.put_nowait(None)
            self._release_slot(entry)
            if lease is not None:
                await asyncio.shield(lease.release())
            await self._record(last_data, entry)

    # Introspection

    def inspect(self) -> dict[str, Any]:
        """
        The state as plain data, for the invariant tests and the dashboard

        Returns:
            gpus (readers / writer per GPU), replicas (port -> model, inflight, alive, pid, ready),
            queue depth, forwards in flight, status, leases, the pinned set, the models being evicted
        """
        return {
            "gpus": {g: {"readers": self.locks.readers(g), "writer": self.locks.writer_held(g)}
                     for g in range(self.placement.num_gpus)},
            "replicas": {port: {"model": r.model, "ready": r.ready, "inflight": r.inflight,
                                "alive": r.alive, "pid": r.proc.pid, "engine": r.engine}
                         for port, r in sorted(self.state.replicas.items())},
            "queued": len(self._queue),
            "forwarding": len(self._forwards),
            "status": self.status.value,
            "running": self._running,
            # P2.7: every lease (ids included: the tests' view, not a listing), the pinned set, evictions under way
            "leases": [{"id": l.id, "model": l.model, "holder": l.holder, "state": l.state.value, "seq": l.seq,
                        "live": l.live(self._clock()), "expires_at": l.expires_at, "granted_at": l.granted_at,
                        "active": l.active, "revoked_by": l.revoked_by.value if l.revoked_by else None,
                        "blocked_by": sorted(l.blocked_by), "protected_by": sorted(l.protected_by), "load": l.load}
                       for l in sorted(self.leases.by_id.values(), key=lambda l: l.seq)],
            "pinned": sorted(self._pinned()),
            "evicting": sorted(self.state.evicting),
            "reload_holds": sorted(self._reload_holds),
            # P2.9: the protections now, since when a load wanted each resident's room, and who waits on what
            "protected": {m: p.view() for m, p in sorted(self.protected_models().items())},
            "room_wanted": dict(sorted(self.state.room_wanted.items())),
            "waiting_on_protection": self.waiting_on_protection(),
        }
