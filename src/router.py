"""
LLMRouter: the typed config, the request history, the /v1/models report, and
the scheduler behind them

The scheduling and process supervision live in scheduler.Scheduler (one owner
task over one SchedulerState, see that module); this class owns everything
around it: loading router.toml and the model files (at startup, and again on a
reload: POST /router/reload or SIGHUP), the SQLite request history, the Vulkan device log, and the /v1/models report
(built from config and the weights' headers, no process asked). api.py and
main.py talk to the router only through the methods here.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import os
import re
import time
from collections.abc import Callable, Iterable
from typing import Any, TypedDict, cast

import aiosqlite
import httpx

from api_addon import build_models_report, props_report
from config import LlamaCppEngine, LoadedConfig, diff_configs, load_config
from footprint import sampler as footprint_sampler
from footprint.engine_reported import strata_reported
from footprint.estimate import Estimate, estimate
from footprint.served import Correction, GGUFCache
from engine_stats import Family, ReplicaRef, StatsReader, render_prometheus
from model_meta import MetaCache
from pagecache import model_files, resident_bytes
from procs import Spawner, asyncio_spawner
from replicas import Placement, detect_num_gpus
from routes import STRATA, engine_type
from leases import Lease
from scheduler import (Envelope, ForwardResult, LeaseOutcome, ReloadResult, RouterStopping, Scheduler, Status,
                       StreamQueue)

__all__ = ["LLMRouter", "Status", "Envelope", "HistoryRow", "ForwardResult", "StreamQueue", "ReloadResult",
           "LeaseOutcome"]

HISTORY_DB_PATH = os.environ.get("HISTORY_DB_PATH", "/webui/monitor/history.db")

MiB = 1048576  # the footprint's bytes -> MiB, unrounded


class HistoryRow(TypedDict):
    """One row of request history as stored in the SQLite history table."""
    id: int
    model: str
    request_time: float
    response_time: float
    prompt_n: int
    predicted_n: int
    cache_n: int
    prompt_ms: float | None
    predicted_ms: float | None
    key_name: str | None # the router API key it came with (P2.8-3)


RATE_WINDOW = 8
"""The rolling rates in /status read a model's last RATE_WINDOW timed requests."""
RATE_MIN_PREFILL = 64
"""A request counts toward the prefill rate only with this many prompt tokens processed past the cache."""



def _per_replica(measured: dict[str, Any], tier: str) -> dict[str, Any]:
    """
    A measured tier as /status and /metrics set it beside the one-replica projection

    Every tier is the window's per-replica summary (each point's sum over its
    replicas, divided by their count), the projection's unit: for VRAM,
    measured / projected is the correction; for host, one replica's own anon
    memory; for mapped, one replica's view of the weights' page cache (the sum
    would count a file the replicas share once per replica).
    """
    return measured[f"{tier}_per_replica"]


def _footprint_cards(report: dict[str, Any] | None) -> dict[str, Any]:
    """
    The per-card part of the footprint, in MiB, from the sampler's report()

    {"unattributed": {pdev: {last, p95, max}}, "device": {pdev: {used_mib,
    total_mib}}}: GET /router/footprint's top level and GET /status's
    "footprint". Both empty with no sampler attached.
    """
    unattributed = {pdev: {k: (v / MiB if v is not None else None) for k, v in pts.items()}
                    for pdev, pts in (report["unattributed"].items() if report else [])}
    device = {pdev: {"used_mib": dev["used_bytes"] / MiB, "total_mib": dev["total_bytes"] / MiB}
              for pdev, dev in (report["device"].items() if report else [])}
    return {"unattributed": unattributed, "device": device}

class LLMRouter:
    """
    One llama-server process per loaded model replica

    Loading a model spawns its instances and loads the model into each;
    evicting SIGTERMs those processes, which frees VRAM unconditionally.
    Residency is tracked per GPU: a model pinned to gpus [0, 1] counts against
    GPU 0 and GPU 1, and at most MAX_MODELS_PER_GPU models stay resident per GPU.
    Crashed replicas are reaped and the model reloads on its next request.

    Args:
        router_config_path (str)    : router.toml
        models_dir (str | None)     : the model files' directory (default: MODELS_DIR, else models/ beside router.toml)
        spawner (Spawner)           : the process factory (tests inject a fake one)
        transport                   : the httpx transport to reach children (tests inject one)
        clock                       : the scheduler's wall clock (tests inject one they can advance)
    """

    def __init__(self, router_config_path: str, models_dir: str | None = None, *,
                 spawner: Spawner = asyncio_spawner, transport: httpx.AsyncBaseTransport | None = None,
                 clock: Callable[[], float] = time.time):
        # One validated, frozen view of router.toml + models/*.toml; a bad or
        # unknown key raises config.ConfigError here, at startup. The scheduler
        # holds the one copy (config, placement), which a reload swaps.
        self._router_config_path = router_config_path
        self._models_dir = models_dir
        config = load_config(router_config_path, models_dir)
        print(f"[ROUTER] loaded {router_config_path} and {len(config.models)} model(s) from "
              f"{config.models_dir}: {list(config.models)}", flush=True)
        for line in config.warnings:
            print(line, flush=True)

        # Each model is pinned to a set of GPU ids, so residency and eviction are per GPU;
        # each engine's Vulkan map is validated here, at startup.
        placement = Placement.from_config(config, detect_num_gpus(config))
        self.scheduler = Scheduler(config, placement,
                                   spawner=spawner, transport=transport,
                                   record_history=self.record_history,
                                   record_load=self.record_load,
                                   record_unload=self.record_unload,
                                   model_cache_bytes=self.model_cache_bytes,
                                   clock=clock,
                                   on_swap=self._footprint_forget)
        self.started_at: float = time.time() # one timestamp behind /v1/models "created" and /api/tags "modified_at"
        self._history_db_path = HISTORY_DB_PATH
        # Outside GPU use survives a restart: a router restarted mid-benchmark must not load onto the GPU.
        self.scheduler.gpu_released = os.path.exists(self._released_marker)
        if self.gpu_released:
            print(f"[ROUTER] GPUs released for outside use ({self._released_marker}): every load refused until "
                  "POST /router/reclaim", flush=True)
        self._history_db_ready = False
        self._rates: dict[str, dict[str, Any]] | None = None # recent_rates(), until history changes
        self._meta = MetaCache()
        # P3-6: the footprint, served. main.py sets the sampler (report() +
        # the on_sample hook); the GGUF headers are cached by file version and
        # the correction is the EMA of measured/projected VRAM per model
        self.footprint_sampler: footprint_sampler.FootprintSampler | None = None
        self._gguf = GGUFCache()
        self._correction = Correction()
        # the Strata replicas' own numbers, per model (engine state, not
        # config): refresh_engine_reported() re-reads them, the projection
        # joins them, and _footprint_forget drops a model's on the swap
        self._engine_reported: dict[str, list[dict]] = {}
        # each ready replica's live stats, read with the router's key (P2.8-1: /status, /metrics, /dash)
        self.stats = StatsReader(self.scheduler.client)
        self._metrics_db_error: str | None = None # the last history-DB error /metrics logged, so it logs once

    # Views the API reads (all from the scheduler's one copy, so a reload leaves nothing stale)

    @property
    def config(self) -> LoadedConfig:
        return self.scheduler.config

    @property
    def placement(self) -> Placement:
        return self.scheduler.placement

    @property
    def MAX_MODELS_PER_GPU(self) -> int:
        return self.config.router.MAX_MODELS_PER_GPU

    @property
    def EVICTION_POLICY(self) -> str:
        return self.config.router.EVICTION_POLICY

    @property
    def STRICT_OPENAI_MODELS(self) -> bool:
        return self.config.router.STRICT_OPENAI_MODELS

    @property
    def models_config(self) -> dict[str, Any]:
        """Each model's [openai] table (reasoning_effort, pricing, ...) as the dicts the report builders take."""
        return self.config.models_dict()

    @property
    def status(self) -> Status:
        """The router-wide lifecycle state (inactive/starting/idle/stopping/error)."""
        return self.scheduler.status

    @property
    def num_gpus(self) -> int:
        return self.placement.num_gpus

    @property
    def model_gpus(self) -> dict[str, list[int]]:
        """model -> the GPUs it is pinned to, as lists for the JSON routes."""
        return {mid: list(gpus) for mid, gpus in self.placement.model_gpus.items()}

    def ports(self) -> list[int]:
        """Every tracked replica port, loaded or still coming up, sorted."""
        return self.scheduler.state.ports()

    def instances(self) -> dict[int, str]:
        """port -> model for every replica hosting its model."""
        return self.scheduler.state.instances()

    def has_children(self) -> bool:
        """True while any replica is tracked (whatever the lifecycle status)."""
        return bool(self.scheduler.state.replicas)

    def model_ports(self, model_id: str) -> list[int]:
        """The sorted live ports currently serving model_id."""
        return self.scheduler.state.model_ports(model_id)

    async def get_loaded_models(self) -> set[str]:
        """The models with at least one live replica, after reaping dead ones."""
        self.scheduler.reap_dead()
        return self.scheduler.state.loaded_models()

    def gpu_statuses(self) -> dict[int, str]:
        return self.scheduler.gpu_statuses()

    def overall_status(self) -> Status:
        return self.scheduler.overall_status()

    def inspect(self) -> dict[str, Any]:
        """The scheduler's state as plain data (locks, replicas, queue)."""
        return self.scheduler.inspect()

    # Lifecycle

    async def start(self):
        """Starts the scheduler; replicas spawn on demand at first request."""
        if self.status not in (Status.INACTIVE, Status.ERROR):
            return
        await self._log_vulkan_devices()
        await self.scheduler.start()
        print("[START SUCCESS] Router started, replicas spawn on demand", flush=True)

    async def stop(self):
        """Hard-resets the router: kills every instance and clears the state; the residents' footprint is recorded."""
        # Read before the stop: the models whose replicas it ends (a model mid-eviction gets its unloads row's).
        ending, config, report = self.scheduler.state.ready_models(), self.config, self._footprint_window()
        await self.scheduler.stop()
        await self._record_footprint(ending, "stop", config, report)
        print("[STOP SUCCESS] Router stopped successfully", flush=True)

    async def restart(self):
        """Restarts the router by stopping and starting again."""
        await self.stop()
        await self.start()

    @property
    def _released_marker(self) -> str:
        """Outside GPU use's marker, beside the history DB (read through the path, which tests repoint)"""
        return os.path.join(os.path.dirname(self._history_db_path), "gpu-released")

    @property
    def gpu_released(self) -> bool:
        return self.scheduler.gpu_released

    async def release_gpus(self) -> bool:
        """
        Outside GPU use (POST /router/release): unloads everything and refuses every load until reclaim_gpus

        Kept in a marker file beside the history DB, so a restart keeps it.
        Unloading is restart()'s: every replica killed, every lease revoked,
        queued requests failed. False if a replica would not exit (the GPU may
        not be free).
        """
        os.makedirs(os.path.dirname(self._released_marker), exist_ok=True)
        open(self._released_marker, "w").close() # before the flag: a failed write must leave loads allowed
        self.scheduler.gpu_released = True # before the stop: no load may start while it runs
        await self.stop()
        ok = self.status is not Status.ERROR
        await self.start()
        print(f"[ROUTER] GPUs released for outside use{'' if ok else ', but a replica did not exit'}", flush=True)
        return ok

    def reclaim_gpus(self) -> None:
        """Ends outside GPU use (POST /router/reclaim): the next request loads its model again."""
        if os.path.exists(self._released_marker):
            os.remove(self._released_marker) # before the flag: a failed remove must leave the release in force
        self.scheduler.gpu_released = False
        print("[ROUTER] GPUs reclaimed, loads allowed again", flush=True)

    async def reload(self) -> ReloadResult:
        """
        Re-reads router.toml and every model file and applies them (POST /router/reload, SIGHUP)

        Everything is read and validated first, here, before any await: the
        files, each engine's Vulkan map against the models' pins (the GPU count
        stays the one detected at startup), and the restart-only [router] keys.
        A failure raises and the running config stays. Then the scheduler
        unloads the models whose spawn changed, swaps the config and reloads
        them (Scheduler._reload); an [openai]-only change unloads nothing. If a
        reloaded model fails to come back, the previous config is swapped back
        (result.rolled_back).

        Raises:
            ConfigError: If a file is invalid (nothing changed)
            RestartRequired: If a restart-only [router] key changed (nothing changed)
            RouterStopping: If the router is stopping
        """
        if self.status is Status.STOPPING:
            raise RouterStopping("Router is stopping")
        config = load_config(self._router_config_path, self._models_dir)
        placement = Placement.from_config(config, self.placement.num_gpus)
        diff = diff_configs(self.config, config) # RestartRequired before anything waits
        print(f"[ROUTER] reload: {self._router_config_path} and {len(config.models)} model(s) validated; "
              f"affected {sorted(diff.affected)}", flush=True)
        for line in config.warnings:
            print(line, flush=True)
        # the affected models' footprint state is forgotten at the config
        # swap itself (the scheduler's on_swap hook, _footprint_forget), so a
        # sample read before the swap cannot reach the hook after it
        result = await self.scheduler.reload(config, placement)
        if result.diff.engines_changed and not result.rolled_back:
            await self._log_vulkan_devices(result.diff.engines_changed)
        return result

    # Load / unload / requests (delegated)

    async def load_model(self, model_id: str, force: bool = False, key: str | None = None) -> bool:
        """
        Makes model_id resident, evicting per-GPU overflow and spawning replicas (key: the caller's API key, for its row)

        Raises:
            ValueError: If model_id is not a configured model
            ModelLeased: If it would evict a leased model and force is not set (force revokes those leases)
            RuntimeError: If no replica could be started for the model
        """
        return await self.scheduler.load_model(model_id, force, key)

    async def unload_model(self, model_id: str, force: bool = False, key: str | None = None) -> None:
        """
        Unloads a model by killing all of its replica processes (key: the caller's API key, for its row)

        Raises:
            ModelLeased: If a live lease pins it and force is not set (force revokes its leases)
        """
        await self.scheduler.unload_model(model_id, force, key)

    # Leases (P2.7; the scheduler owns them, see scheduler.Scheduler.acquire_lease)

    async def acquire_lease(self, model_id: str, holder: str, ttl_s: float, *,
                            queue: bool = False, load: bool = False, key: str | None = None) -> LeaseOutcome:
        """Grants, queues or refuses a lease on model_id (POST /router/leases); key names the taker's API key."""
        return await self.scheduler.acquire_lease(model_id, holder, ttl_s, queue=queue, load=load, key=key)

    def renew_lease(self, lease_id: str, *, used: bool = False) -> Lease | None:
        """Extends a live lease; used marks a request carrying its X-Router-Lease header. None if unknown."""
        return self.scheduler.renew_lease(lease_id, used=used)

    def lease_request_started(self, lease_id: str) -> bool:
        """A request carrying X-Router-Lease arrived: renews it and keeps it alive while in flight; True if counted."""
        return self.scheduler.lease_request_started(lease_id)

    def lease_request_ended(self, lease_id: str, counted: bool) -> None:
        """That request's reply ended: the lease's TTL counts again from now."""
        self.scheduler.lease_request_ended(lease_id, counted)

    async def wait_lease(self, lease_id: str, wait: float) -> Lease | None:
        """The long-poll: returns once the lease's state changes or wait seconds pass; None if unknown."""
        return await self.scheduler.wait_lease(lease_id, wait)

    def release_lease(self, lease_id: str) -> Lease | None:
        """Ends a lease and forgets its id; None if unknown."""
        return self.scheduler.release_lease(lease_id)

    def lease_view(self, lease: Lease) -> dict[str, Any]:
        """One lease as its holder sees it."""
        return self.scheduler.lease_view(lease)

    def wanted_by(self, lease: Lease) -> list[dict[str, Any]]:
        """The queued leases this granted lease holds back."""
        return self.scheduler.wanted_by(lease)

    def lease_listing(self) -> list[dict[str, Any]]:
        """Every lease, ids redacted."""
        return self.scheduler.lease_listing()

    def model_snapshot(self) -> dict[str, Any]:
        """The per-model view: inflight, slots, queued, idle_s, leases; plus the lease queue."""
        return self.scheduler.model_snapshot()

    async def add_request(self, request: Envelope) -> asyncio.Future[ForwardResult]:
        """
        Enqueues a request and returns a Future that resolves when it is served

        Non-streaming futures resolve with an httpx.Response; streaming futures
        with an asyncio.Queue of chunks terminated by a None sentinel.
        """
        return await self.scheduler.add_request(request)

    def cancel_request(self, future: asyncio.Future[ForwardResult]) -> None:
        """Drops a request whose client has gone away, queued or in flight."""
        self.scheduler.cancel_request(future)

    # History DB

    async def init_history_db(self):
        """
        Creates the history table and indexes, enabling WAL journaling

        Ensures the DB directory exists and marks the history store as ready
        A database written before cache_n, prompt_ms, predicted_ms or key_name
        existed is migrated in place (the new columns stay NULL on the old rows)
        """
        os.makedirs(os.path.dirname(self._history_db_path), exist_ok=True)
        async with aiosqlite.connect(self._history_db_path) as db:
            await db.execute("PRAGMA journal_mode=WAL")
            await db.execute("""
                CREATE TABLE IF NOT EXISTS history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    model TEXT NOT NULL,
                    request_time REAL NOT NULL,
                    response_time REAL NOT NULL,
                    prompt_n INTEGER NOT NULL,
                    predicted_n INTEGER NOT NULL,
                    cache_n INTEGER NOT NULL DEFAULT 0,
                    prompt_ms REAL,
                    predicted_ms REAL,
                    key_name TEXT
                )
            """)
            cursor = await db.execute("PRAGMA table_info(history)")
            columns = {row[1] for row in await cursor.fetchall()}
            if "cache_n" not in columns:
                await db.execute("ALTER TABLE history ADD COLUMN cache_n INTEGER NOT NULL DEFAULT 0")
            for column in ("prompt_ms", "predicted_ms"):
                if column not in columns:
                    await db.execute(f"ALTER TABLE history ADD COLUMN {column} REAL")
            if "key_name" not in columns:
                await db.execute("ALTER TABLE history ADD COLUMN key_name TEXT")
            await db.execute("CREATE INDEX IF NOT EXISTS idx_history_model ON history(model)")
            await db.execute("CREATE INDEX IF NOT EXISTS idx_history_time ON history(request_time)")
            # The loads table is new (P3.5-2): a pre-existing DB simply does not have it.
            await db.execute("""
                CREATE TABLE IF NOT EXISTS loads (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    model TEXT NOT NULL,
                    engine TEXT NOT NULL,
                    gpus TEXT NOT NULL,
                    "trigger" TEXT NOT NULL,
                    outcome TEXT NOT NULL,
                    error TEXT,
                    evicted TEXT,
                    spawn_s REAL,
                    load_s REAL,
                    total_s REAL,
                    cache_resident_bytes INTEGER NOT NULL DEFAULT 0,
                    cache_total_bytes INTEGER NOT NULL DEFAULT 0,
                    key_name TEXT,
                    wait_s REAL,
                    evict_s REAL
                )
            """)
            cursor = await db.execute("PRAGMA table_info(loads)")
            load_columns = {row[1] for row in await cursor.fetchall()}
            for column, kind in (("key_name", "TEXT"), ("wait_s", "REAL"), ("evict_s", "REAL")):
                if column not in load_columns:
                    await db.execute(f"ALTER TABLE loads ADD COLUMN {column} {kind}")
            await db.execute('CREATE INDEX IF NOT EXISTS idx_loads_model ON loads(model)')
            await db.execute("CREATE INDEX IF NOT EXISTS idx_loads_time ON loads(ts)")
            # P3.5: one row per model whose replicas the scheduler killed (a swap, an unload, a reload).
            await db.execute("""
                CREATE TABLE IF NOT EXISTS unloads (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    model TEXT NOT NULL,
                    engine TEXT NOT NULL,
                    gpus TEXT NOT NULL,
                    "trigger" TEXT NOT NULL,
                    evicted_for TEXT,
                    outcome TEXT NOT NULL,
                    replicas INTEGER NOT NULL,
                    wait_s REAL,
                    kill_s REAL,
                    key_name TEXT
                )
            """)
            await db.execute("CREATE INDEX IF NOT EXISTS idx_unloads_model ON unloads(model)")
            await db.execute("CREATE INDEX IF NOT EXISTS idx_unloads_time ON unloads(ts)")
            # P3's exit check: one row per model whose replicas went (its unloads row's, or a stop's), the
            # sampler's window and the estimate as they were then, so they outlive the process. MiB, per replica.
            await db.execute("""
                CREATE TABLE IF NOT EXISTS footprint (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    model TEXT NOT NULL,
                    "trigger" TEXT NOT NULL,
                    unload_id INTEGER,
                    load_id INTEGER,
                    samples INTEGER NOT NULL,
                    projected_vram_mib REAL,
                    vram_p95_mib REAL,
                    vram_max_mib REAL,
                    host_p95_mib REAL,
                    mapped_p95_mib REAL,
                    correction REAL,
                    projected TEXT,
                    measured TEXT NOT NULL
                )
            """)
            await db.execute("CREATE INDEX IF NOT EXISTS idx_footprint_model ON footprint(model)")
            await db.commit()
        self._history_db_ready = True

    async def _ensure_history_db(self):
        """Initializes the history DB lazily if it is not ready yet."""
        if not self._history_db_ready:
            await self.init_history_db()

    async def record_history(
        self,
        model: str,
        request_time: float,
        response_time: float,
        prompt_n: int,
        predicted_n: int,
        cache_n: int = 0,
        prompt_ms: float | None = None,
        predicted_ms: float | None = None,
        *,
        key_name: str | None = None,
    ):
        """
        Inserts one request-history row, swallowing any storage error

        Args:
            model (str)             : The model id that served the request
            request_time (float)    : Unix timestamp the request was enqueued
            response_time (float)   : Unix timestamp the response completed
            prompt_n (int)          : Number of prompt tokens processed
            predicted_n (int)       : Number of generated tokens
            cache_n (int)           : Number of prompt tokens reused from the cache
            prompt_ms (float | None): The engine's prefill time, None when it reported none
            predicted_ms (float | None): The engine's decode time, None when it reported none
            key_name (str | None)   : The router API key the request came with (P2.8-3), None with no keys file
        """
        try:
            await self._ensure_history_db()
            async with aiosqlite.connect(self._history_db_path) as db:
                await db.execute(
                    "INSERT INTO history (model, request_time, response_time, prompt_n, predicted_n, cache_n, "
                    "prompt_ms, predicted_ms, key_name) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (model, request_time, response_time, prompt_n, predicted_n, cache_n, prompt_ms, predicted_ms,
                     key_name),
                )
                await db.commit()
            self._rates = None
        except Exception as e:
            print(f"[ROUTER] failed to record history: {e}", flush=True)

    def model_cache_bytes(self, model_id: str) -> tuple[int, int]:
        """
        How many bytes of the model's weight files are in the page cache right now

        P3.5-1's resident_bytes over the model's resolved files (the preset's
        model plus shards and mmproj, or the Strata path args); a missing file
        counts 0/0, not an error. The scheduler reads this at decision time,
        before a load's spawn.

        Args:
            model_id (str): The model whose files are measured

        Returns:
            tuple[int, int]: (resident_bytes, total_bytes)
        """
        try:
            resident, total, _missing = resident_bytes(model_files(model_id, self.config))
            return int(resident), int(total)
        except Exception as exc:
            print(f"[ROUTER] could not read page-cache residency for {model_id}: {exc}", flush=True)
            return 0, 0

    async def record_load(self, event: dict[str, Any]) -> None:
        """
        Inserts one loads row, swallowing any storage error

        The scheduler's load callback: one row per load it performs, with its
        trigger, outcome, timings and the page-cache residency read at decision
        time (a failed load carries the worker's reason in error).

        Args:
            event (dict): The load event the scheduler built (_load_event)
        """
        try:
            await self._ensure_history_db()
            async with aiosqlite.connect(self._history_db_path) as db:
                await db.execute(
                    'INSERT INTO loads (ts, model, engine, gpus, "trigger", outcome, error, evicted, '
                    "spawn_s, load_s, total_s, cache_resident_bytes, cache_total_bytes, key_name, wait_s, evict_s) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (event["ts"], event["model"], event["engine"], json.dumps(event["gpus"]),
                     event["trigger"], event["outcome"], event.get("error"),
                     json.dumps(event.get("evicted") or []),
                     event["spawn_s"], event["load_s"], event["total_s"],
                     event["cache_resident_bytes"], event["cache_total_bytes"], event.get("key_name"),
                     event.get("wait_s"), event.get("evict_s")),
                )
                await db.commit()
        except Exception as e:
            print(f"[ROUTER] failed to record load event: {e}", flush=True)

    async def record_unload(self, event: dict[str, Any]) -> None:
        """
        Inserts one unloads row, swallowing any storage error

        The scheduler's unload callback: one row per model whose replicas it
        killed, with the trigger (swap / unload / reload), the model a swap
        evicted it for, the outcome, the lease wait and the kill time.

        Then the model's footprint row (_record_footprint), linked to it.

        Args:
            event (dict): The unload event the scheduler built (_kill_model)
        """
        config, report = self.config, self._footprint_window() # before any await: a reload's config swap follows
        unload_id = None
        try:
            await self._ensure_history_db()
            async with aiosqlite.connect(self._history_db_path) as db:
                cursor = await db.execute(
                    'INSERT INTO unloads (ts, model, engine, gpus, "trigger", evicted_for, outcome, replicas, wait_s, kill_s, '
                    "key_name) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (event["ts"], event["model"], event["engine"], json.dumps(event["gpus"]), event["trigger"],
                     event.get("evicted_for"), event["outcome"], event["replicas"], event.get("wait_s"), event["kill_s"],
                     event.get("key_name")),
                )
                unload_id = cursor.lastrowid
                await db.commit()
        except Exception as e:
            print(f"[ROUTER] failed to record unload event: {e}", flush=True)
        await self._record_footprint([event["model"]], event["trigger"], config, report, unload_id)

    async def _record_footprint(self, models: Iterable[str], trigger: str, config: LoadedConfig,
                                report: dict[str, Any] | None, unload_id: int | None = None) -> None:
        """
        Inserts one footprint row per model whose replicas just went, swallowing any storage error

        The sampler's window (per-replica MiB) and the estimate, as config and
        report had them when the caller read both, before its first await; a
        model with no point in the window writes nothing. load_id is the
        model's latest ok loads row, the residency the window measured.
        """
        models = [m for m in models if report is not None and m in report["models"]]
        if not models:
            return
        try:
            rows = await asyncio.to_thread(self._footprint_rows, config, report, self._engine_reported, models)
            await self._ensure_history_db()
            async with aiosqlite.connect(self._history_db_path) as db:
                for mid in models:
                    row = rows[mid]
                    measured, projected, corr = row["measured"], row["projected"], row["correction"]
                    cursor = await db.execute("SELECT max(id) FROM loads WHERE model = ? AND outcome = 'ok'", (mid,))
                    load_id = (await cursor.fetchone())[0]
                    await db.execute(
                        'INSERT INTO footprint (ts, model, "trigger", unload_id, load_id, samples, projected_vram_mib, '
                        "vram_p95_mib, vram_max_mib, host_p95_mib, mapped_p95_mib, correction, projected, measured) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (time.time(), mid, trigger, unload_id, load_id, measured["samples"],
                         projected.total("vram") if projected is not None else None,
                         measured["vram_per_replica"]["p95"], measured["vram_per_replica"]["max"],
                         measured["host_per_replica"]["p95"], measured["mapped_per_replica"]["p95"],
                         corr["vram"] if corr is not None else None,
                         json.dumps(projected.to_dict()) if projected is not None else None,
                         json.dumps(measured)),
                    )
                await db.commit()
        except Exception as e:
            print(f"[ROUTER] failed to record footprint: {e}", flush=True)

    async def get_loads(
        self,
        model: str = "",
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """
        Returns load-event rows, most recent first

        Args:
            model (str)   : The model to filter by; "" for all models
            limit (int)   : Max rows to return; 0 means no limit

        Returns:
            The list of load rows as dicts (gpus and evicted decoded from JSON)
        """
        rows = await self._event_rows("loads", model, limit)
        for d in rows:
            d["evicted"] = json.loads(d["evicted"]) if d["evicted"] is not None else []
        return rows

    async def get_unloads(self, model: str = "", limit: int = 100) -> list[dict[str, Any]]:
        """
        Returns unload-event rows, most recent first

        Args:
            model (str)   : The model to filter by; "" for all models
            limit (int)   : Max rows to return; 0 means no limit

        Returns:
            The list of unload rows as dicts (gpus decoded from JSON)
        """
        return await self._event_rows("unloads", model, limit)

    async def _event_rows(self, table: str, model: str, limit: int) -> list[dict[str, Any]]:
        """The rows of the loads or unloads table, newest first, gpus decoded."""
        await self._ensure_history_db()
        clauses: list[str] = []
        params: list[Any] = []
        if model:
            clauses.append("model = ?")
            params.append(model)
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        lim = " LIMIT ?" if limit else ""
        if limit:
            params.append(limit)
        async with aiosqlite.connect(self._history_db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                f"SELECT * FROM {table}{where} ORDER BY ts DESC, id DESC{lim}",
                params,
            )
            rows: list[dict[str, Any]] = []
            for row in await cursor.fetchall():
                d = dict(row)
                d["gpus"] = json.loads(d["gpus"])
                rows.append(d)
            return rows

    async def get_history(
        self,
        model: str | None = None,
        limit: int = 500,
        since: float | None = None,
        until: float | None = None,
    ) -> list[HistoryRow]:
        """
        Returns request-history rows, most recent first

        Args:
            model (str | None)  : The model to filter by, or None for all models
            limit (int)         : Max rows to return; 0 means no limit
            since (float | None): Only rows with request_time >= this unix ts, if set
            until (float | None): Only rows with request_time <= this unix ts, if set

        Returns:
            The list of history rows as dicts
        """
        await self._ensure_history_db()
        clauses: list[str] = []
        params: list[Any] = []
        if model:
            clauses.append("model = ?")
            params.append(model)
        if since is not None:
            clauses.append("request_time >= ?")
            params.append(since)
        if until is not None:
            clauses.append("request_time <= ?")
            params.append(until)
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        lim = " LIMIT ?" if limit else ""
        if limit:
            params.append(limit)
        async with aiosqlite.connect(self._history_db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                f"SELECT * FROM history{where} ORDER BY request_time DESC{lim}",
                params,
            )
            rows = await cursor.fetchall()
            # dict(row) is a dynamic sqlite row, so widen to object before the cast.
            return [cast(HistoryRow, cast(object, dict(row))) for row in rows]

    async def reset_history(self):
        """Deletes all rows from the request-history table."""
        await self._ensure_history_db()
        async with aiosqlite.connect(self._history_db_path) as db:
            await db.execute("DELETE FROM history")
            await db.commit()
        self._rates = None

    async def recent_rates(self) -> dict[str, dict[str, Any]]:
        """
        Per model, the decode and prefill rates of its last RATE_WINDOW timed requests

        Token-weighted (the window's tokens over its milliseconds), so a short
        reply cannot swing it. Decode counts every request the engine timed
        that wrote a token; prefill only those that processed RATE_MIN_PREFILL
        prompt tokens past the cache, since a near-total cache hit's rate is
        mostly overhead. The rate one request saw, not a replica's throughput
        across busy slots (engine_stats' tok_s). Kept until a request is
        recorded or the history reset; an unreadable DB gives no rates.

        Returns:
            model -> {decode_tok_s, decode_n, prefill_tok_s, prefill_n}, a rate None with no request to read
        """
        if self._rates is not None and self._rates.keys() >= self.config.models.keys(): # a reload may add a model
            return self._rates
        rates: dict[str, dict[str, Any]] = {}
        try:
            await self._ensure_history_db()
            async with aiosqlite.connect(self._history_db_path) as db:
                for mid in self.config.models:
                    row: dict[str, Any] = {}
                    for kind, n_col, ms_col, floor in (("decode", "predicted_n", "predicted_ms", 1),
                                                       ("prefill", "prompt_n", "prompt_ms", RATE_MIN_PREFILL)):
                        cursor = await db.execute(
                            f"SELECT COUNT(*), SUM({n_col}), SUM({ms_col}) FROM (SELECT {n_col}, {ms_col} FROM history "
                            f"WHERE model = ? AND {ms_col} > 0 AND {n_col} >= ? ORDER BY id DESC LIMIT ?)",
                            (mid, floor, RATE_WINDOW))
                        count, tokens, ms = await cursor.fetchone() or (0, None, None)
                        row[f"{kind}_tok_s"] = round(1000.0 * tokens / ms, 1) if count and ms else None
                        row[f"{kind}_n"] = count
                    rates[mid] = row
        except Exception as e:
            print(f"[ROUTER] could not read the recent rates: {e}", flush=True)
            return {}
        self._rates = rates
        return rates

    # Metadata

    async def _log_vulkan_devices(self, only: Iterable[str] | None = None):
        """
        Logs the Vulkan devices each mapped engine sees and where its map sends each GPU

        Best effort: a binary without --list-devices, or one that hangs, only
        costs the log line. Runs only for an engine with vulkan_devices, since
        that is when a wrong index silently moves a model onto another device.
        It runs with the engine's env, so it shows what the replicas see; a
        reload passes only the engines it changed.
        """
        for name, engine in self.config.engines.items():
            if only is not None and name not in only:
                continue
            if not isinstance(engine, LlamaCppEngine) or engine.vulkan_devices is None:
                continue
            exe = engine.binary
            names: dict[int, str] = {}
            try:
                env = {**os.environ, **engine.env} # what the replicas see (env cannot carry the Vulkan mask here)
                env.pop("GGML_VK_VISIBLE_DEVICES", None) # list every device, not a masked view
                proc = await asyncio.create_subprocess_exec(
                    exe, "--list-devices",
                    stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT, env=env,
                )
                out, _ = await asyncio.wait_for(proc.communicate(), timeout=15.0)
                for line in out.decode(errors="replace").splitlines():
                    m = re.match(r"\s*Vulkan(\d+):\s*(.*)", line)
                    if m:
                        names[int(m.group(1))] = m.group(2).strip()
            except (OSError, asyncio.TimeoutError) as exc:
                print(f"[ROUTER] could not list Vulkan devices with {exe!r}: {exc}", flush=True)
            for vk, label in sorted(names.items()):
                print(f"[ROUTER] engine {name}: Vulkan{vk}: {label}", flush=True)
            for gpu, vk in enumerate(engine.vulkan_devices):
                print(f"[ROUTER] engine {name}: GPU {gpu} -> Vulkan{vk} ({names.get(vk, 'not listed')})", flush=True)

    async def models_report(self) -> dict[str, Any]:
        """
        Builds the /v1/models listing from config and the weights' GGUF headers

        One path for every model, loaded or not: no process is proxied. The
        headers are read once per file version, off the event loop.

        Returns:
            An OpenAI-style {"object": "list", "data": [...]} dict
        """
        files = await asyncio.to_thread(lambda: {mid: self._meta.read(m) for mid, m in self.config.models.items()})
        return build_models_report(self.config.models, files, int(self.started_at))

    async def model_props(self, model_id: str) -> dict[str, Any]:
        """
        llama.cpp's GET /props for one configured model, from its files like models_report

        Args:
            model_id (str): A configured model id

        Returns:
            The props object; no replica is asked, so nothing loads
        """
        cfg = self.config.models[model_id]
        files = await asyncio.to_thread(self._meta.read, cfg)
        return props_report(cfg, files, model_id in self.scheduler.state.loaded_models())

    # Live stats, /status and /metrics (P2.8-1)

    def ready_replicas(self) -> list[ReplicaRef]:
        """
        The replicas whose model is loaded and serving, the only ones whose stats are read

        A replica still loading, or one whose model is being evicted, is left
        out: reading those could race the load or the kill, and a ready
        replica is asked nothing that could make it load.
        """
        evicting = self.scheduler.state.evicting
        return [ReplicaRef(port, r.model, r.engine) for port, r in sorted(self.scheduler.state.replicas.items())
                if r.ready and r.alive and r.model not in evicting]

    async def replica_stats(self) -> list[dict[str, Any]]:
        """Each ready replica's live stats (engine_stats.StatsReader), with the router's own in-flight count."""
        reads = await self.stats.read(self.ready_replicas())
        replicas = self.scheduler.state.replicas
        for read in reads:
            r = replicas.get(read["port"])
            read["inflight"] = r.inflight if r is not None else 0
            read["gpus"] = list(r.gpus) if r is not None else []
        return reads

    def _footprint_window(self) -> dict[str, Any] | None:
        """The sampler's report(), None while main.py has attached no sampler."""
        return self.footprint_sampler.report() if self.footprint_sampler is not None else None

    def footprint_sample(self, model: str, point: dict) -> None:
        """The sampler's on_sample hook (its thread): fold one measured point
        into the model's correction. ``projected`` is one replica's estimate
        (with the engine-reported expert cache joined in); the point's bytes
        are the sum over its ``replicas`` ready replicas, so the correction
        compares per replica. Never raises: a sample that cannot be
        estimated is dropped."""
        config = self.config # one config for the check and the estimate, whatever a reload does meanwhile
        if model not in config.models:
            return
        epoch = self._correction.epoch(model)  # before the estimate: a forget landing in it voids the update
        try:
            est = self._join_reported(estimate(model, config, read=self._gguf.read),
                                      self._engine_reported.get(model, []))
            total = est.total("vram")
        except Exception:
            return
        replicas = point.get("replicas", 1) or 1
        self._correction.update(model, point["vram_bytes"] / MiB / replicas, total, epoch=epoch)

    def _join_reported(self, est: Estimate, reported: list[dict]) -> Estimate:
        """The engine-reported expert cache (P3-5) joins the projection: a
        Strata estimate whose "experts" VRAM term the engine sizes (mib
        None) takes the mean of the model's ready replicas'
        ``expert_cache_mib``. Only a term whose mib is None is filled; with
        no report (or no usable number) the estimate is unchanged."""
        mibs = [r["expert_cache_mib"] for r in reported if r.get("expert_cache_mib") is not None]
        if not mibs:
            return est
        mean = sum(mibs) / len(mibs)
        terms = [dataclasses.replace(t, mib=mean)
                 if t.name == "experts" and t.tier == "vram" and t.mib is None else t
                 for t in est.terms]
        return dataclasses.replace(est, terms=tuple(terms))

    async def refresh_engine_reported(self) -> dict[str, list[dict]]:
        """The Strata replicas' own numbers, per model: the latest read of
        each ready Strata replica's expert cache and VRAM, stored so the
        sampler's hook, /status and /metrics join the projection without
        reading a replica. A model with no ready replica (or no Strata model
        at all) is absent; with no Strata model the stored dict is returned
        as is."""
        if not any(engine_type(cfg) == STRATA for cfg in self.config.models.values()):
            return self._engine_reported
        reads = await self.stats.read([r for r in self.ready_replicas() if r.engine == STRATA])
        reported: dict[str, list[dict]] = {}
        for read in reads:
            if read["ok"]:
                reported.setdefault(read["model"], []).append(
                    {"port": read["port"], **dataclasses.asdict(strata_reported(read["stats"]))})
        self._engine_reported = reported
        return reported

    def _footprint_forget(self, models) -> None:
        """The scheduler's on_swap hook (the config swap, under the lease):
        the models' spawn shape changed, so their measured points, correction
        and engine-reported numbers describe a process that no longer runs."""
        if self.footprint_sampler is not None:
            self.footprint_sampler.forget(models)
        self._correction.forget(models)
        for model in models:
            self._engine_reported.pop(model, None)

    def _footprint_rows(self, config: LoadedConfig,
                        report: dict[str, Any] | None,
                        engine_reported: dict[str, list[dict]],
                        only: Iterable[str] | None = None) -> dict[str, dict[str, Any]]:
        """Every model of *config* as a footprint row without engine_reported
        (the estimate, the sampler *report*'s window, the correction), as plain
        data. Sync: the estimates read GGUF headers, so the callers run it
        through asyncio.to_thread, and pass the config they read before that
        await, so a reload meanwhile cannot leave the rows and the caller's
        model list disagreeing. Nothing config-derived is stored: estimate()
        runs per read (only the GGUF headers are cached, by file version).
        *engine_reported* is the stored per-model engine numbers (fix 2): a
        Strata model's estimate is joined with them before it is served, so
        the projection the callers take from the rows already carries the
        engine-sized expert cache. *only* names the models to row instead
        (one config lacks, as a rollback's, gets projected None and the error)."""
        rows: dict[str, dict[str, Any]] = {}
        for mid in (config.models if only is None else only):
            projected, projected_error = None, None
            try:
                projected = self._join_reported(estimate(mid, config, read=self._gguf.read),
                                                engine_reported.get(mid, []))
            except Exception as exc:
                projected_error = f"{type(exc).__name__}: {exc}"
            measured = None
            if report is not None and mid in report["models"]:
                row = report["models"][mid]
                measured = {"samples": row["samples"], "replicas": row["replicas"],
                            "vram": {k: (v / MiB if v is not None else None) for k, v in row["vram_bytes"].items()},
                            "vram_per_replica": {k: (v / MiB if v is not None else None)
                                                 for k, v in row["vram_per_replica_bytes"].items()},
                            "host_per_replica": {k: (v / MiB if v is not None else None)
                                                 for k, v in row["anon_per_replica_bytes"].items()},
                            "mapped_per_replica": {k: (v / MiB if v is not None else None)
                                                   for k, v in row["mapped_per_replica_bytes"].items()},
                            "host": {k: (v / MiB if v is not None else None) for k, v in row["anon_bytes"].items()},
                            "mapped": {k: (v / MiB if v is not None else None) for k, v in row["mapped_bytes"].items()}}
            rows[mid] = {"projected": projected, "projected_error": projected_error,
                         "measured": measured, "correction": self._correction.get(mid)}
        return rows

    async def footprint_report(self) -> dict[str, Any]:
        """GET /router/footprint: every configured model's projected estimate,
        its measured window and its correction, plus the unattributed VRAM and
        the cards' used/total. engine_reported is the Strata replicas' own
        numbers (a read that failed is left out; None when there is none)."""
        config = self.config
        report = self._footprint_window()
        engine_reported = await self.refresh_engine_reported()
        rows = await asyncio.to_thread(self._footprint_rows, config, report, engine_reported)
        models: dict[str, Any] = {}
        for mid, cfg in config.models.items():
            row = rows[mid]
            models[mid] = {"engine": engine_type(cfg),
                           "projected": row["projected"].to_dict() if row["projected"] is not None else None,
                           "projected_error": row["projected_error"],
                           "measured": row["measured"],
                           "correction": row["correction"],
                           "engine_reported": engine_reported.get(mid) or None}
        return {"window_s": footprint_sampler.WINDOW_S, "models": models, **_footprint_cards(report)}

    async def status_report(self, stats: bool = True) -> dict[str, Any]:
        """
        GET /status: the router-wide view, one place

        Per GPU status; per configured model its state (ready, loading,
        unloaded), engine, GPUs, ports, in-flight, slots, queued and leases
        (model_snapshot's fields for resident or leased models), protected
        while a swap may not evict it and waiting_for while its own load waits
        on protected models (P2.9, both absent otherwise), and the
        rolling rates of its last requests (recent_rates, None while the
        history cannot be read); the request
        queue's depth and the lease queue; each ready replica's live stats.
        The footprint block's measured_vram_p95_mib is per replica, like
        projected_vram_mib and the correction. The top-level footprint is the
        per-card unattributed and device MiB, /router/footprint's shape; like
        the model blocks it reads the sampler's window only, so it is there
        with stats=False too.
        Read-only: nothing here waits for a lock, grants a lease or loads.
        stats=False (GET /status?stats=0, what /chat polls) leaves the replicas
        out, so a view of the models' states asks no replica anything.
        """
        snapshot = self.model_snapshot()
        queued = self.scheduler.queued_by_model()
        waiting = self.scheduler.waiting_on_protection()
        rates = await self.recent_rates()
        config = self.config
        window = self._footprint_window()
        fp_rows = await asyncio.to_thread(self._footprint_rows, config, window, self._engine_reported)
        models: dict[str, Any] = {}
        for mid, cfg in config.models.items():
            snap = snapshot["models"].get(mid, {})
            fp = fp_rows[mid]
            models[mid] = {
                "state": self.scheduler.model_state(mid),
                "engine": engine_type(cfg),
                "gpus": list(self.placement.model_gpus.get(mid, ())),
                "ports": self.model_ports(mid),
                "inflight": snap.get("inflight", 0),
                "slots": snap.get("slots", self.scheduler.model_slots(mid)),
                "queued": queued.get(mid, 0),
                "idle_s": snap.get("idle_s"),
                "leases": snap.get("leases", []),
                # P2.9: what protects it from a swap, and the protected models its own load waits on
                **({"protected": snap["protected"]} if "protected" in snap else {}),
                **({"waiting_for": waiting[mid]} if mid in waiting else {}),
                "recent": rates.get(mid),
                # measured_vram_p95_mib is per replica, like projected_vram_mib
                # and the correction (the window's per-replica VRAM)
                "footprint": {"projected_vram_mib": fp["projected"].total("vram") if fp["projected"] is not None else None,
                              "measured_vram_p95_mib": _per_replica(fp["measured"], "vram")["p95"] if fp["measured"] is not None else None,
                              "correction": fp["correction"]["vram"] if fp["correction"] is not None else None},
            }
        return {
            "status": self.overall_status().value,
            "lifecycle": self.status.value,
            "gpu_released": self.gpu_released,
            "gpu_status": {str(g): s for g, s in self.gpu_statuses().items()},
            "num_gpus": self.num_gpus,
            "queue": {"depth": sum(queued.values())},
            "models": models,
            "lease_queue": snapshot["lease_queue"],
            # the cards, as /router/footprint's top level has them: the sampler's window only, no replica asked
            "footprint": _footprint_cards(window),
            "replicas": await self.replica_stats() if stats else None,
            "time": round(time.time(), 3),
        }

    async def history_totals(self) -> list[dict[str, Any]]:
        """Per model: requests and token sums over the whole request history."""
        await self._ensure_history_db()
        async with aiosqlite.connect(self._history_db_path) as db:
            cursor = await db.execute(
                "SELECT model, COUNT(*), COALESCE(SUM(prompt_n), 0), COALESCE(SUM(cache_n), 0), "
                "COALESCE(SUM(predicted_n), 0) FROM history GROUP BY model ORDER BY model")
            return [{"model": m, "requests": n, "prompt_n": p, "cache_n": c, "predicted_n": d}
                    for m, n, p, c, d in await cursor.fetchall()]

    async def load_totals(self) -> list[dict[str, Any]]:
        """Per model, outcome and trigger: loads, the ones that evicted something (swaps), their total seconds."""
        await self._ensure_history_db()
        async with aiosqlite.connect(self._history_db_path) as db:
            cursor = await db.execute(
                'SELECT model, outcome, "trigger", COUNT(*), '
                "SUM(CASE WHEN evicted IS NOT NULL AND evicted != '[]' THEN 1 ELSE 0 END), "
                "COALESCE(SUM(total_s), 0), SUM(CASE WHEN total_s IS NOT NULL THEN 1 ELSE 0 END), "
                "COALESCE(SUM(wait_s), 0), COALESCE(SUM(evict_s), 0) "
                'FROM loads GROUP BY model, outcome, "trigger" ORDER BY model, outcome, "trigger"')
            return [{"model": m, "outcome": o, "trigger": t, "loads": n, "swaps": s, "total_s": ts, "timed": tn,
                     "wait_s": ws, "evict_s": es}
                    for m, o, t, n, s, ts, tn, ws, es in await cursor.fetchall()]

    async def unload_totals(self) -> list[dict[str, Any]]:
        """Per model, trigger and outcome: the unloads table's rows and their kill seconds."""
        await self._ensure_history_db()
        async with aiosqlite.connect(self._history_db_path) as db:
            cursor = await db.execute(
                'SELECT model, "trigger", outcome, COUNT(*), COALESCE(SUM(kill_s), 0) '
                'FROM unloads GROUP BY model, "trigger", outcome ORDER BY model, "trigger", outcome')
            return [{"model": m, "trigger": t, "outcome": o, "unloads": n, "kill_s": ks}
                    for m, t, o, n, ks in await cursor.fetchall()]

    async def metrics_text(self) -> str:
        """
        GET /metrics: the router's own metrics, then its replicas' engine metrics relabelled with model and port

        The router's (llama_router_*): queue depth, per-GPU status, per-model
        residency, in-flight and queued requests and ready replicas, leases by
        state and the lease queue, loads and swaps and their seconds (total,
        lease wait, evictions) from the loads table, unloads and their kill
        seconds from the unloads table, requests and tokens from the history
        (all counters; /router/reset_history resets the history's). Then each ready replica's own
        families (llama.cpp's llamacpp:*, Strata's vllm:* and strata:*). The
        per-model in-flight counts are model_snapshot()'s, the ones /status and
        /router serve. A history DB that cannot be read leaves only its
        families out (logged once, until it reads again).
        """
        def fam(name: str, kind: str, help_: str) -> Family:
            return families.setdefault(name, Family(name, kind, help_))

        def add(name: str, kind: str, help_: str, value: float, **labels: Any) -> None:
            fam(name, kind, help_).samples.append((name, {k: str(v) for k, v in labels.items()}, float(value)))

        families: dict[str, Family] = {}
        queued = self.scheduler.queued_by_model()
        add("llama_router_queue_depth", "gauge", "Requests waiting in the router's queue.", sum(queued.values()))
        for g, s in self.gpu_statuses().items():
            for state in ("idle", "serving", "swapping"):
                add("llama_router_gpu_status", "gauge", "1 for the GPU's current status.", int(s == state),
                    gpu=g, status=state)
        ready = self.ready_replicas()
        loaded = self.scheduler.state.ready_models()
        snapshot = self.model_snapshot()
        for mid in self.config.models:
            add("llama_router_model_resident", "gauge", "1 while the model has a ready replica.", int(mid in loaded),
                model=mid)
            add("llama_router_model_inflight", "gauge", "Requests being forwarded to the model's replicas.",
                snapshot["models"].get(mid, {}).get("inflight", 0), model=mid)
            add("llama_router_model_queued", "gauge", "Requests in the router's queue for the model.",
                queued.get(mid, 0), model=mid)
            add("llama_router_model_replicas", "gauge", "The model's ready replicas.",
                sum(1 for r in ready if r.model == mid), model=mid)
            add("llama_router_model_protected", "gauge", "1 while a swap may not evict the model (P2.9).",
                int("protected" in snapshot["models"].get(mid, {})), model=mid)
        for mid, seconds in sorted(self.scheduler.held_idle_seconds().items()):
            add("llama_router_protection_held_idle_seconds_total", "counter",
                "Seconds a protection of the model held a load back while the model had nothing in flight.",
                round(seconds, 3), model=mid)
        now_leases = self.lease_listing()
        for state in ("queued", "granted", "expired", "revoked", "released"):
            add("llama_router_leases", "gauge", "Model leases the router remembers, by state.",
                sum(1 for l in now_leases if l["state"] == state), state=state)
        add("llama_router_lease_queue_depth", "gauge", "Leases waiting to be granted.",
            len(snapshot["lease_queue"]))
        for mid, fp in (await asyncio.to_thread(self._footprint_rows, self.config, self._footprint_window(),
                                                self._engine_reported)).items():
            if fp["projected"] is not None:
                for tier in ("vram", "host", "mapped"):
                    add("llama_router_footprint_projected_mib", "gauge",
                        "The estimate's projected footprint of the model, in MiB, per tier.",
                        fp["projected"].total(tier), model=mid, tier=tier)
            if fp["measured"] is not None:
                for tier in ("vram", "host", "mapped"):
                    for stat in ("last", "p95", "max"):
                        add("llama_router_footprint_measured_mib", "gauge",
                            "The sampler's measured footprint of the model, in MiB, per tier and stat, "
                            "per replica, like the projection.",
                            _per_replica(fp["measured"], tier)[stat], model=mid, tier=tier, stat=stat)
            if fp["correction"] is not None:
                add("llama_router_footprint_correction", "gauge",
                    "The EMA of the model's measured/projected VRAM ratio.",
                    fp["correction"]["vram"], model=mid)
        try:
            load_rows, history_rows = await self.load_totals(), await self.history_totals()
            unload_rows = await self.unload_totals()
            self._metrics_db_error = None
        except Exception as exc: # a locked, corrupt or missing DB: the gauges and the engines' families still answer
            load_rows, history_rows, unload_rows = [], [], []
            if self._metrics_db_error != str(exc):
                print(f"[ROUTER] /metrics: the history DB cannot be read ({exc}); its counters are left out", flush=True)
            self._metrics_db_error = str(exc)
        for row in load_rows:
            labels = {"model": row["model"], "outcome": row["outcome"], "trigger": row["trigger"]}
            add("llama_router_loads_total", "counter", "Loads the scheduler performed (the loads table).",
                row["loads"], **labels)
            add("llama_router_swaps_total", "counter", "Loads that evicted another model first.", row["swaps"], **labels)
            add("llama_router_load_seconds_total", "counter", "Seconds those loads took, decision to ready.",
                row["total_s"], **labels)
            add("llama_router_load_wait_seconds_total", "counter",
                "Of those, seconds waiting for the GPUs' exclusive lease (not the load's own cost).",
                row["wait_s"], **labels)
            add("llama_router_load_evict_seconds_total", "counter", "Of those, seconds killing the evicted models.",
                row["evict_s"], **labels)
        for row in unload_rows:
            labels = {"model": row["model"], "trigger": row["trigger"], "outcome": row["outcome"]}
            add("llama_router_unloads_total", "counter",
                "Models whose replicas the scheduler killed: swap, unload, reload (the unloads table).",
                row["unloads"], **labels)
            add("llama_router_unload_seconds_total", "counter",
                "Seconds those kills took, first SIGTERM to the last exit.", row["kill_s"], **labels)
        for row in history_rows:
            m = {"model": row["model"]}
            add("llama_router_requests_total", "counter", "Requests served that reported tokens (the history).",
                row["requests"], **m)
            add("llama_router_prompt_tokens_total", "counter", "Prompt tokens the engines processed (net of cache).",
                row["prompt_n"], **m)
            add("llama_router_cached_tokens_total", "counter", "Prompt tokens reused from the engines' caches.",
                row["cache_n"], **m)
            add("llama_router_predicted_tokens_total", "counter", "Tokens the engines generated.",
                row["predicted_n"], **m)
        engine = await self.stats.prometheus(ready)
        return render_prometheus([*families.values(), *engine.values()])
