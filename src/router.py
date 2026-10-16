"""
LLMRouter: the typed config, the request history, the /v1/models report, and
the scheduler behind them

The scheduling and process supervision live in scheduler.Scheduler (one owner
task over one SchedulerState, see that module); this class owns everything
around it: loading router.toml and the model files once at startup, the
SQLite request history, the Vulkan device log, and the /v1/models report
(built from config and the weights' headers, no process asked). api.py and
main.py talk to the router only through the methods here.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
from typing import Any, TypedDict, cast

import aiosqlite
import httpx

from api_addon import build_models_report
from config import LlamaCppEngine, LoadedConfig, load_config
from model_meta import MetaCache
from pagecache import model_files, resident_bytes
from procs import Spawner, asyncio_spawner
from replicas import Placement, detect_num_gpus
from scheduler import Envelope, ForwardResult, Scheduler, Status, StreamQueue

__all__ = ["LLMRouter", "Status", "Envelope", "HistoryRow", "ForwardResult", "StreamQueue"]

HISTORY_DB_PATH = os.environ.get("HISTORY_DB_PATH", "/webui/monitor/history.db")


class HistoryRow(TypedDict):
    """One row of request history as stored in the SQLite history table."""
    id: int
    model: str
    request_time: float
    response_time: float
    prompt_n: int
    predicted_n: int
    cache_n: int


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
    """

    def __init__(self, router_config_path: str, models_dir: str | None = None, *,
                 spawner: Spawner = asyncio_spawner, transport: httpx.AsyncBaseTransport | None = None):
        # One validated, frozen view of router.toml + models/*.toml; a bad or
        # unknown key raises config.ConfigError here, at startup.
        self.config: LoadedConfig = load_config(router_config_path, models_dir)
        settings = self.config.router
        self.MAX_MODELS_PER_GPU = settings.MAX_MODELS_PER_GPU
        self.EVICTION_POLICY = settings.EVICTION_POLICY
        self.STRICT_OPENAI_MODELS = settings.STRICT_OPENAI_MODELS
        # Each model's [openai] table (reasoning_effort, pricing, ...) as the dicts the report builders take.
        self.models_config: dict[str, Any] = self.config.models_dict()
        print(f"[ROUTER] loaded {router_config_path} and {len(self.config.models)} model(s) from "
              f"{self.config.models_dir}: {list(self.config.models)}", flush=True)

        # Each model is pinned to a set of GPU ids, so residency and eviction are per GPU;
        # each engine's Vulkan map is validated here, at startup.
        self.placement = Placement.from_config(self.config, detect_num_gpus(self.config))
        self.scheduler = Scheduler(self.config, self.placement,
                                   spawner=spawner, transport=transport,
                                   record_history=self.record_history,
                                   record_load=self.record_load,
                                   model_cache_bytes=self.model_cache_bytes)
        self.started_at: float = time.time() # one timestamp behind /v1/models "created" and /api/tags "modified_at"
        self._history_db_path = HISTORY_DB_PATH
        self._history_db_ready = False
        self._meta = MetaCache()

    # Views the API reads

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
        """Hard-resets the router: kills every instance and clears the state."""
        await self.scheduler.stop()
        print("[STOP SUCCESS] Router stopped successfully", flush=True)

    async def restart(self):
        """Restarts the router by stopping and starting again."""
        await self.stop()
        await self.start()

    # Load / unload / requests (delegated)

    async def load_model(self, model_id: str) -> bool:
        """
        Makes model_id resident, evicting per-GPU overflow and spawning replicas

        Raises:
            ValueError: If model_id is not a configured model
            RuntimeError: If no replica could be started for the model
        """
        return await self.scheduler.load_model(model_id)

    async def unload_model(self, model_id: str) -> None:
        """Unloads a model by killing all of its replica processes."""
        await self.scheduler.unload_model(model_id)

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
        A database written before cache_n existed is migrated in place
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
                    cache_n INTEGER NOT NULL DEFAULT 0
                )
            """)
            cursor = await db.execute("PRAGMA table_info(history)")
            columns = {row[1] for row in await cursor.fetchall()}
            if "cache_n" not in columns:
                await db.execute("ALTER TABLE history ADD COLUMN cache_n INTEGER NOT NULL DEFAULT 0")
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
                    cache_total_bytes INTEGER NOT NULL DEFAULT 0
                )
            """)
            await db.execute('CREATE INDEX IF NOT EXISTS idx_loads_model ON loads(model)')
            await db.execute("CREATE INDEX IF NOT EXISTS idx_loads_time ON loads(ts)")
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
        """
        try:
            await self._ensure_history_db()
            async with aiosqlite.connect(self._history_db_path) as db:
                await db.execute(
                    "INSERT INTO history (model, request_time, response_time, prompt_n, predicted_n, cache_n) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (model, request_time, response_time, prompt_n, predicted_n, cache_n),
                )
                await db.commit()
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
                    "spawn_s, load_s, total_s, cache_resident_bytes, cache_total_bytes) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (event["ts"], event["model"], event["engine"], json.dumps(event["gpus"]),
                     event["trigger"], event["outcome"], event.get("error"),
                     json.dumps(event.get("evicted") or []),
                     event["spawn_s"], event["load_s"], event["total_s"],
                     event["cache_resident_bytes"], event["cache_total_bytes"]),
                )
                await db.commit()
        except Exception as e:
            print(f"[ROUTER] failed to record load event: {e}", flush=True)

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
                f"SELECT * FROM loads{where} ORDER BY ts DESC, id DESC{lim}",
                params,
            )
            rows: list[dict[str, Any]] = []
            for row in await cursor.fetchall():
                d = dict(row)
                d["gpus"] = json.loads(d["gpus"])
                d["evicted"] = json.loads(d["evicted"]) if d["evicted"] is not None else []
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

    # Metadata

    async def _log_vulkan_devices(self):
        """
        Logs the Vulkan devices each mapped engine sees and where its map sends each GPU

        Best effort: a binary without --list-devices, or one that hangs, only
        costs the log line. Runs only for an engine with vulkan_devices, since
        that is when a wrong index silently moves a model onto another device.
        """
        for name, engine in self.config.engines.items():
            if not isinstance(engine, LlamaCppEngine) or engine.vulkan_devices is None:
                continue
            exe = engine.binary
            names: dict[int, str] = {}
            try:
                env = dict(os.environ)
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

    def model_context_windows(self) -> dict[str, int]:
        """
        Returns the effective per-request context window for each configured model

        The preset's kv-unified-per-slot when set, else llama.cpp's even split
        of the total KV context "-c" across the "--parallel" slots, read from
        the engine defaults merged under the model's [args]; models with neither
        are omitted. The [openai] context_length is the report's, not this.

        Returns:
            A dict mapping model id to its effective per-slot context in tokens
        """
        return {
            mid: m.facts.context_window
            for mid, m in self.config.models.items()
            if m.facts.context_window is not None
        }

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
