"""
The loads table: one row per load the scheduler performs, recorded through a callback

The in-process harness (core.inproc) runs the real LLMRouter, so the rows are the
ones GET /router/loads serves: it loads, swaps, crashes, fails and cancels a load
and checks the table holds one row per load with the right trigger and outcome.

A load is a load that did something (evicted or spawned): load_model on a model
that is already resident returns early with no spawn and no timings, so it
records nothing. The tests that need several rows alternate A and B on GPU 0.

The router-facing read is `LLMRouter.get_loads(model, limit)` (async, newest
first, model "" for all), the counterpart of get_history.

Beside each load, the scheduler records the kills (the unloads table: a
swap's eviction, an explicit unload, a reload's swap-out), and a load row
splits its lease wait (wait_s) and its evictions (evict_s) out of total_s, so
a cost table can take the queue out: the tests after the load ones.

The history table beside it gains the engine's own prefill and decode times
(`prompt_ms`, `predicted_ms` from the reply's timings), which `recent_rates`
turns into /status's rolling per-model rates: the tests at the bottom.
"""

from __future__ import annotations

import ast
import asyncio
import json
import shutil
import sqlite3
import tempfile
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

from core.inproc import FakeWorld, snapshot, write_inproc_configs, write_inproc_model
from router import LLMRouter

pytestmark = pytest.mark.stateful

SRC = Path(__file__).resolve().parents[2] / "src"

# A and B share GPU 0 (MAX_MODELS_PER_GPU 1), so loading one evicts the other; C has GPU 1.
MODELS: dict[str, dict[str, Any]] = {
    "A": {"instances": 1, "gpus": [0]},
    "B": {"instances": 1, "gpus": [0]},
    "C": {"instances": 1, "gpus": [1]},
}
COLUMNS = {
    "ts", "model", "engine", "gpus", "trigger", "outcome",
    "error", "evicted", "spawn_s", "load_s", "total_s", "wait_s", "evict_s",
    "cache_resident_bytes", "cache_total_bytes",
}
UNLOAD_COLUMNS = {
    "ts", "model", "engine", "gpus", "trigger", "evicted_for", "outcome", "replicas", "wait_s", "kill_s", "key_name",
}
QUIET_TIMEOUT = 10.0


class InprocRouter:
    """One in-process LLMRouter over a fresh fake world, its history DB in a temp dir"""

    def __init__(self, models: dict[str, dict[str, Any]] = MODELS,
                 model_paths: dict[str, Path] | None = None,
                 settings: dict[str, Any] | None = None) -> None:
        self.work_dir = Path(tempfile.mkdtemp(prefix="inproc-loads-"))
        self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)
        self.world = FakeWorld()
        # Point a model's preset at a real file, so its page-cache numbers are not 0/0.
        models = {mid: ({**entry, "args": {**entry.get("args", {}), "model": str(model_paths[mid])}}
                        if mid in (model_paths or {}) else entry)
                  for mid, entry in models.items()}
        router_path, models_dir = write_inproc_configs(self.work_dir, models, settings)
        self.router = LLMRouter(str(router_path), str(models_dir),
                                spawner=self.world.spawn, transport=self.world.transport)
        self.router._history_db_path = str(self.work_dir / "history.db")
        self.models = models
        self.run(self.router.start())

    def run(self, coro: Any) -> Any:
        return self.loop.run_until_complete(coro)

    def settle(self, seconds: float = 0.02) -> None:
        self.run(asyncio.sleep(seconds))

    def send(self, model: str) -> asyncio.Future:
        body = {"model": model, "messages": [{"role": "user", "content": "ping"}], "max_tokens": 8}
        return self.run(self.router.add_request({
            "path": "/v1/chat/completions", "method": "POST", "body": json.dumps(body),
            "headers": {"content-type": "application/json"}, "is_streaming": False, "model": model,
        }))

    def load(self, model: str) -> None:
        assert self.run(self.router.load_model(model)) is True

    def wait_quiet(self, *ops: asyncio.Future, timeout: float = QUIET_TIMEOUT) -> None:
        """Waits until ops are done and nothing is queued, forwarding or holding a GPU exclusively"""
        async def go() -> bool:
            deadline = self.loop.time() + timeout
            while self.loop.time() < deadline:
                snap = snapshot(self.router)
                if (all(op.done() for op in ops) and snap.queued == 0 and snap.forwarding == 0
                        and not any(g.writer for g in snap.gpus.values())):
                    return True
                await asyncio.sleep(0.005)
            return False
        assert self.run(go()), "router never went quiet"

    def loads(self, model: str = "", limit: int = 100) -> list[dict[str, Any]]:
        return self.run(self.router.get_loads(model, limit))

    def unloads(self, model: str = "", limit: int = 100) -> list[dict[str, Any]]:
        return self.run(self.router.get_unloads(model, limit))

    def close(self) -> None:
        try:
            self.run(self.router.stop())
        finally:
            pending = [t for t in asyncio.all_tasks(self.loop) if not t.done()]
            for task in pending:
                task.cancel()
            if pending:
                self.run(asyncio.gather(*pending, return_exceptions=True))
            self.loop.close()
            shutil.rmtree(self.work_dir, ignore_errors=True)


@pytest.fixture
def ctx() -> InprocRouter:
    router = InprocRouter()
    try:
        yield router
    finally:
        router.close()


def test_request_triggered_load_records_one_ok_row(ctx: InprocRouter) -> None:
    fut = ctx.send("A")
    ctx.wait_quiet(fut)
    assert fut.result().status_code == 200
    rows = ctx.loads()
    assert len(rows) == 1
    row = rows[0]
    assert COLUMNS <= set(row)
    assert (row["model"], row["trigger"], row["outcome"]) == ("A", "request", "ok")
    assert row["engine"] == "llama.cpp"
    assert row["gpus"] == [0]
    assert row["evicted"] == []
    assert row["error"] is None


def test_explicit_load_records_trigger_explicit(ctx: InprocRouter) -> None:
    ctx.load("A")
    rows = ctx.loads()
    assert len(rows) == 1
    assert (rows[0]["model"], rows[0]["trigger"], rows[0]["outcome"]) == ("A", "explicit", "ok")


def test_llama_cpp_row_timings(ctx: InprocRouter) -> None:
    """spawn_s, load_s and the lease wait are measured for llama.cpp and fit inside total_s; nothing evicted, no evict_s"""
    ctx.load("A")
    row = ctx.loads()[0]
    assert isinstance(row["ts"], (int, float))
    for key in ("spawn_s", "load_s", "total_s", "wait_s"):
        assert isinstance(row[key], (int, float)) and row[key] >= 0, key
    assert row["evict_s"] is None
    assert row["wait_s"] + row["spawn_s"] + row["load_s"] <= row["total_s"] + 1e-6


def test_an_already_resident_load_records_nothing(ctx: InprocRouter) -> None:
    ctx.load("A")
    ctx.load("A")
    fut = ctx.send("A")
    ctx.wait_quiet(fut)
    assert len(ctx.loads()) == 1


def test_swap_records_the_evicted_model(ctx: InprocRouter) -> None:
    ctx.load("A")
    ctx.load("B")
    rows = ctx.loads()
    assert [r["model"] for r in rows] == ["B", "A"]
    assert rows[0]["evicted"] == ["A"]
    assert rows[1]["evicted"] == []


def test_a_load_on_another_gpu_evicts_nothing(ctx: InprocRouter) -> None:
    ctx.load("A")
    ctx.load("C")
    row = ctx.loads(model="C")[0]
    assert row["gpus"] == [1]
    assert row["evicted"] == []


def test_reload_after_crash_records_its_trigger(ctx: InprocRouter) -> None:
    fut = ctx.send("A")
    ctx.wait_quiet(fut)
    ctx.world.by_port[ctx.router.model_ports("A")[0]].crash()
    ctx.settle()
    fut = ctx.send("A")
    ctx.wait_quiet(fut)
    assert fut.result().status_code == 200
    rows = ctx.loads()
    assert [(r["trigger"], r["outcome"]) for r in rows] == [("reload_after_crash", "ok"), ("request", "ok")]


def test_explicit_reload_after_crash_also_records_the_crash(ctx: InprocRouter) -> None:
    """The crash, not the caller, is why the model is loading again"""
    ctx.load("A")
    ctx.world.by_port[ctx.router.model_ports("A")[0]].crash()
    ctx.settle()
    ctx.load("A")
    assert ctx.loads()[0]["trigger"] == "reload_after_crash"


def test_reload_after_eviction_is_not_a_crash_reload(ctx: InprocRouter) -> None:
    ctx.load("A")
    ctx.load("B")
    fut = ctx.send("A")
    ctx.wait_quiet(fut)
    rows = ctx.loads()
    assert [(r["model"], r["trigger"]) for r in rows] == [("A", "request"), ("B", "explicit"), ("A", "explicit")]
    assert rows[0]["evicted"] == ["B"]


def test_failed_load_records_outcome_failed_with_the_workers_line(ctx: InprocRouter) -> None:
    ctx.world.fail_loads["B"] = "CUDA OOM: out of memory"
    with pytest.raises(RuntimeError):
        ctx.run(ctx.router.load_model("B"))
    rows = ctx.loads()
    assert len(rows) == 1
    row = rows[0]
    assert (row["model"], row["trigger"], row["outcome"]) == ("B", "explicit", "failed")
    assert "CUDA OOM: out of memory" in row["error"]
    assert isinstance(row["total_s"], (int, float))
    # The spawn window ran (the child reached health); only the load never settled.
    assert isinstance(row["spawn_s"], (int, float))
    assert row["load_s"] is None


def test_failed_request_triggered_load_records_trigger_request(ctx: InprocRouter) -> None:
    ctx.world.fail_loads["A"] = "invalid device: Vulkan1"
    fut = ctx.send("A")
    ctx.wait_quiet(fut)
    assert isinstance(fut.exception(), RuntimeError)
    rows = ctx.loads()
    assert len(rows) == 1
    assert (rows[0]["trigger"], rows[0]["outcome"]) == ("request", "failed")
    assert "invalid device: Vulkan1" in rows[0]["error"]


def test_a_load_cancelled_by_stop_records_outcome_cancelled(ctx: InprocRouter) -> None:
    """The row is written before stop() returns"""
    ctx.world.hold_load("A")
    task = ctx.loop.create_task(ctx.router.load_model("A"))

    async def until_writer() -> None:
        while not any(g.writer for g in snapshot(ctx.router).gpus.values()):
            await asyncio.sleep(0.005)
    ctx.run(asyncio.wait_for(until_writer(), QUIET_TIMEOUT))
    ctx.run(ctx.router.stop())
    ctx.run(asyncio.gather(task, return_exceptions=True))
    rows = ctx.loads()
    assert len(rows) == 1
    assert (rows[0]["model"], rows[0]["outcome"]) == ("A", "cancelled")


def test_filters_and_order(ctx: InprocRouter) -> None:
    for model in ("A", "B", "A", "B", "C"):
        ctx.load(model)
    rows = ctx.loads()
    assert [r["model"] for r in rows] == ["C", "B", "A", "B", "A"]
    ts = [r["ts"] for r in rows]
    assert ts == sorted(ts, reverse=True)
    assert [r["model"] for r in ctx.loads(model="A")] == ["A", "A"]
    assert [r["model"] for r in ctx.loads(limit=2)] == ["C", "B"]
    assert [r["model"] for r in ctx.loads(model="B", limit=1)] == ["B"]


def test_cache_bytes_come_from_the_model_files(tmp_path: Path) -> None:
    """cache_total_bytes is the preset model file's size; missing files count 0/0, not an error"""
    weights = tmp_path / "A.gguf"
    weights.write_bytes(b"\0" * 65536)
    ctx = InprocRouter(model_paths={"A": weights})
    try:
        ctx.load("A")
        ctx.load("B")  # /models/B.gguf does not exist
        a, = ctx.loads(model="A")
        b, = ctx.loads(model="B")
        assert a["cache_total_bytes"] == 65536
        assert 0 <= a["cache_resident_bytes"] <= 65536
        assert (b["cache_resident_bytes"], b["cache_total_bytes"]) == (0, 0)
    finally:
        ctx.close()


def test_strata_row_has_null_load_s() -> None:
    """Strata loads before it listens: spawn_s is measured, load_s is null"""
    ctx = InprocRouter(models={**MODELS, "S": {"instances": 1, "gpus": [1], "engine": "strata"}})
    try:
        ctx.load("S")
        row, = ctx.loads(model="S")
        assert (row["engine"], row["outcome"]) == ("strata", "ok")
        assert row["load_s"] is None
        assert isinstance(row["spawn_s"], (int, float))
    finally:
        ctx.close()


def test_init_history_db_adds_the_loads_table_to_an_old_db(ctx: InprocRouter) -> None:
    """A history DB from before P3.5-2 gains the loads and unloads tables and keeps its rows"""
    old = ctx.work_dir / "old" / "history.db"
    old.parent.mkdir()
    with sqlite3.connect(old) as db:
        db.execute("CREATE TABLE history (id INTEGER PRIMARY KEY AUTOINCREMENT, model TEXT NOT NULL, "
                   "request_time REAL NOT NULL, response_time REAL NOT NULL, prompt_n INTEGER NOT NULL, "
                   "predicted_n INTEGER NOT NULL, cache_n INTEGER NOT NULL DEFAULT 0)")
        db.execute("INSERT INTO history (model, request_time, response_time, prompt_n, predicted_n) "
                   "VALUES ('A', 1, 2, 3, 4)")
    ctx.router._history_db_path = str(old)
    ctx.router._history_db_ready = False
    ctx.run(ctx.router.init_history_db())
    with sqlite3.connect(old) as db:
        columns = {row[1] for row in db.execute("PRAGMA table_info(loads)")}
        unload_columns = {row[1] for row in db.execute("PRAGMA table_info(unloads)")}
        assert db.execute("SELECT COUNT(*) FROM history").fetchone() == (1,)
    assert COLUMNS <= columns
    assert UNLOAD_COLUMNS <= unload_columns
    ctx.load("A")
    assert len(ctx.loads()) == 1


def test_init_history_db_adds_the_wait_and_evict_columns_to_an_old_loads_table(ctx: InprocRouter) -> None:
    """A loads table from before the split gains wait_s and evict_s, its old rows reading null"""
    old = ctx.work_dir / "old" / "history.db"
    old.parent.mkdir()
    with sqlite3.connect(old) as db:
        db.execute("CREATE TABLE loads (id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL, model TEXT NOT NULL, "
                   "engine TEXT NOT NULL, gpus TEXT NOT NULL, \"trigger\" TEXT NOT NULL, outcome TEXT NOT NULL, "
                   "error TEXT, evicted TEXT, spawn_s REAL, load_s REAL, total_s REAL, "
                   "cache_resident_bytes INTEGER NOT NULL DEFAULT 0, cache_total_bytes INTEGER NOT NULL DEFAULT 0)")
        db.execute("INSERT INTO loads (ts, model, engine, gpus, \"trigger\", outcome, evicted, spawn_s, load_s, "
                   "total_s) VALUES (1, 'A', 'llama.cpp', '[0]', 'explicit', 'ok', '[]', 1.0, 2.0, 3.5)")
    ctx.router._history_db_path = str(old)
    ctx.router._history_db_ready = False
    ctx.load("A")
    new, old_row = ctx.loads()
    assert (old_row["wait_s"], old_row["evict_s"], old_row["key_name"]) == (None, None, None)
    assert isinstance(new["wait_s"], (int, float))


def test_the_scheduler_core_does_not_import_sqlite() -> None:
    """Recording goes through the callback the scheduler is given"""
    for name in ("scheduler.py", "replicas.py", "procs.py", "rwlock.py"):
        tree = ast.parse((SRC / name).read_text())
        imported = {alias.name.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.Import)
                    for alias in node.names}
        imported |= {(node.module or "").split(".")[0] for node in ast.walk(tree)
                     if isinstance(node, ast.ImportFrom)}
        assert not imported & {"sqlite3", "aiosqlite"}, name


def test_cache_bytes_read_does_not_block_the_event_loop(ctx: InprocRouter) -> None:
    """The decision-time residency read runs off the loop

    A slow provider (standing in for resident_bytes' mmap+mincore over multi-GiB weights)
    must not stall the loop that forwards every GPU's traffic, inside the load's lease.
    """
    original = ctx.router.scheduler._cache_bytes_of

    def slow(model_id: str) -> tuple[int, int]:
        time.sleep(0.3)
        return original(model_id) if original is not None else (0, 0)

    ctx.router.scheduler._cache_bytes_of = slow
    gaps: list[float] = []
    last = [ctx.loop.time()]

    async def heartbeat() -> None:
        while True:
            now = ctx.loop.time()
            gaps.append(now - last[0])
            last[0] = now
            await asyncio.sleep(0.001)

    hb = ctx.loop.create_task(heartbeat())
    try:
        ctx.load("A")
    finally:
        hb.cancel()
        ctx.run(asyncio.gather(hb, return_exceptions=True))
    assert max(gaps) < 0.1, f"the event loop stalled {max(gaps):.3f}s during the load"


class _DelayedTransport(httpx.AsyncBaseTransport):
    """Wraps the world's transport, delaying one port's requests to one path"""

    def __init__(self, inner: httpx.AsyncBaseTransport, port: int, path: str, delay: float) -> None:
        self.inner = inner
        self.port = port
        self.path = path
        self.delay = delay

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.url.port == self.port and request.url.path == self.path:
            await asyncio.sleep(self.delay)
        return await self.inner.handle_async_request(request)


def _delay_app(app: Any, path: str, delay: float) -> Any:
    """An ASGI wrapper delaying requests to one path (a fake child's app is swappable)"""

    async def wrapped(scope: Any, receive: Any, send: Any) -> None:
        if scope.get("type") == "http" and scope.get("path") == path:
            await asyncio.sleep(delay)
        await app(scope, receive, send)

    return wrapped


def _sick_health_app(app: Any) -> Any:
    """An ASGI wrapper whose /health always answers 503: a replica that never settles"""

    async def wrapped(scope: Any, receive: Any, send: Any) -> None:
        if scope.get("type") == "http" and scope.get("path") == "/health":
            await send({"type": "http.response.start", "status": 503,
                        "headers": [(b"content-type", b"application/json")]})
            await send({"type": "http.response.body", "body": b'{"status": "error"}'})
            return
        await app(scope, receive, send)

    return wrapped


def test_two_replica_row_timings_are_one_replicas() -> None:
    """instances=2: spawn_s and load_s are the settling replica's pair, not two replicas' maxima"""
    ctx = InprocRouter(models={"A": {"instances": 2, "gpus": [0]}})
    try:
        delay = 0.25
        base_spawn = ctx.world.spawn

        async def delayed_spawn(cmd: list[str], env: dict[str, str], mode: Any) -> Any:
            child = await base_spawn(cmd, env, mode)
            if child.port == 30000: # the first replica answers /health late
                child.app = _delay_app(child.app, "/health", delay)
            return child

        ctx.router.scheduler._spawner = delayed_spawn
        ctx.router.scheduler._transport = _DelayedTransport(ctx.world.transport, 30001, "/models/load", delay)
        ctx.load("A")
        row, = ctx.loads(model="A")
        assert row["outcome"] == "ok"
        assert isinstance(row["spawn_s"], (int, float))
        assert isinstance(row["load_s"], (int, float))
        # One replica's windows fit inside the load's; two replicas' independent maxima sum past it.
        assert row["spawn_s"] + row["load_s"] <= row["total_s"] + 1e-6
    finally:
        ctx.close()


def test_a_partial_load_records_the_settled_replicas_pair() -> None:
    """instances=2 with one replica that never settles: the ok row's pair is the
    settled replica's (a real load), not the staller's wider window with load_s null"""
    ctx = InprocRouter(models={"A": {"instances": 2, "gpus": [0]}})
    try:
        base_spawn = ctx.world.spawn

        async def sick_spawn(cmd: list[str], env: dict[str, str], mode: Any) -> Any:
            child = await base_spawn(cmd, env, mode)
            if child.port == 30001: # the second replica never becomes healthy
                child.app = _sick_health_app(child.app)
            return child

        ctx.router.scheduler._spawner = sick_spawn
        ctx.load("A")
        row, = ctx.loads(model="A")
        assert row["outcome"] == "ok"
        assert isinstance(row["load_s"], (int, float)) # the settled replica did load
        # The staller's window (two health timeouts) is wider than the whole load; the row's
        # pair must be the settled replica's, so it fits inside total_s.
        assert row["spawn_s"] + row["load_s"] <= row["total_s"] + 1e-6
    finally:
        ctx.close()


def test_a_failed_health_stall_records_the_spawn_windows_it_measured() -> None:
    """A replica that never becomes healthy: the failed row carries the measured
    spawn window (two health-timeout attempts), not null"""
    ctx = InprocRouter(models={"A": {"instances": 1, "gpus": [0]}},
                       settings={"HEALTH_CHECK_TIMEOUT": 1.0, "START_RETRIES": 2})
    try:
        base_spawn = ctx.world.spawn

        async def sick_spawn(cmd: list[str], env: dict[str, str], mode: Any) -> Any:
            child = await base_spawn(cmd, env, mode)
            if child.kind == "llama": # never answers /health ok: two 1.0 s probe windows
                child.app = _sick_health_app(child.app)
            return child

        ctx.router.scheduler._spawner = sick_spawn
        with pytest.raises(RuntimeError):
            ctx.run(ctx.router.load_model("A"))
        row, = ctx.loads(model="A")
        assert row["outcome"] == "failed"
        assert row["load_s"] is None # no load ever ran
        assert isinstance(row["spawn_s"], (int, float))
        # Two 1.0 s probe windows, measured: the row prices the stall, and it fits the load.
        assert 1.9 <= row["spawn_s"] <= row["total_s"]
    finally:
        ctx.close()


def test_a_cancel_mid_spawn_records_the_settled_replicas_pair() -> None:
    """instances=2: a stop() that lands while the second replica is still probing
    health keeps the settled replica's measured pair in the cancelled row"""
    ctx = InprocRouter(models={"A": {"instances": 2, "gpus": [0]}})
    try:
        base_spawn = ctx.world.spawn

        async def slow_spawn(cmd: list[str], env: dict[str, str], mode: Any) -> Any:
            child = await base_spawn(cmd, env, mode)
            if child.port == 30001: # the second replica answers /health a full second late
                child.app = _delay_app(child.app, "/health", 1.0)
            return child

        ctx.router.scheduler._spawner = slow_spawn
        task = ctx.loop.create_task(ctx.router.load_model("A"))

        async def stop_once_first_replica_settled() -> None:
            deadline = ctx.loop.time() + QUIET_TIMEOUT
            while ctx.loop.time() < deadline:
                snap = snapshot(ctx.router)
                first = snap.replicas.get(30000)
                if first is not None and first.model == "A" and first.alive:
                    await asyncio.sleep(0.01) # the spawn task appends its pair right after ready
                    break
                await asyncio.sleep(0.005)
            await ctx.router.stop()

        ctx.run(stop_once_first_replica_settled())
        ctx.run(asyncio.gather(task, return_exceptions=True))
        row, = ctx.loads(model="A")
        assert row["outcome"] == "cancelled"
        # The settled replica's pair survived the cancel: what loading this model costs is measured.
        assert isinstance(row["spawn_s"], (int, float))
        assert isinstance(row["load_s"], (int, float))
        assert row["spawn_s"] + row["load_s"] <= row["total_s"] + 1e-6
    finally:
        ctx.close()


def test_a_load_cancelled_before_any_spawn_records_null_spawn_s(ctx: InprocRouter) -> None:
    """A lease wait is not a spawn: the cancelled row's spawn_s is null, not a measured 0.0"""
    ctx.load("A")
    ctx.world.hold_chat("A")
    fut = ctx.send("A")
    ctx.settle(0.2) # the held chat takes a reader slot on GPU 0
    # B shares GPU 0 with A, so its load waits for the exclusive lease behind the held chat.
    task = ctx.loop.create_task(ctx.router.load_model("B"))
    ctx.settle(0.2)
    assert not task.done()
    # The load never reached a serving replica (a snapshot maps a spawned-but-not-ready
    # replica's model to None, so the replica view cannot show this; model_ports can).
    assert ctx.router.model_ports("B") == []
    assert not any(r.model == "B" and r.alive for r in snapshot(ctx.router).replicas.values())
    ctx.run(ctx.router.stop())
    ctx.run(asyncio.gather(task, fut, return_exceptions=True))
    row, = ctx.loads(model="B")
    assert (row["trigger"], row["outcome"]) == ("explicit", "cancelled")
    assert row["spawn_s"] is None
    assert row["load_s"] is None
    # It never got the GPUs: all of it was the wait, none of it the load's own cost.
    assert row["wait_s"] == row["total_s"]
    assert row["evict_s"] is None


def test_a_load_cancelled_during_the_residency_read_records_no_evictions(ctx: InprocRouter) -> None:
    """A cancel in the residency-read window evicts nothing: the row says so, and the
    resident model's replica is still alive at the cancel"""
    ctx.load("A")
    original = ctx.router.scheduler._cache_bytes_of

    def slow(model_id: str) -> tuple[int, int]:
        time.sleep(0.5) # the residency read, in its worker thread, takes half a second
        return original(model_id) if original is not None else (0, 0)

    ctx.router.scheduler._cache_bytes_of = slow
    task = ctx.loop.create_task(ctx.router.load_model("B")) # B shares GPU 0, so it would evict A

    a_alive = False

    async def cancel_mid_read() -> None:
        nonlocal a_alive
        await asyncio.sleep(0.2) # B's load is in its 0.5 s residency read
        snap = snapshot(ctx.router)
        a = [r for r in snap.replicas.values() if r.model == "A"]
        a_alive = bool(a) and all(r.alive for r in a)
        await ctx.router.stop()

    ctx.run(cancel_mid_read())
    ctx.run(asyncio.gather(task, return_exceptions=True))
    assert a_alive # A was never killed
    row, = ctx.loads(model="B")
    assert (row["outcome"], row["evicted"]) == ("cancelled", [])


def test_a_load_cancelled_mid_kill_records_only_the_killed_models() -> None:
    """C on [0, 1] evicts A (GPU 0) and B (GPU 1): a cancel mid-kill of B records only A"""
    ctx = InprocRouter(models={
        "A": {"instances": 1, "gpus": [0]},
        "B": {"instances": 1, "gpus": [1]},
        "C": {"instances": 1, "gpus": [0, 1]},
    })
    try:
        ctx.load("A")
        ctx.load("B")
        b_ports = set(ctx.router.model_ports("B"))
        original_kill = ctx.router.scheduler._kill_replica

        async def slow_kill(port: int) -> bool:
            if port in b_ports:
                await asyncio.sleep(1.0) # stand in for the production kill grace
            return await original_kill(port)

        ctx.router.scheduler._kill_replica = slow_kill
        task = ctx.loop.create_task(ctx.router.load_model("C"))

        b_alive = False

        async def cancel_mid_kill() -> None:
            nonlocal b_alive
            deadline = ctx.loop.time() + QUIET_TIMEOUT
            while ctx.loop.time() < deadline:
                snap = snapshot(ctx.router)
                a = [r for r in snap.replicas.values() if r.model == "A"]
                b = [r for r in snap.replicas.values() if r.model == "B"]
                if not a and b: # A's kill has completed, B's is still in flight
                    b_alive = all(r.alive for r in b)
                    break
                await asyncio.sleep(0.005)
            await ctx.router.stop()

        ctx.run(cancel_mid_kill())
        ctx.run(asyncio.gather(task, return_exceptions=True))
        assert b_alive # B was still resident when the load was cancelled
        row, = ctx.loads(model="C")
        assert (row["outcome"], row["evicted"]) == ("cancelled", ["A"])
    finally:
        ctx.close()


def test_a_load_after_a_racing_unload_is_not_a_crash_reload() -> None:
    """A touch that lands in a load's finally must not mark a plain load a crash reload

    A request-load of A held on its load POST, a concurrent unload of A queued behind the
    load's lease, then the release: the unload kills A's replica (slow to die) and forgets
    the model while the inline load is still returning. The loop's touch of A can land in
    that window; on the old code it resurrected times[A] and the next load of A recorded
    reload_after_crash for a model that never crashed. (Before P2.5 the load's finally also
    spent the kill grace on the idle supervisor, which widened the window.)
    """
    ctx = InprocRouter(settings={"GRACEFUL_KILL_TIMEOUT": 0.5})
    try:
        base_spawn = ctx.world.spawn

        async def slow_spawn(cmd: list[str], env: dict[str, str], mode: Any) -> Any:
            child = await base_spawn(cmd, env, mode)
            # Realistic deaths: a replica needs 0.2 s to tear down after SIGTERM.
            if child.kind == "llama":
                child.slow_term = 0.2
            return child

        ctx.router.scheduler._spawner = slow_spawn

        ctx.world.hold_load("A")
        fut = ctx.send("A")

        async def until_writer() -> None:
            # The inline load of A holds the exclusive lease on GPU 0.
            while not any(g.writer for g in snapshot(ctx.router).gpus.values()):
                await asyncio.sleep(0.005)
        ctx.run(asyncio.wait_for(until_writer(), QUIET_TIMEOUT))

        task = ctx.loop.create_task(ctx.router.unload_model("A")) # queues behind the load's lease
        ctx.world.release_load("A")
        ctx.run(asyncio.gather(fut, task, return_exceptions=True))
        ctx.wait_quiet()
        assert not ctx.router.scheduler.state.times, "times describes a model with no replica"

        ctx.load("A")
        rows = ctx.loads(model="A")
        assert [(r["model"], r["trigger"], r["outcome"]) for r in rows] == [
            ("A", "explicit", "ok"), ("A", "request", "ok")]
        assert not ctx.router.scheduler.state.crashed
    finally:
        ctx.close()


def test_a_stop_during_the_ok_row_write_records_one_ok_row_and_refuses(ctx: InprocRouter) -> None:
    """A stop() that lands on the ok row's write: the row lands once (the load did settle),
    and the load surfaces the cancellation — it never answers True for a stopping router"""
    original = ctx.router.scheduler._record_load

    async def slow(event: dict[str, Any]) -> None:
        await asyncio.sleep(0.4) # widen the write window a stop() can land in
        if original is not None:
            await original(event)

    ctx.router.scheduler._record_load = slow
    task = ctx.loop.create_task(ctx.router.load_model("A"))

    async def stop_at_the_write() -> None:
        deadline = ctx.loop.time() + QUIET_TIMEOUT
        while ctx.loop.time() < deadline:
            first = snapshot(ctx.router).replicas.get(30000)
            if first is not None and first.model == "A" and first.alive:
                await asyncio.sleep(0.05) # the load has entered the 0.4 s write
                break
            await asyncio.sleep(0.005)
        await ctx.router.stop()

    ctx.run(stop_at_the_write())
    (exc,) = ctx.run(asyncio.gather(task, return_exceptions=True))
    assert isinstance(exc, RuntimeError) # "Router is stopping", never a normal True
    rows = ctx.loads()
    assert len(rows) == 1 # the ok row, not a second cancelled one
    assert rows[0]["outcome"] == "ok"


def test_a_crash_leaves_no_times_for_a_model_with_no_replica(ctx: InprocRouter) -> None:
    """times tracks residents only: a crash of a model's last replica drops its entry

    The reload trigger rides the crash mark, not the times entry — at a quiet router the
    dead model has no times, and the next load still records reload_after_crash.
    """
    ctx.load("A")
    ctx.world.by_port[ctx.router.model_ports("A")[0]].crash()
    ctx.router.scheduler.reap_dead()
    assert ctx.router.scheduler.state.times == {}, "times describes a model with no replica"
    assert "A" in ctx.router.scheduler.state.crashed
    ctx.load("A")
    row = ctx.loads(model="A")[0]
    assert (row["trigger"], row["outcome"]) == ("reload_after_crash", "ok")
    assert not ctx.router.scheduler.state.crashed


def test_a_crash_mid_top_up_keeps_times_for_the_loading_sibling() -> None:
    """The last-departure test counts not-yet-ready siblings

    A loses one of its two replicas to a crash; while the top-up for it is still loading,
    the surviving ready replica crashes. The not-yet-ready sibling keeps the model's times
    entry, and the crash mark survives for the reload trigger.
    """
    ctx = InprocRouter(models={"A": {"instances": 2, "gpus": [0]}})
    try:
        base_spawn = ctx.world.spawn

        async def slow_spawn(cmd: list[str], env: dict[str, str], mode: Any) -> Any:
            child = await base_spawn(cmd, env, mode)
            if child.kind == "llama" and child.port == 30000:
                # A's 30000 replica settles late, inside the 2.0 s health timeout.
                child.app = _delay_app(child.app, "/health", 1.0)
            return child

        ctx.router.scheduler._spawner = slow_spawn
        ctx.load("A")
        ctx.world.by_port[30000].crash()
        ctx.router.scheduler.reap_dead()
        assert "A" in ctx.router.scheduler.state.times # 30001 keeps the model resident

        task = ctx.loop.create_task(ctx.router.load_model("A")) # top-up, its child settling 1 s late

        async def until_top_up_in_flight() -> None:
            deadline = ctx.loop.time() + QUIET_TIMEOUT
            while ctx.loop.time() < deadline:
                loading = ctx.router.scheduler.state.replicas.get(30000)
                if loading is not None and not loading.ready:
                    return
                await asyncio.sleep(0.005)
        ctx.run(asyncio.wait_for(until_top_up_in_flight(), QUIET_TIMEOUT))

        ctx.world.by_port[30001].crash() # the last ready replica dies mid top-up
        ctx.router.scheduler.reap_dead()
        assert "A" in ctx.router.scheduler.state.times # the loading sibling keeps it
        assert "A" in ctx.router.scheduler.state.crashed

        ctx.run(asyncio.gather(task, return_exceptions=True))
        assert task.exception() is None # the top-up settled
        assert not ctx.router.scheduler.state.crashed # the settled top-up consumes the mark
        assert ctx.router.scheduler.state.loaded_models() == {"A"}
    finally:
        ctx.close()


def test_a_load_whose_replica_dies_at_settle_keeps_the_crash_mark() -> None:
    """The settle reaps before it records: a replica that dies between its ready and the
    settle line, swept by the /router poll, leaves no times entry, keeps the crash mark,
    and the next load records reload_after_crash"""
    ctx = InprocRouter()
    try:
        original = ctx.router.scheduler._spawn_replica

        async def crashing(port: int, model_id: str) -> Any:
            failure, s, l = await original(port, model_id)
            if failure is None:
                ctx.world.by_port[port].crash()  # the settled child dies at the door
                await ctx.router.get_loaded_models()  # the /router poll, in the window
            return failure, s, l

        ctx.router.scheduler._spawn_replica = crashing
        ctx.load("A")
        row = ctx.loads(model="A")[0]
        assert (row["trigger"], row["outcome"]) == ("explicit", "ok")
        # The load's own count said the replica came up, but the model holds nothing:
        assert ctx.router.scheduler.state.times == {}
        assert "A" in ctx.router.scheduler.state.crashed
        assert ctx.router.scheduler.state.loaded_models() == set()
        ctx.router.scheduler._spawn_replica = original
        ctx.load("A")
        rows = ctx.loads(model="A")
        assert [(r["model"], r["trigger"], r["outcome"]) for r in rows] == [
            ("A", "reload_after_crash", "ok"), ("A", "explicit", "ok")]
        assert not ctx.router.scheduler.state.crashed
    finally:
        ctx.close()


def test_a_load_that_ends_with_nothing_resident_keeps_the_crash_mark() -> None:
    """A load that ends with the model resident on nothing keeps the crash mark

    The second replica's load POST stalls (a real model's load takes tens of
    seconds); while it stalls, the first (ready) replica dies and the /router poll
    reaps it. The loading replica dies too, so the load's own count says one came up
    and it records ok — but the model holds no replica: no times entry, the crash
    mark kept, and the next load a crash reload.
    """
    ctx = InprocRouter(models={"A": {"instances": 2, "gpus": [0]}})
    try:
        base_spawn = ctx.world.spawn

        async def stalled_spawn(cmd: list[str], env: dict[str, str], mode: Any) -> Any:
            child = await base_spawn(cmd, env, mode)
            if child.kind == "llama" and child.port == 30001:
                # The second replica's load POST stalls for 20 s, so its window spans
                # the first replica's death, the way a real model's load does.
                child.app = _delay_app(child.app, "/models/load", 20.0)
            return child

        ctx.router.scheduler._spawner = stalled_spawn
        task = ctx.loop.create_task(ctx.router.load_model("A"))

        async def until_both_replicas() -> None:
            deadline = ctx.loop.time() + QUIET_TIMEOUT
            while ctx.loop.time() < deadline:
                replicas = ctx.router.scheduler.state.replicas
                first, second = replicas.get(30000), replicas.get(30001)
                if first is not None and first.ready and second is not None and not second.ready:
                    return
                await asyncio.sleep(0.005)
        ctx.run(asyncio.wait_for(until_both_replicas(), QUIET_TIMEOUT))

        # The first (ready) replica dies; the /router poll reaps it, as every second in
        # production. The loading sibling keeps the times entry, the mark is set.
        ctx.world.by_port[30000].crash()
        ctx.run(ctx.router.get_loaded_models())
        assert "A" in ctx.router.scheduler.state.crashed

        # The loading replica dies too: its load request resets, the attempt is fatal, and
        # the load's own count says one of two came up, so it does not raise.
        ctx.world.by_port[30001].crash()
        ctx.run(asyncio.gather(task, return_exceptions=True))
        assert task.exception() is None
        ctx.router.scheduler._spawner = base_spawn

        # The load ended with the model resident on nothing: no times entry, mark kept.
        assert ctx.router.scheduler.state.times == {}
        assert "A" in ctx.router.scheduler.state.crashed
        assert ctx.router.scheduler.state.loaded_models() == set()

        ctx.load("A")
        rows = ctx.loads(model="A")
        assert [(r["model"], r["trigger"], r["outcome"]) for r in rows] == [
            ("A", "reload_after_crash", "ok"), ("A", "explicit", "ok")]
        assert not ctx.router.scheduler.state.crashed
    finally:
        ctx.close()


# Request timings and the rolling rates (/status's per-model "recent")

def history(ctx: InprocRouter) -> list[dict[str, Any]]:
    return ctx.run(ctx.router.get_history(limit=0))


def record(ctx: InprocRouter, model: str, prompt_n: int, predicted_n: int,
           prompt_ms: float | None, predicted_ms: float | None) -> None:
    ctx.run(ctx.router.record_history(model, 1.0, 2.0, prompt_n, predicted_n, 0, prompt_ms, predicted_ms))


def test_a_request_records_the_engines_times(ctx: InprocRouter) -> None:
    """The fake's timings (prompt_ms 10, predicted_ms 20) land in the history row"""
    fut = ctx.send("A")
    ctx.wait_quiet(fut)
    row = history(ctx)[0]
    assert (row["model"], row["prompt_ms"], row["predicted_ms"]) == ("A", 10.0, 20.0)


def test_token_counts_without_timings_have_no_times() -> None:
    """usage alone carries no durations, and a time that is not a positive number is not one"""
    from scheduler import _token_counts
    usage = {"usage": {"prompt_tokens": 12, "completion_tokens": 3,
                       "prompt_tokens_details": {"cached_tokens": 2}}}
    assert _token_counts(usage) == (10, 3, 2, None, None)
    odd = {"timings": {"prompt_n": 4, "predicted_n": 2, "prompt_ms": 0, "predicted_ms": True}}
    assert _token_counts(odd)[3:] == (None, None)


def test_init_history_db_adds_the_time_columns_to_an_old_db(ctx: InprocRouter) -> None:
    """A history DB from before the times keeps its rows, with NULL times, and takes new ones"""
    old = ctx.work_dir / "old-times" / "history.db"
    old.parent.mkdir()
    with sqlite3.connect(old) as db:
        db.execute("CREATE TABLE history (id INTEGER PRIMARY KEY AUTOINCREMENT, model TEXT NOT NULL, "
                   "request_time REAL NOT NULL, response_time REAL NOT NULL, prompt_n INTEGER NOT NULL, "
                   "predicted_n INTEGER NOT NULL, cache_n INTEGER NOT NULL DEFAULT 0)")
        db.execute("INSERT INTO history (model, request_time, response_time, prompt_n, predicted_n) "
                   "VALUES ('A', 1, 2, 300, 40)")
    ctx.router._history_db_path = str(old)
    ctx.router._history_db_ready = False
    ctx.run(ctx.router.init_history_db())
    assert [(r["prompt_ms"], r["predicted_ms"]) for r in history(ctx)] == [(None, None)]
    assert ctx.run(ctx.router.recent_rates())["A"] == {"decode_tok_s": None, "decode_n": 0,
                                                       "prefill_tok_s": None, "prefill_n": 0}
    record(ctx, "A", 300, 40, 100.0, 400.0)
    assert ctx.run(ctx.router.recent_rates())["A"]["decode_tok_s"] == 100.0


def test_recent_rates_are_token_weighted_over_the_window(ctx: InprocRouter) -> None:
    """Σ tokens / Σ ms over the last RATE_WINDOW timed requests, so a short reply barely moves it"""
    from router import RATE_WINDOW
    for _ in range(RATE_WINDOW):             # pushed out of the window by the ones after it
        record(ctx, "A", 1000, 100, 100.0, 100.0)
    for _ in range(RATE_WINDOW - 1):
        record(ctx, "A", 1000, 100, 1000.0, 2000.0)
    record(ctx, "A", 1000, 2, 1000.0, 1.0)  # a 2-token reply at 2000 tok/s
    rates = ctx.run(ctx.router.recent_rates())["A"]
    decode_tokens, decode_ms = 100 * (RATE_WINDOW - 1) + 2, 2000.0 * (RATE_WINDOW - 1) + 1.0
    assert rates["decode_n"] == rates["prefill_n"] == RATE_WINDOW
    assert rates["decode_tok_s"] == round(1000.0 * decode_tokens / decode_ms, 1)
    assert rates["prefill_tok_s"] == 1000.0
    assert ctx.run(ctx.router.recent_rates())["B"]["decode_n"] == 0


def test_prefill_counts_only_requests_that_read_a_real_prompt(ctx: InprocRouter) -> None:
    """A near-total cache hit (prompt_n below RATE_MIN_PREFILL) and an untimed reply are left out"""
    from router import RATE_MIN_PREFILL
    record(ctx, "A", 2000, 50, 1000.0, 500.0)
    record(ctx, "A", RATE_MIN_PREFILL - 1, 50, 100.0, 500.0)
    record(ctx, "A", 2000, 50, None, None)
    rates = ctx.run(ctx.router.recent_rates())["A"]
    assert (rates["prefill_tok_s"], rates["prefill_n"]) == (2000.0, 1)
    assert (rates["decode_tok_s"], rates["decode_n"]) == (100.0, 2)


def test_recent_rates_follow_new_rows_and_a_reset(ctx: InprocRouter) -> None:
    """The cached rates are dropped when a request is recorded and when the history is reset"""
    record(ctx, "A", 1000, 100, 1000.0, 1000.0)
    assert ctx.run(ctx.router.recent_rates())["A"]["decode_tok_s"] == 100.0
    record(ctx, "A", 1000, 300, 1000.0, 1000.0)
    assert ctx.run(ctx.router.recent_rates())["A"]["decode_tok_s"] == 200.0
    ctx.run(ctx.router.reset_history())
    assert ctx.run(ctx.router.recent_rates())["A"]["decode_n"] == 0


def test_status_serves_the_recent_rates(ctx: InprocRouter) -> None:
    """GET /status's per-model "recent" is recent_rates' row, for every configured model"""
    fut = ctx.send("A")
    ctx.wait_quiet(fut)
    models = ctx.run(ctx.router.status_report(stats=False))["models"]
    assert set(models) == set(MODELS)
    assert models["A"]["recent"]["decode_n"] == 1
    assert models["A"]["recent"]["decode_tok_s"] == round(1000.0 * history(ctx)[0]["predicted_n"] / 20.0, 1)
    assert models["C"]["recent"] == {"decode_tok_s": None, "decode_n": 0, "prefill_tok_s": None, "prefill_n": 0}


# The lease wait, the evictions and the unloads (P3.5)


def test_a_swap_times_its_evictions(ctx: InprocRouter) -> None:
    """A swap's row has evict_s, and wait, evictions and the spawn window together fit total_s"""
    ctx.load("A")
    ctx.load("B")
    row = ctx.loads(model="B")[0]
    assert row["evicted"] == ["A"]
    assert isinstance(row["evict_s"], (int, float)) and row["evict_s"] >= 0
    assert row["wait_s"] + row["evict_s"] + row["spawn_s"] + row["load_s"] <= row["total_s"] + 1e-6


def test_wait_s_is_the_wait_for_the_gpus(ctx: InprocRouter) -> None:
    """A load behind an in-flight generation on its GPU: the drain is wait_s, not the load's own cost"""
    ctx.load("A")
    ctx.world.hold_chat("A")
    fut = ctx.send("A")
    ctx.run(asyncio.wait_for(ctx.world.chats_parked("A"), QUIET_TIMEOUT))
    task = ctx.loop.create_task(ctx.router.load_model("B"))  # B shares GPU 0: it waits for the generation
    ctx.settle(0.3)
    assert not task.done()
    ctx.world.release_chat("A")
    ctx.wait_quiet(task, fut)
    row = ctx.loads(model="B")[0]
    assert row["outcome"] == "ok"
    assert row["wait_s"] >= 0.25
    # The rest (residency read, the kill, the spawn) is quick on the fake: the wait is most of the row.
    assert row["total_s"] - row["wait_s"] < row["wait_s"]


def test_a_swap_records_the_evicted_models_unload(ctx: InprocRouter) -> None:
    """One unloads row per evicted model: trigger swap, evicted_for the loading model, no wait of its own"""
    ctx.load("A")
    ctx.run(ctx.router.load_model("B", key="ops"))
    row, = ctx.unloads()
    assert UNLOAD_COLUMNS <= set(row)
    assert (row["model"], row["trigger"], row["evicted_for"], row["outcome"]) == ("A", "swap", "B", "ok")
    assert (row["engine"], row["gpus"], row["replicas"]) == ("llama.cpp", [0], 1)
    assert row["wait_s"] is None  # the load's row has it
    assert row["key_name"] == "ops"
    load = ctx.loads(model="B")[0]
    assert 0 <= row["kill_s"] <= load["evict_s"] + 1e-6
    assert load["ts"] <= row["ts"]


def test_an_explicit_unload_records_its_wait_and_kill(ctx: InprocRouter) -> None:
    ctx.load("A")
    ctx.run(ctx.router.unload_model("A", key="ops"))
    row, = ctx.unloads()
    assert (row["model"], row["trigger"], row["evicted_for"], row["outcome"]) == ("A", "unload", None, "ok")
    assert isinstance(row["wait_s"], (int, float)) and isinstance(row["kill_s"], (int, float))
    assert row["key_name"] == "ops"


def test_unloading_a_model_that_is_not_loaded_records_nothing(ctx: InprocRouter) -> None:
    ctx.run(ctx.router.unload_model("A"))
    assert ctx.unloads() == []


def test_kill_s_includes_the_wait_out_the_kill_grace() -> None:
    """A replica slow to exit on SIGTERM: kill_s prices the wait, all replicas killed together"""
    ctx = InprocRouter(models={"A": {"instances": 2, "gpus": [0]}}, settings={"GRACEFUL_KILL_TIMEOUT": 2.0})
    try:
        ctx.load("A")
        for port in ctx.router.model_ports("A"):
            ctx.world.by_port[port].slow_term = 0.3
        ctx.run(ctx.router.unload_model("A"))
        row, = ctx.unloads()
        assert row["replicas"] == 2
        assert 0.25 <= row["kill_s"] < 0.6  # in parallel, not one after the other
    finally:
        ctx.close()


def test_a_reload_records_its_swap_out() -> None:
    """A config reload's swap-out of a resident model: trigger reload, with the reload's wait for the GPUs"""
    ctx = InprocRouter()
    try:
        ctx.load("A")
        write_inproc_model(ctx.work_dir, "A", {**ctx.models["A"], "args": {"ctk": "q8_0"}})
        ctx.run(ctx.router.reload())
        row, = ctx.unloads()
        assert (row["model"], row["trigger"], row["evicted_for"], row["outcome"]) == ("A", "reload", None, "ok")
        assert isinstance(row["wait_s"], (int, float))
        assert [r["trigger"] for r in ctx.loads(model="A")] == ["reload", "explicit"]
    finally:
        ctx.close()


def test_a_strata_unload_names_its_engine() -> None:
    ctx = InprocRouter(models={**MODELS, "S": {"instances": 1, "gpus": [1], "engine": "strata"}})
    try:
        ctx.load("S")
        ctx.run(ctx.router.unload_model("S"))
        row, = ctx.unloads(model="S")
        assert (row["engine"], row["gpus"], row["trigger"]) == ("strata", [1], "unload")
    finally:
        ctx.close()


def test_a_crash_and_a_stop_are_not_unloads(ctx: InprocRouter) -> None:
    ctx.load("A")
    ctx.world.by_port[ctx.router.model_ports("A")[0]].crash()
    ctx.settle()
    ctx.load("A")
    ctx.run(ctx.router.stop())
    assert ctx.unloads() == []


def test_metrics_count_the_waits_evictions_and_unloads(ctx: InprocRouter) -> None:
    ctx.load("A")
    ctx.load("B")
    text = ctx.run(ctx.router.metrics_text())
    for family in ("llama_router_load_wait_seconds_total", "llama_router_load_evict_seconds_total",
                   "llama_router_unload_seconds_total"):
        assert f"# TYPE {family} counter" in text, family
    assert 'llama_router_unloads_total{model="A",trigger="swap",outcome="ok"} 1' in text
