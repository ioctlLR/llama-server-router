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
"""

from __future__ import annotations

import ast
import asyncio
import json
import shutil
import sqlite3
import tempfile
from pathlib import Path
from typing import Any

import pytest

from core.inproc import FakeWorld, snapshot, write_inproc_configs
from router import LLMRouter

pytestmark = pytest.mark.stateful

SRC = Path(__file__).resolve().parents[2] / "src"

# A and B share GPU 0 (MAX_MODELS_PER_GPU 1), so loading one evicts the other; C has GPU 1.
MODELS: dict[str, dict[str, Any]] = {
    "A": {"num_instance": 1, "gpus": [0]},
    "B": {"num_instance": 1, "gpus": [0]},
    "C": {"num_instance": 1, "gpus": [1]},
}
COLUMNS = {
    "ts", "model", "engine", "gpus", "trigger", "outcome",
    "error", "evicted", "spawn_s", "load_s", "total_s",
    "cache_resident_bytes", "cache_total_bytes",
}
QUIET_TIMEOUT = 10.0


class InprocRouter:
    """One in-process LLMRouter over a fresh fake world, its history DB in a temp dir"""

    def __init__(self, models: dict[str, dict[str, Any]] = MODELS,
                 model_paths: dict[str, Path] | None = None) -> None:
        self.work_dir = Path(tempfile.mkdtemp(prefix="inproc-loads-"))
        self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)
        self.world = FakeWorld()
        config_path, presets_path = write_inproc_configs(self.work_dir, models)
        # Point a model's preset at a real file, so its page-cache numbers are not 0/0.
        text = presets_path.read_text()
        for mid, path in (model_paths or {}).items():
            text = text.replace(f"model = /models/{mid}.gguf", f"model = {path}")
        presets_path.write_text(text)
        self.router = LLMRouter(str(config_path), str(presets_path),
                                spawner=self.world.spawn, transport=self.world.transport)
        self.router._history_db_path = str(self.work_dir / "history.db")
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
    """spawn_s and load_s are measured for llama.cpp and fit inside total_s"""
    ctx.load("A")
    row = ctx.loads()[0]
    assert isinstance(row["ts"], (int, float))
    for key in ("spawn_s", "load_s", "total_s"):
        assert isinstance(row[key], (int, float)) and row[key] >= 0, key
    assert row["spawn_s"] + row["load_s"] <= row["total_s"] + 1e-6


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
    ctx = InprocRouter(models={**MODELS, "S": {"num_instance": 1, "gpus": [1], "engine": "strata"}})
    try:
        ctx.load("S")
        row, = ctx.loads(model="S")
        assert (row["engine"], row["outcome"]) == ("strata", "ok")
        assert row["load_s"] is None
        assert isinstance(row["spawn_s"], (int, float))
    finally:
        ctx.close()


def test_init_history_db_adds_the_loads_table_to_an_old_db(ctx: InprocRouter) -> None:
    """A history DB from before P3.5-2 gains the loads table and keeps its rows"""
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
        assert db.execute("SELECT COUNT(*) FROM history").fetchone() == (1,)
    assert COLUMNS <= columns
    ctx.load("A")
    assert len(ctx.loads()) == 1


def test_the_scheduler_core_does_not_import_sqlite() -> None:
    """Recording goes through the callback the scheduler is given"""
    for name in ("scheduler.py", "replicas.py", "procs.py", "rwlock.py"):
        tree = ast.parse((SRC / name).read_text())
        imported = {alias.name.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.Import)
                    for alias in node.names}
        imported |= {(node.module or "").split(".")[0] for node in ast.walk(tree)
                     if isinstance(node, ast.ImportFrom)}
        assert not imported & {"sqlite3", "aiosqlite"}, name
