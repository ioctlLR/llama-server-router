"""
The replicas' live stats behind GET /status and GET /metrics, on both engines

The in-process harness runs the real LLMRouter over fake llama.cpp and Strata
children (core.inproc; a Strata child answers Strata's JSON /metrics and
/slots). It pins what the HTTP contract tests cannot reach: a Strata replica's
stats and its own Prometheus families, that a read takes no GPU reader (it is
off the locks: a reader would starve the writer an unload needs), and that a
replica still loading is never read.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

import pytest

from core.inproc import FakeWorld, write_inproc_configs
from engine_stats import parse_prometheus
from router import LLMRouter

pytestmark = pytest.mark.stateful

MODELS: dict[str, dict[str, Any]] = {
    "A": {"instances": 1, "gpus": [0]},
    "S": {"instances": 1, "gpus": [1], "engine": "strata"},
}


class Inproc:
    def __init__(self) -> None:
        self.work_dir = Path(tempfile.mkdtemp(prefix="inproc-stats-"))
        self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)
        self.world = FakeWorld()
        router_path, models_dir = write_inproc_configs(self.work_dir, MODELS)
        self.router = LLMRouter(str(router_path), str(models_dir),
                                spawner=self.world.spawn, transport=self.world.transport)
        self.router._history_db_path = str(self.work_dir / "history.db")
        self.run(self.router.start())

    def run(self, coro: Any) -> Any:
        return self.loop.run_until_complete(coro)

    def send(self, model: str) -> asyncio.Future:
        body = {"model": model, "messages": [{"role": "user", "content": "ping"}]}
        return self.run(self.router.add_request({
            "path": "/v1/chat/completions", "method": "POST", "body": json.dumps(body),
            "headers": {"content-type": "application/json"}, "is_streaming": False, "model": model,
        }))

    def close(self) -> None:
        try:
            self.world.release_all()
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
def h() -> Inproc:
    harness = Inproc()
    try:
        yield harness
    finally:
        harness.close()


def test_both_engines_stats_and_metrics_while_one_generates(h: Inproc) -> None:
    """A held llama.cpp generation reads busy, a served Strata one is in its table; reads take no GPU reader"""
    done = h.send("S")
    h.run(asyncio.wait_for(done, 10.0))
    h.world.hold_chat("A")
    held = h.send("A")
    h.run(asyncio.wait_for(h.world.chats_parked("A"), 10.0))

    report = h.run(h.router.status_report())
    assert report["models"]["A"]["state"] == "ready" and report["models"]["A"]["inflight"] == 1
    assert report["models"]["S"]["engine"] == "strata" and report["models"]["S"]["slots"] == 1
    by_model = {r["model"]: r for r in report["replicas"]}
    a, s = by_model["A"], by_model["S"]
    assert a["ok"] and s["ok"], (a["error"], s["error"])
    assert a["engine"] == "llama.cpp" and a["inflight"] == 1
    assert a["stats"]["phase"] == "generating" and a["stats"]["slots"]["busy"] == 1 and a["stats"]["processing"] == 1
    assert s["engine"] == "strata" and s["stats"]["phase"] == "idle"
    assert s["stats"]["totals"]["requests"] == 1 and s["stats"]["totals"]["predicted_tokens"] == 5
    assert s["stats"]["extras"]["requests"][0]["hit_rate"] == 0.9
    assert s["stats"]["extras"]["engine"]["expert_slots"] == 64

    gpus = h.router.inspect()["gpus"]
    assert gpus[0]["readers"] == 1 and gpus[1]["readers"] == 0, "a stats read took a GPU reader"

    fams = parse_prometheus(h.run(h.router.metrics_text()))
    a_port, s_port = str(a["port"]), str(s["port"])
    assert [(l, v) for _, l, v in fams["llamacpp:requests_processing"].samples] == [({"model": "A", "port": a_port}, 1)]
    (labels, value), = [(l, v) for _, l, v in fams["vllm:generation_tokens_total"].samples]
    assert labels == {"model_name": "S", "model": "S", "port": s_port} and value == 5
    assert {l["model"]: v for _, l, v in fams["llama_router_model_inflight"].samples} == {"A": 1, "S": 0}

    h.world.release_chat("A")
    h.run(asyncio.wait_for(held, 10.0))
    assert all(not c.app.state.unauthorized for c in h.world.children.values()), "a read went without the key"


def test_a_replica_still_loading_is_not_read(h: Inproc) -> None:
    """Only ready replicas are asked: one held in its load is listed as loading, with no stats read"""
    h.world.hold_load("A")
    load = asyncio.ensure_future(h.router.load_model("A"), loop=h.loop)
    h.run(asyncio.wait_for(h.world.loads_parked("A"), 10.0))
    assert any(c.kind == "llama" and c.alive for c in h.world.children.values()), "the replica is spawned"
    report = h.run(h.router.status_report())
    assert report["models"]["A"]["state"] == "loading" and report["replicas"] == []
    assert h.router.ready_replicas() == []
    h.world.release_load("A")
    assert h.run(asyncio.wait_for(load, 10.0)) is True
    report = h.run(h.router.status_report())
    assert [r["model"] for r in report["replicas"]] == ["A"]


def test_metrics_without_a_readable_history_db_keeps_the_gauges(h: Inproc, capsys: pytest.CaptureFixture[str]) -> None:
    """A DB that cannot be opened drops only the loads and history counters, logged once"""
    h.run(asyncio.wait_for(h.send("A"), 10.0))
    h.router._history_db_path = str(h.work_dir) # a directory: sqlite cannot open it
    h.router._history_db_ready = True
    capsys.readouterr()
    first = parse_prometheus(h.run(h.router.metrics_text()))
    second = parse_prometheus(h.run(h.router.metrics_text()))
    for fams in (first, second):
        assert "llama_router_loads_total" not in fams and "llama_router_requests_total" not in fams
        assert {l["model"]: v for _, l, v in fams["llama_router_model_resident"].samples}["A"] == 1
        assert "llamacpp:requests_processing" in fams, "the engines' families stay"
    assert capsys.readouterr().out.count("[ROUTER] /metrics: the history DB cannot be read") == 1


def test_status_without_stats_asks_no_replica(h: Inproc) -> None:
    """stats=False (GET /status?stats=0) lists the models' states and reads nothing from the replicas"""
    h.run(asyncio.wait_for(h.send("A"), 10.0))
    calls: list[str] = []
    orig = h.router.stats._get
    async def counting(ref):
        calls.append(ref.model)
        return await orig(ref)
    h.router.stats._get = counting
    report = h.run(h.router.status_report(stats=False))
    assert report["replicas"] is None and report["models"]["A"]["state"] == "ready" and calls == []
