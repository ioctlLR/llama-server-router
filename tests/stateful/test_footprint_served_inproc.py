"""
P3-6 through the in-process router: the footprint served

The in-process harness runs the real LLMRouter over fake llama.cpp and Strata
children (core.inproc). It pins what the HTTP contract test cannot: the
EWMA correction folded from samples (alpha 0.2), that a reload forgets only
the models its diff touches (an [args] edit touches the model, an [openai]-
only edit touches nothing), a Strata model's engine-reported terms, and the
footprint fields on /status rows and /metrics.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

import pytest

from core.gguf_sparse import mib, write_sparse
from core.inproc import FakeWorld, write_inproc_configs, write_inproc_model
from core import tomlw
from engine_stats import parse_prometheus
from footprint.estimate import estimate
from router import LLMRouter

pytestmark = pytest.mark.stateful

MiB = 1 << 20


def dense_gguf(path: Path) -> Path:
    return write_sparse(path, "llama", kinds=["attention"] * 4, n_vocab=1000,
                        tensors={"token_embd.weight": mib(10.0), "blk.0.ffn_up.weight": mib(20.0)},
                        kv={"attention.head_count": 16, "attention.head_count_kv": 8, "embedding_length": 2048,
                            "attention.key_length": 128, "attention.value_length": 128, "context_length": 8192})


class Inproc:
    def __init__(self) -> None:
        self.work_dir = Path(tempfile.mkdtemp(prefix="inproc-footprint-"))
        self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)
        self.world = FakeWorld()
        self.weights = dense_gguf(self.work_dir / "dense.gguf")
        self.models = {"A": {"instances": 1, "gpus": [0], "args": {"model": str(self.weights)}},
                       "B": {"instances": 1, "gpus": [1], "args": {"model": str(self.weights)}},
                       "S": {"instances": 1, "gpus": [2], "engine": "strata"}}
        self.router_path, self.models_dir = write_inproc_configs(self.work_dir, self.models, settings={"NUM_GPUS": 3})
        self.router = LLMRouter(str(self.router_path), str(self.models_dir),
                                spawner=self.world.spawn, transport=self.world.transport)
        self.router._history_db_path = str(self.work_dir / "history.db")
        self.run(self.router.start())

    def run(self, coro: Any) -> Any:
        return self.loop.run_until_complete(coro)

    def send(self, model: str) -> Any:
        body = {"model": model, "messages": [{"role": "user", "content": "ping"}]}
        fut = self.run(self.router.add_request({"path": "/v1/chat/completions", "method": "POST", "body": json.dumps(body),
            "headers": {"content-type": "application/json"}, "is_streaming": False, "model": model}))
        return self.run(fut)

    def close(self) -> None:
        try:
            self.world.release_all(); self.run(self.router.stop())
        finally:
            pending = [t for t in asyncio.all_tasks(self.loop) if not t.done()]
            for t in pending: t.cancel()
            if pending: self.run(asyncio.gather(*pending, return_exceptions=True))
            self.loop.close(); shutil.rmtree(self.work_dir, ignore_errors=True)


@pytest.fixture
def h():
    harness = Inproc()
    try: yield harness
    finally: harness.close()


def test_no_sampler_serves_the_projection_only(h: Inproc) -> None:
    """With no sampler the report is the projection: measured and correction None, no unattributed, no device"""
    report = h.run(h.router.footprint_report())
    assert set(report["models"]) == {"A", "B", "S"}
    row = report["models"]["A"]
    assert row["projected"] == json.loads(json.dumps(estimate("A", h.router.config).to_dict()))
    assert row["projected_error"] is None
    assert row["measured"] is None and row["correction"] is None and row["engine_reported"] is None
    assert report["unattributed"] == {} and report["device"] == {}


def test_correction_is_the_ewma_of_the_vram_ratios(h: Inproc) -> None:
    """Two samples fold into the alpha-0.2 EWMA of vram over the projection, per model"""
    proj = estimate("A", h.router.config).total("vram")
    h.router.footprint_sample("A", {"t": 1.0, "vram_bytes": 40 * MiB, "anon_bytes": 0, "mapped_bytes": 0})
    h.router.footprint_sample("A", {"t": 2.0, "vram_bytes": 60 * MiB, "anon_bytes": 0, "mapped_bytes": 0})
    ewma = 0.2 * (60.0 / proj) + 0.8 * (40.0 / proj)
    report = h.run(h.router.footprint_report())
    assert report["models"]["A"]["correction"] == {"vram": pytest.approx(ewma), "samples": 2}
    assert report["models"]["B"]["correction"] is None


def test_reload_forgets_only_the_affected_models(h: Inproc) -> None:
    """An [args] edit forgets its model's samples and correction; an [openai]-only edit forgets nothing"""
    from core.fakeproc import FakeWorld as ProcWorld
    from footprint.sampler import FootprintSampler

    pw = ProcWorld(h.work_dir / "proc", h.work_dir / "sys")
    pw.spawn("A", 9001, 500, vram=40 * MiB)
    pw.spawn("B", 9002, 600, vram=40 * MiB)
    s = FootprintSampler(proc_root=pw.proc_root, sysfs_root=pw.sysfs_root, on_sample=h.router.footprint_sample)
    h.router.footprint_sampler = s
    s.sample(pw.snapshot())
    assert set(s.report()["models"]) >= {"A", "B"}
    assert s.report()["models"]["A"]["vram_bytes"]["last"] is not None
    report = h.run(h.router.footprint_report())
    assert report["models"]["A"]["correction"] is not None
    assert report["models"]["B"]["correction"] is not None
    b_correction = report["models"]["B"]["correction"]

    write_inproc_model(h.work_dir, "A", {**h.models["A"], "args": {"model": str(h.weights), "ctk": "q8_0"}})
    h.run(h.router.reload())
    assert "A" not in s.report()["models"] and "B" in s.report()["models"]
    report = h.run(h.router.footprint_report())
    assert report["models"]["A"]["correction"] is None and report["models"]["A"]["measured"] is None
    assert report["models"]["B"]["correction"] == b_correction
    # nothing derived from the config outlives the reload: the projection is the new config's (q8_0 K cache)
    assert report["models"]["A"]["projected"] == json.loads(json.dumps(estimate("A", h.router.config).to_dict()))
    assert report["models"]["A"]["projected"] != report["models"]["B"]["projected"]

    tomlw.edit(h.models_dir / "B.toml", lambda d: d.__setitem__("openai", {"context_length": 4096}))
    h.run(h.router.reload())
    assert "B" in s.report()["models"]
    assert h.run(h.router.footprint_report())["models"]["B"]["correction"] == b_correction


def test_strata_engine_reported_terms(h: Inproc) -> None:
    """A ready Strata replica's engine-reported terms are served per port; llama.cpp's are None"""
    h.send("S")
    port = h.router.model_ports("S")[0]
    report = h.run(h.router.footprint_report())
    assert report["models"]["S"]["engine_reported"] == [
        {"port": port, "expert_slots": 64, "expert_cache_mib": 512,
         "vram_free_mib": None, "arena_mib": None, "context": None}]
    assert report["models"]["A"]["engine_reported"] is None


def test_status_rows_and_metrics_carry_the_footprint(h: Inproc) -> None:
    """/status rows carry the three footprint fields and /metrics the projected gauges per tier"""
    rows = h.run(h.router.status_report())["models"]
    for row in rows.values():
        assert set(row["footprint"]) == {"projected_vram_mib", "measured_vram_p95_mib", "correction"}
    assert rows["A"]["footprint"]["projected_vram_mib"] == pytest.approx(estimate("A", h.router.config).total("vram"))
    fams = parse_prometheus(h.run(h.router.metrics_text()))
    tiers = {labels["tier"] for _, labels, _ in fams["llama_router_footprint_projected_mib"].samples
             if labels["model"] == "A"}
    assert tiers == {"vram", "host", "mapped"}
