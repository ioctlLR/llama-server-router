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
    # A's q8_0 K cache is smaller than B's f16 one, same weights: the totals, not the rows (they name their model)
    assert report["models"]["A"]["projected"]["totals"]["vram"] < report["models"]["B"]["projected"]["totals"]["vram"]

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


# ---------------------------------------------------------------------------
# P3-6 review 1: one test per defect (docs/reviews/p3-6-review-1.md)
# ---------------------------------------------------------------------------


def test_correction_of_a_two_replica_model_is_per_replica(h: Inproc) -> None:
    """Review 1, finding 1: the sampler's point sums every ready replica's tree,
    while estimate() projects one replica, so a model with instances = 2 whose
    replicas each measure exactly X reads a correction of 2X / projection. Two
    identical replicas must give the same ratio as one."""
    from core.fakeproc import FakeWorld as ProcWorld
    from footprint.sampler import FootprintSampler

    write_inproc_model(h.work_dir, "A", {**h.models["A"], "instances": 2})
    h.run(h.router.reload())
    assert h.router.config.models["A"].instances == 2
    pw = ProcWorld(h.work_dir / "proc", h.work_dir / "sys")
    pw.spawn("A", 9001, 500, vram=40 * MiB)
    pw.spawn("A", 9003, 700, vram=40 * MiB)
    s = FootprintSampler(proc_root=pw.proc_root, sysfs_root=pw.sysfs_root, on_sample=h.router.footprint_sample)
    h.router.footprint_sampler = s
    s.sample(pw.snapshot())
    proj = estimate("A", h.router.config).total("vram")
    row = h.run(h.router.footprint_report())["models"]["A"]
    assert row["measured"]["replicas"] == 2
    assert row["correction"]["vram"] == pytest.approx(40.0 / proj), (
        "each replica measures 40 MiB against a one-replica projection; the correction compares the "
        f"two replicas' sum with one replica's projection ({row['correction']['vram']:.4f} vs {40.0 / proj:.4f})")


def test_strata_engine_reported_experts_join_the_projection(h: Inproc) -> None:
    """Review 1, finding 2: P3-5 leaves the Strata expert cache's VRAM term
    (mib None, source "engine (P3-5)") to "P3-6's join". The report serves
    engine_reported beside the projection but never joins it, so the
    projection, its VRAM total, /status's projected_vram_mib and the
    correction's denominator all leave out a cache the engine reports (512 MiB
    from the fake) and the measured VRAM includes."""
    native = dense_gguf(h.work_dir / "s-native.gguf")
    (h.work_dir / "strata" / "S.json").write_text(json.dumps(
        {"model_name": "S", "args": ["--native", str(native), "--expert-cache", "64"]}))
    h.run(h.router.reload())
    h.send("S")
    row = h.run(h.router.footprint_report())["models"]["S"]
    assert row["projected_error"] is None, row["projected_error"]
    assert row["engine_reported"] and row["engine_reported"][0]["expert_cache_mib"] == 512
    experts = [t for t in row["projected"]["terms"] if t["name"] == "experts" and t["tier"] == "vram"]
    assert len(experts) == 1
    assert experts[0]["mib"] == 512, (
        f"the engine reports a 512 MiB expert cache; the projection's experts/vram term is {experts[0]['mib']!r}")
    unjoined = estimate("S", h.router.config).total("vram")
    assert row["projected"]["totals"]["vram"] == pytest.approx(unjoined + 512)


def test_a_reload_starts_the_correction_at_the_swap(h: Inproc) -> None:
    """Review 1, finding 3: LLMRouter.reload() forgets the affected models only
    after Scheduler.reload() returns, which is after every affected resident
    model has been loaded again. A sample of a model's new replica taken while
    the reload is still loading another model is folded into the old config's
    EWMA (mixing the two shapes), and then dropped with it. The new config's
    samples must start the correction from the swap and survive the reload."""
    h.send("A")
    h.send("B")
    h.router.footprint_sample("A", {"t": 1.0, "vram_bytes": 40 * MiB, "anon_bytes": 0, "mapped_bytes": 0})
    assert h.run(h.router.footprint_report())["models"]["A"]["correction"]["samples"] == 1

    for mid in ("A", "B"):
        write_inproc_model(h.work_dir, mid, {**h.models[mid], "args": {"model": str(h.weights), "ctk": "q8_0"}})
    h.world.hold_load("B")
    task = h.loop.create_task(h.router.reload())
    h.run(h.world.loads_parked("B"))  # A is back on the new config; B's reload is still loading
    try:
        assert h.router.model_ports("A"), "A is loaded again before B"
        proj = estimate("A", h.router.config).total("vram")  # the new config's (q8_0 K cache)
        h.router.footprint_sample("A", {"t": 2.0, "vram_bytes": 80 * MiB, "anon_bytes": 0, "mapped_bytes": 0})
        during = h.run(h.router.footprint_report())["models"]["A"]["correction"]
    finally:
        h.world.release_load("B")
        result = h.run(task)
    assert not result.rolled_back
    after = h.run(h.router.footprint_report())["models"]["A"]["correction"]
    expected = {"vram": pytest.approx(80.0 / proj), "samples": 1}
    assert during == expected, f"mid-reload, the new replica's sample was folded into the old EWMA: {during}"
    assert after == expected, f"the new config's sample did not survive the reload: {after}"


# ---------------------------------------------------------------------------
# P3-6 review 2: one test per defect (docs/reviews/p3-6-review-2.md)
# ---------------------------------------------------------------------------


def test_status_footprint_compares_a_two_replica_model_like_with_like(h: Inproc) -> None:
    """Review 2, finding 1: the round-1 fix made the correction per replica, but
    /status's block still sets one replica's projection beside the p95 of the
    replicas' sum, so a two-replica model whose replicas each measure exactly
    40 MiB reads twice its projection there while its correction says 40/proj.
    The block's two numbers must compare like with like: their ratio is the
    correction."""
    from core.fakeproc import FakeWorld as ProcWorld
    from footprint.sampler import FootprintSampler

    write_inproc_model(h.work_dir, "A", {**h.models["A"], "instances": 2})
    h.run(h.router.reload())
    pw = ProcWorld(h.work_dir / "proc", h.work_dir / "sys")
    pw.spawn("A", 9001, 500, vram=40 * MiB)
    pw.spawn("A", 9003, 700, vram=40 * MiB)
    s = FootprintSampler(proc_root=pw.proc_root, sysfs_root=pw.sysfs_root, on_sample=h.router.footprint_sample)
    h.router.footprint_sampler = s
    s.sample(pw.snapshot())
    fp = h.run(h.router.status_report())["models"]["A"]["footprint"]
    assert fp["correction"] == pytest.approx(40.0 / fp["projected_vram_mib"])
    assert fp["measured_vram_p95_mib"] / fp["projected_vram_mib"] == pytest.approx(fp["correction"]), (
        f"/status sets measured {fp['measured_vram_p95_mib']} MiB (both replicas) beside projected "
        f"{fp['projected_vram_mib']:.2f} MiB (one replica)")


def test_a_ready_replica_holding_no_vram_does_not_fold_a_zero(h: Inproc) -> None:
    """Review 2, finding 2 (round 1's nitpick 3): a ready replica whose worker
    has exited under its live supervisor (llama-server's router mode keeps the
    supervisor up and only flags the failure) is still ready and alive to the
    scheduler, so every 5 s sample measures 0 VRAM for it and folds a ratio of
    0 into the EWMA: 20 % of the correction per sample, about 93 % in a minute,
    for a fault of the replica, not of the estimate. A sample whose trees hold
    no VRAM is not a measurement of the projection and must leave the
    correction as it was."""
    from core.fakeproc import FakeWorld as ProcWorld
    from footprint.sampler import FootprintSampler

    pw = ProcWorld(h.work_dir / "proc", h.work_dir / "sys")
    pw.spawn("A", 9001, 500, vram=40 * MiB)
    s = FootprintSampler(proc_root=pw.proc_root, sysfs_root=pw.sysfs_root, on_sample=h.router.footprint_sample)
    h.router.footprint_sampler = s
    s.sample(pw.snapshot())
    before = h.run(h.router.footprint_report())["models"]["A"]["correction"]
    assert before is not None and before["vram"] > 0
    pw.worker_exits(9001)  # the supervisor stays: the replica is still ready and alive
    s.sample(pw.snapshot())
    assert s.report()["models"]["A"]["vram_bytes"]["last"] == 0
    after = h.run(h.router.footprint_report())["models"]["A"]["correction"]
    assert after == before, f"a 0 VRAM sample was folded in as a ratio of 0: {before} -> {after}"


# ---------------------------------------------------------------------------
# P3-6 review 3: one test per defect (docs/reviews/p3-6-review-3.md)
# ---------------------------------------------------------------------------


def test_metrics_footprint_compares_a_two_replica_model_like_with_like(h: Inproc) -> None:
    """Review 3, finding 1: round 2 made /status's measured VRAM per replica, but
    /metrics still exports the replicas' sum as llama_router_footprint_measured_mib
    beside one replica's llama_router_footprint_projected_mib, with no replica
    count to divide by, so a panel of measured / projected reads twice the
    correction gauge for a two-replica model. The gauges must compare like with
    like, as /status now does: measured / projected is the correction."""
    from core.fakeproc import FakeWorld as ProcWorld
    from footprint.sampler import FootprintSampler

    write_inproc_model(h.work_dir, "A", {**h.models["A"], "instances": 2})
    h.run(h.router.reload())
    pw = ProcWorld(h.work_dir / "proc", h.work_dir / "sys")
    pw.spawn("A", 9001, 500, vram=40 * MiB)
    pw.spawn("A", 9003, 700, vram=40 * MiB)
    s = FootprintSampler(proc_root=pw.proc_root, sysfs_root=pw.sysfs_root, on_sample=h.router.footprint_sample)
    h.router.footprint_sampler = s
    s.sample(pw.snapshot())
    fams = parse_prometheus(h.run(h.router.metrics_text()))

    def gauge(name: str, **labels: str) -> float:
        found = [v for _, l, v in fams[name].samples if all(l.get(k) == want for k, want in labels.items())]
        assert len(found) == 1, (name, labels, found)
        return found[0]

    projected = gauge("llama_router_footprint_projected_mib", model="A", tier="vram")
    measured = gauge("llama_router_footprint_measured_mib", model="A", tier="vram", stat="last")
    correction = gauge("llama_router_footprint_correction", model="A")
    assert correction == pytest.approx(40.0 / projected)
    assert measured / projected == pytest.approx(correction), (
        f"/metrics exports measured {measured} MiB (both replicas) beside projected {projected:.2f} MiB (one replica)")


# ---------------------------------------------------------------------------
# P3-6 review 4: one test per defect (docs/reviews/p3-6-review-4.md)
# ---------------------------------------------------------------------------


def test_metrics_measured_host_and_mapped_are_per_replica_like_the_projection(h: Inproc) -> None:
    """Review 4, finding 1: llama_router_footprint_measured_mib is per replica for
    tier="vram" but the replicas' sum for "host" and "mapped", in one family,
    beside a projected_mib family that is one replica's on every tier. Each
    replica's anon memory is its own, so the sum is instances x the projection's
    unit; and mapped is RssFile per process, so the sum counts the one shared
    weights file once per replica (more page cache than exists). Every tier of
    the measured gauge is per replica, as the projection is."""
    from core.fakeproc import FakeWorld as ProcWorld
    from footprint.sampler import FootprintSampler

    write_inproc_model(h.work_dir, "A", {**h.models["A"], "instances": 2})
    h.run(h.router.reload())
    pw = ProcWorld(h.work_dir / "proc", h.work_dir / "sys")
    pw.spawn("A", 9001, 500, vram=40 * MiB)
    pw.spawn("A", 9003, 700, vram=40 * MiB)
    s = FootprintSampler(proc_root=pw.proc_root, sysfs_root=pw.sysfs_root, on_sample=h.router.footprint_sample)
    h.router.footprint_sampler = s
    s.sample(pw.snapshot())
    window = s.report()["models"]["A"]
    assert window["replicas"] == 2
    fams = parse_prometheus(h.run(h.router.metrics_text()))
    for tier, key in (("vram", "vram_bytes"), ("host", "anon_bytes"), ("mapped", "mapped_bytes")):
        found = [v for _, l, v in fams["llama_router_footprint_measured_mib"].samples
                 if l["model"] == "A" and l["tier"] == tier and l["stat"] == "last"]
        assert len(found) == 1
        per_replica = window[key]["last"] / 2 / MiB
        assert found[0] == pytest.approx(per_replica), (
            f"tier {tier}: the gauge reads {found[0]:.4f} MiB, one replica holds {per_replica:.4f} MiB "
            f"(the sum is {window[key]['last'] / MiB:.4f})")


def test_an_unload_and_a_stop_persist_the_footprint(h: Inproc) -> None:
    """A model's window and estimate outlive the process: a row per unload (linked to it and its load) and per stop"""
    import sqlite3
    from core.fakeproc import FakeWorld as ProcWorld
    from footprint.sampler import FootprintSampler

    pw = ProcWorld(h.work_dir / "proc", h.work_dir / "sys")
    pw.spawn("A", 9001, 500, vram=40 * MiB)
    pw.spawn("B", 9002, 600, vram=50 * MiB)
    s = FootprintSampler(proc_root=pw.proc_root, sysfs_root=pw.sysfs_root, on_sample=h.router.footprint_sample)
    h.router.footprint_sampler = s
    s.sample(pw.snapshot())
    h.send("A"); h.send("B")
    h.run(h.router.unload_model("A"))
    h.run(h.router.stop()) # B is resident: a stop row; A, already unloaded, gets none
    db = sqlite3.connect(h.router._history_db_path)
    db.row_factory = sqlite3.Row
    rows = {r["model"]: r for r in db.execute("SELECT * FROM footprint")}
    assert set(rows) == {"A", "B"}
    a, b = rows["A"], rows["B"]
    assert a["trigger"] == "unload" and a["unload_id"] == db.execute("SELECT id FROM unloads WHERE model = 'A'").fetchone()[0]
    assert a["load_id"] == db.execute("SELECT max(id) FROM loads WHERE model = 'A'").fetchone()[0]
    assert a["vram_p95_mib"] == pytest.approx(40.0) and a["samples"] == 1
    assert a["projected_vram_mib"] == pytest.approx(estimate("A", h.router.config).total("vram"))
    assert json.loads(a["projected"])["model"] == "A" and json.loads(a["measured"])["samples"] == 1
    assert b["trigger"] == "stop" and b["unload_id"] is None and b["vram_p95_mib"] == pytest.approx(50.0)
