"""
The router's own GET /status and GET /metrics (P2.8-1)

The route table does not serve the engines' read endpoints, so the router
reads its ready replicas itself (with its key, off the queue and the locks)
and serves the result. With nothing loaded both answer from the router alone
and spawn nothing; with a replica up they carry its live stats and its own
metrics, labelled with the model.
"""

import threading
import time
from pathlib import Path

import httpx
import pytest

from core import tomlw
from core.fake_boot import boot_router, fake_cfg
from engine_stats import parse_prometheus

pytestmark = pytest.mark.contract

MODEL = "FakeModel0-p2"
CHAT = {"model": MODEL, "messages": [{"role": "user", "content": "ping"}]}


def _samples(text: str, name: str) -> dict[tuple[tuple[str, str], ...], float]:
    fam = parse_prometheus(text)[name]
    return {tuple(sorted(labels.items())): value for _, labels, value in fam.samples}


def test_status_and_metrics_with_nothing_loaded(tmp_path: Path) -> None:
    """Every configured model is listed unloaded, no replica, no engine metrics, and nothing is spawned"""
    proc = boot_router(tmp_path, fake_cfg())
    try:
        status = httpx.get(f"{proc.base_url}/status", timeout=10.0)
        assert status.status_code == 200, proc.tail_log()
        body = status.json()
        assert body["status"] == "idle" and body["gpu_status"] == {"0": "idle"}
        assert body["queue"] == {"depth": 0} and body["lease_queue"] == [] and body["replicas"] == []
        assert set(body["models"]) == {"FakeModel0-p2", "FakeModel1-p2"}
        row = body["models"][MODEL]
        assert row == {"state": "unloaded", "engine": "llama.cpp", "gpus": [0], "ports": [], "inflight": 0,
                       "slots": 2, "queued": 0, "idle_s": None, "leases": [],
                       "recent": {"decode_tok_s": None, "decode_n": 0, "prefill_tok_s": None, "prefill_n": 0},
                       # P3-6: fake_cfg's weights do not exist, so nothing is projected; nothing is loaded
                       "footprint": {"projected_vram_mib": None, "measured_vram_p95_mib": None,
                                     "correction": None}}

        metrics = httpx.get(f"{proc.base_url}/metrics", timeout=10.0)
        assert metrics.status_code == 200
        assert metrics.headers["content-type"].startswith("text/plain; version=0.0.4")
        assert _samples(metrics.text, "llama_router_queue_depth") == {(): 0}
        assert _samples(metrics.text, "llama_router_model_resident") == {(("model", "FakeModel0-p2"),): 0,
                                                                         (("model", "FakeModel1-p2"),): 0}
        assert _samples(metrics.text, "llama_router_gpu_status")[(("gpu", "0"), ("status", "idle"))] == 1
        assert "llamacpp:" not in metrics.text and "llama_router_loads_total" not in metrics.text
        assert httpx.get(f"{proc.base_url}/router", timeout=10.0).json()["instances"] == {}, "a read spawned a replica"
    finally:
        proc.stop()


def test_status_and_metrics_with_a_replica_up(tmp_path: Path) -> None:
    """The replica's live stats and engine metrics appear, labelled with the model; the router's counters count"""
    proc = boot_router(tmp_path, fake_cfg())
    try:
        assert httpx.post(f"{proc.base_url}/v1/chat/completions", json=CHAT, timeout=60.0).status_code == 200
        body = httpx.get(f"{proc.base_url}/status", timeout=10.0).json()
        row = body["models"][MODEL]
        assert row["state"] == "ready" and len(row["ports"]) == 1 and row["inflight"] == 0
        assert body["models"]["FakeModel1-p2"]["state"] == "unloaded"
        (replica,) = body["replicas"]
        assert replica["ok"], replica["error"]
        assert (replica["port"], replica["model"], replica["engine"]) == (row["ports"][0], MODEL, "llama.cpp")
        stats = replica["stats"]
        assert stats["phase"] == "idle" and stats["slots"]["total"] == 2 and stats["slots"]["busy"] == 0
        assert stats["totals"]["predicted_tokens"] == 5 and stats["totals"]["prompt_tokens"] == 11

        light = httpx.get(f"{proc.base_url}/status", params={"stats": "0"}, timeout=10.0).json()
        assert light["replicas"] is None and light["models"][MODEL]["state"] == "ready", "?stats=0 keeps the models"

        text = httpx.get(f"{proc.base_url}/metrics", timeout=10.0).text
        port = str(row["ports"][0])
        assert _samples(text, "llamacpp:tokens_predicted_total") == {(("model", MODEL), ("port", port)): 5}
        assert _samples(text, "llama_router_model_resident")[(("model", MODEL),)] == 1
        assert _samples(text, "llama_router_requests_total") == {(("model", MODEL),): 1}
        assert _samples(text, "llama_router_predicted_tokens_total") == {(("model", MODEL),): 5}
        loads = _samples(text, "llama_router_loads_total")
        assert loads == {(("model", MODEL), ("outcome", "ok"), ("trigger", "request")): 1}
        assert text.count("# TYPE llamacpp:tokens_predicted_total counter") == 1
    finally:
        proc.stop()


def _slow_stream(_router_path: Path, models_dir: Path) -> None:
    for model_file in models_dir.glob("*.toml"):
        tomlw.edit(model_file, lambda d: d["args"].__setitem__("fake-stream-s", 3))


def test_status_shows_a_generation_in_flight(tmp_path: Path) -> None:
    """While a stream runs, the router counts it in flight and the replica's slot reads busy"""
    proc = boot_router(tmp_path, fake_cfg(), patch=_slow_stream)
    try:
        def stream() -> None:
            with httpx.stream("POST", f"{proc.base_url}/v1/chat/completions", json={**CHAT, "stream": True},
                              timeout=60.0) as resp:
                for _ in resp.iter_bytes():
                    pass

        t = threading.Thread(target=stream)
        t.start()
        deadline = time.monotonic() + 20.0
        body: dict = {}
        while time.monotonic() < deadline:
            body = httpx.get(f"{proc.base_url}/status", timeout=10.0).json()
            reps = body["replicas"]
            if body["models"][MODEL]["inflight"] == 1 and reps and (reps[0]["stats"] or {}).get("phase") == "generating":
                break # the stats are cached for a second, so the first reads may predate the stream
            time.sleep(0.1)
        assert body["models"][MODEL]["inflight"] == 1, body
        (replica,) = body["replicas"]
        assert replica["inflight"] == 1 and replica["stats"]["slots"]["busy"] == 1
        assert replica["stats"]["phase"] == "generating"
        t.join(30.0)
    finally:
        proc.stop()
