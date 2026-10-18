"""
P3-6 over HTTP: the footprint served by the running router

Boots the real src/main.py over a fake llama-server (core.fake_boot) with a
fake sysfs (FOOTPRINT_SYSFS_ROOT) and one model whose sparse GGUF the
estimator can read. It pins the wire shapes: GET /router/footprint with
nothing loaded (the projection, the device and unattributed MiB, the
unreadable model's projected_error) and with a replica up (the measured
MiB; no correction, since the fake's 0 VRAM is not folded in), plus the footprint fields on /status and the
llama_router_footprint_* gauges on /metrics.
"""

import json
import time
from pathlib import Path

import httpx
import pytest

from core import tomlw
from core.fake_boot import boot_router, fake_cfg
from core.gguf_sparse import mib, write_sparse
from config import load_config
from engine_stats import parse_prometheus
from footprint.estimate import estimate

pytestmark = pytest.mark.contract

MODEL = "FakeModel0-p2"
OTHER = "FakeModel1-p2"
PDEV = "0000:03:00.0"


def dense_gguf(path: Path) -> Path:
    return write_sparse(path, "llama", kinds=["attention"] * 4, n_vocab=1000,
                        tensors={"token_embd.weight": mib(10.0), "blk.0.ffn_up.weight": mib(20.0)},
                        kv={"attention.head_count": 16, "attention.head_count_kv": 8, "embedding_length": 2048,
                            "attention.key_length": 128, "attention.value_length": 128, "context_length": 8192})


def poll(fn, proc, timeout: float = 15.0):
    """Calls *fn* every 0.25 s until it returns truthy (the sampler runs every 5 s), else fails with the router log"""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = fn()
        if value:
            return value
        time.sleep(0.25)
    raise AssertionError(f"timed out after {timeout}s:\n{proc.tail_log()}")


def test_footprint_served_over_http(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The report, the /status fields and the /metrics gauges, cold and with a replica up"""
    sysfs = tmp_path / "sys"
    d = sysfs / "card0" / "device"
    d.mkdir(parents=True)
    (d / "uevent").write_text("DRIVER=amdgpu\nPCI_SLOT_NAME=0000:03:00.0\n")
    (d / "mem_info_vram_used").write_text("1073741824\n")
    (d / "mem_info_vram_total").write_text("34359738368\n")
    monkeypatch.setenv("FOOTPRINT_SYSFS_ROOT", str(sysfs))

    weights = dense_gguf(tmp_path / "dense.gguf")
    paths: dict[str, Path] = {}

    def patch(router_path: Path, models_dir: Path) -> None:
        paths.update(router=router_path, models=models_dir)
        tomlw.edit(models_dir / f"{MODEL}.toml", lambda d: d["args"].__setitem__("model", str(weights)))

    proc = boot_router(tmp_path, fake_cfg(), patch=patch)
    try:
        base = proc.base_url
        expected = estimate(MODEL, load_config(str(paths["router"]), str(paths["models"])))

        def body():
            r = httpx.get(base + "/router/footprint", timeout=10.0)
            assert r.status_code == 200, (r.status_code, r.text)
            return r.json()

        # the monitor loop's first sample reads the card; until then device is {}
        report = poll(lambda: (b := body())["device"] and b, proc)
        assert report["device"] == {PDEV: {"used_mib": 1024.0, "total_mib": 32768.0}}
        assert report["unattributed"][PDEV] == {"last": 1024.0, "p95": 1024.0, "max": 1024.0}
        m0 = report["models"][MODEL]
        assert m0["projected"] == json.loads(json.dumps(expected.to_dict()))
        assert m0["measured"] is None and m0["correction"] is None and m0["engine_reported"] is None
        m1 = report["models"][OTHER]
        assert m1["projected"] is None and isinstance(m1["projected_error"], str) and m1["projected_error"]

        status = httpx.get(base + "/status", timeout=10.0).json()
        assert status["models"][MODEL]["footprint"] == {
            "projected_vram_mib": pytest.approx(expected.total("vram")),
            "measured_vram_p95_mib": None, "correction": None}
        # /status's top-level footprint: the cards, /router/footprint's shape, with ?stats=0 too
        # (it reads the sampler's window, never a replica), so /dash need poll nothing new
        cards = {"unattributed": report["unattributed"], "device": report["device"]}
        assert status["footprint"] == cards
        light = httpx.get(base + "/status", params={"stats": "0"}, timeout=10.0).json()
        assert light["replicas"] is None and light["footprint"] == cards
        fams = parse_prometheus(httpx.get(base + "/metrics", timeout=10.0).text)
        models = {labels["model"] for _, labels, _ in fams["llama_router_footprint_projected_mib"].samples}
        assert models == {MODEL}

        r = httpx.post(base + "/v1/chat/completions",
                       json={"model": MODEL, "messages": [{"role": "user", "content": "ping"}]}, timeout=60)
        assert r.status_code == 200, proc.tail_log()

        report = poll(lambda: (b := body())["models"][MODEL]["measured"] is not None and b, proc)
        measured = report["models"][MODEL]["measured"]
        assert measured["replicas"] == 1 and measured["samples"] >= 1
        assert measured["vram"] == {"last": 0.0, "p95": 0.0, "max": 0.0}
        assert measured["host"]["last"] > 0
        # the fake holds no GPU memory: a 0 VRAM point measures nothing about the
        # estimate and is not folded in (P3-6 review 2), so there is no correction yet
        assert report["models"][MODEL]["correction"] is None

        status = httpx.get(base + "/status", timeout=10.0).json()
        fp = status["models"][MODEL]["footprint"]
        assert fp["measured_vram_p95_mib"] == 0.0 and fp["correction"] is None
        fams = parse_prometheus(httpx.get(base + "/metrics", timeout=10.0).text)
        measured_samples = [s for s in fams["llama_router_footprint_measured_mib"].samples
                            if s[1]["model"] == MODEL]
        assert len(measured_samples) == 9
        assert "llama_router_footprint_correction" not in fams, "no correction, so no gauge"
    finally:
        proc.stop()
