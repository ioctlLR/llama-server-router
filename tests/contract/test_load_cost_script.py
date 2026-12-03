"""
scripts/benchmark-load-cost.py (P3.5) against the real router over the fake llama-server

The script's main runs with its production Http (urllib against the router)
and injected page-cache calls, so nothing is dropped from this host's cache:
every cycle unloads and loads through the admin routes and reads back the
rows it wrote (a loads row, trigger explicit; an unloads row, trigger
unload), a cold cycle drops exactly the model's files between the two, and
--report-only builds the same table from the router's rows without loading.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from core.fake_boot import RouterProcess

pytestmark = pytest.mark.contract

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "benchmark-load-cost.py"
M0, M1 = "FakeModel0-p2", "FakeModel1-p2"  # both on GPU 0: loading one evicts the other


def _load() -> Any:
    spec = importlib.util.spec_from_file_location("benchmark_load_cost", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


blc = _load()


def test_cycles_record_a_row_per_operation_and_write_the_table(fake_router: RouterProcess, tmp_path: Path,
                                                                capsys: pytest.CaptureFixture[str]) -> None:
    dropped: list[list[str]] = []

    def drop(paths: list[Path]) -> list[str]:
        dropped.append([str(p) for p in paths])
        return []

    def residency(paths: list[Path]) -> tuple[int, int, list[str]]:
        return 0, 100, []

    code = blc.main(["--instance-url", fake_router.base_url, "--config", str(fake_router.work_dir / "router.toml"),
                     "--cycles", "2", "--output-dir", str(tmp_path), M0, M1], drop=drop, residency=residency)
    assert code == 0, fake_router.tail_log()
    out, = tmp_path.glob("benchmark-load-cost-*.json")
    records = json.loads(out.read_text())["cycles"]
    # The fake models are mmap'd llama.cpp models (no lm key): a warm and a cold cycle per round.
    assert [(r["model"], r["kind"], r["cycle"]) for r in records] == [
        (m, k, i) for m in (M0, M1) for i in range(2) for k in ("warm", "cold")]
    for r in records:
        assert r["error"] is None
        assert (r["load"]["model"], r["load"]["trigger"], r["load"]["outcome"]) == (r["model"], "explicit", "ok")
        assert (r["unload"]["model"], r["unload"]["trigger"]) == (r["model"], "unload")
        assert isinstance(r["load"]["wait_s"], (int, float))
    assert len({r["load"]["id"] for r in records}) == len(records)  # each cycle its own row
    # One drop per cold cycle, of exactly the model's files (its preset's weights).
    assert dropped == [["/models/fake0.gguf"]] * 2 + [["/models/fake1.gguf"]] * 2
    table = capsys.readouterr().out
    assert f"| {M0} |" in table and f"| {M1} |" in table
    assert out.with_suffix(".md").read_text() == table


def test_report_only_reads_the_rows_and_loads_nothing(fake_router: RouterProcess,
                                                      capsys: pytest.CaptureFixture[str]) -> None:
    resp = httpx.post(f"{fake_router.base_url}/models/load", json={"model": M0}, timeout=60.0)
    assert resp.status_code == 200, fake_router.tail_log()
    before = httpx.get(f"{fake_router.base_url}/router/loads?limit=0", timeout=30.0).json()
    code = blc.main(["--instance-url", fake_router.base_url, "--config", str(fake_router.work_dir / "router.toml"),
                     "--report-only"])
    assert code == 0
    assert httpx.get(f"{fake_router.base_url}/router/loads?limit=0", timeout=30.0).json() == before
    assert f"| {M0} |" in capsys.readouterr().out


def test_an_unknown_model_is_a_usage_error(fake_router: RouterProcess) -> None:
    assert blc.main(["--instance-url", fake_router.base_url, "--config", str(fake_router.work_dir / "router.toml"),
                     "NoSuchModel"]) == 2
