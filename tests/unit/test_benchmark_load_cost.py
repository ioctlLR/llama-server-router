"""
scripts/benchmark-load-cost.py (P3.5): the cost table and the residency classes

The table is built from hand-written rows shaped like /router/loads' and
/router/unloads': cost is total_s - wait_s, a row's class is its page-cache
residency at the decision for an mmap'd llama.cpp model and "any" otherwise,
and rows recorded before the wait_s split are left out and counted. The cycles
themselves run against the fake router in tests/contract/test_benchmark_load_cost.py.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

from config import load_config
from core import tomlw

pytestmark = pytest.mark.unit

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "benchmark-load-cost.py"
GIB = 1024 ** 3


def _load() -> Any:
    spec = importlib.util.spec_from_file_location("benchmark_load_cost", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


blc = _load()


@pytest.fixture
def config(tmp_path: Path) -> Any:
    """Mapped (load mode unset) on vk, Coder (lm = none) on rocm, Flash on Strata"""
    (tmp_path / "models").mkdir()
    tomlw.write(tmp_path / "models" / "Mapped.toml", {"engine": "vk", "args": {"model": "/m.gguf", "np": 1}})
    tomlw.write(tmp_path / "models" / "Coder.toml",
                {"engine": "rocm", "args": {"model": "/c.gguf", "np": 1, "lm": "none"}})
    strata_json = tmp_path / "Flash.json"
    strata_json.write_text(json.dumps({"model_name": "Flash", "args": ["--native", "/n.gguf"]}))
    tomlw.write(tmp_path / "models" / "Flash.toml", {"engine": "strata", "config": str(strata_json)})
    tomlw.write(tmp_path / "router.toml", {
        "router": {"llm_base_port": 30000},
        "engines": {"vk": {"type": "llama.cpp", "binary": "/bin/llama-server"},
                    "rocm": {"type": "llama.cpp", "binary": "/bin/llama-server-rocm"},
                    "strata": {"type": "strata", "venv": "/fake/venv"}},
    })
    return load_config(str(tmp_path / "router.toml"))


def load_row(model: str, total_s: float, wait_s: float | None, resident: float = 1.0, *,
             gib: float = 10.0, outcome: str = "ok", **extra: Any) -> dict[str, Any]:
    size = int(gib * GIB)
    return {"model": model, "engine": "llama.cpp", "outcome": outcome, "trigger": "explicit",
            "total_s": total_s, "wait_s": wait_s, "spawn_s": 0.5, "load_s": 3.0, "evict_s": None,
            "cache_resident_bytes": int(size * resident), "cache_total_bytes": size, **extra}


def rows_of(table: str) -> list[list[str]]:
    return [[c.strip() for c in line.strip("|").split("|")] for line in table.splitlines()
            if line.startswith("|") and not line.startswith("|---")]


def test_only_an_mmapped_llama_cpp_model_has_a_cold_cycle(config: Any) -> None:
    assert blc.is_mmapped(config, "Mapped")
    assert not blc.is_mmapped(config, "Coder")  # lm = none reads its weights in
    assert not blc.is_mmapped(config, "Flash")


@pytest.mark.parametrize(("resident", "cls"), [(1.0, "warm"), (0.9, "warm"), (0.5, "partial"),
                                               (0.1, "cold"), (0.0, "cold")])
def test_residency_classes_an_mmapped_row(resident: float, cls: str) -> None:
    assert blc.residency_class(load_row("Mapped", 5.0, 0.0, resident), mmapped=True) == cls


def test_a_row_whose_files_the_router_could_not_read_is_unread() -> None:
    assert blc.residency_class(load_row("Mapped", 5.0, 0.0, gib=0.0), mmapped=True) == "unread"


def test_residency_is_no_class_where_it_is_no_signal() -> None:
    assert blc.residency_class(load_row("Flash", 20.0, 0.0, 0.0), mmapped=False) == "any"


def test_cost_takes_the_wait_out_and_groups_by_engine_model_and_class(config: Any) -> None:
    loads = [
        load_row("Mapped", 9.0, 4.0, 1.0),   # warm, cost 5
        load_row("Mapped", 7.0, 0.0, 1.0),   # warm, cost 7
        load_row("Mapped", 30.0, 0.0, 0.0),  # cold, cost 30
        load_row("Flash", 25.0, 5.0, 0.0, gib=40.0),  # any, cost 20
    ]
    unloads = [{"model": "Mapped", "outcome": "ok", "kill_s": 0.4},
               {"model": "Mapped", "outcome": "ok", "kill_s": 0.8},
               {"model": "Mapped", "outcome": "cancelled", "kill_s": 9.0}]
    table = blc.cost_table(loads, unloads, config)
    rows = rows_of(table)
    detail = {(r[0], r[1], r[2]): r for r in rows if len(r) == 12 and r[0] != "engine"}
    warm = detail[("vk", "Mapped", "warm")]
    assert warm[3] == "2" and warm[4] == "6.00" and warm[5] == "5.00-7.00"
    assert warm[6] == "0.60"  # 6 s over 10 GiB
    assert warm[10] == "2.00"  # median wait
    assert warm[11] == "0.60"  # median of the ok kills only
    assert detail[("vk", "Mapped", "cold")][4] == "30.00"
    assert detail[("strata", "Flash", "any")][4] == "20.00"
    summary = {(r[0], r[1]): r for r in rows if len(r) == 6 and r[0] != "engine"}
    assert summary[("vk", "warm")][2:5] == ["2", "1", "6.00"]
    assert summary[("strata", "any")][5] == "0.50"


def test_rows_without_wait_s_and_failed_rows_are_left_out(config: Any) -> None:
    loads = [load_row("Mapped", 9.0, None), load_row("Mapped", 5.0, 1.0),
             load_row("Mapped", 99.0, 0.0, outcome="failed")]
    table = blc.cost_table(loads, [], config)
    detail = [r for r in rows_of(table) if len(r) == 12 and r[0] == "vk"]
    assert [r[3] for r in detail] == ["1"]
    assert "1 ok load row(s) without wait_s" in table


def test_a_model_no_longer_configured_is_listed_under_its_rows_engine(config: Any) -> None:
    table = blc.cost_table([load_row("Gone", 5.0, 0.0)], [], config)
    assert ["llama.cpp", "Gone", "any"] == rows_of(table)[1][:3]
