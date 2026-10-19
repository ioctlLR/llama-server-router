"""
scripts/thrash-test.py (P2.9): the arm names, the router.toml edit, the gap source and the waste summary

The arms and the summary are pure; the gap source reads a history DB written
here. The users themselves need a router with real prompt caches (the fake's
cache_n is always 0), so they are exercised only on the box.
"""

from __future__ import annotations

import argparse
import importlib.util
import sqlite3
import tomllib
from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.unit

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "thrash-test.py"


def _load() -> Any:
    spec = importlib.util.spec_from_file_location("thrash_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tt = _load()
A, B = "Big", "Other"


def test_arm_names() -> None:
    assert tt.parse_arm("off") == tt.Arm("off", 0.0, 0.0)
    assert tt.parse_arm("g5c120") == tt.Arm("g5c120", 5.0, 120.0)
    assert tt.parse_arm("g0.5c45") == tt.Arm("g0.5c45", 0.5, 45.0)
    for bad in ("g5", "c120", "g5c0", "5c120"):
        with pytest.raises(argparse.ArgumentTypeError):
            tt.parse_arm(bad)


def test_knobs_replace_old_lines_and_leave_the_rest() -> None:
    text = ('[router]\napi_port = 1\nEVICTION_GRACE = 60.0 # old\nllm_base_port = 2\n\n'
            '[engines.x]\ntype = "llama.cpp"\nEVICTION_GRACE_NOTE = "kept"\n')
    new = tt.set_knobs(text, 5.0, 120.0)
    doc = tomllib.loads(new)
    assert doc["router"] == {"api_port": 1, "llm_base_port": 2, "EVICTION_COOLDOWN": 120.0, "EVICTION_GRACE": 5.0}
    assert doc["engines"]["x"]["EVICTION_GRACE_NOTE"] == "kept"
    assert "# old" not in new
    assert tt.set_knobs(new, 5.0, 120.0) == new # idempotent: one pair of lines, under the header


def test_knobs_need_a_router_table() -> None:
    with pytest.raises(ValueError):
        tt.set_knobs('[engines.x]\ntype = "llama.cpp"\n', 5.0, 120.0)


def test_gaps_are_per_model_capped_and_leave_out_the_test_key(tmp_path: Path) -> None:
    db_path = tmp_path / "history.db"
    db = sqlite3.connect(db_path)
    db.execute("CREATE TABLE history (model TEXT, request_time REAL, response_time REAL, key_name TEXT)")
    rows = []
    for i in range(60): # model M: requests 10 s apart, each 2 s long -> 8 s gaps
        rows.append(("M", 10.0 * i, 10.0 * i + 2, None))
    for i in range(60): # model N: 500 s apart -> capped
        rows.append(("N", 500.0 * i, 500.0 * i + 1, "pi"))
    for i in range(60): # the test's own rows: 0 s gaps, left out
        rows.append(("M", 5.0 + 10.0 * i, 6.0 + 10.0 * i, "thrash"))
    db.executemany("INSERT INTO history VALUES (?, ?, ?, ?)", rows)
    db.commit()
    db.close()
    gaps = tt.history_gaps(db_path, 180.0, "thrash")
    assert sorted(set(gaps)) == [8.0, 180.0] and len(gaps) == 59 + 59
    with pytest.raises(SystemExit): # under 100 gaps is too few to draw from
        tt.history_gaps(_one_model_db(tmp_path), 180.0, "thrash")


def _one_model_db(tmp_path: Path) -> Path:
    path = tmp_path / "small.db"
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE history (model TEXT, request_time REAL, response_time REAL, key_name TEXT)")
    db.executemany("INSERT INTO history VALUES (?, ?, ?, ?)", [("M", float(i), i + 0.5, None) for i in range(50)])
    db.commit()
    db.close()
    return path


def _row(user: str, model: str, turn: int, t_send: float, t_done: float, **kw: Any) -> Any:
    defaults = dict(status=200, prompt_n=1000, cache_n=0, predicted_n=100, prompt_ms=1000.0, predicted_ms=1000.0)
    defaults.update(kw)
    return tt.Row("g5c120", "pair", user, model, 1, turn, t_send, t_done, **defaults)


def test_lost_cache_counts_only_turns_whose_model_was_swapped_out() -> None:
    rows = [
        _row("A", A, 0, 0.0, 10.0),
        _row("A", A, 1, 11.0, 20.0, cache_n=900, expected_prefix=1100), # kept: 200 missed, no swap -> not lost
        _row("A", A, 2, 30.0, 90.0, cache_n=0, expected_prefix=2100), # A swapped out at 25 -> 2100 lost
        _row("B", B, 0, 21.0, 29.0, prompt_n=2000, prompt_ms=1000.0),
    ]
    loads = [{"model": B, "evicted": [A], "outcome": "ok", "total_s": 16.0, "wait_s": 1.0},
             {"model": A, "evicted": [B], "outcome": "ok", "total_s": 5.0, "wait_s": 0.0},
             {"model": A, "evicted": [], "outcome": "ok", "total_s": 4.0, "wait_s": 0.0}]
    unloads = [{"model": A, "trigger": "swap", "kill_s": 0.5, "ts": 25.0},
               {"model": B, "trigger": "swap", "kill_s": 0.25, "ts": 31.0}]
    s = tt.summarize(tt.parse_arm("g5c120"), "pair", rows, loads, unloads, 3.0, 100.0, [A, B], 0)
    assert s["prefill_tok_s"][A] == pytest.approx(1000.0) # 3000 tokens over 3 s
    assert s["lost_cache_tokens"] == {A: 2100, B: 0}
    t = s["terms"]
    assert t["load_s"] == pytest.approx(15.0 + 5.0) # the load that evicted nothing is not a swap
    assert t["kill_s"] == pytest.approx(0.75)
    assert t["lost_cache_s"] == pytest.approx(2.1)
    assert t["held_idle_s"] == 3.0
    assert s["waste_s"] == pytest.approx(20.0 + 0.75 + 2.1 + 3.0)
    assert s["swaps"] == 2 and s["unexplained_misses"] == 0
    assert s["model_weighted_tok_s"] == pytest.approx((300 / 100 + 100 / 100) / 2)


def test_the_bound_includes_the_waiting_requests_own_prefill() -> None:
    # A's turn 2 waited 60 s: cooldown 30 + longest plain request 10 + longest swap 15 is only 55,
    # but its own cold prefill (5000 tokens at 1000 tok/s) adds 5.
    rows = [
        _row("A", A, 0, 0.0, 10.0, prompt_n=1000, prompt_ms=1000.0),
        _row("A", A, 1, 20.0, 80.0, prompt_n=5000, prompt_ms=5000.0, expected_prefix=1100),
    ]
    loads = [{"model": A, "evicted": [B], "outcome": "ok", "total_s": 15.0, "wait_s": 0.0}]
    unloads = [{"model": A, "trigger": "swap", "kill_s": 0.1, "ts": 25.0}] # during turn 1: it is not a plain request
    s = tt.summarize(tt.parse_arm("g5c30"), "pair", rows, loads, unloads, 0.0, 100.0, [A, B], 0)
    assert s["longest_s"] == 60.0
    assert s["bound_s"] == pytest.approx(30.0 + 10.0 + 15.0 + 5.0)
    assert s["within_bound"] is True
    off = tt.summarize(tt.parse_arm("off"), "pair", rows, loads, unloads, 0.0, 100.0, [A, B], 0)
    assert off["bound_s"] is None and off["within_bound"] is None
