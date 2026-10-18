"""
The engine-reported footprint terms, pinned against the recorded Strata stats

footprint/engine_reported.py reads the facts Strata serves in GET /metrics's
engine block (the router already fetches them through engine_stats.strata_stats,
so there is no new reader here) and turns them into the MiB terms the fit diff
names. If Strata renames an INFO fact, this is the test that should say so.
"""

import json
from pathlib import Path

import pytest

import engine_stats as es
from footprint.engine_reported import strata_reported

pytestmark = pytest.mark.unit

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "engine_stats"


def fixture(name: str) -> str:
    return (FIXTURES / name).read_text()


def stats() -> dict:
    """The dict engine_stats.strata_stats returns for the recorded fixture"""
    return es.strata_stats(json.loads(fixture("strata-metrics.json")),
                           json.loads(fixture("strata-slots.json")))


def test_strata_reported() -> None:
    """The five MiB terms, read off the fixture's engine block"""
    r = strata_reported(stats())
    assert r.expert_slots == 13215
    assert r.expert_cache_mib == 25687
    assert r.vram_free_mib == 510
    assert r.arena_mib == 25760
    assert r.context == 50000


def test_strata_reported_older_engine() -> None:
    """An engine without the newer facts leaves those fields None, not 0"""
    engine = dict(stats()["extras"]["engine"])
    for key in ("vram_free_mib", "arena_mib", "context"):
        engine.pop(key)
    s = stats()
    s["extras"]["engine"] = engine
    r = strata_reported(s)
    assert r.expert_slots == 13215 and r.expert_cache_mib == 25687
    assert r.vram_free_mib is None and r.arena_mib is None and r.context is None


def test_strata_reported_absent_stats() -> None:
    """No stats, empty stats, or no extras/engine: every field is None"""
    for s in (None, {}, {"extras": {}}, {"extras": {"engine": {}}},
              {"extras": {"other": {}}}, {"engine": {"context": 50000}}):
        r = strata_reported(s)
        assert (r.expert_slots, r.expert_cache_mib, r.vram_free_mib,
                r.arena_mib, r.context) == (None, None, None, None, None)


def test_strata_reported_non_int_values() -> None:
    """A string, a bool, or None is not an int: the field stays None"""
    for bad in ("0.55", True, False, None, 13215.0):
        s = stats()
        s["extras"]["engine"] = {"expert_slots": bad}
        r = strata_reported(s)
        assert r.expert_slots is None
        assert r.expert_cache_mib is None and r.vram_free_mib is None


# Review round 1 (2026-10-18). These pin defects found in review; the fixer does not edit them.

def test_strata_reported_malformed_stats_do_not_raise() -> None:
    """extras or engine that is not a dict (None, a string, a list) reads as absent"""
    for s in ({"extras": None}, {"extras": "x"}, {"extras": []}, {"extras": {"engine": None}},
              {"extras": {"engine": "x"}}, {"extras": {"engine": [1]}}, "not a dict"):
        r = strata_reported(s)
        assert (r.expert_slots, r.expert_cache_mib, r.vram_free_mib, r.arena_mib, r.context) == \
            (None, None, None, None, None)
