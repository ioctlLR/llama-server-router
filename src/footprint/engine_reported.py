"""
P3-5 engine-reported footprint terms, read off the stats the router already has.

Strata serves every ``INFO k=v`` fact in ``GET /metrics``'s ``engine`` block;
the router already fetches those through ``engine_stats.strata_stats``. This
module turns that block into the MiB terms the fit diff names, with no new
fetch and no reader of the GPU locks. A field is ``None`` when the engine does
not serve the fact (an older engine, the tier off), never 0.

``estimate()`` stays pure: the engine-reported terms (``mib`` None, source
``engine (P3-5)``) are filled in by P3-6's join, not by the estimator.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["EngineReported", "strata_reported"]


@dataclass(frozen=True)
class EngineReported:
    """The engine-reported terms, all MiB, each ``None`` when absent"""

    expert_slots: int | None
    expert_cache_mib: int | None
    vram_free_mib: int | None
    arena_mib: int | None
    context: int | None


def _int(value: object) -> int | None:
    """The value as an int, or None: a bool is not an int, and neither is a float"""
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def strata_reported(stats: dict | None) -> EngineReported:
    """
    The engine-reported terms from a Strata replica's stats.

    Args:
        stats: the dict ``engine_stats.strata_stats`` returns (its
            ``extras["engine"]`` is Strata's ``/metrics`` ``engine`` block),
            or ``None`` while the replica has no stats.

    Returns:
        An ``EngineReported`` with each field ``None`` when the engine block
        is absent or does not serve the fact as an int.
    """
    if not isinstance(stats, dict):
        stats = {}
    extras = stats.get("extras")
    if not isinstance(extras, dict):
        extras = {}
    engine = extras.get("engine")
    if not isinstance(engine, dict):
        engine = {}
    return EngineReported(
        expert_slots=_int(engine.get("expert_slots")),
        expert_cache_mib=_int(engine.get("expert_cache_mib")),
        vram_free_mib=_int(engine.get("vram_free_mib")),
        arena_mib=_int(engine.get("arena_mib")),
        context=_int(engine.get("context")),
    )
