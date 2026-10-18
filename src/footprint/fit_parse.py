"""
P3-5 llama.cpp fit-oracle parser: ``parse(text) -> Fit``.

Turns a ``llama-fit-params`` run (the router's oracle for what the weights
and KV really take, P3-7) into the ``Fit`` the fit diff names: the projected
line, one row per device from the ``common_memory_breakdown_print`` table,
the Host row, and the no-oracle case. The table's columns are renamed to the
estimator's terms: model -> weights, context -> kv, compute -> compute,
unaccounted -> unaccounted.

``failed to fit params to free device memory: <reason>`` (what every deployed
worker logs under ``ngl = 99``; the line also reaches the router's stderr
tail) is "no oracle data", not an error: ``no_oracle`` True with the reason
after that colon. Lines may carry the router's ``[pid] `` echo and llama.cpp's
``<t.tt.ttt.ttt> <L> `` prefix; both are stripped. Never raises.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

__all__ = ["DeviceFit", "Fit", "parse"]

_PID = re.compile(r"^\[\d+\] ?")
_TS = re.compile(r"^\d+\.\d+\.\d+\.\d+ [A-Z] ")
# The table rows carry the "common_memory_breakdown_print: " prefix, so the
# match is a search, not anchored at the line start. The printer left-pads
# every number column to its widest cell, so any token boundary is a run of
# spaces, not a single one.
_DEVICE = re.compile(
    r"\|\s+- (.+?)\s*\|\s*(-?\d+)\s*=\s*(-?\d+)\s*\+\s*\(\s*(-?\d+)\s*=\s*(-?\d+)"
    r"\s*\+\s*(-?\d+)\s*\+\s*(-?\d+)\s*\)\s*\+\s*(-?\d+)\s*\|$")
# The Host row's first number is the total, not a term.
_HOST = re.compile(
    r"\|\s+- Host\s*\|\s*(-?\d+)\s*=\s*(-?\d+)\s*\+\s+(-?\d+)\s*\+\s+(-?\d+)\s*\|$")
_PROJECTED = re.compile(
    r"projected to use (\d+) MiB of device memory vs\. (\d+) MiB of free device memory")
_ABORT = re.compile(r"failed to fit params to free device memory: (.+)$")


@dataclass(frozen=True)
class DeviceFit:
    """One device row of the fit's memory breakdown table, MiB"""

    name: str
    total_mib: int | None
    free_mib: int | None
    self_mib: int | None
    terms: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class Fit:
    """A llama-fit-params run, in the estimator's term names"""

    no_oracle: bool
    reason: str | None
    projected_mib: int | None
    free_mib: int | None
    devices: list[DeviceFit]
    host: dict[str, int] | None


def _strip(line: str) -> str:
    """The line without its optional ``[pid] `` and timestamp/level prefixes"""
    line = _PID.sub("", line)
    return _TS.sub("", line)


def parse(text: str) -> Fit:
    """
    Parse a llama-fit-params run.

    Args:
        text: the run's output (its stdout, or the router's stderr tail of
            one of its workers).

    Returns:
        The ``Fit``: the projected line, the device and Host rows, and
        ``no_oracle`` True (with the reason) for a fit that aborted, or for
        text with neither a projection nor a table.
    """
    reason: str | None = None
    projected_mib: int | None = None
    free_mib: int | None = None
    devices: list[DeviceFit] = []
    host: dict[str, int] | None = None

    for raw in text.splitlines():
        line = _strip(raw)
        m = _ABORT.search(line)
        if m:
            reason = m.group(1).strip()
            continue
        m = _PROJECTED.search(line)
        if m:
            projected_mib = int(m.group(1))
            free_mib = int(m.group(2))
            continue
        m = _DEVICE.search(line)
        if m:
            devices.append(DeviceFit(
                name=m.group(1),
                total_mib=int(m.group(2)),
                free_mib=int(m.group(3)),
                self_mib=int(m.group(4)),
                terms={
                    "weights": int(m.group(5)),
                    "kv": int(m.group(6)),
                    "compute": int(m.group(7)),
                    "unaccounted": int(m.group(8)),
                }))
            continue
        m = _HOST.search(line)
        if m:
            host = {
                "weights": int(m.group(2)),
                "kv": int(m.group(3)),
                "compute": int(m.group(4)),
            }

    if reason is not None:
        no_oracle = True
    else:
        no_oracle = projected_mib is None and not devices and host is None
    return Fit(
        no_oracle=no_oracle,
        reason=reason,
        projected_mib=projected_mib,
        free_mib=free_mib,
        devices=devices,
        host=host,
    )
