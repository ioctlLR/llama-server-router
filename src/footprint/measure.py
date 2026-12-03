"""
P3-1 process-tree ledger: read the footprint of a set of pids from /proc.

Every reader takes a ``proc_root`` (default ``/proc``) so tests run on a
fake tree built from the real ``/proc`` files P3-0's ``--dump`` captured
(``tests/fixtures/proc/``, one set per engine). The three readers:

- ``tree(pid)`` — *pid* first, then every descendant at any depth, from the
  ppids in ``<proc_root>/*/stat``; ``[]`` if *pid* is gone.
- ``vram_bytes(pids)`` — the DRM fdinfo of every pid, deduplicated by
  ``(drm-pdev, drm-client-id)`` across all *pids* (P3-0's rule: a client seen
  through several fds of one pid, or through several pids, counts once).
- ``ram(pids)`` — summed over *pids*: ``smaps_rollup``'s ``Anonymous + Swap``
  as ``anon_bytes`` and ``Rss - Anonymous`` as ``mapped_bytes`` (the same
  pages ``/proc/<pid>/status`` calls ``RssAnon``; ``smaps_rollup`` has no
  ``RssAnon`` line), plus ``minflt`` and ``majflt`` from ``stat`` (fields 10
  and 12, counted after the comm).

A pid that vanishes between calls contributes nothing and raises nothing: a
sampler of live trees must survive process churn.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path

PROC_ROOT = Path("/proc")

# stat fields after the closing paren of the comm, 0-based:
# state ppid pgrp session tty tpgid flags minflt cminflt majflt cmajflt utime ...
_STAT_MINLEN = 10
_STAT_PPID = 1
_STAT_MINFLT = 7
_STAT_MAJFLT = 9
_STAT_STARTTIME = 19

# smaps_rollup values carry a " kB" suffix
_KIB = 1024

# DRM fdinfo memory values carry an optional unit suffix: bare bytes, KiB or MiB
_UNITS: tuple[tuple[str, int], ...] = (("MiB", 1024 * 1024), ("KiB", 1024))


def _fdinfo_bytes(value: str) -> int:
    """One DRM fdinfo memory figure in bytes; ``""``/garbage reads as 0"""
    value = value.strip()
    scale = 1
    for unit, factor in _UNITS:
        if value.endswith(unit):
            scale = factor
            value = value[: -len(unit)].strip()
            break
    try:
        return int(value) * scale
    except ValueError:
        return 0


def _stat_tail(proc_root: Path, pid: int) -> list[str] | None:
    """The fields of ``<proc_root>/<pid>/stat`` after the last ``") "``, so a
    comm with spaces and parens (``strata (worker) 2``) still parses; None if
    the pid is gone or the line is malformed.

    The line is read as *bytes* and split on the last ``b") "``: the comm is
    the task's 15 raw bytes, written by the kernel with no encoding behind it
    (an 8-bit name is a normal line), while every field taken — state, ppid,
    ``minflt``, ``majflt`` — is ASCII after the comm. A text read would decode
    the name with the locale codec, which a POSIX deployment (no ``LANG``/
    ``LC_*`` set) does not guarantee to be utf-8, and an undecodable name
    would raise out of a reader whose contract is to survive process churn."""
    try:
        raw = (proc_root / str(pid) / "stat").read_bytes()
    except OSError:
        return None
    tail = raw.rpartition(b") ")[2]
    try:
        fields = tail.decode("ascii").split()
    except UnicodeDecodeError:
        return None
    return fields if len(fields) >= _STAT_MINLEN else None


def _ppid(proc_root: Path, pid: int) -> int | None:
    tail = _stat_tail(proc_root, pid)
    if tail is None:
        return None
    try:
        return int(tail[_STAT_PPID])
    except ValueError:
        return None


def faults(pid: int, proc_root: str | Path = PROC_ROOT) -> tuple[int, int, int] | None:
    """``(starttime, minflt, majflt)`` of one process from one read of its stat:
    the lifetime counters together with the identity they belong to, so a rate
    is only ever a delta of one process's own counters; None if the pid is gone
    or the line cannot carry them."""
    tail = _stat_tail(Path(proc_root), pid)
    if tail is None or len(tail) <= _STAT_STARTTIME:
        return None
    try:
        return int(tail[_STAT_STARTTIME]), int(tail[_STAT_MINFLT]), int(tail[_STAT_MAJFLT])
    except ValueError:
        return None


def tree(pid: int, proc_root: str | Path = PROC_ROOT) -> list[int]:
    """*pid* first, then every descendant at any depth; ``[]`` if *pid* is gone.

    Sibling subtrees are never included: the children map is built from the
    ppids of every pid under *proc_root*, and only *pid*'s subtree is walked.

    The walk is guarded by a visited set: the scan is not atomic (a parent can
    exit and its pid be reused under its own child between two stat reads), so
    the collected ppid edges can contain a cycle, and the walk must terminate
    with each pid listed once.
    """
    proc_root = Path(proc_root)
    if _ppid(proc_root, pid) is None:
        return []
    children: dict[int, list[int]] = {}
    try:
        entries = list(proc_root.iterdir())
    except OSError:
        return []
    for entry in entries:
        if not entry.name.isdigit():
            continue
        ppid = _ppid(proc_root, int(entry.name))
        if ppid is not None:
            children.setdefault(ppid, []).append(int(entry.name))
    out: list[int] = []
    queue = deque([pid])
    visited = {pid}
    while queue:
        current = queue.popleft()
        out.append(current)
        for child in sorted(children.get(current, [])):
            if child not in visited:
                visited.add(child)
                queue.append(child)
    return out


def _drm_clients(proc_root: Path, pid: int) -> list[tuple[str, str, int, int]]:
    """Every DRM client in ``<proc_root>/<pid>/fdinfo/*`` as
    ``(pdev, client_id, vram_bytes, gtt_bytes)``, fds in numeric order.

    A DRM fd is anchored by ``drm-client-id`` (the dedup key); fds without it
    are not clients. A pid with no fdinfo dir (vanished, or e.g. Strata's
    serve wrapper) yields ``[]``.
    """
    fdinfo = proc_root / str(pid) / "fdinfo"
    try:
        names = list(fdinfo.iterdir())
    except OSError:
        return []
    names.sort(key=lambda p: (int(p.name) if p.name.isdigit() else -1, p.name))
    out: list[tuple[str, str, int, int]] = []
    for entry in names:
        try:
            text = entry.read_text()
        except OSError:
            continue
        info: dict[str, str] = {}
        for line in text.splitlines():
            key, sep, val = line.partition(":")
            key = key.strip()
            if sep and key in ("drm-pdev", "drm-client-id", "drm-memory-vram", "drm-memory-gtt"):
                info[key] = val.strip()
        if "drm-client-id" in info:
            out.append(
                (
                    info.get("drm-pdev", ""),
                    info["drm-client-id"],
                    _fdinfo_bytes(info.get("drm-memory-vram", "0")),
                    _fdinfo_bytes(info.get("drm-memory-gtt", "0")),
                )
            )
    return out


def vram_bytes(pids: list[int], proc_root: str | Path = PROC_ROOT) -> dict:
    """DRM vram/gtt of *pids*, one entry per ``(drm-pdev, drm-client-id)``.

    The dedup is across all *pids*: a client id is per device, and a client
    passed from one pid to another (Strata's wrapper hands the engine its
    render fd) is one client, not two. ``duplicates_dropped`` counts the
    repeated sightings.
    """
    proc_root = Path(proc_root)
    seen: set[tuple[str, str]] = set()
    vram = gtt = 0
    per_pdev: dict[str, int] = {}
    duplicates = 0
    for pid in pids:
        for pdev, client_id, c_vram, c_gtt in _drm_clients(proc_root, pid):
            key = (pdev, client_id)
            if key in seen:
                duplicates += 1
                continue
            seen.add(key)
            vram += c_vram
            gtt += c_gtt
            per_pdev[pdev] = per_pdev.get(pdev, 0) + c_vram
    return {"vram_bytes": vram, "gtt_bytes": gtt, "per_pdev": per_pdev,
            "duplicates_dropped": duplicates}


def _smaps_rollup(proc_root: Path, pid: int) -> dict[str, int] | None:
    """The ``Rss``/``Anonymous``/``Swap`` lines of ``smaps_rollup`` in kB;
    None if the pid is gone."""
    try:
        text = (proc_root / str(pid) / "smaps_rollup").read_text()
    except OSError:
        return None
    out: dict[str, int] = {}
    for line in text.splitlines():
        key, sep, val = line.partition(":")
        if not sep:
            continue
        key = key.strip()
        if key not in ("Rss", "Anonymous", "Swap"):
            continue
        try:
            out[key] = int(val.replace("kB", "").strip())
        except ValueError:
            pass
    return out


def ram(pids: list[int], proc_root: str | Path = PROC_ROOT) -> dict:
    """RAM of *pids*: ``anon_bytes`` (``Anonymous + Swap``), ``mapped_bytes``
    (``Rss - Anonymous``) from ``smaps_rollup``, and ``minflt``/``majflt``
    (stat fields 10 and 12) — summed over *pids*."""
    proc_root = Path(proc_root)
    anon = mapped = minflt = majflt = 0
    for pid in pids:
        rollup = _smaps_rollup(proc_root, pid)
        if rollup is not None:
            anonymous = rollup.get("Anonymous", 0)
            anon += (anonymous + rollup.get("Swap", 0)) * _KIB
            mapped += (rollup.get("Rss", 0) - anonymous) * _KIB
        tail = _stat_tail(proc_root, pid)
        if tail is not None:
            try:
                minflt += int(tail[_STAT_MINFLT])
                majflt += int(tail[_STAT_MAJFLT])
            except ValueError:
                pass
    return {"anon_bytes": anon, "mapped_bytes": mapped, "minflt": minflt, "majflt": majflt}
