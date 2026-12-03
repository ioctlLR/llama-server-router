"""
P3-2 footprint sampler: sample each replica's process tree on a cadence and
keep a rolling window per model.

``FootprintSampler(proc_root=..., sysfs_root=..., clock=...)`` — the roots
default to ``/proc`` and ``/sys/class/drm``, the clock to ``time.time``, so
tests run on fixture trees and fake time with no ``main.py`` and no real
``/proc``. ``main.py`` builds the one sampler, sets it as
``router.footprint_sampler`` (P3-6 serves ``report()`` from there) and runs
``sample()`` through ``asyncio.to_thread`` every ``INTERVAL_S`` (5 s) from
its monitor loop; ``report()`` runs on the event loop while a ``sample()``
may be running in its thread, so a lock keeps each window whole to both.

``on_sample`` (P3-6) is a hook called, off the lock, after each sample with
one ``(model, point)`` per model that got a point, *point* ``{t, vram_bytes,
anon_bytes, mapped_bytes, replicas}`` — the bytes are the sum over the model's
ready replicas' trees, and ``replicas`` is how many of them the point sums
(the correction compares per replica against one replica's projection); each
call is wrapped so one failure cannot stop the rest (it prints
``[footprint] on_sample failed: ...``). ``forget(models)`` drops the named
models' windows (a reload that changes their spawn shape makes the old points
stale) and records a cutoff per model: a sample stamped at or before the
cutoff gives that model no point (it closed the race where a sample read
before the swap reached the hook after it); the cutoff is checked when the
point is appended, under the lock, and re-checked at hook time, under the
lock again, so a forget landing between the two (the reload's swap, on the
event loop, while this thread runs an earlier model's hook) keeps the stale
point out of the hook; the cutoff ages out with the window.

``sample(snapshot)`` takes one sample. *snapshot* is ``Scheduler.inspect()``'s
dict, read on the event loop by the caller: ``replicas[port]`` carries
``model``, ``ready``, ``alive``, ``pid`` and ``engine``. Each tree comes from
P3-1's ``measure.tree``/``vram_bytes``/``ram``:

- a replica's tree is ``measure.tree(pid)`` from the spawned root pid
  (llama-server's supervisor, Strata's serve wrapper), so the worker/engine
  under it is included;
- only ``alive`` and ``ready`` replicas of a model not in ``evicting`` enter
  a model's window (a loading replica's footprint is still growing, an
  evicting one's is shrinking, and a dead one's pid may already belong to
  someone else);
- a live replica that is still loading or being evicted is nonetheless
  subtracted from ``unattributed``, since its VRAM belongs to it;
- a model whose every tree is empty this round (all its pids vanished) gets
  no sample point, not a point of zeros.

``unattributed`` = sysfs used − Σ trees, per pdev.
sysfs is per card (``<sysfs_root>/card*/device/mem_info_vram_used``, the
card's pdev from ``device/uevent``'s ``PCI_SLOT_NAME``, as P3-0's probe reads
it), so ``unattributed`` is per pdev, against the trees' ``per_pdev``.

Fault rates are faults per second between two samples of the same
*process*, never of a tree's sum: a tree is several processes (supervisor and
worker, wrapper and engine), each named by ``(pid, starttime)`` (stat field
22 — the kernel's answer to "who wears this pid number now"). A process seen
for the first time contributes no rate, so neither a pid number the kernel
recycled nor a child that joined the tree between two samples (a respawned
worker, a Strata engine started under its wrapper) reads its lifetime
counters as a burst, and a process that left the tree takes its counters
with it instead of making the sum go down. A model's rate point is the sum
over its processes present in both samples; with none, no point.

``report()`` is the window as plain data: per model the last, p95 and max of
VRAM, anon RAM, mapped RAM and the fault rates (p95 is the nearest-rank
percentile, the ``ceil(0.95 * n)``-th smallest value), per pdev the same for
``unattributed`` (its own window), and ``device`` the latest sysfs read.
Points older than ``WINDOW_S`` (2 h) are pruned by the clock, so a model's
window outlives the replica that filled it.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from pathlib import Path
from typing import Callable

from . import measure

INTERVAL_S = 5
WINDOW_S = 7200

PROC_ROOT = Path("/proc")
SYSFS_ROOT = Path("/sys/class/drm")


def _p95(values: list) -> int | float:
    """Nearest-rank p95: the ``ceil(0.95 * n)``-th smallest value, exact
    integer arithmetic (no float rank)."""
    rank = (95 * len(values) + 99) // 100
    return sorted(values)[rank - 1]


def _summary(values: list) -> dict:
    """``last``/``p95``/``max`` over a window's values, the latest sample
    last; all ``None`` when the window is empty (the fault-rate shape)."""
    if not values:
        return {"last": None, "p95": None, "max": None}
    return {"last": values[-1], "p95": _p95(values), "max": max(values)}


def _sysfs_int(path: Path) -> int | None:
    """One sysfs attribute as an int; None if missing, unreadable or non-numeric."""
    try:
        return int(path.read_text().strip())
    except (OSError, ValueError):
        return None


class _ModelWindow:
    """One model's rolling window: its byte points (in sample order) and its
    fault-rate points, plus what the latest sample says about it."""

    __slots__ = ("engine", "replicas", "points", "minflt", "majflt")

    def __init__(self) -> None:
        self.engine: str | None = None
        self.replicas = 0        # ready replicas in the latest sample
        self.points: deque = deque()  # (t, vram, anon, mapped, n)
        self.minflt: deque = deque()  # (t, rate)
        self.majflt: deque = deque()


class FootprintSampler:
    """Samples replica trees on a cadence and keeps a 2-hour window per model."""

    def __init__(self, proc_root: str | Path = PROC_ROOT,
                 sysfs_root: str | Path = SYSFS_ROOT,
                 clock: Callable[[], float] = time.time,
                 on_sample: Callable[[str, dict], None] | None = None) -> None:
        self._proc_root = Path(proc_root)
        self._sysfs_root = Path(sysfs_root)
        self._clock = clock
        self._on_sample = on_sample
        # report() (event loop) and sample() (worker thread) both touch the
        # windows, so neither may see the other's half-updated one.
        self._lock = threading.Lock()
        self._models: dict[str, _ModelWindow] = {}
        self._cutoff: dict[str, float] = {}  # model -> forget's stamp: no point at or before it
        self._unattributed: dict[str, deque] = {}  # pdev -> (t, value)
        self._device: dict[str, dict] = {}
        # (pid, starttime) -> (t, minflt, majflt) of every process of every
        # sampled tree, for fault rates: the pair names the process, so a
        # recycled pid number or a child joining a tree never diffs a
        # stranger's lifetime counters
        self._procs: dict[tuple[int, int], tuple[float, int, int]] = {}

    # ------------------------------------------------------------------
    # one sample
    # ------------------------------------------------------------------

    def sample(self, snapshot: dict) -> None:
        """One sample from a ``Scheduler.inspect()``-shaped *snapshot*.

        Reads files only (no scheduler state), so ``main.py`` runs it through
        ``asyncio.to_thread``. Never raises on a vanished pid or a missing
        sysfs: a sampler of live trees must survive process churn.
        """
        now = self._clock()

        # Every alive replica's tree, read off the lock: file IO.
        # model -> [(engine, vram, ram, {(pid, starttime): (minflt, majflt)})] for the ready
        # ones; subtract: per_pdev of every alive tree (ready or still
        # loading).
        models: dict[str, list] = {}
        ready_count: dict[str, int] = {}
        subtract: list[dict[str, int]] = []
        # a model being evicted: its replicas are being killed, so a tree read
        # now is shrinking (a deployed point read mid-kill had 0 VRAM); it gets
        # no point and no ready replica, but its VRAM is still subtracted below,
        # as it stays the process's until it exits
        evicting = set(snapshot.get("evicting") or ())
        for port in sorted((snapshot.get("replicas") or {})):
            r = snapshot["replicas"][port]
            if r.get("alive") and r.get("ready") and r["model"] not in evicting:
                model = r["model"]
                ready_count[model] = ready_count.get(model, 0) + 1
            pid = r.get("pid")
            if pid is None or not r.get("alive"):
                continue  # a dead replica's pid may already be someone else's
            pids = measure.tree(pid, self._proc_root)
            if not pids:
                continue  # vanished between inspect() and the read: no tree
            vram = measure.vram_bytes(pids, self._proc_root)
            ram = measure.ram(pids, self._proc_root)
            subtract.append(vram["per_pdev"])
            if r.get("ready") and r["model"] not in evicting:
                # each process's counters with its identity, read off the lock
                procs = {}
                for p in pids:
                    f = measure.faults(p, self._proc_root)
                    if f is not None:
                        procs[(p, f[0])] = (f[1], f[2])
                models.setdefault(r["model"], []).append((r.get("engine"), vram, ram, procs))

        devices = self._read_sysfs()

        points: list[tuple[str, dict]] = []
        with self._lock:
            for model, trees in models.items():
                rec = self._models.setdefault(model, _ModelWindow())
                vram = sum(t[1]["vram_bytes"] for t in trees)
                anon = sum(t[2]["anon_bytes"] for t in trees)
                mapped = sum(t[2]["mapped_bytes"] for t in trees)
                # a forget stamped at or after this sample's read: the point
                # describes the old spawn shape, so it is dropped (the fault
                # rates below still update, they are per process)
                if now > self._cutoff.get(model, float("-inf")):
                    rec.points.append((now, vram, anon, mapped, len(trees)))
                    points.append((model, {"t": now, "vram_bytes": vram,
                                           "anon_bytes": anon, "mapped_bytes": mapped,
                                           "replicas": len(trees)}))
                rec.engine = trees[0][0] or rec.engine
                # fault rates: per process, (pid, starttime), present in both
                # samples; a first sighting (recycled pid number, a child that
                # joined the tree) records its counters and adds no rate
                min_rate = maj_rate = 0.0
                rated = 0
                for *_, procs in trees:
                    for key, (minflt, majflt) in procs.items():
                        prev = self._procs.get(key)
                        self._procs[key] = (now, minflt, majflt)
                        if prev is None:
                            continue  # first sighting of this process: no rate
                        dt = now - prev[0]
                        if dt <= 0:
                            continue  # same instant: no rate, no division
                        # a process's lifetime counters only grow; clamp anyway
                        min_rate += max(0, minflt - prev[1]) / dt
                        maj_rate += max(0, majflt - prev[2]) / dt
                        rated += 1
                if rated:
                    rec.minflt.append((now, min_rate))
                    rec.majflt.append((now, maj_rate))
            # the latest sample's view for every known model: one that unloaded
            # since its last point (or whose ready replicas' trees all vanished)
            # reports 0 replicas
            for model, rec in self._models.items():
                rec.replicas = ready_count.get(model, 0)
            # The report's `device` is the latest sysfs read, so a read that
            # answers no card (wedged, gone, unreadable root) replaces it with
            # the empty map: the cards that left are not presented again, and
            # their unattributed rows age out with the window
            self._device = devices
            for pdev, dev in devices.items():
                attributed = sum(per.get(pdev, 0) for per in subtract)
                self._unattributed.setdefault(pdev, deque()).append(
                    (now, dev["used_bytes"] - attributed))
            self._prune(now)
        if self._on_sample is not None:
            for model, point in points:
                # the hooks run off the lock, one model at a time, and a
                # forget may have landed between the append and this call
                # (the reload's swap, on the event loop, while this thread
                # runs an earlier model's hook): re-check the cutoff
                with self._lock:
                    if point["t"] <= self._cutoff.get(model, float("-inf")):
                        continue
                try:
                    self._on_sample(model, point)
                except Exception as exc:
                    print(f"[footprint] on_sample failed: {exc!r}", flush=True)

    def forget(self, models) -> None:
        """Drop the named models' windows (a reload changed their spawn
        shape, so their old points describe a process that no longer runs),
        and stamp a cutoff per model: a sample read before the forget but
        delivered to the hook after it is stamped at or before the cutoff
        and gives that model no point."""
        with self._lock:
            for model in models:
                self._models.pop(model, None)
                self._cutoff[model] = self._clock()

    # ------------------------------------------------------------------
    # the window as plain data
    # ------------------------------------------------------------------

    def report(self) -> dict:
        """The window as plain data: per model last/p95/max of VRAM, anon,
        mapped and the fault rates; ``unattributed`` per
        pdev (its own window); ``device`` the latest sysfs read."""
        now = self._clock()
        with self._lock:
            self._prune(now)
            models = {}
            for name, rec in self._models.items():
                if not rec.points:
                    continue
                models[name] = {
                    "engine": rec.engine,
                    "replicas": rec.replicas,
                    "samples": len(rec.points),
                    "vram_bytes": _summary([p[1] for p in rec.points]),
                    "vram_per_replica_bytes": _summary([p[1] / p[4] for p in rec.points]),
                    "anon_per_replica_bytes": _summary([p[2] / p[4] for p in rec.points]),
                    "mapped_per_replica_bytes": _summary([p[3] / p[4] for p in rec.points]),
                    "anon_bytes": _summary([p[2] for p in rec.points]),
                    "mapped_bytes": _summary([p[3] for p in rec.points]),
                    "minflt_per_s": _summary([r for _, r in rec.minflt]),
                    "majflt_per_s": _summary([r for _, r in rec.majflt]),
                }
            unattributed = {pdev: _summary([v for _, v in points])
                            for pdev, points in self._unattributed.items() if points}
            device = {pdev: dict(dev) for pdev, dev in self._device.items()}
        return {"window_s": WINDOW_S, "models": models,
                "unattributed": unattributed, "device": device}

    # ------------------------------------------------------------------
    # internals
    # ------------------------------------------------------------------

    def _read_sysfs(self) -> dict[str, dict]:
        """The cards under ``sysfs_root`` as ``pdev -> {used_bytes, total_bytes}``,
        the pdev from ``device/uevent``'s ``PCI_SLOT_NAME`` (as P3-0's probe
        reads it); ``{}`` when the root is missing."""
        try:
            entries = list(self._sysfs_root.iterdir())
        except OSError:
            return {}
        devices: dict[str, dict] = {}
        for entry in entries:
            device = entry / "device"
            pdev = None
            try:
                for line in (device / "uevent").read_text().splitlines():
                    if line.startswith("PCI_SLOT_NAME="):
                        pdev = line.split("=", 1)[1].strip()
            except OSError:
                continue
            if not pdev:
                continue  # not a card (no device/uevent)
            used = _sysfs_int(device / "mem_info_vram_used")
            if used is None:
                continue
            devices[pdev] = {"used_bytes": used,
                             "total_bytes": _sysfs_int(device / "mem_info_vram_total") or 0}
        return devices

    def _prune(self, now: float) -> None:
        """Drop points (and the tree records behind the rates) older than the
        window; called under the lock, from sample() and report() alike.

        The test is the stamp against the horizon, not the position in the
        deque: the clock is the wall clock (``time.time``), a clock correction
        steps it backwards, and a sample taken after the step is stamped
        *behind* an older point — popping from the left would stop at the
        first in-window stamp and keep every stale point behind it."""
        horizon = now - WINDOW_S
        for rec in self._models.values():
            rec.points = deque(p for p in rec.points if p[0] >= horizon)
            rec.minflt = deque(p for p in rec.minflt if p[0] >= horizon)
            rec.majflt = deque(p for p in rec.majflt if p[0] >= horizon)
        self._models = {name: rec for name, rec in self._models.items() if rec.points}
        self._unattributed = {
            pdev: deque(pt for pt in pts if pt[0] >= horizon)
            for pdev, pts in self._unattributed.items()}
        self._unattributed = {p: pts for p, pts in self._unattributed.items() if pts}
        # a process not resampled for a window is "seen for the first time" again
        self._procs = {key: t for key, t in self._procs.items() if t[0] >= horizon}
        self._cutoff = {model: t for model, t in self._cutoff.items() if t >= horizon}
