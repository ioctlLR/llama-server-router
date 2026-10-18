"""
P3-6 the footprint, served: the two pieces ``GET /router/footprint`` serves
from, beside the sampler's window.

``GGUFCache(reader=read_gguf_meta)`` is the ``read=`` seam of ``estimate()``:
it reads each weights file once per file version, the version being the
``(size, mtime_ns)`` of an ``os.stat``, so a projection of a model whose file
has not changed costs no GGUF parse. The reader is called only on a miss, and
its errors propagate (an unreadable file is not a cache hit). A lock keeps
the dict whole to the sampler's thread and the event loop alike.

``Correction(alpha=ALPHA)`` is the per-model EWMA of measured VRAM over the
projected VRAM total that P3-7's fit diff names: the first ratio is the value,
each later one folds in at ``alpha`` (0.2) against the previous. A point with
no projection (or a zero one) is skipped, not folded in; a point with no
measured VRAM is skipped too — a replica holding no VRAM (its worker exited
under a live supervisor) measures nothing about the estimate. ``forget(models)``
drops the named models' EWMA and bumps their epoch, which the router calls on
a reload for the models its diff touches; ``update(epoch=)`` is a no-op when
the epoch it was given no longer matches (a forget landed while the hook was
estimating).
"""

from __future__ import annotations

import os
import threading
from pathlib import Path

from .gguf_meta import GGUFMeta, read_gguf_meta

__all__ = ["ALPHA", "GGUFCache", "Correction"]

ALPHA = 0.2


class GGUFCache:
    """Reads each weights file once per file version, for ``estimate(read=)``."""

    def __init__(self, reader=read_gguf_meta) -> None:
        self._reader = reader
        self._lock = threading.Lock()
        # path -> (version, meta); the version is the stat that produced it
        self._cache: dict[str, tuple[tuple[int, int], GGUFMeta]] = {}

    def read(self, path: Path) -> GGUFMeta:
        """The file's meta, from the cache when its ``(size, mtime_ns)`` is
        unchanged since the last read; the reader's errors come out as-is."""
        st = os.stat(path)
        version = (st.st_size, st.st_mtime_ns)
        with self._lock:
            hit = self._cache.get(str(path))
            if hit is not None and hit[0] == version:
                return hit[1]
        meta = self._reader(path)
        with self._lock:
            self._cache[str(path)] = (version, meta)
        return meta


class Correction:
    """The per-model EWMA of measured VRAM over the projected VRAM total."""

    def __init__(self, alpha: float = ALPHA) -> None:
        self._alpha = alpha
        self._lock = threading.Lock()
        self._values: dict[str, dict] = {}
        self._epochs: dict[str, int] = {}

    def update(self, model: str, measured_vram_mib: float, projected_vram_mib: float | None,
               epoch: int | None = None) -> None:
        """Fold one sample in: the first ratio is the value, then
        ``alpha * ratio + (1 - alpha) * previous``; a missing or zero
        projection is skipped, not folded in, and a zero measurement is
        skipped too (a replica holding no VRAM measures nothing about the
        estimate). A *epoch* that no longer matches the model's current one
        (a forget landed while the hook was estimating) is a no-op."""
        if projected_vram_mib is None or projected_vram_mib <= 0:
            return
        if measured_vram_mib <= 0:
            return
        ratio = measured_vram_mib / projected_vram_mib
        with self._lock:
            if epoch is not None and self._epochs.get(model, 0) != epoch:
                return
            prev = self._values.get(model)
            if prev is None:
                value = ratio
            else:
                value = self._alpha * ratio + (1 - self._alpha) * prev["vram"]
            self._values[model] = {"vram": value, "samples": (prev["samples"] if prev else 0) + 1}

    def epoch(self, model: str) -> int:
        """The model's current epoch: 0 until a ``forget`` bumps it."""
        with self._lock:
            return self._epochs.get(model, 0)

    def get(self, model: str) -> dict | None:
        """``{"vram": float, "samples": int}``, or None with no samples folded in."""
        with self._lock:
            value = self._values.get(model)
            return dict(value) if value is not None else None

    def forget(self, models) -> None:
        """Drop the named models' EWMA, leaving the others', and bump their
        epoch so an update in flight with the old one is a no-op."""
        with self._lock:
            for model in models:
                self._values.pop(model, None)
                self._epochs[model] = self._epochs.get(model, 0) + 1

