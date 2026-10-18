"""
P3-5 Strata sizing facts, read off the engine's log.

The log the model's JSON names (``StrataRef.log``) is appended across starts
and is large, so ``sizing`` finds the LAST ``[strata] <ts> engine started:``
marker by reading the file backwards in fixed-size blocks (never the whole
file into memory) and parses only the lines after it, forward. Each line is
matched by its label with a regex, never by position: 0.1.45's ``INFO`` line
gained a ``logit_bias=1`` prefix, and a start's lines are interleaved with
unrelated ones.

The ``[strata] note: ... MiB of VRAM free`` line is not parsed: it is
serve's stdout (it lands in the router's log), conditional, and repeats
``vram_free_mib``.

Synchronous; the caller runs it off the event loop. It never raises on bad
content: a missing, unreadable or empty file, no marker, or a last start with
no ``expert cache auto:`` line yet all give ``None``.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

__all__ = ["Sizing", "sizing"]

_BLOCK = 64 * 1024

_MARKER = re.compile(rb"\[strata\] (\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) engine started:")
# The marker is fixed length (all digits); a marker can only straddle a block
# boundary within its own length, so the carried head must be at least this.
_MARKER_LEN = len(b"[strata] 0000-00-00 00:00:00 engine started:")

_AUTO = re.compile(
    r"expert cache auto: ([\d.]+) GiB free, (\d+) MiB reserved"
    r" \(\+(\d+) MiB for the draft head[^)]*\) -> (\d+) slots")
_SLOTS = re.compile(r"expert cache (\d+) slots, ([\d.]+) GiB of VRAM")
# Only the primary card's forms: a layer split prints "strata serve: CUDA<n>: N
# MiB of VRAM free ...", which must not overwrite the primary's figure.
_FREE = re.compile(r"strata serve: (?:WARNING: )?(\d+) MiB of VRAM free with everything loaded")
_LOW = re.compile(r"add --vram-reserve-mib (\d+)")
_ADAPTED = re.compile(r"a (\d+) MiB reserve instead -> (\d+) slots")
_LOWERED = re.compile(r"lowered to (\d+) MiB")


@dataclass(frozen=True)
class Sizing:
    """The sizing facts of a Strata start, as its log printed them"""

    started: str
    auto_free_gib: float | None
    auto_reserve_mib: int | None
    draft_head_mib: int | None
    auto_slots: int | None
    slots: int | None
    cache_gib: float | None
    free_after_load_mib: int | None
    low: bool
    recommended_reserve_mib: int | None
    reserve_adapted: bool
    adapted_reserve_mib: int | None


def _last_marker(path: Path) -> tuple[str, int] | None:
    """
    The last start marker's timestamp and the offset just past its line.

    Reads the file backwards in ``_BLOCK``-sized chunks; the first marker
    found that way is the last one in the file. Blocks are stitched as
    ``this_block + head`` where ``head`` is the first ``_MARKER_LEN`` bytes of
    the block read in the previous (later) iteration, so index ``j`` of the
    buffer is file offset ``pos + j`` and a marker straddling a block boundary
    is found. Only matches that START inside ``this_block`` count: a match
    lying wholly in the carried bytes was already examined in the later
    block. A marker starts a line, so the match must too; at a block's index
    0 the preceding byte is the last byte of the next-earlier block, which is
    read on demand.
    """
    try:
        with open(path, "rb") as f:
            size = f.seek(0, os.SEEK_END)
            if size == 0:
                return None
            pos = size
            head = b""
            while pos > 0:
                read = min(_BLOCK, pos)
                pos -= read
                f.seek(pos)
                block = f.read(read)
                buf = block + head
                best = None
                for m in _MARKER.finditer(buf):
                    if m.start() >= len(block):
                        continue
                    if m.start() == 0:
                        if pos > 0:
                            f.seek(pos - 1)
                            if f.read(1) != b"\n":
                                continue
                    elif buf[m.start() - 1] != 0x0A:
                        continue
                    best = m
                if best is not None:
                    nl = buf.find(b"\n", best.end())
                    line_end = pos + (nl + 1 if nl != -1 else len(buf))
                    return best.group(1).decode("ascii"), line_end
                head = buf[:_MARKER_LEN]
            return None
    except OSError:
        return None


def sizing(log_path: str | Path) -> Sizing | None:
    """
    The sizing facts of the last start in a Strata engine's log.

    Args:
        log_path: the log the model's JSON names (``StrataRef.log``).

    Returns:
        The ``Sizing`` of the last ``engine started:`` marker, or ``None``
        for a missing, unreadable or empty file, no marker, or a last start
        that has not printed its ``expert cache auto:`` line yet.
    """
    try:
        path = Path(log_path)
        found = _last_marker(path)
        if found is None:
            return None
        started, offset = found
        with open(path, "rb") as f:
            f.seek(offset)
            lines = f.read().decode("utf-8", "replace").splitlines()
    except OSError:
        return None

    auto_free_gib: float | None = None
    auto_reserve_mib: int | None = None
    draft_head_mib: int | None = None
    auto_slots: int | None = None
    slots: int | None = None
    cache_gib: float | None = None
    free_after_load_mib: int | None = None
    low = False
    recommended_reserve_mib: int | None = None
    reserve_adapted = False
    adapted_reserve_mib: int | None = None

    for line in lines:
        m = _AUTO.search(line)
        if m:
            auto_free_gib = float(m.group(1))
            auto_reserve_mib = int(m.group(2))
            draft_head_mib = int(m.group(3))
            auto_slots = int(m.group(4))
            continue
        m = _SLOTS.search(line)
        if m:
            slots = int(m.group(1))
            cache_gib = float(m.group(2))
            continue
        m = _ADAPTED.search(line)
        if m:
            reserve_adapted = True
            adapted_reserve_mib = int(m.group(1))
            continue
        m = _FREE.search(line)
        if m:
            free_after_load_mib = int(m.group(1))
            m = _LOW.search(line)
            if m:
                low = True
                recommended_reserve_mib = int(m.group(1))
                continue
            if "WARNING" in line:
                m = _LOWERED.search(line)
                if m:
                    reserve_adapted = True
                    adapted_reserve_mib = int(m.group(1))

    if auto_slots is None:
        return None
    return Sizing(
        started=started,
        auto_free_gib=auto_free_gib,
        auto_reserve_mib=auto_reserve_mib,
        draft_head_mib=draft_head_mib,
        auto_slots=auto_slots,
        slots=slots,
        cache_gib=cache_gib,
        free_after_load_mib=free_after_load_mib,
        low=low,
        recommended_reserve_mib=recommended_reserve_mib,
        reserve_adapted=reserve_adapted,
        adapted_reserve_mib=adapted_reserve_mib,
    )
