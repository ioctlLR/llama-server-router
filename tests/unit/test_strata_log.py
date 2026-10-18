"""
The sizing facts read off a Strata engine's log, pinned against recorded logs

footprint/strata_log.py finds the LAST "[strata] <ts> engine started:" marker
in a (large, append-only) log and reads the sizing lines that follow it: the
auto expert-cache line, the "expert cache N slots" line, the free-VRAM line
(in its plain, LOW and WARNING forms) and the reserve-adaptation lines. The
numbers below are read off the fixtures in tests/fixtures/strata_log/.
"""

from pathlib import Path

import pytest

from footprint.strata_log import sizing

pytestmark = pytest.mark.unit

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "strata_log"

MARKER = ("[strata] 2026-10-18 10:00:00 engine started: /opt/strata/engine/strata "
          "--serve --pack /srv/ai/strata-data/packs/swift-iq3_s --expert-cache auto "
          "--prefill auto --max-context 50000 --kv int8 --vram-reserve-mib 620")
AUTO = "strata generate: expert cache auto: 25.91 GiB free, 620 MiB reserved (+218 MiB for the draft head) -> 10117 slots"
SLOTS = "strata generate: expert cache 13215 slots, 25.09 GiB of VRAM; policy is"
FREE = "strata serve: 510 MiB of VRAM free with everything loaded"


def test_swift_real_log() -> None:
    """The real log: the last start's sizing, the earlier start's not"""
    s = sizing(FIXTURES / "swift-iq3_s.log")
    assert s is not None
    assert s.started == "2026-10-17 10:53:58"
    assert s.auto_free_gib == 25.91
    assert s.auto_reserve_mib == 620
    assert s.draft_head_mib == 218
    assert s.auto_slots == 10117
    assert s.slots == 13215 and s.cache_gib == 25.09
    assert s.free_after_load_mib == 510
    assert s.low is False and s.recommended_reserve_mib is None
    assert s.reserve_adapted is False and s.adapted_reserve_mib is None


def test_low_log() -> None:
    """The LOW free line: low True, the recommended reserve, free 190"""
    s = sizing(FIXTURES / "low.log")
    assert s is not None
    assert s.started == "2026-10-18 09:10:42"
    assert s.auto_reserve_mib == 300 and s.auto_slots == 10241
    assert s.slots == 13377 and s.cache_gib == 25.40
    assert s.free_after_load_mib == 190
    assert s.low is True and s.recommended_reserve_mib == 622
    assert s.reserve_adapted is False and s.adapted_reserve_mib is None


def test_reserve_adapted_log() -> None:
    """The adapted-reserve lines: 434 from both, slots from the cache line"""
    s = sizing(FIXTURES / "reserve-adapted.log")
    assert s is not None
    assert s.started == "2026-10-18 09:20:13"
    assert s.auto_free_gib == 4.12
    assert s.auto_reserve_mib == 700 and s.auto_slots == 1284
    assert s.adapted_reserve_mib == 434 and s.reserve_adapted is True
    assert s.slots == 1410 and s.cache_gib == 2.68
    assert s.free_after_load_mib == 171
    assert s.low is False and s.recommended_reserve_mib is None


def test_starting_log_has_no_sizing_yet() -> None:
    """A last start with no sizing line is None, not the earlier start's values"""
    assert sizing(FIXTURES / "starting.log") is None


def test_missing_file() -> None:
    assert sizing(FIXTURES / "no-such.log") is None


def test_empty_file(tmp_path: Path) -> None:
    p = tmp_path / "empty.log"
    p.write_text("")
    assert sizing(p) is None


def test_sizing_lines_without_marker(tmp_path: Path) -> None:
    """Sizing lines before any start marker count for no start"""
    p = tmp_path / "unmarked.log"
    p.write_text("\n".join([AUTO, SLOTS, FREE]) + "\n")
    assert sizing(p) is None


def test_large_log_reads_from_the_end(tmp_path: Path) -> None:
    """> 8 MiB of unrelated lines between the last marker and its sizing lines"""
    junk = "strata generate: heartbeat tick\n" * 350000
    p = tmp_path / "big.log"
    p.write_text(MARKER + "\n" + junk + AUTO + "\n" + SLOTS + "\n" + FREE + "\n")
    s = sizing(p)
    assert s is not None
    assert s.started == "2026-10-18 10:00:00"
    assert s.auto_slots == 10117 and s.slots == 13215
    assert s.free_after_load_mib == 510


def test_large_log_ignores_older_starts(tmp_path: Path) -> None:
    """> 8 MiB of older starts before the last marker must not leak in"""
    old = (MARKER.replace("10:00:00", "09:00:00") + "\n"
           + "strata generate: expert cache auto: 26.16 GiB free, 620 MiB reserved (+218 MiB for the draft head) -> 10220 slots\n"
           + "strata generate: expert cache 13346 slots, 25.34 GiB of VRAM; policy is\n"
           + "strata serve: 508 MiB of VRAM free with everything loaded\n")
    p = tmp_path / "old.log"
    p.write_text(old * 40000 + MARKER + "\n" + AUTO + "\n" + SLOTS + "\n" + FREE + "\n")
    s = sizing(p)
    assert s is not None
    assert s.started == "2026-10-18 10:00:00"
    assert s.auto_slots == 10117 and s.slots == 13215
    assert s.free_after_load_mib == 510


def test_labels_not_positions(tmp_path: Path) -> None:
    """An unrelated line between the sizing lines, and a parenthesised clause
    in the auto line, do not break the parse"""
    p = tmp_path / "interleaved.log"
    p.write_text("\n".join([
        MARKER,
        "strata generate: GPU 0: AMD Radeon AI PRO R9700 (gfx1201)",
        "strata generate: expert cache auto: 25.91 GiB free, 620 MiB reserved (+218 MiB for the draft head, 218 MiB of draft KV) -> 10117 slots",
        "strata generate: session is up (engine 0.1.41)",
        SLOTS,
        FREE,
    ]) + "\n")
    s = sizing(p)
    assert s is not None
    assert s.auto_free_gib == 25.91 and s.auto_reserve_mib == 620
    assert s.draft_head_mib == 218 and s.auto_slots == 10117
    assert s.slots == 13215 and s.cache_gib == 25.09
    assert s.free_after_load_mib == 510


# Review round 1 (2026-10-18). These pin defects found in review; the fixer does not edit them.

EARLIER = ("[strata] 2026-10-18 08:00:00 engine started: /opt/strata/engine/strata --serve\n"
           "strata generate: expert cache auto: 26.16 GiB free, 620 MiB reserved (+218 MiB for the draft head) -> 10220 slots\n"
           "strata generate: expert cache 13346 slots, 25.34 GiB of VRAM; policy is\n"
           "strata serve: 508 MiB of VRAM free with everything loaded\n")


def _junk(n: int) -> str:
    """n bytes of unrelated lines"""
    line = "strata serve: prompt 16 tokens = 0 reused + 16 read in 174 ms (91.8 tok/s)\n"
    return (line * (n // len(line) + 1))[:n]


def test_sizing_lines_right_after_a_marker_far_from_the_end(tmp_path: Path) -> None:
    """The last marker > 1 MiB from the end, its sizing lines right after it: the
    reader must resume exactly at the line after the marker, not bytes past it"""
    p = tmp_path / "far.log"
    p.write_text(_junk(200000) + EARLIER + MARKER + "\n" + AUTO + "\n" + SLOTS + "\n" + FREE + "\n" + _junk((1 << 20) + 12345))
    s = sizing(p)
    assert s is not None
    assert s.started == "2026-10-18 10:00:00"
    assert (s.auto_free_gib, s.auto_reserve_mib, s.draft_head_mib, s.auto_slots) == (25.91, 620, 218, 10117)
    assert (s.slots, s.cache_gib, s.free_after_load_mib) == (13215, 25.09, 510)


@pytest.mark.parametrize("boundary", [4096, 65536, 1 << 20])
def test_a_marker_across_a_block_boundary_is_found(tmp_path: Path, boundary: int) -> None:
    """Wherever the last marker falls relative to a read-block boundary (any power-of-two
    block size), it is found, and the earlier start's values never come back"""
    start = MARKER + "\n" + AUTO + "\n" + SLOTS + "\n" + FREE + "\n"
    sizing_len = len(start) - len(MARKER) - 1
    step = max(1, len(MARKER) // 12)
    for n in range(boundary - sizing_len - len(MARKER) - 8, boundary - sizing_len + 8, step):
        p = tmp_path / f"cross-{boundary}-{n}.log"
        p.write_text(_junk(3 * boundary) + EARLIER + start + _junk(n))
        s = sizing(p)
        assert s is not None, n
        assert (s.started, s.auto_slots, s.slots, s.free_after_load_mib) == \
            ("2026-10-18 10:00:00", 10117, 13215, 510), n
        p.unlink()


def test_a_later_cards_free_line_does_not_replace_the_primarys(tmp_path: Path) -> None:
    """A layer split prints "strata serve: CUDA<n>: N MiB of VRAM free with everything
    loaded" (and its LOW form, which recommends --vram-reserve-later-mib) after the
    primary card's line: free_after_load_mib, low and the recommendation are CUDA0's"""
    p = tmp_path / "split.log"
    p.write_text("\n".join([
        MARKER, AUTO, SLOTS, FREE,
        "strata serve: CUDA1: 640 MiB of VRAM free with everything loaded",
        "strata serve: CUDA2: 140 MiB of VRAM free with everything loaded - LOW: its window graphs are "
        "captured on first use and need room too, and a full card can stall a request; add "
        "--vram-reserve-later-mib 992 to the config's args (or lower --max-context)",
    ]) + "\n")
    s = sizing(p)
    assert s is not None
    assert s.free_after_load_mib == 510
    assert s.low is False and s.recommended_reserve_mib is None
