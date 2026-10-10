"""
P3-1 process-tree ledger: src/footprint/measure.py

Every reader takes a `proc_root` (default ``/proc``) so tests run on a fake
tree. The card pins three readers:

  - ``tree(pid, proc_root)`` — *pid* and every descendant at any depth, from
    the ppids in ``<proc_root>/*/stat``; *pid* first, ``[]`` if it is gone;
  - ``vram_bytes(pids, proc_root)`` — the DRM fdinfo of every pid, deduplicated
    by ``(drm-pdev, drm-client-id)`` across all *pids* (P3-0's rule: a client
    seen through several fds of one pid, or through several pids, counts once):
    ``{"vram_bytes", "gtt_bytes", "per_pdev": {pdev: vram bytes},
    "duplicates_dropped"}``;
  - ``ram(pids, proc_root)`` — summed over *pids*: ``smaps_rollup``'s
    ``Anonymous + Swap`` as ``anon_bytes`` and ``Rss - Anonymous`` as
    ``mapped_bytes`` (the card says ``RssAnon``, which is ``/proc/<pid>/status``'s
    name; ``smaps_rollup`` calls the same pages ``Anonymous``), plus ``minflt`` and
    ``majflt`` from ``stat`` (fields 10 and 12, counted after the comm).

The engine fixtures are the real ``/proc`` files P3-0's ``--dump`` captured
(``tests/fixtures/proc/``, README there), one set per engine; every expected
number below is read from those files. The cases no capture shows (a client
shared across two pids, swap, a comm with spaces and parens, deeper trees,
a pid that vanished) use small synthetic trees.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "proc"
KiB = 1024
GPU = "0000:03:00.0"   # the R9700 (router GPU 0)
IGPU = "0000:7b:00.0"  # the iGPU: every engine also opens it, holding a few KiB


@pytest.fixture(scope="module")
def measure():
    # Imported here, not at module level, so a missing module fails these tests one
    # by one instead of stopping the whole suite at collection.
    from footprint import measure as m
    return m


@pytest.fixture
def vulkan() -> Path:
    """llama.cpp Vulkan (27B): supervisor 738199 -> worker 738249"""
    return FIXTURES / "llama-vulkan"


@pytest.fixture
def rocm() -> Path:
    """llama.cpp ROCm (Coder-Next): supervisor 738378 -> worker 738420"""
    return FIXTURES / "llama-rocm"


@pytest.fixture
def strata() -> Path:
    """Strata (Flash-Next): serve wrapper 738585 -> engine 738587"""
    return FIXTURES / "strata"


@pytest.fixture
def all_engines(tmp_path: Path) -> Path:
    """The three captures merged into one proc root: three sibling trees under router 738128"""
    root = tmp_path / "proc"
    for engine in ("llama-vulkan", "llama-rocm", "strata"):
        shutil.copytree(FIXTURES / engine, root, dirs_exist_ok=True)
    return root


def write_pid(root: Path, pid: int, ppid: int, comm: str = "proc", *,
              smaps: dict[str, int] | None = None, fdinfo: dict[str, dict[str, str]] | None = None,
              minflt: int = 0, majflt: int = 0) -> None:
    """One synthetic /proc/<pid>: a stat line, optionally smaps_rollup (kB) and DRM fdinfo files"""
    d = root / str(pid)
    d.mkdir(parents=True)
    # Fields 3.. after the comm: state ppid pgrp session tty tpgid flags minflt cminflt majflt cmajflt utime ...
    (d / "stat").write_text(f"{pid} ({comm}) S {ppid} {ppid} {ppid} 0 -1 4194304 "
                            f"{minflt} 0 {majflt} 0 99 7 0 0 20 0 1 0 100 0 0\n")
    if smaps is not None:
        (d / "smaps_rollup").write_text(
            "00400000-7fff00000000 ---p 00000000 00:00 0                          [rollup]\n"
            + "".join(f"{key}:{value:>18} kB\n" for key, value in smaps.items()))
    if fdinfo is not None:
        (d / "fdinfo").mkdir()
        for fd, keys in fdinfo.items():
            (d / "fdinfo" / fd).write_text("pos:\t0\nflags:\t02100002\nmnt_id:\t26\n"
                                           + "".join(f"{key}:\t{value}\n" for key, value in keys.items()))


def drm(client: str, pdev: str = GPU, vram: str = "0 KiB", gtt: str = "0 KiB") -> dict[str, str]:
    return {"drm-driver": "amdgpu", "drm-pdev": pdev, "drm-client-id": client,
            "drm-memory-vram": vram, "drm-memory-gtt": gtt}


# tree(pid)


def test_tree_is_the_pid_then_its_descendants(measure, rocm: Path):
    assert measure.tree(738378, rocm) == [738378, 738420]


def test_tree_of_a_leaf_is_itself(measure, rocm: Path):
    assert measure.tree(738420, rocm) == [738420]


def test_tree_reaches_strata_engine_under_its_wrapper(measure, strata: Path):
    """Strata's VRAM is in the engine, a child of the serve wrapper the router spawned"""
    assert measure.tree(738585, strata) == [738585, 738587]


def test_tree_excludes_sibling_trees(measure, all_engines: Path):
    """Three replicas under one router: each tree holds only its own processes"""
    assert measure.tree(738199, all_engines) == [738199, 738249]
    assert measure.tree(738378, all_engines) == [738378, 738420]
    assert measure.tree(738585, all_engines) == [738585, 738587]


def test_tree_goes_to_any_depth(measure, tmp_path: Path):
    root = tmp_path / "proc"
    write_pid(root, 10, 1)
    write_pid(root, 11, 10)
    write_pid(root, 12, 11)
    write_pid(root, 13, 12)
    write_pid(root, 14, 10)
    write_pid(root, 20, 1)  # a sibling of 10, not under it
    tree = measure.tree(10, root)
    assert tree[0] == 10
    assert sorted(tree) == [10, 11, 12, 13, 14]


def test_tree_parses_a_comm_with_spaces_and_parens(measure, tmp_path: Path):
    """The ppid is the field after the LAST ") ": a comm may hold both"""
    root = tmp_path / "proc"
    write_pid(root, 10, 1)
    write_pid(root, 11, 10, comm="strata (worker) 2")
    write_pid(root, 12, 11, comm=") 99 (")
    assert sorted(measure.tree(10, root)) == [10, 11, 12]


def test_tree_of_a_vanished_pid_is_empty(measure, rocm: Path):
    assert measure.tree(999999, rocm) == []


def test_tree_defaults_to_the_real_proc(measure):
    assert measure.tree(os.getpid())[0] == os.getpid()


# vram_bytes(pids)


def test_vram_vulkan_counts_a_client_seen_through_two_fds_once(measure, vulkan: Path):
    """Every Vulkan client is open on two fds (3+4, 5+6 in the supervisor, 3+4, 6+9 in the
    worker): four duplicate sightings, dropped. Counted twice, the worker would read 61 GB."""
    result = measure.vram_bytes([738199, 738249], vulkan)
    assert result["vram_bytes"] == (12 + 12 + 12 + 31258748) * KiB
    assert result["gtt_bytes"] == (2048 + 2048 + 2048 + 1703056) * KiB
    assert result["per_pdev"] == {GPU: (12 + 31258748) * KiB, IGPU: (12 + 12) * KiB}
    assert result["duplicates_dropped"] == 4


def test_vram_rocm(measure, rocm: Path):
    result = measure.vram_bytes([738378, 738420], rocm)
    assert result["vram_bytes"] == (48 + 28 + 32 + 32490748) * KiB
    assert result["gtt_bytes"] == (6180 + 2088 + 2088 + 8268) * KiB
    assert result["per_pdev"] == {GPU: (48 + 32490748) * KiB, IGPU: (28 + 32) * KiB}
    assert result["duplicates_dropped"] == 0


def test_vram_strata_wrapper_holds_no_drm_client(measure, strata: Path):
    """The serve wrapper has no fdinfo DRM keys at all; the engine holds the model"""
    result = measure.vram_bytes([738585, 738587], strata)
    assert result["vram_bytes"] == (32801904 + 32) * KiB
    assert result["gtt_bytes"] == (8268 + 2088) * KiB
    assert result["per_pdev"] == {GPU: 32801904 * KiB, IGPU: 32 * KiB}
    assert result["duplicates_dropped"] == 0
    assert measure.vram_bytes([738585], strata)["vram_bytes"] == 0


def test_vram_counts_a_client_shared_across_two_pids_once(measure, tmp_path: Path):
    """The card's rule: a (pdev, client id) passed from one pid to another (Strata's wrapper
    hands the engine its render fd) is one client, not two"""
    root = tmp_path / "proc"
    write_pid(root, 10, 1, fdinfo={"5": drm("700", vram="1000 KiB", gtt="10 KiB")})
    write_pid(root, 11, 10, fdinfo={"7": drm("700", vram="1000 KiB", gtt="10 KiB"),
                                    "8": drm("701", vram="5 KiB")})
    result = measure.vram_bytes([10, 11], root)
    assert result["vram_bytes"] == 1005 * KiB
    assert result["gtt_bytes"] == 10 * KiB
    assert result["duplicates_dropped"] == 1


def test_vram_dedups_on_the_pair_not_the_client_id(measure, tmp_path: Path):
    """Client ids are per device: the same id on two pdevs is two clients"""
    root = tmp_path / "proc"
    write_pid(root, 10, 1, fdinfo={"3": drm("42", pdev=GPU, vram="100 KiB"),
                                   "4": drm("42", pdev=IGPU, vram="7 KiB")})
    result = measure.vram_bytes([10], root)
    assert result["per_pdev"] == {GPU: 100 * KiB, IGPU: 7 * KiB}
    assert result["duplicates_dropped"] == 0


def test_vram_reads_the_unit_suffix(measure, tmp_path: Path):
    """DRM fdinfo memory values carry an optional unit: none (bytes), KiB or MiB"""
    root = tmp_path / "proc"
    write_pid(root, 10, 1, fdinfo={"3": drm("1", vram="3 MiB", gtt="2048"),
                                   "4": drm("2", vram="4 KiB", gtt="1 MiB")})
    result = measure.vram_bytes([10], root)
    assert result["vram_bytes"] == 3 * 1024 * KiB + 4 * KiB
    assert result["gtt_bytes"] == 2048 + 1024 * KiB


def test_vram_skips_fds_that_are_not_drm_clients(measure, tmp_path: Path):
    root = tmp_path / "proc"
    write_pid(root, 10, 1, fdinfo={"0": {}, "3": drm("9", vram="64 KiB")})
    assert measure.vram_bytes([10], root)["vram_bytes"] == 64 * KiB


def test_vram_of_a_vanished_pid_is_zero(measure, rocm: Path):
    """A pid that exited between tree() and the read contributes nothing and raises nothing"""
    result = measure.vram_bytes([999999], rocm)
    assert (result["vram_bytes"], result["gtt_bytes"], result["per_pdev"]) == (0, 0, {})
    both = measure.vram_bytes([738420, 999999], rocm)
    assert both["vram_bytes"] == (32490748 + 32) * KiB


def test_vram_of_no_pids_is_zero(measure, rocm: Path):
    assert measure.vram_bytes([], rocm) == {"vram_bytes": 0, "gtt_bytes": 0, "per_pdev": {},
                                            "duplicates_dropped": 0}


# ram(pids): smaps_rollup + stat faults


@pytest.mark.parametrize("engine, pid, rss, anonymous, minflt, majflt", [
    ("llama-vulkan", 738199, 88324, 11524, 4863, 0),
    ("llama-vulkan", 738249, 1350396, 325240, 420384, 0),
    ("llama-rocm", 738378, 222436, 27744, 11298, 4),
    ("llama-rocm", 738420, 23212304, 445756, 5743426, 5),
    ("strata", 738585, 200348, 185936, 52977, 0),
    ("strata", 738587, 35983312, 34907560, 10497573, 46),
])
def test_ram_of_one_captured_pid(measure, engine: str, pid: int, rss: int, anonymous: int,
                                 minflt: int, majflt: int):
    """Each capture has Swap 0, so anon is Anonymous; majflt is stat field 12, not utime (14)"""
    assert measure.ram([pid], FIXTURES / engine) == {
        "anon_bytes": anonymous * KiB, "mapped_bytes": (rss - anonymous) * KiB,
        "minflt": minflt, "majflt": majflt}


def test_ram_sums_over_the_tree(measure, strata: Path):
    assert measure.ram([738585, 738587], strata) == {
        "anon_bytes": (185936 + 34907560) * KiB,
        "mapped_bytes": (200348 - 185936 + 35983312 - 34907560) * KiB,
        "minflt": 52977 + 10497573, "majflt": 0 + 46}


def test_ram_counts_swapped_anon_as_anon(measure, tmp_path: Path):
    """anon = Anonymous + Swap: an anonymous page pushed to swap is still the process's"""
    root = tmp_path / "proc"
    write_pid(root, 10, 1, smaps={"Rss": 1000, "Pss": 900, "Anonymous": 600, "Swap": 250},
              minflt=12, majflt=3)
    assert measure.ram([10], root) == {"anon_bytes": 850 * KiB, "mapped_bytes": 400 * KiB,
                                       "minflt": 12, "majflt": 3}


def test_ram_reads_faults_after_a_comm_with_spaces(measure, tmp_path: Path):
    root = tmp_path / "proc"
    write_pid(root, 10, 1, comm="strata (x) 7 8", smaps={"Rss": 8, "Anonymous": 8, "Swap": 0},
              minflt=111, majflt=22)
    result = measure.ram([10], root)
    assert (result["minflt"], result["majflt"]) == (111, 22)


def test_ram_of_a_vanished_pid_is_zero(measure, rocm: Path):
    assert measure.ram([999999], rocm) == {"anon_bytes": 0, "mapped_bytes": 0, "minflt": 0, "majflt": 0}
    assert measure.ram([738378, 999999], rocm)["anon_bytes"] == 27744 * KiB


def test_ram_of_no_pids_is_zero(measure, rocm: Path):
    assert measure.ram([], rocm) == {"anon_bytes": 0, "mapped_bytes": 0, "minflt": 0, "majflt": 0}


def test_ram_defaults_to_the_real_proc(measure):
    result = measure.ram([os.getpid()])
    assert result["anon_bytes"] > 0
    assert result["minflt"] > 0


# The three readers together, as P3-2's sampler will call them


@pytest.mark.parametrize("engine, root_pid, vram_kib", [
    ("llama-vulkan", 738199, 12 + 12 + 12 + 31258748),
    ("llama-rocm", 738378, 48 + 28 + 32 + 32490748),
    ("strata", 738585, 32801904 + 32),
])
def test_tree_then_vram_matches_the_capture_report(measure, all_engines: Path, engine: str,
                                                   root_pid: int, vram_kib: int):
    """tree() then vram_bytes() on the merged root gives each replica the total P3-0's probe
    reported for it (tests/fixtures/proc/<engine>.report.txt), untouched by its siblings"""
    pids = measure.tree(root_pid, all_engines)
    assert measure.vram_bytes(pids, all_engines)["vram_bytes"] == vram_kib * KiB
