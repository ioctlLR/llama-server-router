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

The readers' contract is a sampler running against a *live* ``/proc`` every
5 s (P3-2), and the scan is not atomic: by the time every stat line has been
read, pids have exited and been reused, so the ppid edges one pass collects
are not a tree — they can contain cycles (a parent read before its death, a
pid reused as a descendant of its own child read after). The randomized
invariant test at the bottom pins what ``tree()`` must be over any such graph;
the pinned cases beside it are the cycles it found.

A live scan also meets stat lines it cannot read: a pid that exited between
the ``iterdir`` and the read, a partial read, and a comm that is not text at
all (a process name is 15 raw bytes, and the kernel writes them verbatim). The
stat tail — the ppid, ``minflt``, ``majflt`` — is ASCII after the comm, so an
8-bit name is readable. The randomized invariant for that is beside the cycles
one, and a live ``/proc`` scan of a *whole machine* is what P3-2 does, so a
stray 8-bit process name far from any replica is on that path too.

The last sections pin the rules whole rather than case by case: one randomized
invariant per shape (a churned ppid graph, every stat line a scan can dial, an
arbitrary fdinfo forest) and one over a proc root in *all* the kernel's formats
at once — arbitrary task-name bytes, a ``smaps_rollup`` whose ledger lines sit
among the other lines this box's rollups carry, and fdinfo files holding clients
among amdgpu's five other vram keys, each figure in a unit form the kernel
writes. Beside them a test names a *live* process and its own child with 8-bit
bytes through ``prctl(PR_SET_NAME)`` and reads them from the real ``/proc``, so
the bytes-name path is checked against the kernel's writing and not only
against files the test wrote.
"""

from __future__ import annotations

import ctypes
import multiprocessing
import os
import shutil
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

pytestmark = pytest.mark.unit

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "proc"
KiB = 1024
GPU = "0000:03:00.0"   # the R9700 (router GPU 0)
IGPU = "0000:7b:00.0"  # the iGPU: every engine also opens it, holding a few KiB


@pytest.fixture
def posix_ctype():
    """LC_CTYPE=C for the test's duration, restoring it after: the codec text-mode
    reads default to becomes ASCII, which is what a POSIX-locale deployment has."""
    import locale
    saved = locale.setlocale(locale.LC_CTYPE)
    locale.setlocale(locale.LC_CTYPE, "C")
    try:
        yield locale.getpreferredencoding(False)
    finally:
        locale.setlocale(locale.LC_CTYPE, saved)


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


def write_pid(root: Path, pid: int, ppid: int, comm: str | bytes = "proc", *,
              smaps: dict[str, int] | None = None, fdinfo: dict[str, dict[str, str]] | None = None,
              minflt: int = 0, majflt: int = 0) -> None:
    """One synthetic /proc/<pid>: a stat line, optionally smaps_rollup (kB) and DRM fdinfo files

    The comm goes in as bytes: ``/proc/<pid>/stat`` carries the task's 15-byte
    name verbatim, with no encoding behind it, so a test can write the 8-bit
    names a live /proc holds (see ``test_tree_reads_a_comm_the_kernel_named_in_bytes``).
    """
    d = root / str(pid)
    d.mkdir(parents=True)
    comm = comm.encode() if isinstance(comm, str) else bytes(comm)
    # Fields 3.. after the comm: state ppid pgrp session tty tpgid flags minflt cminflt majflt cmajflt utime ...
    (d / "stat").write_bytes(b"%d (" % pid + comm +
                             b") S %d %d %d 0 -1 4194304 %d 0 %d 0 99 7 0 0 20 0 1 0 100 0 0\n"
                             % (ppid, ppid, ppid, minflt, majflt))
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


# The comm is raw bytes, not text. Shown on this box (kernel 7.0.0-38-generic) by
# naming a process with non-UTF-8 bytes and reading its own stat back:
#   $ .venv/bin/python /tmp/probe_comm.py     # prctl(PR_SET_NAME, b"\xb5\xff\xffbytes")
#   prctl rc 0 errno 0
#   comm bytes: b'\xb5\xff\xffbytes\n'
#   stat bytes: b'792209 (\xb5\xff\xffbytes) R 792207 792207 792207'
#   decodes as UTF-8: NO -> 'utf-8' codec can't decode byte 0xb5 in position 8: invalid start byte
# (the probe: libc.prctl(15, name), then Path("/proc/self/stat").read_bytes();
# this box's live /proc had no such pid at the time: 0 of its numeric entries
# fail a utf-8 decode — the name is any 8-bit executable on the machine, and
# tree() scans all of /proc, so one is enough to reach every caller)


def test_tree_reads_a_comm_the_kernel_named_in_bytes(measure, tmp_path: Path):
    """An 8-bit process name is a normal stat line: the tail (ppid) is ASCII, so
    the pid joins its tree. A sampler must not die on a name it cannot decode —
    and tree() reads every pid's stat to build the children map, so the name
    needs not be in the tree being walked."""
    root = tmp_path / "proc"
    write_pid(root, 10, 1)
    write_pid(root, 11, 10, comm=b"\xb5\xff\xffbytes")      # the bytes prctl wrote above
    write_pid(root, 12, 11, comm=b"caf\xe9-worker")          # latin-1 e-acute
    write_pid(root, 13, 1, comm=b"\xc3\xa9" * 5)             # valid utf-8, for contrast
    write_pid(root, 20, 1, comm=b"\xff\xfe\xfc")             # an 8-bit name in NO relation to 10
    assert measure.tree(10, root) == [10, 11, 12]            # the walk reads every stat
    assert measure.tree(11, root) == [11, 12]
    assert measure.tree(13, root) == [13]


def test_ram_reads_a_comm_the_kernel_named_in_bytes(measure, tmp_path: Path):
    """minflt/majflt sit after the comm, so an 8-bit name is no obstacle: the
    pid's faults and smaps numbers are reported like any other pid's"""
    root = tmp_path / "proc"
    write_pid(root, 10, 1, comm=b"\xb5\xff\xffbytes", smaps={"Rss": 900, "Anonymous": 400, "Swap": 60},
              minflt=4242, majflt=7)
    write_pid(root, 11, 10, comm=b"caf\xe9", smaps={"Rss": 100, "Anonymous": 10, "Swap": 0},
              minflt=5, majflt=0)
    assert measure.ram([10, 11], root) == {
        "anon_bytes": (400 + 60 + 10) * KiB, "mapped_bytes": (900 - 400 + 100 - 10) * KiB,
        "minflt": 4247, "majflt": 7}


def test_vram_reads_a_pid_whose_tree_has_a_named_in_bytes_sibling(measure, tmp_path: Path):
    """fdinfo's own keys are ASCII, so the VRAM ledger is whole beside such a name"""
    root = tmp_path / "proc"
    write_pid(root, 10, 1, comm=b"\xb5\xff", fdinfo={"3": drm("88", vram="512 KiB")})
    write_pid(root, 11, 10, comm=b"\xff\xfe", fdinfo={"4": drm("89", vram="1 MiB")})
    assert measure.vram_bytes([10, 11], root)["vram_bytes"] == (512 + 1024) * KiB


def test_readers_of_a_utf8_name_do_not_depend_on_the_locale_codec(measure, tmp_path: Path,
                                                                   posix_ctype):
    """A name in ordinary UTF-8 (a binary called "café-llama") reads too, under a
    POSIX LC_CTYPE where the codec `read_text()` defaults to is ASCII. The readers
    must not lean on the locale: the deployment sets no locale of its own (no
    LANG or LC_* line in docker/, module.nix, package.nix or flake.nix).

    The premise, shown on this box:
      $ env -i LC_CTYPE=C PYTHONUTF8=0 PYTHONCOERCECLOCALE=0 .venv/bin/python -c \
            "import locale; print(repr(locale.getpreferredencoding(False)))"
      'ANSI_X3.4-1968'
    (with PEP 538 coercion left on, as it is in this checkout, the same probe
    prints 'utf-8'; the readers cannot count on that being true where they run)
    """
    assert posix_ctype == "ANSI_X3.4-1968"      # the locale codec is ASCII here
    root = tmp_path / "proc"
    write_pid(root, 10, 1, comm="caf\u00e9-llama".encode(),
              smaps={"Rss": 500, "Anonymous": 200, "Swap": 0}, minflt=9, majflt=1)
    write_pid(root, 11, 10, comm="\u5c65\u53f2-server".encode(),
              smaps={"Rss": 300, "Anonymous": 100, "Swap": 20}, minflt=4, majflt=0)
    assert measure.tree(10, root) == [10, 11]
    assert measure.ram([10, 11], root) == {"anon_bytes": 320 * KiB, "mapped_bytes": 500 * KiB,
                                           "minflt": 13, "majflt": 1}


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


def test_proc_root_is_the_knob_and_accepts_a_str(measure, tmp_path: Path):
    """Every reader takes proc_root (the card's only knob) as a str or a Path; a
    root that is not a directory reads as an empty tree, not an error"""
    root = tmp_path / "proc"
    write_pid(root, 10, 1, smaps={"Rss": 8, "Anonymous": 8, "Swap": 0},
              fdinfo={"3": drm("5", vram="8 KiB")}, minflt=1, majflt=2)
    as_str = str(root)
    assert measure.tree(10, root) == measure.tree(10, as_str) == [10]
    assert measure.vram_bytes([10], as_str)["vram_bytes"] == 8 * KiB
    assert measure.ram([10], as_str) == measure.ram([10], root)
    not_a_dir = tmp_path / "a-file"          # a proc_root that is a file
    not_a_dir.write_text("10 (llama-server) S 1 1 1 0 -1 0 0 0 0 0 0\n")
    assert measure.tree(10, not_a_dir) == []
    assert measure.vram_bytes([10], not_a_dir)["vram_bytes"] == 0
    assert measure.ram([10], not_a_dir) == {"anon_bytes": 0, "mapped_bytes": 0,
                                            "minflt": 0, "majflt": 0}


# ---------------------------------------------------------------------------
# tree() over a churned ppid graph: the sampler's contract (Hypothesis)
# ---------------------------------------------------------------------------


def tree_in_child(measure, pid: int, root: Path, timeout: float) -> list[int] | None:
    """``measure.tree()`` in a forked child, killed after *timeout*: a walk that
    never terminates must fail the test, not wedge the suite. Returns the list,
    or None if the walk had not returned when the child was killed."""
    ctx = multiprocessing.get_context("fork")
    box: multiprocessing.Queue = ctx.Queue()
    proc = ctx.Process(target=lambda: box.put(measure.tree(pid, root)), daemon=True)
    proc.start()
    proc.join(timeout)
    if proc.is_alive():
        proc.terminate()
        proc.join(timeout)
        return None
    if proc.exitcode != 0:
        raise AssertionError(f"tree() died in the child (exitcode {proc.exitcode})")
    return box.get_nowait()


def guarded_reachable(root: int, parents: dict[int, int], truncated: int | None) -> frozenset[int]:
    """The pids a walk from *root* must find: the reachable set of the ppid graph,
    each pid at most once. *truncated* is a pid whose stat line the scan could not
    read (a partial read, an empty one, a file the pid's exit took away): it gives
    no edge, like a vanished pid, and an empty tree when it is the root."""
    if root == truncated:
        return frozenset()
    kids: dict[int, list[int]] = {}
    for pid, ppid in parents.items():
        if pid != truncated:
            kids.setdefault(ppid, []).append(pid)
    seen: set[int] = set()
    stack = [root]
    while stack:
        current = stack.pop()
        if current in seen:
            continue
        seen.add(current)
        stack.extend(kids.get(current, []))
    return frozenset(seen)


@st.composite
def churned_graph(draw):
    """One non-atomic /proc scan: each pid's ppid is read at its own moment, so it
    is any pid in the graph (cycles, self-parents), the parent of a pid reused
    under its own child, or 1 (outside the root); at most one pid churns mid-scan
    and leaves a truncated stat line."""
    pids = draw(st.lists(st.integers(200, 235), max_size=10, unique=True, min_size=1))
    parents = {pid: draw(st.sampled_from(pids + [1])) for pid in pids}
    truncated = draw(st.one_of(st.none(), st.sampled_from(pids)))
    return pids[0], parents, truncated


# tmp_path is a function-scoped fixture and @given runs the body many times in
# one call, so it is NOT reset between examples: an example that writes a proc
# root into it must wipe the dir first (the test asserts the dir holds exactly
# its own graph, so a leftover from an earlier example fails here, not as a
# spurious mismatch later). Shown on this box:
#   $ .venv/bin/python -m pytest /tmp/probe_tmppath.py -q -s   # @given body writing tmp_path/marker
#   distinct tmp_path dirs across examples: 1
#   ('/tmp/pytest-of-user/pytest-55/test_tmp_path_shared_across_ex0', 'marker present at example start:', False)
#   ('/tmp/pytest-of-user/pytest-55/test_tmp_path_shared_across_ex0', 'marker present at example start:', True)
#   ... (True for every later example)
CHURN_SETTINGS = settings(
    max_examples=60,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
)


def check_churned_graph(measure, tmp_path: Path, graph) -> None:
    """The rule over any ppid graph a live scan can yield: tree() terminates, puts
    *pid* first, lists every pid at most once, and yields exactly the pids
    reachable from *pid* — a cycle from pid reuse must stop the walk, not spin it
    (the module's contract: "a sampler of live trees must survive process churn")"""
    root_pid, parents, truncated = graph
    root = tmp_path / "proc"
    if root.exists():
        shutil.rmtree(root)
    for pid, ppid in parents.items():
        write_pid(root, pid, ppid)
        if pid == truncated:
            (root / str(pid) / "stat").write_text(f"{pid} (strata (wor")  # partial read
    on_disk = sorted(int(p.name) for p in root.iterdir())
    assert on_disk == sorted(parents), (
        f"the example's proc root holds {on_disk}, not its own graph {sorted(parents)}:"
        " tmp_path is shared across a @given body, so an example that writes a graph"
        " must wipe the dir it writes into"
    )
    expected = guarded_reachable(root_pid, parents, truncated)
    tree = tree_in_child(measure, root_pid, root, timeout=2.0)
    assert tree is not None, (
        f"tree({root_pid}) walked the ppid graph {parents} forever: a cycle in the"
        " ppids a live scan collected never terminates the walk"
    )
    if expected:
        assert tree[0] == root_pid
    assert len(set(tree)) == len(tree), f"tree() listed a pid twice: {tree}"
    assert frozenset(tree) == expected


@CHURN_SETTINGS
@given(graph=churned_graph())
def test_tree_is_the_guarded_reachable_set_over_churned_graphs(measure, tmp_path: Path, graph):
    check_churned_graph(measure, tmp_path, graph)


@pytest.mark.parametrize("parents", [
    {10: 11, 11: 10},               # pid reuse mid-scan: a parent read before its death
    {10: 10},                       # a pid that is its own parent
    {10: 11, 11: 12, 12: 10},       # a three-pid cycle
])
def test_tree_terminates_on_a_ppid_cycle(measure, tmp_path: Path, parents: dict[int, int]):
    """The pinned cycles the randomized invariant found: each must yield the
    reachable pids, *pid* first and once, not spin forever"""
    root = tmp_path / "proc"
    for pid, ppid in parents.items():
        write_pid(root, pid, ppid)
    tree = tree_in_child(measure, 10, root, timeout=5.0)
    assert tree is not None, (
        f"tree(10) walked the cycle {parents} forever: the walk has no visited guard,"
        " so one cycle in a live /proc scan wedges P3-2's sampler"
    )
    assert tree[0] == 10
    assert len(set(tree)) == len(tree)
    assert set(tree) == set(parents)


# ---------------------------------------------------------------------------
# every stat line a live scan can hand the readers (Hypothesis)
# ---------------------------------------------------------------------------

# The task name verbatim: 15 raw bytes, with parens, spaces and 8-bit names the
# kernel writes with no encoding behind them (the prctl probe above shows the box
# accepting b"\xb5\xff\xffbytes" and putting it in stat).
# A name may also hold a newline or a tab, which the kernel writes into the stat
# FILE literally (see the prctl probe in
# test_readers_read_a_process_the_kernel_itself_named_in_bytes: naming a process
# b"a\nb" gives b'832671 (a\nb) R 832670 832670 832670', a three-line file whose
# first line holds no ppid), and PR_SET_NAME takes at most 15 bytes, so the
# kernel's own line never carries a longer comm.
NAME_BYTES = [b"llama-server", b"strata (worker) 2", b") 99 (", b"caf\xe9",
              b"\xb5\xff\xffbytes", b"\xc3\xa9\xe7\xbb\x8d", b"x", b"",
              b"a\nb", b"x\t9) 7", b"15bytes-long-nam", b") ) , ()"]

# A stat line a live scan can find unreadable: the pid exited between the
# iterdir and the read, a partial read, an empty read. Each gives no ppid,
# like a vanished pid, and must raise nothing.
UNREADABLE = ["missing", "partial", "empty"]

STAT_SETTINGS = settings(
    max_examples=80,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
)


@st.composite
def stat_lines(draw):
    """A small acyclic tree (a parent is drawn from the pids before it, as a real
    scan of a fresh tree yields) with 8-bit comms throughout, and at most one
    pid whose stat line the scan could not read."""
    pids = [300 + i for i in range(draw(st.integers(1, 5)))]
    spec = {}
    for i, pid in enumerate(pids):
        rss = draw(st.integers(0, 200000))
        spec[pid] = {"ppid": draw(st.sampled_from(pids[:i] + [1])),
                     "comm": draw(st.sampled_from(NAME_BYTES)),
                     "rss": rss, "anon": draw(st.integers(0, rss)),
                     "swap": draw(st.integers(0, 500)),
                     "minflt": draw(st.integers(0, 10 ** 7)),
                     "majflt": draw(st.integers(0, 10 ** 4))}
    damaged = draw(st.one_of(st.none(),
                             st.tuples(st.sampled_from(pids), st.sampled_from(UNREADABLE))))
    return pids, spec, damaged


def write_damaged_stat(root: Path, pid: int, mode: str) -> None:
    stat = root / str(pid) / "stat"
    if mode == "missing":
        stat.unlink()                      # the pid exited after the iterdir
    elif mode == "partial":
        stat.write_bytes(stat.read_bytes()[:12])   # a read cut mid-comm: no ") " left
    elif mode == "empty":
        stat.write_bytes(b"")


def check_stat_lines(measure, tmp_path: Path, data) -> None:
    """The rule over every stat line the sampler can meet: no reader raises, the
    fields that sit after the comm (the ppid, minflt, majflt) are read whenever
    the line has them — so an 8-bit process name is a readable line and its pid
    joins the tree and the sums — and a line that cannot be read drops only its
    own pid's edge, never the scan."""
    pids, spec, damaged = data
    root = tmp_path / "proc"
    if root.exists():
        shutil.rmtree(root)                # tmp_path is shared across examples
    unreadable: int | None = None
    for pid, s in spec.items():
        write_pid(root, pid, s["ppid"], comm=s["comm"],
                  smaps={"Rss": s["rss"], "Anonymous": s["anon"], "Swap": s["swap"]},
                  fdinfo={"3": drm(str(pid), vram=f"{pid - 299} KiB")},
                  minflt=s["minflt"], majflt=s["majflt"])
        if damaged is not None and damaged[0] == pid:
            write_damaged_stat(root, pid, damaged[1])
            unreadable = pid
    root_pid = pids[0]
    parents = {p: s["ppid"] for p, s in spec.items()}
    tree = measure.tree(root_pid, root)
    assert frozenset(tree) == guarded_reachable(root_pid, parents, unreadable)
    assert len(set(tree)) == len(tree), f"tree() listed a pid twice: {tree}"
    if tree:
        assert tree[0] == root_pid
    assert measure.ram(pids, root) == {
        "anon_bytes": sum(s["anon"] + s["swap"] for s in spec.values()) * KiB,
        "mapped_bytes": sum(s["rss"] - s["anon"] for s in spec.values()) * KiB,
        "minflt": sum(s["minflt"] for p, s in spec.items() if p != unreadable),
        "majflt": sum(s["majflt"] for p, s in spec.items() if p != unreadable)}
    # fdinfo's own keys are ASCII, so the VRAM ledger is whole over any stat line
    assert measure.vram_bytes(pids, root)["vram_bytes"] == sum(
        (p - 299) for p in pids) * KiB


@STAT_SETTINGS
@given(data=stat_lines())
def test_readers_parse_every_stat_line_a_live_scan_finds(measure, tmp_path: Path, data):
    check_stat_lines(measure, tmp_path, data)


# ---------------------------------------------------------------------------
# vram_bytes' dedup over an arbitrary fdinfo forest (Hypothesis)
# ---------------------------------------------------------------------------


@st.composite
def fdinfo_forest(draw):
    """Every fd of every pid, each holding one (pdev, drm-client-id) or being a
    plain fd: a client reached through dup()'d fds of one pid and through fds of
    several pids (Strata's wrapper handing the engine its render fd), the pair
    seen across devices, and client ids repeated across pids."""
    pids = [400 + i for i in range(draw(st.integers(1, 4)))]
    pairs = draw(st.lists(st.tuples(st.sampled_from([GPU, IGPU]), st.integers(500, 506)),
                          max_size=6, unique=True))
    clients = [{"pdev": p, "id": str(c), "vram": draw(st.integers(0, 5000)),
                "gtt": draw(st.integers(0, 900))} for p, c in pairs]
    owner: dict[tuple[int, str], int | None] = {}
    for pid in pids:
        for fd in range(draw(st.integers(0, 4))):
            owner[(pid, str(fd))] = draw(st.one_of(
                st.none(), st.sampled_from(range(len(clients))) if clients else st.none()))
    return pids, clients, owner


def check_fdinfo_forest(measure, tmp_path: Path, forest) -> None:
    """The card's rule over any fdinfo forest: one entry per (drm-pdev,
    drm-client-id) however many fds of how many pids reveal it, vram and gtt
    summed once per client, per_pdev a partition of vram_bytes, and
    duplicates_dropped every sighting past the first."""
    pids, clients, owner = forest
    root = tmp_path / "proc"
    if root.exists():
        shutil.rmtree(root)                # tmp_path is shared across examples
    sightings = 0
    seen: set[int] = set()
    for (pid, fd), idx in owner.items():
        d = root / str(pid) / "fdinfo"
        d.mkdir(parents=True, exist_ok=True)
        if idx is None:
            (d / fd).write_text("pos:\t0\nflags:\t02100002\nmnt_id:\t26\n")
            continue
        c = clients[idx]
        sightings += 1
        seen.add(idx)
        (d / fd).write_text("pos:\t0\n" + "".join(
            f"{k}:\t{v}\n" for k, v in drm(c["id"], pdev=c["pdev"],
                                           vram=f"{c['vram']} KiB",
                                           gtt=f"{c['gtt']} KiB").items()))
    live = [clients[i] for i in sorted(seen)]
    expected_per_pdev: dict[str, int] = {}
    for c in live:
        expected_per_pdev[c["pdev"]] = expected_per_pdev.get(c["pdev"], 0) + c["vram"] * KiB
    got = measure.vram_bytes(pids, root)
    assert got["vram_bytes"] == sum(c["vram"] for c in live) * KiB, (pids, owner, got)
    assert got["gtt_bytes"] == sum(c["gtt"] for c in live) * KiB, (pids, owner, got)
    assert got["per_pdev"] == expected_per_pdev, (pids, owner, got)
    assert sum(got["per_pdev"].values()) == got["vram_bytes"], got
    assert got["duplicates_dropped"] == sightings - len(live), (pids, owner, got)


@STAT_SETTINGS
@given(forest=fdinfo_forest())
def test_vram_bytes_is_one_entry_per_client_over_random_fdinfo(measure, tmp_path: Path, forest):
    check_fdinfo_forest(measure, tmp_path, forest)


# ---------------------------------------------------------------------------
# all three readers over any proc root written in the kernel's own formats
# (Hypothesis): every ledger rule at once, against an independent model
# ---------------------------------------------------------------------------

# A task name is the 15 bytes of PR_SET_NAME verbatim (TASK_COMM_LEN is 16 with
# the NUL). Shown on this box (kernel 7.0.0-38-generic) by naming the running
# process with ctypes and reading its own stat back as bytes:
#   $ .venv/bin/python -c "import ctypes, os; \
#         libc = ctypes.CDLL('libc.so.6'); \
#         libc.prctl(15, ctypes.create_string_buffer(b'a\nb'), 0, 0, 0); \
#         print(open(f'/proc/{os.getpid()}/stat', 'rb').read()[:34])"
#   b'832671 (a\nb) R 832670 832670 832670'
# so the alphabet is weighted to the bytes that make the line hard to split: the
# kernel's separator is the LAST `) "`, and a name full of `) `, newlines, tabs
# and 8-bit bytes is a normal line.
COMM_ALPHABET = b"() \t\n0123456789SRZ\xff\xe9\xa9"

# The other lines this box's smaps_rollup files carry, taken from the keys of
# every readable one on it:
#   $ for p in $(ls /proc | grep -E '^[0-9]+$'); do [ -r /proc/$p/smaps_rollup ] \
#         && cat /proc/$p/smaps_rollup; done | sed 's/:.*//' | grep -E '^[A-Za-z]' \
#         | sort | uniq -c
#     188 SwapPss / Swap / ShmemPmdMapped / Shared_Hugetlb / Shared_Dirty /
#     Shared_Clean / Rss / Referenced / Pss_Shmem / Pss_File / Pss_Dirty /
#     Pss_Anon / Pss / Private_Hugetlb / Private_Dirty / Private_Clean / Locked /
#     LazyFree / KSM / FilePmdMapped / Anonymous / AnonHugePages
# They share prefixes with the ledger's three (Pss_Anon, SwapPss), which is what
# makes them the noise worth drawing. (`grep -c '^RssAnon' /proc/self/smaps_rollup`
# -> 0: the rollup has no RssAnon line, the card's point, and the file starts with
# one range header, `head -2 /proc/self/smaps_rollup` ->
#   62ae5a638000-7fffa2cc3000 ---p 00000000 00:00 0                          [rollup]
#   Rss:                7960 kB)
SMAPS_NOISE = ["Pss: 7 kB", "Pss_Anon: 7 kB", "Pss_File: 7 kB", "Pss_Shmem: 7 kB",
               "Private_Dirty: 7 kB", "Private_Clean: 7 kB", "Shared_Dirty: 7 kB",
               "Shared_Clean: 7 kB", "Referenced: 7 kB", "SwapPss: 7 kB",
               "AnonHugePages: 0 kB", "ShmemPmdMapped: 0 kB", "FilePmdMapped: 0 kB",
               "Shared_Hugetlb: 0 kB", "Private_Hugetlb: 0 kB", "KSM: 0 kB",
               "LazyFree: 7 kB", "Locked: 0 kB"]

# The other keys this box's fdinfo files carry (the same scan of
# /proc/*/fdinfo/*: 44761 lines, 0 of them non-ASCII, keys listed by `sed 's/\t.*//' | sort | uniq -c`).
# amdgpu prints five more vram figures beside drm-memory-vram — total, shared,
# resident, purgeable and amd-requested — and drm-memory-cpu, all of them in KiB
# like the ledger's two. A ledger that summed every key with "vram" in it would
# report multiples of what the driver has on the card.
FDINFO_NOISE = [("ino", "1458"), ("pasid", "117"), ("exp_name", "drm"),
                ("Pid", "1234"), ("NSpid", "1234"),
                ("drm-driver", "amdgpu"),
                ("drm-total-vram", "999 KiB"), ("drm-shared-vram", "7 MiB"),
                ("drm-resident-vram", "12345 KiB"), ("drm-purgeable-vram", "3 KiB"),
                ("amd-requested-vram", "4 KiB"), ("amd-evicted-vram", "5 KiB"),
                ("drm-total-gtt", "6 KiB"), ("drm-resident-gtt", "8 KiB"),
                ("amd-requested-gtt", "9 KiB"), ("drm-memory-cpu", "11 KiB"),
                ("drm-engine-gfx", "238460654932 ns")]

# The figure forms the box's fdinfo writes (every value here ends in " KiB", and
# amdgpu's drm-memory-gtt/drm-memory-cpu carry an extra space before it, as in
# `cat /proc/10780/fdinfo/11` -> `drm-memory-gtt: \t8108 KiB`) plus the forms a
# figure can take in the card's rule, and a value that is not a number at all.
FIGURE_FORMS = ("{n} KiB", "{n}", "{n} MiB", "{n}  KiB", " {n} KiB ", "{n} KB", "none")


@st.composite
def memory_figure(draw):
    """One fdinfo memory figure: the text as it sits in the file and the bytes it
    stands for. The card's units are a bare number (bytes), KiB and MiB; a unit it
    does not name (KB) and a non-number are 0, the reading every figure that is
    not a number gets."""
    n = draw(st.integers(0, 40_000))
    form = draw(st.sampled_from(FIGURE_FORMS))
    text = "not a number" if form == "none" else form.format(n=n)
    bytes_of = {"{n}": n, "{n} KiB": n * KiB, "{n}  KiB": n * KiB, " {n} KiB ": n * KiB,
                "{n} MiB": n * 1024 * KiB, "{n} KB": 0, "none": 0}
    return text, bytes_of[form]


@st.composite
def kernel_forest(draw):
    """A proc root in the kernel's own formats: a small acyclic tree whose every
    pid is named with arbitrary task bytes (no NUL — the kernel's name is a
    NUL-terminated string — and at most 15 of them, what PR_SET_NAME stores), a
    smaps_rollup whose three ledger lines sit in a permutation of the box's other
    rollup lines, and fdinfo files holding DRM clients — one client reached by
    dup'd fds of one pid and by fds of several pids, each figure in one of the
    kernel's unit forms, a client's drm-pdev key present or absent — among the
    box's other fdinfo keys."""
    pids = [600 + i for i in range(draw(st.integers(1, 5)))]
    clients = [{"pdev": draw(st.sampled_from([GPU, IGPU, None])),
                "id": str(draw(st.integers(700, 703))),
                "vram": draw(memory_figure()), "gtt": draw(memory_figure())}
               for _ in range(draw(st.integers(1, 4)))]
    spec, fds = {}, {}
    for i, pid in enumerate(pids):
        rss = draw(st.integers(0, 40_000_000))
        anon, swap = draw(st.integers(0, rss)), draw(st.integers(0, 4000))
        lines = [f"Rss:{rss:>18} kB", f"Anonymous:{anon:>18} kB", f"Swap:{swap:>18} kB"]
        noise = draw(st.lists(st.sampled_from(SMAPS_NOISE), max_size=8, unique=True))
        spec[pid] = {"ppid": draw(st.sampled_from(pids[:i] + [1])),
                     "comm": bytes(draw(st.lists(st.sampled_from(list(COMM_ALPHABET)), max_size=15))),
                     "rss": rss, "anon": anon, "swap": swap,
                     "minflt": draw(st.integers(0, 10 ** 7)),
                     "majflt": draw(st.integers(0, 10 ** 4)),
                     "rollup": list(draw(st.permutations(lines + noise)))}
        fds[pid] = {str(fd): draw(st.one_of(st.none(), st.sampled_from(range(len(clients)))))
                    for fd in range(draw(st.integers(0, 4)))}
    return pids, spec, clients, fds


FOREST_SETTINGS = settings(
    max_examples=80,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
)


def check_forest(measure, tmp_path: Path, forest) -> None:
    """The ledger's rules, all three readers, over any proc root in the formats the
    kernel writes:

    - ``tree()`` is the subtree the ppids reach, *pid* first and once;
    - ``vram_bytes()`` is one entry per ``(drm-pdev, drm-client-id)`` — the figure
      of the fd that revealed it, in whichever unit form the kernel wrote, with
      ``drm-pdev`` present or absent — and no other vram-shaped key of the box's
      fdinfo (total, shared, resident, purgeable, amd-requested) counts;
    - ``ram()`` is ``Anonymous + Swap`` and ``Rss - Anonymous`` from the rollup,
      plus the faults after the comm, and no other line of the rollup (Pss_Anon,
      SwapPss, THPeligible, a second range header) moves them;

    for any task name the kernel can store, and nothing raises."""
    pids, spec, clients, fdmap = forest
    root = tmp_path / "proc"
    if root.exists():
        shutil.rmtree(root)                # tmp_path is shared across examples
    for pid in pids:
        s = spec[pid]
        fdinfo = {}
        for fd, idx in fdmap[pid].items():
            keys = dict(FDINFO_NOISE)
            if idx is not None:
                c = clients[idx]
                if c["pdev"] is not None:
                    keys["drm-pdev"] = c["pdev"]
                keys["drm-client-id"] = c["id"]
                keys["drm-memory-vram"] = c["vram"][0]
                keys["drm-memory-gtt"] = c["gtt"][0]
            fdinfo[fd] = keys
        write_pid(root, pid, s["ppid"], comm=s["comm"], fdinfo=fdinfo,
                  minflt=s["minflt"], majflt=s["majflt"])
        (root / str(pid) / "smaps_rollup").write_text(
            "62ae5a638000-7fffa2cc3000 ---p 00000000 00:00 0                          [rollup]\n"
            + "".join(f"{line}\n" for line in s["rollup"]))

    parents = {p: s["ppid"] for p, s in spec.items()}
    tree = measure.tree(pids[0], root)
    assert tree[0] == pids[0]
    assert len(set(tree)) == len(tree), f"tree() listed a pid twice: {tree}"
    assert frozenset(tree) == guarded_reachable(pids[0], parents, None)

    assert measure.ram(pids, root) == {
        "anon_bytes": sum(s["anon"] + s["swap"] for s in spec.values()) * KiB,
        "mapped_bytes": sum(s["rss"] - s["anon"] for s in spec.values()) * KiB,
        "minflt": sum(s["minflt"] for s in spec.values()),
        "majflt": sum(s["majflt"] for s in spec.values())}

    seen: set[tuple[str, str]] = set()
    want_vram = want_gtt = dupes = 0
    want_per_pdev: dict[str, int] = {}
    for pid in pids:
        for fd in sorted(fdmap[pid], key=int):        # the kernel's fd order: numeric
            idx = fdmap[pid][fd]
            if idx is None:
                continue
            c = clients[idx]
            pdev = c["pdev"] if c["pdev"] is not None else ""
            if (pdev, c["id"]) in seen:
                dupes += 1
                continue
            seen.add((pdev, c["id"]))
            want_vram += c["vram"][1]
            want_gtt += c["gtt"][1]
            want_per_pdev[pdev] = want_per_pdev.get(pdev, 0) + c["vram"][1]
    got = measure.vram_bytes(pids, root)
    assert got["vram_bytes"] == want_vram, (pids, fdmap, clients, got)
    assert got["gtt_bytes"] == want_gtt, (pids, fdmap, clients, got)
    assert got["per_pdev"] == want_per_pdev, (pids, fdmap, clients, got)
    assert sum(got["per_pdev"].values()) == got["vram_bytes"], got
    assert got["duplicates_dropped"] == dupes, (pids, fdmap, clients, got)


@FOREST_SETTINGS
@given(forest=kernel_forest())
def test_readers_answer_the_ledger_rules_for_any_proc_root_in_the_kernels_formats(
        measure, tmp_path: Path, forest):
    check_forest(measure, tmp_path, forest)


# ---------------------------------------------------------------------------
# a process the *kernel* names in bytes: live /proc, not a file the test wrote
# ---------------------------------------------------------------------------

PR_SET_NAME = 15
BYTE_NAME = b"caf\xe9-\xff-router"
BYTE_DESC = b"\xb5\xff\xfe-worxr"


def name_myself(name: bytes) -> None:
    """prctl(PR_SET_NAME, name): the kernel stores the task's 15 bytes and writes
    them into its stat line verbatim. Shown on this box (kernel 7.0.0-38-generic):

      $ .venv/bin/python -c "import ctypes, os; \
            libc = ctypes.CDLL('libc.so.6'); \
            libc.prctl(15, ctypes.create_string_buffer(b'caf\\xe9-\\xff-wrkr'), 0, 0, 0); \
            print(open(f'/proc/{os.getpid()}/stat', 'rb').read()[:40])"
      b'832261 (caf\\xe9-\\xff-wrkr) R 832260 832260'   # rc 0, errno 0

    and that line is not valid UTF-8: 'utf-8' codec can't decode byte 0xe9 in
    position 11: invalid continuation byte."""
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    if libc.prctl(PR_SET_NAME, ctypes.create_string_buffer(name), 0, 0, 0) != 0:
        raise OSError(f"prctl(PR_SET_NAME, {name!r}) failed, errno {ctypes.get_errno()}")


def kernel_named_tree(box, release, name: bytes, desc_name: bytes) -> None:
    """A process and a child of its own, both named with raw bytes by the kernel.
    Each puts (role, pid) in *box* only once its own name is in effect, so the
    reader that pops them reads a stat line the kernel has already written: a
    gate, no sleep, no race."""
    name_myself(name)
    if os.fork() == 0:
        name_myself(desc_name)
        box.put(("desc", os.getpid()))
        release.wait()
        os._exit(0)
    box.put(("root", os.getpid()))
    release.wait()


def live_stat_faults(pid: int) -> tuple[int, int]:
    """minflt/majflt of a live pid, read as bytes and split here: the readers are
    checked against an independent read of the same file, not against a number
    the test wrote. Both processes are blocked in the release gate, so the
    counters do not move between the two reads."""
    tail = (Path("/proc") / str(pid) / "stat").read_bytes().rpartition(b") ")[2].split()
    return int(tail[7]), int(tail[9])


def test_readers_read_a_process_the_kernel_itself_named_in_bytes(measure):
    """The bytes-name path against the live kernel, not a fixture: a process and
    its own child, each named with 8-bit bytes, so /proc/<pid>/stat is a line no
    codec can decode and the ppid and the faults sit after it in ASCII. tree()
    walks it, ram() sums its faults and pages, vram_bytes() reads it, and nothing
    raises — P3-2's sampler runs against a whole machine, where one such name is
    enough to reach every sample of every replica."""
    ctx = multiprocessing.get_context("fork")
    box, release = ctx.Queue(), ctx.Event()
    proc = ctx.Process(target=kernel_named_tree,
                       args=(box, release, BYTE_NAME, BYTE_DESC), daemon=True)
    proc.start()
    roles: dict[str, int] = dict([box.get(timeout=30), box.get(timeout=30)])
    try:
        root_pid, desc_pid = roles["root"], roles["desc"]
        raw = (Path("/proc") / str(root_pid) / "stat").read_bytes()
        assert BYTE_NAME in raw                       # the kernel wrote the bytes
        with pytest.raises(UnicodeDecodeError):
            raw.decode("utf-8")                       # the premise: no codec reads it
        assert measure.tree(root_pid) == [root_pid, desc_pid]
        assert measure.tree(desc_pid) == [desc_pid]
        root_faults, desc_faults = live_stat_faults(root_pid), live_stat_faults(desc_pid)
        result = measure.ram([root_pid, desc_pid])
        assert (result["minflt"], result["majflt"]) == (root_faults[0] + desc_faults[0],
                                                       root_faults[1] + desc_faults[1])
        assert result["anon_bytes"] > 0 and result["mapped_bytes"] > 0
        assert measure.vram_bytes([root_pid, desc_pid]) == {
            "vram_bytes": 0, "gtt_bytes": 0, "per_pdev": {}, "duplicates_dropped": 0}
    finally:
        release.set()                                # let both processes leave
        proc.join(30)
        box.close()


def test_readers_read_a_stat_file_the_kernel_wrote_over_several_lines(measure,
                                                                      tmp_path: Path):
    """A task name may contain a newline and the kernel writes it into the stat
    FILE literally (naming a process b"a\\nb" on this box gives
    b'832671 (a\\nb) R 832670 832670 832670' — three lines, and the ppid is on the
    second of them). The readers read the file and take the fields after the LAST
    b") ", so the pid joins its tree and its faults are summed like any other's."""
    root = tmp_path / "proc"
    write_pid(root, 10, 1, comm=b"a\nb", smaps={"Rss": 100, "Anonymous": 40, "Swap": 8},
              minflt=77, majflt=3)
    write_pid(root, 11, 10, comm=b"tab\tname) 7", fdinfo={"3": drm("91", vram="64 KiB")})
    assert (root / "10" / "stat").read_bytes().count(b"\n") == 2      # the multi-line file
    assert measure.tree(10, root) == [10, 11]
    assert measure.ram([10, 11], root) == {"anon_bytes": 48 * KiB, "mapped_bytes": 60 * KiB,
                                           "minflt": 77, "majflt": 3}
    assert measure.vram_bytes([10, 11], root)["vram_bytes"] == 64 * KiB
