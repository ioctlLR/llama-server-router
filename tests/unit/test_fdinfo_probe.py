"""
P3-0 fdinfo probe (gate): scripts/fdinfo-probe.py, the tree-sum vs sysfs comparison

The probe is the gate for the P3 ledger (docs/scheduler-budgets.md, "Ledger
(decided)"): per-process-tree VRAM from /proc/<pid>/fdinfo/* DRM keys
(drm-driver, drm-pdev, drm-client-id, drm-memory-vram, drm-memory-gtt),
deduplicated by (drm-pdev, drm-client-id), summed per tree, printed beside
the sysfs mem_info_vram_used delta. The card pins "no library code", so the
whole probe lives in scripts/ and these tests import it by path.

Pinned by the card spec:
  - the tree is every process under the router's pid (Strata holds its VRAM
    in a grandchild, so a parent-only scan would read 0);
  - one (drm-pdev, drm-client-id) counts once, across fds of one pid and
    across pids of one tree;
  - sums are per tree (and per pdev, since sysfs is per card);
  - the sysfs side reads mem_info_vram_used per card, mapped to a drm-pdev
    through the device's uevent PCI_SLOT_NAME, before and after the scan
    (that before/after difference is the "delta" printed beside the sums);
  - --dump DIR copies each pid's stat, smaps_rollup and DRM fdinfo files
    into DIR as P3-1's fixtures, shaped so DIR is itself a proc_root;
  - the report answers "within 5% of the sysfs delta" per engine.

The /proc and /sys samples are verbatim from the dev box (kernel 7.0.0-38-
generic, uid 1000): the fdinfo text is `cat /proc/555963/fdinfo/7` of the
running strata engine (2026-10-10), which shows the tab-after-colon layout,
the " KiB" suffix, the extra space on `drm-memory-gtt:`/`drm-memory-cpu:`,
and drm-pdev as a PCI address (`0000:03:00.0`), matching card1's
PCI_SLOT_NAME.
"""

import importlib.util
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

pytestmark = pytest.mark.unit

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "fdinfo-probe.py"

# The strata engine's fd 7 on the dev box, verbatim (`cat /proc/555963/fdinfo/7`),
# truncated to the five keys the probe prints (the kernel writes ~30 drm-* keys).
FDINFO_AMDGPU = """\
pos:	0
flags:	02100002
mnt_id:	13
drm-driver:	amdgpu
drm-pdev:	0000:03:00.0
drm-client-id:	447
drm-total-vram:	32954576 KiB
drm-resident-vram:	32954576 KiB
drm-memory-vram:	32954576 KiB
drm-memory-gtt: 	8272 KiB
drm-memory-cpu: 	0 KiB
"""

# The engine's fd 8: the iGPU (card2), a 32 KiB vram client.
FDINFO_IGPU = """\
pos:	0
flags:	02100002
mnt_id:	13
drm-driver:	amdgpu
drm-pdev:	0000:7b:00.0
drm-client-id:	448
drm-memory-vram:	32 KiB
drm-memory-gtt: 	2088 KiB
"""

# A non-DRM fd (a plain socket) and a drm-less render fd: no drm-client-id.
FDINFO_PLAIN = """\
pos:	1024
flags:	02
mnt_id:	9
"""


@pytest.fixture(scope="module")
def probe():
    """scripts/fdinfo-probe.py as a module (the hyphen blocks a plain import)"""
    spec = importlib.util.spec_from_file_location("fdinfo_probe", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def mkpid(root: Path, pid: int, comm: str, ppid: int) -> None:
    """A fake <proc_root>/<pid>/stat shaped like the kernel's (comm in parens)"""
    d = root / str(pid)
    d.mkdir(parents=True)
    (d / "stat").write_text(
        f"{pid} ({comm}) S {ppid} {pid} {pid} 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0\n"
    )
    # A minimal smaps_rollup for --dump to copy.
    (d / "smaps_rollup").write_text(
        "Rss: 1000 kB\nPss: 900 kB\nRssAnon: 400 kB\nRssFile: 600 kB\nSwap: 0 kB\n"
    )


def mkfd(pid_dir: Path, fd: str, text: str) -> None:
    d = pid_dir / "fdinfo"
    d.mkdir(exist_ok=True)
    (d / fd).write_text(text)


def mksysfs(root: Path, card: str, pdev: str, used_bytes: int) -> None:
    d = root / card / "device"
    d.mkdir(parents=True)
    (d / "mem_info_vram_used").write_text(f"{used_bytes}\n")
    (d / "uevent").write_text(f"DRIVER=amdgpu\nPCI_SLOT_NAME={pdev}\n")


@pytest.fixture
def proot(tmp_path: Path) -> Path:
    """A fake /proc: router 100 with tree 200->201->202 (strata) and tree 300 (llama-server)

    200 (python serve) and 201 (strata) share the dGPU client 447 (fd passing),
    202 (a worker) repeats it as a second fd, and 300 (llama-server) is an
    iGPU client. 400 is a sibling of the router and must never appear.
    """
    root = tmp_path / "proc"
    mkpid(root, 100, "python", 1)
    mkpid(root, 200, "python", 100)
    mkpid(root, 201, "strata", 200)
    mkpid(root, 202, "strata worker (x)", 201)
    mkpid(root, 300, "llama-server", 100)
    mkpid(root, 400, "unrelated", 1)
    mkfd(root / "200", "5", FDINFO_AMDGPU)  # same (pdev, client 447) as the engine
    mkfd(root / "200", "9", FDINFO_PLAIN)
    mkfd(root / "201", "7", FDINFO_AMDGPU)
    mkfd(root / "202", "7", FDINFO_AMDGPU)  # a duplicate fd of the same client
    mkfd(root / "202", "8", FDINFO_IGPU)
    mkfd(root / "300", "12", FDINFO_IGPU)
    return root


@pytest.fixture
def sroot(tmp_path: Path) -> Path:
    """A fake /sys/class/drm: card1 = dGPU (0000:03:00.0), card2 = iGPU (0000:7b:00.0)"""
    root = tmp_path / "drm"
    mksysfs(root, "card1", "0000:03:00.0", 33_959_055_360)
    mksysfs(root, "card2", "0000:7b:00.0", 1_708_421_120)
    (root / "version").write_text("2.0.0\n")  # not a card, must be skipped
    return root


# ---------------------------------------------------------------------------
# the tree under the router's pid
# ---------------------------------------------------------------------------


def test_tree_is_every_process_under_the_router_pid(probe, proot: Path) -> None:
    trees = probe.trees_under(100, proot)
    assert [root for root, _ in trees] == [200, 300]
    assert trees[0][1] == [200, 201, 202]  # a grandchild is in the tree
    assert trees[1][1] == [300]
    all_pids = [pid for _, pids in trees for pid in pids]
    assert 100 not in all_pids and 400 not in all_pids  # siblings excluded


def test_stat_parsing_survives_parens_and_spaces_in_comm(probe, proot: Path) -> None:
    # 202's comm is "strata worker (x)"; its ppid must still parse as 201.
    assert probe.read_ppid(202, proot) == 201


def test_vanished_pid_is_skipped_not_fatal(probe, proot: Path) -> None:
    shutil.rmtree(proot / "202")  # the process exits mid-scan
    shutil.rmtree(proot / "300" / "fdinfo")  # no fdinfo directory at all
    trees = probe.trees_under(100, proot)
    assert [root for root, _ in trees] == [200, 300]
    assert trees[0][1] == [200, 201]  # 202 is gone with its directory


# ---------------------------------------------------------------------------
# fdinfo parsing and the (drm-pdev, drm-client-id) dedup
# ---------------------------------------------------------------------------


def test_parse_fdinfo_extracts_the_five_keys(probe) -> None:
    info = probe.parse_fdinfo(FDINFO_AMDGPU)
    assert info is not None
    assert info["drm-driver"] == "amdgpu"
    assert info["drm-pdev"] == "0000:03:00.0"
    assert info["drm-client-id"] == "447"
    # The KiB values survive verbatim, including the extra space on drm-memory-gtt.
    assert info["drm-memory-vram"] == "32954576 KiB"
    assert info["drm-memory-gtt"] == "8272 KiB"
    assert "drm-total-vram" not in info  # only the five pinned keys come back


def test_parse_fdinfo_none_without_a_client_id(probe) -> None:
    assert probe.parse_fdinfo(FDINFO_PLAIN) is None


def test_drm_clients_for_pid_reads_every_fdinfo_of_a_pid(probe, proot: Path) -> None:
    clients = probe.drm_clients_for_pid(202, proot)
    assert [(c.fd, c.pdev, c.client_id) for c in clients] == [
        ("7", "0000:03:00.0", "447"),
        ("8", "0000:7b:00.0", "448"),
    ]
    assert clients[0].vram_bytes == 32_954_576 * 1024
    assert clients[0].gtt_bytes == 8272 * 1024
    assert clients[1].vram_bytes == 32 * 1024
    assert clients[0].driver == "amdgpu"
    assert probe.drm_clients_for_pid(999, proot) == []  # a pid with no fdinfo dir


def test_duplicate_client_ids_count_once(probe, proot: Path) -> None:
    """Client 447 appears in three pids' fds, client 448 in two: five dupes drop, two count"""
    trees, dupes = probe.probe(100, proot)
    all_clients = [c for t in trees for c in t.clients]
    assert {(c.pdev, c.client_id) for c in all_clients} == {
        ("0000:03:00.0", "447"),
        ("0000:7b:00.0", "448"),
    }
    assert dupes == 3  # 447 x2 (pids 201, 202) + 448 x1 (pid 300)
    tree_200 = next(t for t in trees if t.root == 200)
    assert tree_200.vram_bytes() == 32_954_576 * 1024 + 32 * 1024  # dGPU + iGPU, once each


def test_sums_are_per_tree_and_per_pdev(probe, proot: Path) -> None:
    trees, _ = probe.probe(100, proot)
    by_root = {t.root: t for t in trees}
    # The first tree to hold a (pdev, client) counts it; the later one must not.
    # Tree 300's only fd is the iGPU client 448, first seen in tree 200.
    assert by_root[300].vram_bytes() == 0
    assert by_root[300].gtt_bytes() == 0
    assert by_root[200].vram_by_pdev() == {
        "0000:03:00.0": 32_954_576 * 1024,
        "0000:7b:00.0": 32 * 1024,
    }
    assert by_root[200].gtt_bytes() == (8272 + 2088) * 1024


# ---------------------------------------------------------------------------
# the sysfs side
# ---------------------------------------------------------------------------


def test_sysfs_devices_maps_pci_slot_to_vram_used(probe, sroot: Path) -> None:
    devs = probe.sysfs_devices(sroot)
    assert {d.pdev: d.vram_used() for d in devs} == {
        "0000:03:00.0": 33_959_055_360,
        "0000:7b:00.0": 1_708_421_120,
    }
    assert {d.card for d in devs} == {"card1", "card2"}


# ---------------------------------------------------------------------------
# --dump DIR: P3-1's fixtures
# ---------------------------------------------------------------------------


def test_dump_copies_stat_smaps_and_drm_fdinfo_only(probe, proot: Path, tmp_path: Path) -> None:
    dest = tmp_path / "fixtures"
    probe.dump(proot, [200, 201, 202, 300], dest)
    for pid in (200, 201, 202, 300):
        assert (dest / str(pid) / "stat").read_text().startswith(f"{pid} (")
        assert "RssAnon" in (dest / str(pid) / "smaps_rollup").read_text()
    # the DRM fdinfos land; the plain (drm-less) fd 9 of pid 200 does not
    assert (dest / "200" / "fdinfo" / "5").read_text() == FDINFO_AMDGPU
    assert not (dest / "200" / "fdinfo" / "9").exists()
    assert (dest / "202" / "fdinfo" / "7").read_text() == FDINFO_AMDGPU
    assert (dest / "300" / "fdinfo" / "12").read_text() == FDINFO_IGPU
    assert not (dest / "100").exists()  # the router pid is not part of any tree


def test_dump_is_a_proc_root_the_probe_reads_again(probe, proot: Path, tmp_path: Path) -> None:
    """P3-1's readers take a proc_root, so the fixture must answer the same sums"""
    dest = tmp_path / "fixtures"
    probe.dump(proot, [200, 201, 202, 300], dest)
    trees, dupes = probe.probe(100, dest)
    assert [t.root for t in trees] == [200, 300]
    assert next(t for t in trees if t.root == 200).vram_bytes() == (
        32_954_576 * 1024 + 32 * 1024
    )
    assert dupes == 3


# ---------------------------------------------------------------------------
# main(): the report line the gate is judged on
# ---------------------------------------------------------------------------


def run_main(probe, monkeypatch, pid: str, proot: Path, sroot: Path, *extra: str) -> str:
    monkeypatch.setattr(
        "sys.argv",
        ["fdinfo-probe.py", pid, "--proc-root", str(proot), "--sysfs-root", str(sroot), *extra],
    )
    assert probe.main() == 0


def test_main_prints_sums_delta_and_a_within_5pct_verdict(
    probe, monkeypatch, proot: Path, sroot: Path, capsys
) -> None:
    run_main(probe, monkeypatch, "100", proot, sroot)
    out = capsys.readouterr().out
    # the five keys, per fd
    assert "driver=amdgpu" in out and "client=447" in out
    assert "vram=32182.2 MiB" in out  # 32954576 KiB, the tree's dGPU client
    # the sysfs delta beside the sums, and the per-card verdict
    assert "before=32385.9 MiB" in out  # 33959055360 B
    assert "within 5%: yes" in out  # 32182.0 vs 32385.8 is 0.6%
    assert "unattributed" in out
    # per-tree sums
    assert "tree 200" in out and "tree 300" in out


def test_main_verdict_says_no_beyond_5pct(probe, monkeypatch, proot: Path, sroot: Path, capsys) -> None:
    # Raise the dGPU's sysfs reading 10% so the tree sum no longer matches.
    (sroot / "card1" / "device" / "mem_info_vram_used").write_text(
        str(int(32_954_576 * 1024 * 1.10))
    )
    run_main(probe, monkeypatch, "100", proot, sroot)
    out = capsys.readouterr().out
    assert "0000:03:00.0 within 5%: no" in out
    # The iGPU tree sum (32 KiB) against 1.6 GiB of desktop use is no too.
    assert "0000:7b:00.0 within 5%: no" in out


def test_main_baseline_shifts_the_delta(probe, monkeypatch, proot: Path, sroot: Path, capsys) -> None:
    """--baseline-mib is the idle floor: delta = used - baseline (a hardware step records it)"""
    # Floor the iGPU at its desktop use minus the 32 KiB the tree reports.
    run_main(probe, monkeypatch, "100", proot, sroot, "--baseline-mib", "1629.24609375")
    out = capsys.readouterr().out
    assert "0000:7b:00.0 within 5%: yes" in out


def test_main_autodetects_the_router_by_cmdline(
    probe, monkeypatch, proot: Path, sroot: Path, capsys
) -> None:
    (proot / "100" / "cmdline").write_bytes(b".venv/bin/python\x00src/main.py\x00")
    (proot / "400" / "cmdline").write_bytes(b"bash\x00")
    monkeypatch.setattr(
        "sys.argv", ["fdinfo-probe.py", "--proc-root", str(proot), "--sysfs-root", str(sroot)]
    )
    assert probe.main() == 0
    out = capsys.readouterr().out
    assert "router pid 100" in out


# ---------------------------------------------------------------------------
# randomized probe: a fake /proc forest with churn (Hypothesis)
# ---------------------------------------------------------------------------


@dataclass
class FakePid:
    pid: int
    comm: str
    ppid: int
    fds: dict[str, str] = field(default_factory=dict)
    truncated: bool = False


COMMS = ["python", "strata", "strata worker (x)", "a) b", "(nested) y", "llama-server"]
PDEVS = ["0000:03:00.0", "0000:7b:00.0"]
CLIENT_IDS = ["447", "448", "449", "450", "451"]


@st.composite
def proc_forest(draw):
    """A forest under router 100: random comms (parens and spaces included),
    random fds (plain or DRM, vram consistent per (pdev, client)), and at most
    one churned leaf whose stat line is a partial read (no `) ` separator)."""
    vram = {
        (pd, cid): draw(st.integers(0, 40_000_000))
        for pd in PDEVS
        for cid in CLIENT_IDS
    }

    def fds_for() -> dict[str, str]:
        out: dict[str, str] = {}
        for i in range(draw(st.integers(0, 4))):
            if draw(st.booleans()):
                out[str(3 + i)] = "pos:\t0\nflags:\t02\n"
            else:
                pd = draw(st.sampled_from(PDEVS))
                cid = draw(st.sampled_from(CLIENT_IDS))
                out[str(3 + i)] = (
                    "pos:\t0\ndrm-driver:\tamdgpu\ndrm-pdev:\t" + pd
                    + "\ndrm-client-id:\t" + cid
                    + "\ndrm-memory-vram:\t" + str(vram[(pd, cid)]) + " KiB"
                    + "\ndrm-memory-gtt:\t " + str(draw(st.integers(0, 100))) + " KiB\n"
                )
        return out

    pids: list[FakePid] = []
    counter = 200

    def new_pid() -> int:
        nonlocal counter
        counter += 1
        return counter

    def add(parent: int, depth: int) -> None:
        for _ in range(draw(st.integers(0, 3))):
            pid = new_pid()
            pids.append(FakePid(pid, draw(st.sampled_from(COMMS)), parent, fds_for()))
            if depth < 2:
                add(pid, depth + 1)

    for _ in range(draw(st.integers(1, 4))):
        add(100, 0)

    leaves = [p for p in pids if not any(q.ppid == p.pid for q in pids)]
    if leaves and draw(st.booleans()):
        leaf = draw(st.sampled_from(leaves))
        leaf.fds = {}
        leaf.truncated = True
    return pids


def write_forest(root: Path, pids: list[FakePid]) -> None:
    (root / "100").mkdir(parents=True)
    (root / "100" / "stat").write_text("100 (router) S 1 100 100 " + "0 " * 20 + "0\n")
    for p in pids:
        d = root / str(p.pid)
        d.mkdir(parents=True)
        if p.truncated:
            (d / "stat").write_text(f"{p.pid} ({p.comm}")  # partial read: no `) `
        else:
            (d / "stat").write_text(f"{p.pid} ({p.comm}) S {p.ppid} {p.pid} {p.pid} " + "0 " * 20 + "0\n")
        if p.fds:
            fi = d / "fdinfo"
            fi.mkdir()
            for name, text in p.fds.items():
                (fi / name).write_text(text)


def forest_ground_truth(
    probe, pids: list[FakePid]
) -> tuple[dict[int, frozenset[int]], dict[tuple[str, str], int]]:
    """The trees and the (pdev, client) -> vram map the probe must produce"""
    kids: dict[int, list[int]] = {}
    by_pid = {p.pid: p for p in pids}
    for p in pids:
        if p.truncated:
            continue  # a partial stat read gives the scan no edge for this pid
        kids.setdefault(p.ppid, []).append(p.pid)
    trees: dict[int, frozenset[int]] = {}
    for child in sorted(kids.get(100, [])):
        if by_pid[child].truncated:
            continue
        seen, stack = set(), [child]
        while stack:
            x = stack.pop()
            seen.add(x)
            stack.extend(kids.get(x, []))
        trees[child] = frozenset(seen)
    pairs: dict[tuple[str, str], int] = {}
    for p in pids:
        for text in p.fds.values():
            info = probe.parse_fdinfo(text)
            if info is not None:
                pairs[(info.get("drm-pdev", ""), info["drm-client-id"])] = probe.kib_to_bytes(
                    info.get("drm-memory-vram", "0")
                )
    return trees, pairs


# tmp_path is wiped at the start of every example, so it is safe to share
PROBE_SETTINGS = settings(
    max_examples=60,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
)


@PROBE_SETTINGS
@given(forest=proc_forest())
def test_probe_random_forest_invariants(probe, tmp_path: Path, forest) -> None:
    """The rule over any forest, churn included: each tree is exactly one direct
    child's subtree; a (drm-pdev, drm-client-id) is attributed to exactly one
    tree; nothing is dropped or double-counted; a churned pid cannot kill the
    scan (the probe's own contract: "must not die on process churn")."""
    root = tmp_path / "proc"
    if root.exists():
        shutil.rmtree(root)
    write_forest(root, forest)
    gt_trees, gt_pairs = forest_ground_truth(probe, forest)
    trees = probe.trees_under(100, root)
    assert {r: frozenset(ps) for r, ps in trees} == gt_trees
    probed, dupes = probe.probe(100, root)
    sightings = sum(
        1 for p in forest for text in p.fds.values() if probe.parse_fdinfo(text) is not None
    )
    keys: dict[tuple[str, str], int] = {}
    for t in probed:
        for c in t.clients:
            k = (c.pdev, c.client_id)
            assert k not in keys, f"client {k} attributed to two trees"
            keys[k] = c.vram_bytes
    assert keys == gt_pairs
    assert dupes == sightings - len(gt_pairs)


# ---------------------------------------------------------------------------
# churn: a partial stat read must not kill the scan
# ---------------------------------------------------------------------------


def test_probe_survives_a_truncated_stat_line(probe, tmp_path: Path) -> None:
    """A pid that churns mid-scan can leave a partial stat line (no `) ` separator);
    the scan must skip it, not die on it, and the rest of the tree must come back."""
    root = tmp_path / "proc"
    mkpid(root, 100, "router", 1)
    mkpid(root, 200, "eng", 100)
    mkfd(root / "200", "7", FDINFO_AMDGPU)
    bad = root / "300"
    bad.mkdir()
    (bad / "stat").write_text("300 (unterminated")  # a partial read: no `) `, two tokens
    trees = probe.trees_under(100, root)  # must not raise
    probed, _ = probe.probe(100, root)  # must not raise
    all_pids = [pid for _, pids in trees for pid in pids]
    assert 300 not in all_pids  # without a ppid it cannot be a child of the router
    by_root = {t.root: t for t in probed}
    assert by_root[200].vram_bytes() == 32_954_576 * 1024


# ---------------------------------------------------------------------------
# the 5% gate: boundary inclusive, n/a at or below baseline
# ---------------------------------------------------------------------------


def test_main_verdict_is_inclusive_at_exactly_5pct(
    probe, monkeypatch, tmp_path: Path, capsys
) -> None:
    """The gate is "within 5%": exactly 5.0% passes, one byte over fails"""
    root = tmp_path / "proc"
    sroot = tmp_path / "drm"
    mkpid(root, 100, "router", 1)
    mkpid(root, 200, "eng", 100)
    mkfd(
        root / "200",
        "7",
        "pos:\t0\ndrm-driver:\tamdgpu\ndrm-pdev:\t0000:03:00.0\n"
        "drm-client-id:\t447\ndrm-memory-vram:\t1945600 KiB\ndrm-memory-gtt:\t 0 KiB\n",
    )
    mksysfs(sroot, "card1", "0000:03:00.0", 2000 * 1048576)
    run_main(probe, monkeypatch, "100", root, sroot)
    out = capsys.readouterr().out
    assert "0000:03:00.0 within 5%: yes" in out  # diff 100 MiB = exactly 5.0% of 2000
    (sroot / "card1" / "device" / "mem_info_vram_used").write_text(
        str(2100 * 1048576 + 1)
    )
    run_main(probe, monkeypatch, "100", root, sroot)
    out = capsys.readouterr().out
    assert "0000:03:00.0 within 5%: no" in out


def test_main_verdict_is_na_when_delta_is_at_or_below_baseline(
    probe, monkeypatch, proot: Path, sroot: Path, capsys
) -> None:
    """A baseline at or above `used` leaves no model delta to compare: n/a, not no"""
    run_main(probe, monkeypatch, "100", proot, sroot, "--baseline-mib", "40000")
    out = capsys.readouterr().out
    assert "0000:03:00.0 within 5%: n/a" in out
    assert "at or below baseline" in out


def test_probe_terminates_on_a_ppid_cycle_and_reads_byte_names(probe, tmp_path: Path) -> None:
    """The two P3-1 review findings in the probe's own walk: a non-atomic scan can
    put a ppid cycle under the router (pid reuse: here the router's own ppid
    reads as its grandchild), and a comm is raw bytes"""
    root = tmp_path / "proc"
    mkpid(root, 100, "python", 202)  # the cycle 100 -> 200 -> 201 -> 202 -> 100
    mkpid(root, 200, "python", 100)
    mkpid(root, 201, "x", 200)
    mkpid(root, 202, "x", 201)
    (root / "201" / "stat").write_bytes(b"201 (caf\xe9\xff) S 200 201 201 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0\n")
    assert probe.trees_under(100, root) == [(200, [200, 201, 202, 100])]
    assert probe.read_comm(201, root) == "caf\ufffd\ufffd"
