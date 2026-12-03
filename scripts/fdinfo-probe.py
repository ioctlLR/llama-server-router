#!/usr/bin/env python3
"""
P3-0 fdinfo probe (gate): is the per-process-tree DRM fdinfo sum what sysfs says is used?

The P3 ledger (docs/scheduler-budgets.md, "Ledger (decided)") measures a
model's VRAM footprint from the driver's own bookkeeping: every
/proc/<pid>/fdinfo/* of the replica's process tree carries `drm-driver`,
`drm-pdev`, `drm-client-id`, `drm-memory-vram` and `drm-memory-gtt` for the
DRM clients that process holds. A Strata replica keeps its VRAM in a child
of the serve wrapper, and one client can be reached by duplicated fds across
several pids, so the probe walks the whole tree under the router's pid and
deduplicates by (drm-pdev, drm-client-id) before summing, per tree and per
device. It prints those sums beside the sysfs mem_info_vram_used delta
(sampled before and after the scan, the drift of the device ledger under the
probe's own feet) and the per-device verdict the gate is judged on: is the
tree sum within 5% of the sysfs delta (used minus --baseline-mib, the idle
floor a hardware step records with no model loaded). Device used minus the
tree sums is printed as the `unattributed` row.

    scripts/fdinfo-probe.py                    # auto-detects the router (src/main.py)
    scripts/fdinfo-probe.py 554339             # one router pid
    scripts/fdinfo-probe.py --dump DIR         # + P3-1's fixtures
    scripts/fdinfo-probe.py --baseline-mib 204 # idle floor for the 5% verdict

--dump copies each scanned pid's stat, smaps_rollup and DRM fdinfo files
into DIR/<pid>/..., which is exactly the /proc layout P3-1's readers
(src/footprint/measure.py) take as a proc_root, so the fixture answers the
same sums offline.

No library code: the card pins the probe to scripts/, stdlib only. dev box
facts it relies on (measured 2026-10-10, kernel 7.0.0-38-generic, uid 1000):
amdgpu exposes mem_info_vram_used per card; fdinfo's drm-pdev is the PCI
address (0000:03:00.0), matching the card device's uevent PCI_SLOT_NAME;
memory values carry a " KiB" suffix; there is no NVIDIA driver on this box
(/proc/driver/nvidia absent), so the NVML fallback has nothing to do here.
"""

import argparse
import shutil
import sys
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

DRM_KEYS = (
    "drm-driver",
    "drm-pdev",
    "drm-client-id",
    "drm-memory-vram",
    "drm-memory-gtt",
)


def log(msg: str) -> None:
    print(f"[fdinfo-probe] {msg}", flush=True)


def fmt_mib(value: int) -> str:
    return f"{value / 1048576:.1f}"


@dataclass(frozen=True)
class DrmClient:
    """One (drm-pdev, drm-client-id) as first seen, with the fd that revealed it"""

    pid: int
    fd: str
    driver: str
    pdev: str
    client_id: str
    vram_bytes: int
    gtt_bytes: int


@dataclass
class TreeSum:
    """One tree under the router: a direct child and its descendants"""

    root: int
    comm: str
    pids: list[int]
    clients: list[DrmClient] = field(default_factory=list)

    def vram_bytes(self) -> int:
        return sum(c.vram_bytes for c in self.clients)

    def gtt_bytes(self) -> int:
        return sum(c.gtt_bytes for c in self.clients)

    def vram_by_pdev(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for c in self.clients:
            out[c.pdev] = out.get(c.pdev, 0) + c.vram_bytes
        return out


def parse_fdinfo(text: str) -> dict[str, str] | None:
    """The five pinned DRM keys of one fdinfo file; None if it is not a DRM fd

    The kernel writes `key:\\tvalue`; amdgpu's memory lines carry a " KiB"
    suffix and, on 7.0.0-38-generic, an extra space before the value on
    drm-memory-gtt/drm-memory-cpu (`cat /proc/555963/fdinfo/7`, 2026-10-10).
    A DRM fd is anchored by drm-client-id, the dedup key.
    """
    info: dict[str, str] = {}
    for line in text.splitlines():
        key, sep, val = line.partition(":")
        if sep and key.strip() in DRM_KEYS:
            info[key.strip()] = val.strip()
    return info if "drm-client-id" in info else None


def kib_to_bytes(value: str) -> int:
    """fdinfo prints every memory figure in KiB (`32954576 KiB`)"""
    digits = value.replace("KiB", "").strip()
    try:
        return int(digits) * 1024
    except ValueError:
        return 0


def drm_clients_for_pid(pid: int, proc_root: str | Path) -> list[DrmClient]:
    """Every DRM client visible in <proc_root>/<pid>/fdinfo/*, fds sorted numerically

    A pid that vanishes mid-scan (no fdinfo dir, unreadable file) yields what
    it can; a probe of a live system must not die on process churn.
    """
    fdinfo = Path(proc_root) / str(pid) / "fdinfo"
    try:
        names = list(fdinfo.iterdir())
    except OSError:
        return []
    names.sort(key=lambda p: (int(p.name) if p.name.isdigit() else -1, p.name))
    out: list[DrmClient] = []
    for entry in names:
        try:
            info = parse_fdinfo(entry.read_text())
        except OSError:
            continue
        if info is None:
            continue
        out.append(
            DrmClient(
                pid=pid,
                fd=entry.name,
                driver=info.get("drm-driver", ""),
                pdev=info.get("drm-pdev", ""),
                client_id=info["drm-client-id"],
                vram_bytes=kib_to_bytes(info.get("drm-memory-vram", "0")),
                gtt_bytes=kib_to_bytes(info.get("drm-memory-gtt", "0")),
            )
        )
    return out


def read_stat(pid: int, proc_root: str | Path) -> str:
    """<proc_root>/<pid>/stat as text whatever the comm holds: the comm is the
    task's raw name bytes, so a fixed codec with replacement keeps an 8-bit
    name from raising (the fields the probe reads are ASCII after it)."""
    return (Path(proc_root) / str(pid) / "stat").read_text(encoding="utf-8", errors="replace")


def read_ppid(pid: int, proc_root: str | Path) -> int | None:
    """Field 4 of <proc_root>/<pid>/stat: split after the last `) ` so a comm
    containing spaces and parens (e.g. `strata worker (x)`) parses.

    A malformed line (`300 (unterminated`, no `) ` separator; a damaged
    --proc-root fixture) yields no ppid, like a vanished pid: the process
    joins no tree and the scan survives. Live churn shows up as OSError,
    not as a short line: 14008 reads of /proc/*/stat over 10 s beside 8
    threads spawning /bin/true gave 0 malformed lines and 54 OSErrors."""
    try:
        stat = read_stat(pid, proc_root)
    except OSError:
        return None
    tail = stat.rpartition(") ")[2].split()
    if len(tail) <= 1:
        return None
    try:
        return int(tail[1])
    except ValueError:
        return None


def read_comm(pid: int, proc_root: str | Path) -> str:
    try:
        stat = read_stat(pid, proc_root)
    except OSError:
        return "?"
    # comm is between the first "(" and the last ")"; it may contain spaces
    # and nested parens, e.g. "202 (strata worker (x)) S 201 ...".
    return stat.partition("(")[2].rpartition(")")[0]


def trees_under(router_pid: int, proc_root: str | Path) -> list[tuple[int, list[int]]]:
    """(direct child, its whole subtree) for every child of router_pid, pids ascending

    Built from one scan of <proc_root>/<pid>/stat ppids; siblings of the
    router are never in a tree, descendants at any depth are (Strata's VRAM
    sits in a grandchild).
    """
    proc_root = Path(proc_root)
    children: dict[int, list[int]] = {}
    try:
        entries = list(proc_root.iterdir())
    except OSError:
        return []
    for entry in entries:
        if not entry.name.isdigit():
            continue
        ppid = read_ppid(int(entry.name), proc_root)
        if ppid is not None:
            children.setdefault(ppid, []).append(int(entry.name))
    trees: list[tuple[int, list[int]]] = []
    for child in sorted(children.get(router_pid, [])):
        # One scan is not atomic: a reused pid can put a cycle in the ppids.
        pids, queue, seen = [], deque([child]), {child}
        while queue:
            pid = queue.popleft()
            pids.append(pid)
            for kid in sorted(children.get(pid, [])):
                if kid not in seen:
                    seen.add(kid)
                    queue.append(kid)
        trees.append((child, pids))
    return trees


def probe(router_pid: int, proc_root: str | Path) -> tuple[list[TreeSum], int]:
    """Walk every tree under the router pid; dedup clients by (pdev, client id)

    A (drm-pdev, drm-client-id) seen in several fds of one pid (dup()) or in
    several pids of one tree (fd passing: Strata's serve wrapper hands the
    engine its render fd) counts once, in the tree that first revealed it,
    so trees never double-count each other. Returns the per-tree sums and
    the number of duplicate sightings dropped.
    """
    seen: dict[tuple[str, str], DrmClient] = {}
    dupes = 0
    out: list[TreeSum] = []
    for root, pids in trees_under(router_pid, proc_root):
        tree = TreeSum(root=root, comm=read_comm(root, proc_root), pids=pids)
        for pid in pids:
            for client in drm_clients_for_pid(pid, proc_root):
                key = (client.pdev, client.client_id)
                if key in seen:
                    dupes += 1
                else:
                    seen[key] = client
                    tree.clients.append(client)
        out.append(tree)
    return out, dupes


@dataclass(frozen=True)
class SysfsDevice:
    """One amdgpu card: mem_info_vram_used plus the PCI slot naming its drm-pdev"""

    card: str
    pdev: str
    path: Path

    def vram_used(self) -> int:
        try:
            return int((self.path / "device" / "mem_info_vram_used").read_text().strip())
        except (OSError, ValueError):
            return -1


def sysfs_devices(sysfs_root: str | Path) -> list[SysfsDevice]:
    """Every <sysfs_root>/card* with device/mem_info_vram_used (connectors skipped)"""
    root = Path(sysfs_root)
    try:
        entries = sorted(root.iterdir())
    except OSError:
        return []
    out: list[SysfsDevice] = []
    for entry in entries:
        if not entry.name.startswith("card"):
            continue
        device = entry / "device"
        if not (device / "mem_info_vram_used").is_file():
            continue
        pdev = ""
        try:
            for line in (device / "uevent").read_text().splitlines():
                if line.startswith("PCI_SLOT_NAME="):
                    pdev = line.split("=", 1)[1].strip()
        except OSError:
            pass
        out.append(SysfsDevice(card=entry.name, pdev=pdev, path=entry))
    return out


def detect_router_pid(proc_root: str | Path) -> int | None:
    """The pid whose cmdline runs src/main.py (the app has no CLI flags)"""
    proc_root = Path(proc_root)
    matches: list[int] = []
    try:
        entries = list(proc_root.iterdir())
    except OSError:
        return None
    for entry in entries:
        if not entry.name.isdigit():
            continue
        try:
            args = (entry / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        if any(a == b"src/main.py" or a.endswith(b"/src/main.py") for a in args):
            matches.append(int(entry.name))
    return min(matches) if matches else None


def dump(proc_root: str | Path, pids: list[int], dest: str | Path) -> None:
    """Copy stat, smaps_rollup and the DRM fdinfo files of each pid into DIR/<pid>/

    The result is a proc_root: P3-1's readers (src/footprint/measure.py) take
    proc_root as their only knob, so feeding the dump back proves the
    fixture answers the same sums offline.
    """
    proc_root = Path(proc_root)
    dest = Path(dest)
    for pid in pids:
        src, dst = proc_root / str(pid), dest / str(pid)
        dst.mkdir(parents=True, exist_ok=True)
        for name in ("stat", "smaps_rollup"):
            try:
                shutil.copy(src / name, dst / name)
            except OSError:
                pass  # e.g. smaps_rollup of a pid that just exited
        try:
            fdinfos = list((src / "fdinfo").iterdir())
        except OSError:
            continue
        for entry in fdinfos:
            try:
                is_drm = parse_fdinfo(entry.read_text()) is not None
            except OSError:
                continue
            if is_drm:
                (dst / "fdinfo").mkdir(exist_ok=True)
                try:
                    shutil.copy(entry, dst / "fdinfo" / entry.name)
                except OSError:
                    pass


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("pid", nargs="?", type=int, default=None, help="router pid (default: auto-detect src/main.py)")
    ap.add_argument("--proc-root", default="/proc")
    ap.add_argument("--sysfs-root", default="/sys/class/drm")
    ap.add_argument("--dump", metavar="DIR", help="copy each pid's stat, smaps_rollup and DRM fdinfo files into DIR (P3-1 fixtures)")
    ap.add_argument("--baseline-mib", type=float, default=0.0, help="idle sysfs vram_used floor per card; the delta the tree sum is compared against")
    args = ap.parse_args(argv)

    proc_root = Path(args.proc_root)
    pid = args.pid if args.pid is not None else detect_router_pid(proc_root)
    if pid is None:
        log("no router pid given and no src/main.py process found; pass a pid")
        return 2

    devices = sysfs_devices(args.sysfs_root)
    before = {d.pdev: d.vram_used() for d in devices}
    trees, dupes = probe(pid, proc_root)
    after = {d.pdev: d.vram_used() for d in devices}

    log(f"router pid {pid}; proc root {proc_root}; {len(trees)} tree(s); {dupes} duplicate client(s) dropped")
    for tree in trees:
        holders = sorted({c.pid for c in tree.clients})
        log(
            f"tree {tree.root} ({tree.comm}) pids {' '.join(map(str, tree.pids))}: "
            f"vram holders {holders or 'none'}, gtt {fmt_mib(tree.gtt_bytes())} MiB"
        )
        for c in tree.clients:
            log(
                f"  pid {c.pid} fd {c.fd}: driver={c.driver} pdev={c.pdev} "
                f"client={c.client_id} vram={fmt_mib(c.vram_bytes)} MiB gtt={fmt_mib(c.gtt_bytes)} MiB"
            )
        for pdev, vram in sorted(tree.vram_by_pdev().items()):
            log(f"  tree vram pdev {pdev} = {fmt_mib(vram)} MiB")

    total_vram = sum(t.vram_bytes() for t in trees)
    total_gtt = sum(t.gtt_bytes() for t in trees)
    log(f"total (deduped): vram {fmt_mib(total_vram)} MiB gtt {fmt_mib(total_gtt)} MiB")

    for dev in devices:
        log(
            f"sysfs {dev.card} pdev {dev.pdev} mem_info_vram_used "
            f"before={fmt_mib(before[dev.pdev])} MiB after={fmt_mib(after[dev.pdev])} MiB "
            f"delta={fmt_mib(after[dev.pdev] - before[dev.pdev])} MiB"
        )

    tree_by_pdev: dict[str, int] = {}
    for tree in trees:
        for pdev, vram in tree.vram_by_pdev().items():
            tree_by_pdev[pdev] = tree_by_pdev.get(pdev, 0) + vram
    baseline_bytes = int(args.baseline_mib * 1048576)
    for pdev in sorted(set(tree_by_pdev) | {d.pdev for d in devices}):
        tree_vram = tree_by_pdev.get(pdev, 0)
        used = after.get(pdev, -1)
        if used < 0:
            log(f"pdev {pdev} within 5%: n/a (no sysfs mem_info_vram_used; tree {fmt_mib(tree_vram)} MiB)")
            continue
        unattributed = used - tree_vram
        delta = used - baseline_bytes
        if delta <= 0:
            log(f"pdev {pdev} within 5%: n/a (sysfs delta {fmt_mib(delta)} MiB at or below baseline)")
            continue
        diff = abs(tree_vram - delta)
        verdict = "yes" if diff * 20 <= delta else "no"
        log(
            f"pdev {pdev} within 5%: {verdict} "
            f"(tree {fmt_mib(tree_vram)} MiB vs sysfs delta {fmt_mib(delta)} MiB, "
            f"diff {100 * diff / delta:.1f}%, unattributed {fmt_mib(unattributed)} MiB)"
        )

    if args.dump:
        pids = [p for tree in trees for p in tree.pids]
        dump(proc_root, pids, args.dump)
        log(f"dumped {len(pids)} pid(s) to {args.dump} (a proc_root P3-1's readers can take)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
