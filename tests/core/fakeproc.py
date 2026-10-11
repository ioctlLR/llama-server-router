"""
A fake /proc + /sys/class/drm world, for tests of the footprint sampler.

Everything the sampler reads is written here from the world's own state, so a
test states what the sampler must *report* (the VRAM ledger closing per pdev, a
fault rate being the delta of one process, a window point being this sample's
sum) without touching the sampler's internals.

The world's facts:

- a process is ``<proc_root>/<pid>/{stat, smaps_rollup, fdinfo/<fd>}``. Its
  identity is ``(pid, starttime)``: the pair the kernel uses to tell one
  process from the next one wearing the same pid number, and the only thing a
  sampler can use to know that two samples' trees are the same tree *and that
  they have the same members* (a worker respawned under a live supervisor
  joins the tree as a process with a lifetime of counters of its own).
- a tree is a root pid (the spawned supervisor / serve wrapper) and its
  children; only the pids holding a DRM client hold VRAM, one client each,
  deduped by ``drm-client-id`` exactly as P3-0's probe and P3-1's ledger do.
- a card's ``mem_info_vram_used`` is the world's truth: the *foreign* bytes
  (clients of processes the router was not told about) plus the VRAM of every
  live client in the world. A process that exits takes its client with it.
- a card can go dark (``set_card_readable(pdev, False)``): the file answers a
  header line with no number, as a wedged amdgpu serves it, while the world's
  truth keeps changing behind it. A card can also lose the file altogether
  (``set_card_visible(pdev, False)``): its ``device/uevent`` is still there, so
  the entry is a card, and ``mem_info_vram_used`` is not — the layout of a GPU
  whose driver does not expose amdgpu's attribute. Either way the reader gets
  nothing for it, so a report may only carry per-card rows for the cards the
  read answered.
- a device with no card under the root at all (``NO_CARD``) can hold a client:
  VRAM that is real and read by nothing, so it closes no ledger.
- the idle supervisor can die where it stands (``idle_crash()``): ``inspect()``
  keeps listing it with its pid and ``alive=False`` (it is reaped lazily) while
  its client is released and its number goes back to the kernel.
- the ``Scheduler.inspect()``-shaped snapshot the sampler is fed is built from
  the same state, so a sample, the ledger and the rates all describe one world.
- a read can be stopped mid-flight (``gate_fdinfo``): the file becomes a pipe and
  a sample reaching it blocks, so a test can be the event loop and call
  ``report()`` between two of that sample's own reads — with a gate, not a sleep.
"""

from __future__ import annotations

import os
import shutil
import threading
from dataclasses import dataclass, field
from pathlib import Path

KiB = 1024
MiB = 1024 * KiB

GPU = "0000:03:00.0"   # the R9700 (router GPU 0), as the P3-0 capture names it
IGPU = "0000:7b:00.0"  # the iGPU: every engine also opens it
NO_CARD = "0000:5a:00.0"  # a device with no card under /sys/class/drm: a client on
                          # a GPU whose sysfs has no mem_info_vram_used (an NVIDIA
                          # card exposes gpu_busy_percent, not amdgpu's file)

ROUTER_PID = 100       # the router itself: every spawned tree is its child


@dataclass
class Proc:
    """One live process in the fake /proc"""
    pid: int
    ppid: int
    starttime: int
    comm: str = "proc"
    anon_kib: int = 100
    rss_kib: int = 400
    minflt: int = 0
    majflt: int = 0
    client: tuple[str, int] | None = None   # (pdev, vram bytes); one per pid
    client_id: str = ""


@dataclass
class Gate:
    """A read stopped mid-flight: the sample is inside one file's read, and the
    test lets it through when it has finished looking at the window."""
    reader_arrived: threading.Event
    let_through: threading.Event


@dataclass
class Replica:
    """One replica as ``Scheduler.inspect()`` describes it"""
    port: int
    model: str
    pid: int
    engine: str = "llama.cpp"
    ready: bool = True
    alive: bool = True


@dataclass
class Sample:
    """What one sample of this world must produce, per model"""
    points: dict[str, dict] = field(default_factory=dict)   # model -> the sample point
    ready: dict[str, int] = field(default_factory=dict)      # model -> alive & ready replicas
    idle: dict | None = None                                 # the idle supervisor's point


def write_proc(root: Path, p: Proc) -> None:
    """Write ``<root>/<pid>`` for *p*: stat (with its starttime), smaps_rollup,
    and one DRM fdinfo file when it holds a client. Rewritten in place."""
    d = root / str(p.pid)
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    (d / "stat").write_bytes(
        b"%d (" % p.pid + p.comm.encode() +
        b") S %d %d %d 0 -1 4194304 %d 0 %d 0 99 7 0 0 20 0 1 0 %d 0 0\n"
        % (p.ppid, p.ppid, p.ppid, p.minflt, p.majflt, p.starttime))
    (d / "smaps_rollup").write_text(
        "00400000-7fff00000000 ---p 00000000 00:00 0                          [rollup]\n"
        f"Rss:{p.rss_kib:>18} kB\nAnonymous:{p.anon_kib:>18} kB\nSwap:{0:>18} kB\n")
    if p.client is not None:
        pdev, vram = p.client
        (d / "fdinfo").mkdir()
        (d / "fdinfo" / "7").write_text(
            "pos:\t0\nflags:\t02100002\nmnt_id:\t26\n"
            f"drm-driver:\tamdgpu\ndrm-pdev:\t{pdev}\ndrm-client-id:\t{p.client_id}\n"
            f"drm-memory-vram:\t{vram // KiB} KiB\ndrm-memory-gtt:\t0 KiB\n")


class FakeWorld:
    """A fake /proc, the cards under a fake /sys/class/drm, and the replicas
    ``inspect()`` reports, kept in step with each other."""

    def __init__(self, proc_root: Path, sysfs_root: Path,
                 cards: tuple[tuple[str, int], ...] = ((GPU, 32 * MiB), (IGPU, 4 * MiB))) -> None:
        self.proc_root = Path(proc_root)
        self.sysfs_root = Path(sysfs_root)
        self.proc_root.mkdir(parents=True, exist_ok=True)
        self.sysfs_root.mkdir(parents=True, exist_ok=True)
        self.cards = dict(cards)
        self.foreign: dict[str, int] = {pdev: 57 * MiB for pdev, _ in cards}  # bytes not in any tree
        self.dark: set[str] = set()   # cards whose mem_info_vram_used answers nothing (a wedged amdgpu)
        self.no_mem: set[str] = set()  # cards with no mem_info_vram_used file at all
        self.procs: dict[int, Proc] = {}
        self.children: dict[int, list[int]] = {}
        self.replicas: dict[int, Replica] = {}
        self.idle: Replica | None = None   # alive=False: listed by inspect(), process gone
        self._starttime = 1000
        write_proc(self.proc_root, Proc(pid=ROUTER_PID, ppid=1, starttime=self._tick(),
                                        comm="python", anon_kib=50_000, rss_kib=80_000))
        for pdev, total in cards:
            d = self.sysfs_root / f"card-{pdev.replace(':', '_')}" / "device"
            d.mkdir(parents=True, exist_ok=True)
            (d / "uevent").write_text(f"DRIVER=amdgpu\nPCI_SLOT_NAME={pdev}\n")
            (d / "mem_info_vram_total").write_text(f"{total}\n")
        self.refresh_sysfs()

    def _card_dir(self, pdev: str) -> Path:
        return self.sysfs_root / f"card-{pdev.replace(':', '_')}" / "device"

    def _tick(self) -> int:
        self._starttime += 1
        return self._starttime

    # ------------------------------------------------------------------
    # the world, mutating
    # ------------------------------------------------------------------

    def spawn(self, model: str, port: int, pid: int, *, engine: str = "llama.cpp",
              ready: bool = True, vram: int = 4 * MiB, pdev: str = GPU,
              worker: bool = True, idle: bool = False,
              minflt: int = 1000, majflt: int = 10) -> None:
        """Spawn a tree at *pid* (supervisor + worker, the VRAM in the worker)
        and report it as a replica — or as the idle supervisor.

        A *pid* already in use means pid reuse: the kernel gives a recycled
        number to a new process, so this one gets a fresh starttime and fresh
        lifetime counters, exactly as a real respawn does. The kernel only
        hands out a number once its old owner is gone, so the replica (or the
        supervisor) that wore it dies first: its ``inspect()`` entry goes to
        alive=False with its VRAM released, as a crash leaves it.
        """
        self.supersede(pid, worker=worker)
        self.retire(pid)
        if worker:
            self.retire(pid + 1)
        root = Proc(pid=pid, ppid=ROUTER_PID, starttime=self._tick(), comm="llama-server",
                    anon_kib=400, rss_kib=1000, minflt=200, majflt=1)
        self.procs[pid] = root
        write_proc(self.proc_root, root)
        self.children.setdefault(root.ppid, []).append(pid)
        if worker:
            w = Proc(pid=pid + 1, ppid=pid, starttime=self._tick(), comm="llama-server",
                     anon_kib=3000, rss_kib=5000, minflt=minflt, majflt=majflt,
                     client=(pdev, vram), client_id=f"cli-{pid}")
            self.procs[w.pid] = w
            write_proc(self.proc_root, w)
            self.children.setdefault(pid, []).append(w.pid)
        rep = Replica(port=port, model=model, pid=pid, engine=engine, ready=ready)
        if idle:
            self.idle = rep
        else:
            self.replicas[port] = rep
        self.refresh_sysfs()

    def supersede(self, pid: int, worker: bool) -> None:
        """A pid number is about to be handed to a new process: the replica (or
        the idle supervisor) that wore it has died, so ``inspect()`` marks it
        alive=False and its DRM client is released."""
        numbers = {pid, pid + 1} if worker else {pid}
        for rep in self.replicas.values():
            if rep.pid in numbers and rep.alive:
                rep.alive = False
                for child in self.tree(rep.pid):
                    p = self.procs.get(child)
                    if p is not None:
                        p.client = None
                        write_proc(self.proc_root, p)
        if self.idle is not None and self.idle.pid in numbers:
            self.idle_down()

    def retire(self, pid: int) -> None:
        """A process exits: its pid leaves the fake /proc and its DRM client
        is released, which is what the card's used_bytes shows."""
        for child in list(self.children.get(pid, [])):
            self.retire(child)
        p = self.procs.pop(pid, None)
        if p is not None:
            siblings = self.children.get(p.ppid, [])
            if pid in siblings:
                siblings.remove(pid)
            shutil.rmtree(self.proc_root / str(pid), ignore_errors=True)
        self.children.pop(pid, None)

    def settle(self, port: int) -> None:
        rep = self.replicas.get(port)
        if rep is not None:
            rep.ready = True

    def crash(self, port: int) -> None:
        """The replica's process died: ``inspect()`` says alive=False, the pids
        are still listed (a zombie is listed) and its client is released."""
        rep = self.replicas.get(port)
        if rep is None:
            return
        rep.alive = False
        for pid in self.tree(rep.pid):
            p = self.procs.get(pid)
            if p is not None:
                p.client = None
                write_proc(self.proc_root, p)
        self.refresh_sysfs()

    def unload(self, port: int) -> None:
        """The replica is gone from ``inspect()`` and from /proc"""
        rep = self.replicas.pop(port, None)
        if rep is None:
            return
        for pid in self.tree(rep.pid):
            self.retire(pid)
        self.refresh_sysfs()

    def idle_down(self) -> None:
        if self.idle is not None:
            self.retire(self.idle.pid)
            self.idle = None
            self.refresh_sysfs()

    def faults(self, port: int, dmin: int, dmaj: int) -> None:
        """The tree generates faults (a load reading weights, a generation)"""
        rep = self.replicas.get(port)
        if rep is None or rep.pid not in self.procs:
            return
        for pid in self.tree(rep.pid):
            p = self.procs.get(pid)
            if p is not None:
                p.minflt += dmin
                p.majflt += dmaj
                write_proc(self.proc_root, p)

    def worker_exits(self, port: int) -> None:
        """The worker under the supervisor dies: the tree shrinks and its
        counters leave the tree's sum"""
        rep = self.replicas.get(port)
        if rep is None or rep.pid not in self.procs:
            return
        for child in list(self.children.get(rep.pid, [])):
            self.retire(child)
        self.refresh_sysfs()

    def fork_child(self, port: int, pid: int) -> None:
        """A new child under the supervisor, with its own lifetime counters"""
        rep = self.replicas.get(port)
        if rep is None or not rep.alive or pid in self.procs or rep.pid not in self.procs:
            return
        self.retire(pid)
        child = Proc(pid=pid, ppid=rep.pid, starttime=self._tick(), comm="llama-server",
                     anon_kib=50, rss_kib=80, minflt=250_000, majflt=1_200)
        self.procs[pid] = child
        write_proc(self.proc_root, child)
        self.children.setdefault(rep.pid, []).append(pid)

    def set_foreign(self, pdev: str, used: int) -> None:
        """VRAM held by processes the router was never told about"""
        self.foreign[pdev] = used
        self.refresh_sysfs()

    def idle_crash(self) -> None:
        """The idle supervisor's process died: ``inspect()`` keeps listing it with
        its pid and ``alive=False`` (the supervisor is reaped lazily), its DRM
        client is released, and its pid number goes back to the kernel. A reader
        must not sample a tree whose process is gone: the number may be someone
        else's by the next sample."""
        if self.idle is None:
            return
        self.idle.alive = False
        for pid in self.tree(self.idle.pid):
            p = self.procs.get(pid)
            if p is not None:
                p.client = None
                write_proc(self.proc_root, p)
        self.refresh_sysfs()

    def set_card_visible(self, pdev: str, visible: bool = True) -> None:
        """The card's ``mem_info_vram_used`` stops existing: the sysfs entry is
        there (its ``device/uevent`` names the slot) but the file a reader wants
        does not — the layout of a GPU whose driver does not expose amdgpu's
        attribute, and of a card being taken from the box. The read answers
        nothing for it; the VRAM is where it was."""
        if visible:
            if pdev in self.no_mem:
                self.no_mem.discard(pdev)
                self.refresh_sysfs()
            return
        self.no_mem.add(pdev)
        self._card_dir(pdev).mkdir(parents=True, exist_ok=True)
        (self._card_dir(pdev) / "mem_info_vram_used").unlink(missing_ok=True)

    def set_card_readable(self, pdev: str, readable: bool = True) -> None:
        """The card goes dark, or comes back: a wedged amdgpu answers
        ``mem_info_vram_used`` with a header line and no number (measured as a
        live-sysfs shape by the sampler's own resilience test), so the reader
        gets no value for it. The world's truth (``used()``) is unchanged — the
        VRAM is really there — only the read fails."""
        if readable:
            if pdev in self.dark:
                self.dark.discard(pdev)
                self.refresh_sysfs()
            return
        self.dark.add(pdev)
        d = self._card_dir(pdev)
        d.mkdir(parents=True, exist_ok=True)
        (d / "mem_info_vram_used").write_text("device is not responding\n")

    def set_client(self, port: int, vram: int) -> None:
        """The tree's VRAM grows or shrinks (a load landing, a ctx resize)"""
        rep = self.replicas.get(port)
        if rep is None or rep.pid not in self.procs:
            return
        for pid in self.tree(rep.pid):
            p = self.procs.get(pid)
            if p is not None and p.client is not None:
                p.client = (p.client[0], vram)
                write_proc(self.proc_root, p)
        self.refresh_sysfs()

    def move_client(self, port: int, pdev: str) -> None:
        """The tree's VRAM lands on another card (a multi-GPU model gaining a
        second GPU, a ctx resize re-allocating): one card loses the bytes, the
        other gains them, in one move between two samples"""
        rep = self.replicas.get(port)
        if rep is None or rep.pid not in self.procs:
            return
        for pid in self.tree(rep.pid):
            p = self.procs.get(pid)
            if p is not None and p.client is not None:
                p.client = (pdev, p.client[1])
                write_proc(self.proc_root, p)
        self.refresh_sysfs()

    def gate_fdinfo(self, pid: int, fd: str = "7") -> Gate:
        """Stop the next read of ``<proc_root>/<pid>/fdinfo/<fd>`` on a pipe: the
        reader blocks until this world lets a writer through, so a sample can be
        watched (and reported to) from the loop *between two of its own reads*.
        No sleeps: the gate is the reader's arrival and its release. The bytes
        served are this pid's current client, so the sample finishes with the
        world as the test left it."""
        d = self.proc_root / str(pid) / "fdinfo"
        d.mkdir(parents=True, exist_ok=True)
        fifo = d / fd
        fifo.unlink(missing_ok=True)
        os.mkfifo(fifo)
        gate = Gate(threading.Event(), threading.Event())

        def serve() -> None:
            writer = os.open(str(fifo), os.O_WRONLY)     # returns once the reader is there
            gate.reader_arrived.set()
            gate.let_through.wait()
            with os.fdopen(writer, "w") as fh:
                p = self.procs.get(pid)
                if p is not None and p.client is not None:
                    pdev, vram = p.client
                    fh.write("pos:\t0\nflags:\t02100002\nmnt_id:\t26\n"
                             f"drm-driver:\tamdgpu\ndrm-pdev:\t{pdev}\n"
                             f"drm-client-id:\t{p.client_id}\n"
                             f"drm-memory-vram:\t{vram // KiB} KiB\ndrm-memory-gtt:\t0 KiB\n")
        threading.Thread(target=serve, daemon=True).start()
        return gate

    # ------------------------------------------------------------------
    # the world, as what the sampler must report
    # ------------------------------------------------------------------

    def tree(self, root: int) -> list[int]:
        """The pids under *root*, as ``measure.tree`` will walk them: [] when
        *root* itself is gone, which is what makes its whole tree unreadable"""
        if root not in self.procs:
            return []
        out = [root]
        for child in sorted(self.children.get(root, [])):
            if child in self.procs:
                out.extend(self.tree(child))
        return [pid for pid in out if pid in self.procs]

    def snapshot(self) -> dict:
        """One ``Scheduler.inspect()``-shaped dict of the current state"""
        return {
            "gpus": {0: {"readers": 0, "writer": False}},
            "replicas": {port: {"model": r.model, "ready": r.ready, "inflight": 0,
                                "alive": r.alive, "pid": r.pid, "engine": r.engine}
                         for port, r in sorted(self.replicas.items())},
            "idle": {"port": 29999, "pid": self.idle.pid if self.idle else None,
                     "alive": self.idle is not None and self.idle.alive},
            "queued": 0, "forwarding": 0, "status": "inactive", "running": True,
        }

    def card_readable(self, pdev: str) -> bool:
        """Can a reader get a number out of this card right now?"""
        return pdev not in self.dark and pdev not in self.no_mem

    def readable_cards(self) -> set[str]:
        """The cards a sysfs read answers right now — the set a report's per-card
        rows may cover. A device with no card under the root is never in it."""
        return {pdev for pdev in self.cards if self.card_readable(pdev)}

    def used(self) -> dict[str, int]:
        """What the cards say: foreign bytes plus every live client's VRAM"""
        out = dict(self.foreign)
        for p in self.procs.values():
            if p.client is not None:
                out[p.client[0]] = out.get(p.client[0], 0) + p.client[1]
        return out

    def refresh_sysfs(self) -> None:
        """Write the cards' ``mem_info_vram_used``. Only the box's cards have a
        sysfs entry, so VRAM on a device with no card under the root is real and
        read by nothing. A dark card is left as the garbage it answers with: the
        world's truth changes, its read does. A card that lost its
        ``mem_info_vram_used`` gets no file."""
        for pdev, used in self.used().items():
            if pdev not in self.cards or pdev in self.dark or pdev in self.no_mem:
                continue   # a dark card keeps the garbage it answers with
            d = self.sysfs_root / f"card-{pdev.replace(':', '_')}" / "device"
            (d / "mem_info_vram_used").write_text(f"{used}\n")

    def attributed(self) -> dict[str, int]:
        """The VRAM the sampler must subtract per pdev: every alive replica's
        tree (ready or still loading) and the idle supervisor's while it lives
        (a supervisor ``inspect()`` lists dead is owed no subtraction)"""
        out: dict[str, int] = {}
        trees = [r for r in self.replicas.values() if r.alive]
        if self.idle is not None and self.idle.alive:
            trees.append(self.idle)
        for rep in trees:
            for pid in self.tree(rep.pid):
                p = self.procs.get(pid)
                if p is not None and p.client is not None:
                    out[p.client[0]] = out.get(p.client[0], 0) + p.client[1]
        for pdev in self.cards:
            out.setdefault(pdev, 0)
        return out

    def sampled_trees(self, snapshot: dict) -> list[tuple[str, int, int, list[int]]]:
        """(model, port, root pid, tree pids) for the trees that enter a model's
        window this sample: alive, ready, and still in /proc"""
        out = []
        for port, r in sorted((snapshot.get("replicas") or {}).items()):
            if not (r.get("alive") and r.get("ready")):
                continue
            pids = self.tree(r["pid"])
            if pids:
                out.append((r["model"], port, r["pid"], pids))
        return out

    def counters(self, pids: list[int]) -> tuple[int, int, int, int, int]:
        """A tree's (starttime_of_root, minflt, majflt, anon_bytes, mapped_bytes)"""
        minflt = majflt = anon = mapped = 0
        for pid in pids:
            p = self.procs[pid]
            minflt += p.minflt
            majflt += p.majflt
            anon += p.anon_kib * KiB
            mapped += (p.rss_kib - p.anon_kib) * KiB
        root = self.procs[pids[0]]
        return (root.starttime, minflt, majflt, anon, mapped)

    def expect(self, snapshot: dict, prev: dict[tuple[int, int], tuple], now: float) -> Sample:
        """What this sample must produce, per model, given the recorder's rule:
        a rate is the counter delta of *one process* between two samples, and a
        tree's rate is the sum over the processes it contains that were sampled
        both times. A process is named by ``(pid, starttime)``, so a pid the
        kernel handed to a new process (starttime changed) has no previous
        sample to differ against, and neither has a process that *joined* the
        tree since the last sample (a worker respawned under a live supervisor,
        Strata's engine spawning): its lifetime counters are not a delta."""
        out = Sample()
        for model, _port, root, pids in self.sampled_trees(snapshot):
            _st, _min, _maj, anon, mapped = self.counters(pids)
            vram = sum(p.client[1] for pid in pids if (p := self.procs[pid]).client is not None)
            point = out.points.setdefault(
                model, {"vram_bytes": 0, "anon_bytes": 0, "mapped_bytes": 0,
                        "minflt_per_s": None, "majflt_per_s": None, "rated": 0, "engine": None})
            point["vram_bytes"] += vram
            point["anon_bytes"] += anon
            point["mapped_bytes"] += mapped
            point["engine"] = point["engine"] or self.replicas[_port].engine
            for pid in pids:
                proc = self.procs[pid]
                record = prev.get((pid, proc.starttime))
                if record is None:
                    continue          # first sighting of this process (new or joined)
                dt = now - record[0]
                if dt > 0:
                    point["minflt_per_s"] = (point["minflt_per_s"] or 0.0) + max(0, proc.minflt - record[1]) / dt
                    point["majflt_per_s"] = (point["majflt_per_s"] or 0.0) + max(0, proc.majflt - record[2]) / dt
                    point["rated"] += 1
        for model, r in ((r.model, r) for r in self.replicas.values()):
            out.ready[model] = out.ready.get(model, 0) + (1 if (r.alive and r.ready) else 0)
        if self.idle is not None and self.idle.alive:
            pids = self.tree(self.idle.pid)
            if pids:
                _, _, _, anon, mapped = self.counters(pids)
                vram = sum(self.procs[pid].client[1] for pid in pids
                           if self.procs[pid].client is not None)
                out.idle = {"vram_bytes": vram, "anon_bytes": anon, "mapped_bytes": mapped}
        return out

    def records(self, snapshot: dict, prev: dict[tuple[int, int], tuple],
                now: float) -> dict[tuple[int, int], tuple]:
        """The per-*process* records the *next* sample differs against: a process
        sampled now updates its record; one not sampled keeps the record of the
        last sample that saw it (its counters are continuous across a gap, as
        long as the process behind the pid number is the same one).

        (pid, starttime) -> (t, minflt, majflt)"""
        out = dict(prev)
        for _model, _port, _root, pids in self.sampled_trees(snapshot):
            for pid in pids:
                proc = self.procs[pid]
                out[(pid, proc.starttime)] = (now, proc.minflt, proc.majflt)
        return out
