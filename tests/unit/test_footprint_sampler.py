"""
P3-2 footprint sampler: ``src/footprint/sampler.py``

Each replica's process tree is sampled every ``INTERVAL_S`` (5 s) and kept in
a ``WINDOW_S`` (2 h) rolling window per model, like ``GPUMonitor``; per model
the window gives last, p95 and max of VRAM, anon RAM, mapped RAM and the fault
rates. ``unattributed`` = sysfs used − Σ trees, per pdev.

The interface these tests fix (the card leaves the shape to the tests):

- ``FootprintSampler(proc_root=..., sysfs_root=..., clock=...)``: the roots
  default to ``/proc`` and ``/sys/class/drm``, the clock to ``time.time``.
- ``sample(snapshot)`` takes one sample. *snapshot* is ``Scheduler.inspect()``'s
  dict, read on the event loop by the caller; ``sample`` itself only reads
  files, so ``main.py``'s monitor loop runs it through ``asyncio.to_thread``
  every ``INTERVAL_S``. It never raises on a vanished pid or a missing sysfs.
  ``replicas[port]`` carries ``alive``: an entry whose process is
  gone (a crash, reaped lazily) is owed no point and no
  subtraction, whatever pid it lists — the number may be someone else's.
  ``main.py`` builds the one sampler and sets it as ``api.footprint_sampler``
  (P3-6 serves ``report()`` from there); ``report()`` runs on the event loop
  while a ``sample()`` may be running in its thread, so neither may see the
  other's half-updated window.
- ``report()`` is the window as plain data (what P3-6 serves)::

      {"window_s": 7200,
       "models": {model: {"engine": str,       # the engine the latest sample named, one
                          #                        time base with the replicas count below
                          "replicas": int,       # ready replicas in the latest sample
                          "samples": int,        # sample points in the window
                          "vram_bytes":   {"last": int, "p95": int, "max": int},
                          "anon_bytes":   {...}, "mapped_bytes": {...},
                          "minflt_per_s": {"last": float|None, "p95": ..., "max": ...},
                          "majflt_per_s": {...}}},
       "unattributed": {pdev: {"last": int, "p95": int, "max": int}},
       "device": {pdev: {"used_bytes": int, "total_bytes": int}}}   # the latest sysfs read:
       #  a card the read answered is in it; one it did not (dark, gone) is not

What is sampled: a replica's tree is ``measure.tree(pid)`` from the pid
``inspect()`` gives (the spawned process: llama-server's supervisor, Strata's
serve wrapper), so the worker/engine under it is included. Only ``alive`` and
``ready`` replicas enter a model's window (a loading replica's footprint is still
growing, and a dead one's pid may already belong to someone else); a live
replica that is still loading is nonetheless subtracted from ``unattributed``,
since its VRAM belongs to it. A model whose every tree is empty this round (all
its pids vanished) gets no sample point, not a point of zeros.

p95 is the nearest-rank percentile: the ``ceil(0.95 * n)``-th smallest value.

The window is pruned by the injected clock, whatever it does between two samples:
no point older than ``WINDOW_S`` is reported. The default clock is ``time.time``,
the wall clock (``time.monotonic`` is the one documented as "cannot go backward"),
and the clock is injected, so a step backwards is input the sampler must take — a
sample stamped behind an older one leaves the window when it ages out, it does not
sit in the report as a current measurement.

Fault rates are per second between two samples of the same tree — a tree is a set
of processes, each named by its ``(pid, starttime)``, so a process seen for the
first time (a new process wearing a recycled number, or a child that just joined
the tree) contributes no rate: a respawned replica's and a joining worker's
lifetime counters never read as a burst, and the sample after rates them from
their own counters; and a process whose counters went down contributes 0, never a
negative rate. A model's rate point is the sum over the processes present in both
samples; with none, no point.
"""

from __future__ import annotations

import math
import shutil
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "proc"
KiB = 1024
MiB = 1024 * KiB
GPU = "0000:03:00.0"   # the R9700 (router GPU 0)
IGPU = "0000:7b:00.0"  # the iGPU: every engine also opens it


@pytest.fixture(scope="module")
def sampler_mod():
    # Imported here so a missing module fails these tests one by one, not at collection.
    from footprint import sampler
    return sampler


# ---------------------------------------------------------------------------
# fake /proc, fake sysfs, fake clock, inspect() snapshots
# ---------------------------------------------------------------------------


def write_pid(root: Path, pid: int, ppid: int, comm: str = "proc", *,
              smaps: dict[str, int] | None = None, fdinfo: dict[str, dict[str, str]] | None = None,
              minflt: int = 0, majflt: int = 0) -> None:
    """One synthetic /proc/<pid> (rewritten in place if it exists): stat, and
    optionally smaps_rollup (kB) and DRM fdinfo files"""
    d = root / str(pid)
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    (d / "stat").write_bytes(b"%d (" % pid + comm.encode() +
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


def drm(client: str, pdev: str = GPU, vram_kib: int = 0) -> dict[str, str]:
    return {"drm-driver": "amdgpu", "drm-pdev": pdev, "drm-client-id": client,
            "drm-memory-vram": f"{vram_kib} KiB", "drm-memory-gtt": "0 KiB"}


def write_card(root: Path, card: str, pdev: str, used: int, total: int = 32 * 1024 * MiB) -> None:
    """One card under a fake /sys/class/drm, laid out as P3-0's probe reads it"""
    d = root / card / "device"
    d.mkdir(parents=True, exist_ok=True)
    (d / "mem_info_vram_used").write_text(f"{used}\n")
    (d / "mem_info_vram_total").write_text(f"{total}\n")
    (d / "uevent").write_text(f"DRIVER=amdgpu\nPCI_ID=1002:7551\nPCI_SLOT_NAME={pdev}\n")


class FakeClock:
    def __init__(self, now: float = 1_000_000.0):
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def replica(model: str, pid: int, *, engine: str = "llama.cpp", ready: bool = True,
            alive: bool = True) -> dict:
    """One ``inspect()["replicas"][port]`` entry, every key the scheduler gives"""
    return {"model": model, "ready": ready, "inflight": 0, "alive": alive, "pid": pid,
            "engine": engine}


def snapshot(replicas: dict[int, dict] | None = None, evicting: list[str] | None = None) -> dict:
    """A ``Scheduler.inspect()``-shaped dict"""
    return {"gpus": {0: {"readers": 0, "writer": False}},
            "replicas": replicas or {}, "evicting": evicting or [],
            "queued": 0, "forwarding": 0, "status": "inactive", "running": True}


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def proc(tmp_path: Path) -> Path:
    """Router 100; replica A of model "dense" (supervisor 200 -> worker 201, 4 GiB on the
    dGPU, plus a 64 KiB client on the iGPU); replica of model "moe" on Strata (wrapper
    300 -> engine 301, 8 GiB)."""
    root = tmp_path / "proc"
    write_pid(root, 100, 1, "python")
    write_pid(root, 200, 100, "llama-server", smaps={"Rss": 1000, "Anonymous": 400, "Swap": 0},
              minflt=100, majflt=1)
    write_pid(root, 201, 200, "llama-server", smaps={"Rss": 5000, "Anonymous": 3000, "Swap": 100},
              fdinfo={"3": drm("10", IGPU, 64), "6": drm("11", GPU, 4 * 1024 * 1024)},
              minflt=1000, majflt=10)
    write_pid(root, 300, 100, "python", smaps={"Rss": 2000, "Anonymous": 1500, "Swap": 0})
    write_pid(root, 301, 300, "strata", smaps={"Rss": 9000, "Anonymous": 8000, "Swap": 0},
              fdinfo={"7": drm("20", GPU, 8 * 1024 * 1024)}, minflt=500, majflt=5)
    return root


@pytest.fixture
def sysfs(tmp_path: Path) -> Path:
    root = tmp_path / "drm"
    write_card(root, "card1", GPU, used=13 * 1024 * MiB, total=32 * 1024 * MiB)
    write_card(root, "card2", IGPU, used=2 * 1024 * MiB, total=4 * 1024 * MiB)
    (root / "version").write_text("2.0.0\n")  # not a card
    return root


@pytest.fixture
def make(sampler_mod, proc: Path, sysfs: Path, clock: FakeClock):
    def build(**kwargs):
        args = {"proc_root": proc, "sysfs_root": sysfs, "clock": clock} | kwargs
        return sampler_mod.FootprintSampler(**args)
    return build


BOTH = {8080: replica("dense", 200), 8081: replica("moe", 300, engine="strata")}


# ---------------------------------------------------------------------------
# module surface
# ---------------------------------------------------------------------------


def test_cadence_and_window_constants(sampler_mod):
    assert sampler_mod.INTERVAL_S == 5
    assert sampler_mod.WINDOW_S == 7200


def test_roots_default_to_the_real_ones(sampler_mod):
    """No roots given: the live /proc and /sys/class/drm, and an empty snapshot
    samples nothing and raises nothing"""
    s = sampler_mod.FootprintSampler()
    s.sample(snapshot())
    report = s.report()
    assert report["models"] == {} and "idle" not in report
    assert report["window_s"] == 7200


# ---------------------------------------------------------------------------
# one sample: a model is the sum of its replicas' trees
# ---------------------------------------------------------------------------


def test_a_model_is_its_replica_tree_including_the_worker(make):
    s = make()
    s.sample(snapshot(BOTH))
    dense = s.report()["models"]["dense"]
    assert dense["engine"] == "llama.cpp"
    assert dense["replicas"] == 1 and dense["samples"] == 1
    # the worker 201 holds the VRAM, under the supervisor 200 inspect() names
    assert dense["vram_bytes"] == {"last": 4 * 1024 * MiB + 64 * KiB, "p95": 4 * 1024 * MiB + 64 * KiB,
                                   "max": 4 * 1024 * MiB + 64 * KiB}
    assert dense["anon_bytes"]["last"] == (400 + 3000 + 100) * KiB
    assert dense["mapped_bytes"]["last"] == (1000 - 400 + 5000 - 3000) * KiB
    moe = s.report()["models"]["moe"]
    assert moe["engine"] == "strata"
    assert moe["vram_bytes"]["last"] == 8 * 1024 * MiB
    assert moe["anon_bytes"]["last"] == (1500 + 8000) * KiB


def test_first_sample_has_no_fault_rate(make):
    """A rate needs two samples of the same tree"""
    s = make()
    s.sample(snapshot(BOTH))
    dense = s.report()["models"]["dense"]
    assert dense["minflt_per_s"] == {"last": None, "p95": None, "max": None}
    assert dense["majflt_per_s"] == {"last": None, "p95": None, "max": None}


def test_two_replicas_of_one_model_are_summed(make, proc: Path):
    write_pid(proc, 500, 100, "llama-server")
    write_pid(proc, 501, 500, "llama-server", smaps={"Rss": 100, "Anonymous": 50, "Swap": 0},
              fdinfo={"6": drm("30", GPU, 1024 * 1024)})
    s = make()
    s.sample(snapshot({8080: replica("dense", 200), 8082: replica("dense", 500)}))
    dense = s.report()["models"]["dense"]
    assert dense["replicas"] == 2 and dense["samples"] == 1
    assert dense["vram_bytes"]["last"] == 5 * 1024 * MiB + 64 * KiB


def test_the_real_captures_read_as_their_probe_reports(sampler_mod, tmp_path: Path, clock):
    """The three P3-0 captures merged into one /proc: each model's VRAM is the
    total its probe report gave (tests/fixtures/proc/<engine>.report.txt)"""
    root = tmp_path / "proc"
    for engine in ("llama-vulkan", "llama-rocm", "strata"):
        shutil.copytree(FIXTURES / engine, root, dirs_exist_ok=True)
    s = sampler_mod.FootprintSampler(proc_root=root, sysfs_root=tmp_path / "nosys", clock=clock)
    s.sample(snapshot({8080: replica("Qwen3.8-27B", 738199),
                       8081: replica("Qwen3-Coder-Next", 738378),
                       8082: replica("Qwen3.8-Flash-Next", 738585, engine="strata")}))
    models = s.report()["models"]
    assert models["Qwen3.8-27B"]["vram_bytes"]["last"] == (12 + 12 + 12 + 31258748) * KiB
    assert models["Qwen3-Coder-Next"]["vram_bytes"]["last"] == (48 + 28 + 32 + 32490748) * KiB
    assert models["Qwen3.8-Flash-Next"]["vram_bytes"]["last"] == (32801904 + 32) * KiB
    assert models["Qwen3.8-Flash-Next"]["anon_bytes"]["last"] == (185936 + 34907560) * KiB


# ---------------------------------------------------------------------------
# which replicas count
# ---------------------------------------------------------------------------


def test_a_loading_replica_is_not_in_its_models_window(make):
    s = make()
    s.sample(snapshot({8080: replica("dense", 200, ready=False)}))
    assert "dense" not in s.report()["models"]


def test_a_dead_replica_is_not_sampled_even_if_its_pid_exists(make):
    """alive=False: the pid may already be someone else's process"""
    s = make()
    s.sample(snapshot({8080: replica("dense", 200, alive=False)}))
    assert "dense" not in s.report()["models"]


def test_an_evicting_models_replica_is_not_in_its_window(make):
    """inspect()["evicting"]: its replicas are being killed, so their trees are
    shrinking (a point read mid-kill once gave a deployed model last VRAM 0)"""
    s = make()
    s.sample(snapshot(BOTH, evicting=["dense"]))
    models = s.report()["models"]
    assert "dense" not in models
    assert models["moe"]["samples"] == 1


def test_an_evicting_model_keeps_its_window_and_reads_no_ready_replica(make, clock):
    s = make()
    s.sample(snapshot(BOTH))
    clock.advance(5)
    s.sample(snapshot(BOTH, evicting=["dense"]))
    dense = s.report()["models"]["dense"]
    assert dense["samples"] == 1
    assert dense["vram_bytes"]["last"] == 4 * 1024 * MiB + 64 * KiB
    assert dense["replicas"] == 0


def test_an_evicting_replicas_vram_is_still_attributed(make):
    """Until its process exits the VRAM is the replica's, not unattributed"""
    s = make()
    s.sample(snapshot(BOTH, evicting=["dense"]))
    gpu = 13 * 1024 * MiB - 4 * 1024 * MiB - 8 * 1024 * MiB
    assert s.report()["unattributed"][GPU]["last"] == gpu


def test_an_evicting_model_gets_no_hook_call(make):
    calls = []
    s = make(on_sample=lambda model, point: calls.append(model))
    s.sample(snapshot(BOTH, evicting=["dense"]))
    assert calls == ["moe"]


def test_a_model_whose_trees_all_vanished_gets_no_point(make, clock):
    s = make()
    s.sample(snapshot({8080: replica("dense", 200)}))
    clock.advance(5)
    s.sample(snapshot({8080: replica("dense", 99999)}))  # pid gone between inspect() and the read
    dense = s.report()["models"]["dense"]
    assert dense["samples"] == 1
    assert dense["vram_bytes"]["last"] == 4 * 1024 * MiB + 64 * KiB


# ---------------------------------------------------------------------------
# unattributed and device, per pdev
# ---------------------------------------------------------------------------


def test_unattributed_is_sysfs_used_minus_every_tree_per_pdev(make):
    s = make()
    s.sample(snapshot(BOTH))
    report = s.report()
    assert report["device"] == {GPU: {"used_bytes": 13 * 1024 * MiB, "total_bytes": 32 * 1024 * MiB},
                                IGPU: {"used_bytes": 2 * 1024 * MiB, "total_bytes": 4 * 1024 * MiB}}
    gpu = 13 * 1024 * MiB - 4 * 1024 * MiB - 8 * 1024 * MiB
    igpu = 2 * 1024 * MiB - 64 * KiB
    assert report["unattributed"] == {GPU: {"last": gpu, "p95": gpu, "max": gpu},
                                      IGPU: {"last": igpu, "p95": igpu, "max": igpu}}


def test_a_loading_replicas_vram_is_not_unattributed(make):
    s = make()
    s.sample(snapshot({8080: replica("dense", 200, ready=False)}))
    assert s.report()["unattributed"][GPU]["last"] == 13 * 1024 * MiB - 4 * 1024 * MiB


def test_no_sysfs_means_no_unattributed_and_no_device(make, tmp_path: Path):
    s = make(sysfs_root=tmp_path / "absent")
    s.sample(snapshot(BOTH))
    report = s.report()
    assert report["unattributed"] == {} and report["device"] == {}
    assert report["models"]["dense"]["vram_bytes"]["last"] == 4 * 1024 * MiB + 64 * KiB


def test_a_sysfs_read_that_answers_no_card_leaves_no_card_in_the_report(make, sysfs: Path, clock):
    """``device`` is the latest sysfs read, so the report has exactly the cards
    that read answered. The cards leaving is a real move (a driver reload, a GPU
    taken from the box, every card wedged at once): the read answers nothing, and
    the rows of the read before it must go with it — a card that is gone, shown
    with the used_bytes it had when it was last readable, is a card the dashboard
    will keep drawing as present for the rest of the process's life. /proc keeps
    answering throughout, so the trees are still sampled."""
    s = make()
    s.sample(snapshot(BOTH))
    assert set(s.report()["device"]) == {GPU, IGPU}
    shutil.rmtree(sysfs / "card2")          # one card leaves sysfs, the other answers
    clock.advance(5)
    s.sample(snapshot(BOTH))
    report = s.report()
    assert set(report["device"]) == {GPU}, f"the report presents {report['device']} as this read"
    assert report["device"][GPU]["used_bytes"] == 13 * 1024 * MiB
    shutil.rmtree(sysfs)                    # /sys/class/drm answers nothing at all
    clock.advance(5)
    s.sample(snapshot(BOTH))
    report = s.report()
    assert report["device"] == {}, (
        f"no card answered this read and the report still presents {report['device']}: those "
        "used_bytes were read before the cards left"
    )
    assert report["models"]["dense"]["vram_bytes"]["last"] == 4 * 1024 * MiB + 64 * KiB


# ---------------------------------------------------------------------------
# fault rates
# ---------------------------------------------------------------------------


def test_fault_rate_is_the_counter_delta_per_second(make, proc: Path, clock):
    s = make()
    s.sample(snapshot(BOTH))
    clock.advance(10)
    write_pid(proc, 201, 200, "llama-server", smaps={"Rss": 5000, "Anonymous": 3000, "Swap": 100},
              fdinfo={"6": drm("11", GPU, 4 * 1024 * 1024)}, minflt=1500, majflt=30)
    s.sample(snapshot(BOTH))
    dense = s.report()["models"]["dense"]
    assert dense["minflt_per_s"]["last"] == pytest.approx(50.0)  # (1500 - 1000) / 10 s
    assert dense["majflt_per_s"]["last"] == pytest.approx(2.0)   # (30 - 10) / 10 s
    moe = s.report()["models"]["moe"]
    assert moe["minflt_per_s"]["last"] == 0.0 and moe["majflt_per_s"]["last"] == 0.0


def test_a_respawned_replica_is_not_a_fault_burst(make, proc: Path, clock):
    """The model's pid changes (crash, reload): the new tree's lifetime counters
    are not a delta, so no rate point comes from it"""
    s = make()
    s.sample(snapshot({8080: replica("dense", 200)}))
    clock.advance(5)
    s.sample(snapshot({8080: replica("dense", 200)}))
    write_pid(proc, 600, 100, "llama-server", smaps={"Rss": 10, "Anonymous": 5, "Swap": 0},
              fdinfo={"6": drm("60", GPU, 1024)}, minflt=9_000_000, majflt=50_000)
    clock.advance(5)
    s.sample(snapshot({8080: replica("dense", 600)}))
    dense = s.report()["models"]["dense"]
    assert dense["samples"] == 3
    assert dense["minflt_per_s"]["max"] == 0.0
    assert dense["majflt_per_s"]["max"] == 0.0
    clock.advance(5)
    write_pid(proc, 600, 100, "llama-server", smaps={"Rss": 10, "Anonymous": 5, "Swap": 0},
              fdinfo={"6": drm("60", GPU, 1024)}, minflt=9_000_100, majflt=50_010)
    s.sample(snapshot({8080: replica("dense", 600)}))
    dense = s.report()["models"]["dense"]
    assert dense["minflt_per_s"]["last"] == pytest.approx(20.0)
    assert dense["majflt_per_s"]["last"] == pytest.approx(2.0)


def test_a_process_joining_the_tree_is_not_a_fault_burst(make, proc: Path, clock):
    """A child spawns under the supervisor (llama.cpp's supervisor respawning its
    worker, Strata's serve wrapper spawning its engine): the tree's counter sum
    jumps by that process's *lifetime* counters. A rate is the delta of one
    process that was in both samples, so the join contributes none — 9,000,000
    lifetime minor faults are not 1,800,000/s of generation — and the sample
    after it rates the new process from its own counters."""
    s = make()
    s.sample(snapshot({8080: replica("dense", 200)}))
    clock.advance(5)
    write_pid(proc, 201, 200, "llama-server", smaps={"Rss": 5000, "Anonymous": 3000, "Swap": 100},
              fdinfo={"6": drm("11", GPU, 4 * 1024 * 1024)}, minflt=1500, majflt=30)
    s.sample(snapshot({8080: replica("dense", 200)}))
    dense = s.report()["models"]["dense"]
    assert dense["minflt_per_s"]["last"] == pytest.approx(100.0)   # (1500 - 1000) / 5 s
    assert dense["majflt_per_s"]["last"] == pytest.approx(4.0)     # (30 - 10) / 5 s

    clock.advance(5)
    write_pid(proc, 202, 200, "llama-server", smaps={"Rss": 10, "Anonymous": 5, "Swap": 0},
              minflt=9_000_000, majflt=50_000)     # a child joins, lifetime counters and all
    s.sample(snapshot({8080: replica("dense", 200)}))
    dense = s.report()["models"]["dense"]
    assert dense["samples"] == 3
    assert dense["minflt_per_s"]["last"] == pytest.approx(0.0), (
        f"the joining child reads as {dense['minflt_per_s']['last']} minflt/s: the previous "
        "sample never saw this process, so its lifetime counters are no delta"
    )
    assert dense["minflt_per_s"]["max"] == pytest.approx(100.0), (
        f"the model's window has a max of {dense['minflt_per_s']['max']} minflt/s: a process "
        "that joined the tree contributed its lifetime counters as a burst"
    )
    assert dense["majflt_per_s"]["max"] == pytest.approx(4.0)

    clock.advance(5)
    write_pid(proc, 201, 200, "llama-server", smaps={"Rss": 5000, "Anonymous": 3000, "Swap": 100},
              fdinfo={"6": drm("11", GPU, 4 * 1024 * 1024)}, minflt=2000, majflt=40)
    write_pid(proc, 202, 200, "llama-server", smaps={"Rss": 10, "Anonymous": 5, "Swap": 0},
              minflt=9_000_100, majflt=50_010)
    s.sample(snapshot({8080: replica("dense", 200)}))
    dense = s.report()["models"]["dense"]
    assert dense["minflt_per_s"]["last"] == pytest.approx((500 + 100) / 5), (
        f"the sample after the join rates the tree at {dense['minflt_per_s']['last']} minflt/s, "
        "not the delta of each of its processes: the new process has no baseline"
    )
    assert dense["majflt_per_s"]["last"] == pytest.approx((10 + 10) / 5)


def test_counters_going_down_never_make_a_negative_rate(make, proc: Path, clock):
    """The worker exits and its faults leave the tree's sum: that tree contributes 0"""
    s = make()
    s.sample(snapshot({8080: replica("dense", 200)}))
    shutil.rmtree(proc / "201")
    clock.advance(5)
    s.sample(snapshot({8080: replica("dense", 200)}))
    dense = s.report()["models"]["dense"]
    assert dense["minflt_per_s"]["last"] == 0.0
    assert dense["majflt_per_s"]["last"] == 0.0


def test_two_samples_at_the_same_instant_give_no_rate(make):
    s = make()
    s.sample(snapshot(BOTH))
    s.sample(snapshot(BOTH))  # clock not advanced
    rate = s.report()["models"]["dense"]["minflt_per_s"]
    assert rate["last"] is None or math.isfinite(rate["last"])


# ---------------------------------------------------------------------------
# the window: last, nearest-rank p95, max, pruning
# ---------------------------------------------------------------------------


def set_dense_vram(proc: Path, kib: int) -> None:
    write_pid(proc, 201, 200, "llama-server", smaps={"Rss": 5000, "Anonymous": 3000, "Swap": 100},
              fdinfo={"6": drm("11", GPU, kib)}, minflt=1000, majflt=10)


def test_last_p95_max_over_the_window(make, proc: Path, clock):
    """20 points of 20..1 MiB, newest last: last is the newest (1 MiB), max 20 MiB,
    and the nearest-rank p95 the ceil(0.95 * 20) = 19th smallest, 19 MiB"""
    s = make()
    for mib in range(20, 0, -1):
        set_dense_vram(proc, mib * 1024)
        s.sample(snapshot({8080: replica("dense", 200)}))
        clock.advance(5)
    vram = s.report()["models"]["dense"]["vram_bytes"]
    assert vram == {"last": 1 * MiB, "p95": 19 * MiB, "max": 20 * MiB}


def test_points_older_than_the_window_are_dropped(make, proc: Path, clock):
    s = make()
    set_dense_vram(proc, 100 * 1024)
    s.sample(snapshot({8080: replica("dense", 200)}))
    clock.advance(7200 - 5)
    set_dense_vram(proc, 10 * 1024)
    s.sample(snapshot({8080: replica("dense", 200)}))
    assert s.report()["models"]["dense"]["vram_bytes"]["max"] == 100 * MiB
    clock.advance(10)  # the first point is now 7205 s old
    s.sample(snapshot({8080: replica("dense", 200)}))
    dense = s.report()["models"]["dense"]
    assert dense["samples"] == 2
    assert dense["vram_bytes"]["max"] == 10 * MiB


def test_a_clock_step_backwards_leaves_no_point_outside_the_window(make, proc: Path, clock):
    """The clock is injected and its default is ``time.time``, the wall clock, which
    a clock correction steps backwards (``time.monotonic`` is the one documented not
    to go backward; ``.venv/bin/python -c "import time; print(time.monotonic.__doc__)"
    → "Monotonic clock, cannot go backward."). The window's rule — no point older than
    ``WINDOW_S`` is reported — has to survive that. A sample taken during the step is
    stamped *behind* the one before it, so a window that prunes left-to-right stops at
    the first in-window point and keeps the stale one after it: the report then serves
    a 7201-second-old measurement as part of the current 2-hour window, and it keeps
    doing so until the clock climbs back over its stamp."""
    s = make()
    set_dense_vram(proc, 10 * 1024)                                  # 10 MiB, stamped T
    s.sample(snapshot({8080: replica("dense", 200)}))
    clock.advance(-60)                                               # the clock steps back
    set_dense_vram(proc, 100 * 1024)                                 # 100 MiB, stamped T-60
    s.sample(snapshot({8080: replica("dense", 200)}))
    clock.advance(7201)                       # T+7141: the newest point is now 7201 s old

    dense = s.report()["models"]["dense"]
    assert dense["samples"] == 1, (
        f"the window reports {dense['samples']} points: its newest stamp is 7201 s old, "
        "past the 2-hour window"
    )
    assert dense["vram_bytes"] == {"last": 10 * MiB, "p95": 10 * MiB, "max": 10 * MiB}, (
        f"the model's window is {dense['vram_bytes']}: the point stamped behind the step "
        "(100 MiB) is older than the window and is being reported as part of it"
    )
    gpu = s.report()["unattributed"][GPU]
    assert gpu == {"last": 13 * 1024 * MiB - 10 * MiB, "p95": 13 * 1024 * MiB - 10 * MiB,
                   "max": 13 * 1024 * MiB - 10 * MiB}, (
        f"the card's window is {gpu}: its stamp-older point is past the window too"
    )


def test_an_unloaded_model_stays_until_its_window_empties(make, clock):
    """The window outlives the replica (P3-6 reports measured for unloaded models),
    and report() prunes by the clock even when no sample names the model"""
    s = make()
    s.sample(snapshot(BOTH))
    clock.advance(5)
    s.sample(snapshot({8081: replica("moe", 300, engine="strata")}))
    dense = s.report()["models"]["dense"]
    assert dense["replicas"] == 0 and dense["samples"] == 1
    clock.advance(7200)
    assert "dense" not in s.report()["models"]


def test_unattributed_has_its_own_window(make, sysfs: Path, clock):
    s = make()
    s.sample(snapshot(BOTH))
    write_card(sysfs, "card1", GPU, used=20 * 1024 * MiB)
    clock.advance(5)
    s.sample(snapshot(BOTH))
    gpu = s.report()["unattributed"][GPU]
    assert gpu["last"] == 8 * 1024 * MiB
    assert gpu["max"] == 8 * 1024 * MiB
    assert s.report()["device"][GPU]["used_bytes"] == 20 * 1024 * MiB


def test_models_keep_separate_windows(make, proc: Path, clock):
    s = make()
    s.sample(snapshot(BOTH))
    clock.advance(5)
    set_dense_vram(proc, 6 * 1024 * 1024)
    s.sample(snapshot(BOTH))
    models = s.report()["models"]
    assert models["dense"]["vram_bytes"]["max"] == 6 * 1024 * MiB
    assert models["moe"]["vram_bytes"] == {"last": 8 * 1024 * MiB, "p95": 8 * 1024 * MiB,
                                           "max": 8 * 1024 * MiB}


# ---------------------------------------------------------------------------
# the contract main.py and P3-6 rely on: what a sample never does, what a
# card is, and where the sampling runs
# ---------------------------------------------------------------------------


def test_a_sample_raises_nothing_over_files_a_live_proc_hands_it(
        sampler_mod, tmp_path: Path, clock):
    """The sampler runs for weeks beside process churn, so no file a live
    /proc or /sys can hand it ends a window: an 8-bit comm (the kernel writes
    the task name as raw bytes), an fdinfo entry that is a directory, a stat
    line with nothing after the comm, a card whose vram file is unreadable
    (what a wedged amdgpu serves), a card with no uevent, and a sysfs root
    that is a plain file."""
    root = tmp_path / "proc"
    write_pid(root, 100, 1, "python")
    d = root / "200"
    d.mkdir()
    (d / "stat").write_bytes(b"200 (\xb5\xff\xffbytes) S 100 100 100 0 -1 4194304 10 0 1 0 1 1 0 0 20 0 1 0 100 0 0\n")
    (d / "smaps_rollup").write_text("Rss:  not-a-number kB\nAnonymous: 1 kB\n")
    (d / "fdinfo").mkdir()
    (d / "fdinfo" / "3").mkdir()                      # an entry that is a directory
    (d / "fdinfo" / "7").write_text("drm-pdev:\t0000:03:00.0\ndrm-client-id:\t9\ndrm-memory-vram:\tnot-a-number\n")
    (root / "201" / "stat").parent.mkdir(parents=True)
    (root / "201" / "stat").write_bytes(b"201 (x)\n")  # nothing after the comm

    drm = tmp_path / "drm"
    write_card(drm, "card1", GPU, used=4 * 1024 * MiB)
    (drm / "card1" / "device" / "mem_info_vram_used").write_text("device is not responding\n")
    (drm / "card2" / "device").mkdir(parents=True)     # a card with no uevent
    (drm / "version").write_text("2.0.0\n")
    s = sampler_mod.FootprintSampler(proc_root=root, sysfs_root=drm, clock=clock)
    s.sample(snapshot({8080: replica("dense", 200)}))
    report = s.report()
    assert report["device"] == {}                       # the unreadable card is no card
    assert report["unattributed"] == {}
    assert report["models"]["dense"]["vram_bytes"]["last"] == 0
    assert report["models"]["dense"]["anon_bytes"]["last"] == 1024


def test_sysfs_entries_that_are_not_cards_are_skipped(make, tmp_path: Path):
    """The layout a live /sys/class/drm has, measured on this box
    (`ls /sys/class/drm/`: card1, six card1-<connector> dirs, card2, four
    card2-<connector> dirs, renderD128, renderD129, version, and no
    cardN-device — `ls -d /sys/class/drm/card*-device` says no such file).

    A connector's `device` is `../../cardN` (`ls -l /sys/class/drm/card1-DP-1/device`)
    and its uevent is the card's own class uevent, `MAJOR=226 MINOR=1
    DEVNAME=dri/card1 DEVTYPE=drm_minor` with no PCI_SLOT_NAME
    (`cat /sys/class/drm/card1/uevent`), so a connector is not a card. A
    renderD node's `device/uevent` does name the PCI slot
    (`grep -c PCI_SLOT_NAME /sys/class/drm/renderD128/device/uevent` -> 1), so
    it names its own card's pdev: keyed by pdev, that card is one entry and is
    subtracted from `unattributed` once, not twice. `version` is a file."""
    drm = tmp_path / "drm"
    write_card(drm, "card1", GPU, used=4 * 1024 * MiB + 1024 * KiB)
    write_card(drm, "card2", IGPU, used=512 * KiB)
    (drm / "card1-DP-1").mkdir()
    (drm / "card1-DP-1" / "device").symlink_to(drm / "card1")   # .. -> the card's own dir
    (drm / "card1" / "uevent").write_text("MAJOR=226\nMINOR=1\nDEVNAME=card1\n")
    (drm / "renderD128").mkdir()
    (drm / "renderD128" / "device").symlink_to(drm / "card1" / "device")
    (drm / "version").write_text("2.0.0\n")
    s = make(sysfs_root=drm)
    s.sample(snapshot({8080: replica("dense", 200)}))
    report = s.report()
    assert set(report["device"]) == {GPU, IGPU}
    assert report["device"][GPU]["used_bytes"] == 4 * 1024 * MiB + 1024 * KiB
    # dense's worker holds 4 GiB on the dGPU and 64 KiB on the iGPU
    assert report["unattributed"][GPU]["last"] == 1024 * KiB
    assert report["unattributed"][IGPU]["last"] == 448 * KiB


def test_a_sample_in_flight_never_shows_the_loop_a_half_updated_window(make, proc: Path, clock):
    """``report()`` runs on the event loop while ``sample()`` runs in a worker
    thread (main.py's ``asyncio.to_thread``), and the model's point is the sum of
    its replicas' trees. A sample caught between two replicas' reads must not
    reach the loop: a window updated replica by replica would be served as a
    measurement of the model, and P3-6 cannot tell it from a whole sample.

    The second replica's DRM fd is a pipe whose reader is gated by the test, so
    the sample stops between the two trees — no sleeps, and the point the window
    must show is the last whole sample's."""
    import json
    import os
    import threading

    both = {8080: replica("dense", 200), 8081: replica("dense", 300)}
    s = make()
    s.sample(snapshot(both))
    before = s.report()["models"]["dense"]["vram_bytes"]["last"]
    assert before == 12 * 1024 * MiB + 64 * KiB      # 4 GiB + 8 GiB + the iGPU client

    shutil.rmtree(proc / "301" / "fdinfo")
    (proc / "301" / "fdinfo").mkdir()
    fifo = proc / "301" / "fdinfo" / "7"
    os.mkfifo(fifo)
    reader_arrived = threading.Event()
    let_through = threading.Event()

    def serve() -> None:
        fd = os.open(fifo, os.O_WRONLY)               # returns once the reader is there
        reader_arrived.set()
        let_through.wait()
        os.write(fd, b"drm-driver:\tamdgpu\ndrm-pdev:\t0000:03:00.0\ndrm-client-id:\t20\n"
                   b"drm-memory-vram:\t16777216 KiB\ndrm-memory-gtt:\t0 KiB\n")
        os.close(fd)

    threading.Thread(target=serve, daemon=True).start()
    clock.advance(5)
    inflight = threading.Thread(target=s.sample, args=(snapshot(both),), daemon=True)
    inflight.start()
    assert reader_arrived.wait(timeout=10), "the sample never reached the second tree's VRAM read"

    mid = s.report()                                  # the event loop, mid-sample
    assert json.dumps(mid)                            # plain data, mid-sample too
    assert mid["models"]["dense"]["vram_bytes"]["last"] == before, (
        f"the loop was served a window with {mid['models']['dense']['vram_bytes']['last']} bytes "
        f"while a sample had read only the first of the model's two trees"
    )
    assert mid["models"]["dense"]["samples"] == 1, (
        f"the loop saw {mid['models']['dense']['samples']} samples for a sample that has not finished"
    )

    let_through.set()
    inflight.join(timeout=10)
    assert not inflight.is_alive(), "the sample never finished"
    after = s.report()["models"]["dense"]
    assert after["samples"] == 2
    assert after["vram_bytes"]["last"] == 20 * 1024 * MiB + 64 * KiB


def test_main_samples_the_window_off_the_loop_at_the_cadence():
    """main.py's monitor loop: one sampler, handed to the router as
    ``router.footprint_sampler`` (the handle P3-6 serves it through; the old
    ``api.footprint_sampler`` global is gone), and ``sample()`` only ever as the
    call ``asyncio.to_thread`` runs, so the /proc and /sys reads never sit on
    the event loop that forwards every GPU"""
    import ast

    tree = ast.parse((Path(__file__).resolve().parents[2] / "src" / "main.py").read_text())
    built = [n for n in ast.walk(tree)
             if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
             and n.func.attr == "FootprintSampler"]
    assert len(built) == 1, "main.py must own exactly one sampler"
    def assigned_to(owner: str) -> list:
        return [n for n in ast.walk(tree) if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Attribute) and t.attr == "footprint_sampler"
                        and isinstance(t.value, ast.Name) and t.value.id == owner
                        for t in n.targets)]

    assert len(assigned_to("router")) == 1, "the sampler is handed over as router.footprint_sampler"
    assert not assigned_to("api"), "api.footprint_sampler is dead (P3-6 review 2): nothing reads it"
    threaded = [n for n in ast.walk(tree)
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                and n.func.attr == "to_thread" and n.args
                and isinstance(n.args[0], ast.Attribute) and n.args[0].attr == "sample"]
    on_loop = [n for n in ast.walk(tree)
               if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
               and n.func.attr == "sample" and isinstance(n.func.value, ast.Name)
               and n.func.value.id == "footprint"]
    assert len(threaded) == 1, "sample() runs through asyncio.to_thread"
    assert not on_loop, "sample() is never called on the event loop"
    gated = [n for n in ast.walk(tree) if isinstance(n, ast.Attribute) and n.attr == "INTERVAL_S"]
    assert gated, "the cadence is the sampler's INTERVAL_S, not a literal"


def test_on_sample_gets_each_model_point_once_with_its_bytes(make, clock):
    """P3-6's ``on_sample`` hook: one call per model point, with exactly the
    point's keys and the values the report shows as that model's last"""
    calls = []
    s = make(on_sample=lambda model, point: calls.append((model, point)))
    s.sample(snapshot(BOTH))
    report = s.report()
    assert {model for model, _ in calls} == {"dense", "moe"}
    assert len(calls) == 2
    for model, point in calls:
        m = report["models"][model]
        # P3-6 review 1: the point carries its replica count
        assert set(point) == {"t", "vram_bytes", "anon_bytes", "mapped_bytes", "replicas"}
        assert point["replicas"] == 1
        assert point["t"] == clock.now
        assert point["vram_bytes"] == m["vram_bytes"]["last"]
        assert point["anon_bytes"] == m["anon_bytes"]["last"]
        assert point["mapped_bytes"] == m["mapped_bytes"]["last"]


def test_on_sample_never_fires_for_a_loading_replica(make):
    """A model whose only replica is still loading gets no point, so no hook"""
    calls = []
    s = make(on_sample=lambda model, point: calls.append(model))
    s.sample(snapshot({8080: replica("dense", 200, ready=False)}))
    assert calls == []


def test_a_hook_that_raises_keeps_the_points_and_the_other_hooks(make):
    """A hook that raises for one model: the sample's points stay and the other
    model's hook still runs"""
    calls = []

    def hook(model, point):
        if model == "dense":
            raise RuntimeError("boom")
        calls.append(model)

    s = make(on_sample=hook)
    s.sample(snapshot(BOTH))
    report = s.report()
    assert report["models"]["dense"]["samples"] == 1
    assert report["models"]["moe"]["samples"] == 1
    assert calls == ["moe"]


def test_forget_drops_the_named_models_windows_only(make, clock):
    """``forget`` drops the named models' windows; unattributed and device are
    untouched, and the next sample starts the window again at one point"""
    s = make()
    s.sample(snapshot(BOTH))
    unattributed = s.report()["unattributed"]
    device = s.report()["device"]
    s.forget(["dense"])
    report = s.report()
    assert "dense" not in report["models"]
    assert "moe" in report["models"]
    assert report["unattributed"] == unattributed
    assert report["device"] == device
    clock.advance(5)
    s.sample(snapshot(BOTH))
    assert s.report()["models"]["dense"]["samples"] == 1


def test_a_sample_stamped_at_the_cutoff_gets_no_point_or_hook(make, clock):
    """P3-6 review 1: a sample read before the swap reaches the hook after it.
    A model whose stamp is at or before ``forget``'s cutoff gets no point and
    no hook call; the other model's point and hook happen"""
    calls = []
    s = make(on_sample=lambda model, point: calls.append((model, point)))
    s.sample(snapshot(BOTH))
    s.forget(["dense"])
    s.sample(snapshot(BOTH))  # the clock did not move: the stamp is the cutoff
    report = s.report()
    assert "dense" not in report["models"]
    assert report["models"]["moe"]["samples"] == 2
    models = [model for model, _ in calls]
    assert models.count("dense") == 1
    assert models.count("moe") == 2
    assert calls[-1][0] == "moe"
    assert calls[-1][1]["t"] == clock.now


def test_a_forget_between_the_points_and_the_hook_keeps_the_stale_point_out(make):
    """P3-6 review 2: the cutoff is checked when the point is appended, under
    the lock, but the hooks run after the lock is released, one model at a
    time. A ``forget`` landing in between (the reload's swap, on the event
    loop, while this thread runs an earlier model's hook: an estimate on a
    GGUF cache miss) has already dropped the window and the correction, and
    the stale point then reaches the hook anyway, seeding the new config's
    correction with the old shape's bytes. The docstring's promise is that a
    sample read before the forget but delivered after it gives no point."""
    calls = []

    def hook(model, point):
        calls.append(model)
        if len(calls) == 1:
            # the swap lands while the first model's hook runs
            s.forget([m for m in ("dense", "moe") if m != model])

    s = make(on_sample=hook)
    s.sample(snapshot(BOTH))
    first = calls[0]
    other = "moe" if first == "dense" else "dense"
    assert other not in s.report()["models"], "forget dropped the window"
    assert calls == [first], (
        f"{other}'s point was read before the forget and reached the hook after it: {calls}")


def test_the_routers_sampler_attribute_declares_a_type_that_resolves():
    """``LLMRouter.footprint_sampler`` is the handle P3-6 serves the window
    through (it replaced P3-2's ``api.footprint_sampler``), and its declared
    type must resolve. An annotation is not decorative: a string forward
    reference inside a ``| None`` union raises ``TypeError: unsupported
    operand type(s) for |: 'str' and 'NoneType'`` the first time anything
    evaluates it (``typing.get_type_hints``, ``inspect``, pydantic), and under a
    Python that evaluates annotations eagerly the same line fails as it runs.
    An attribute annotated in ``__init__`` is never stored, so the test
    evaluates the annotation's expression in router.py's namespace itself."""
    import ast
    import typing

    import router
    from footprint.sampler import FootprintSampler

    source = (Path(__file__).resolve().parents[2] / "src" / "router.py").read_text()
    found = [n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.AnnAssign)
             and isinstance(n.target, ast.Attribute) and n.target.attr == "footprint_sampler"
             and isinstance(n.target.value, ast.Name) and n.target.value.id == "self"]
    assert len(found) == 1, "LLMRouter.__init__ declares self.footprint_sampler once, with its type"
    expr = compile(ast.Expression(found[0].annotation), "router.py", "eval")
    try:
        declared = eval(expr, vars(router))
    except TypeError as exc:
        pytest.fail(f"router.footprint_sampler's annotation does not evaluate: {exc}")
    assert FootprintSampler in typing.get_args(declared), (
        f"router.footprint_sampler is declared {declared!r}: the sampler's type is named as a "
        "string, which no resolver can look up in router's namespace"
    )
