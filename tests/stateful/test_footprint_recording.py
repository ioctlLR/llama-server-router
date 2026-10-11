"""
The footprint sampler as a recorder: every number it reports is a fact about
the world, in every order of spawns, respawns, pid reuse, crashes, window
pruning and clock moves.

Hypothesis drives ``footprint.sampler.FootprintSampler`` over a
``core.fakeproc`` world (a fake /proc, cards under a fake /sys/class/drm, a
fake clock), sampling once after every step, and checks after every step the
rules a footprint window has to keep:

- **the ledger closes**: for every card, ``sysfs used == Σ trees' vram + the
  window's unattributed``, where Σ covers ready replicas, a replica that is
  still loading, and the idle supervisor, per pdev — over the whole window
  (last, p95, max), and only for the cards the latest sysfs read answered: a
  card that went dark is in the report nowhere;
- **a rate is one process's delta**: every fault-rate point is the counter
  delta per second of *the same process* between two samples, summed over the
  processes the tree contained in both — a process is ``(pid, starttime)``, so
  a pid number the kernel handed to a new process (starttime changed) *and a
  process that joined the tree since the last sample* (a worker respawned under
  a live supervisor, Strata's engine spawning) have nothing to differ against,
  and no rate is ever negative;
- **a point is this sample's sum**: every ``last`` is what the world looked
  like at that sample, ``samples`` counts the samples with a non-empty tree,
  ``p95`` is the documented nearest rank and ``max`` the window maximum; the
  row's ``engine`` and ``replicas`` are the *latest sample's* view (one time
  base for both), so a model reloaded on another engine reports the engine it
  runs on now, not the engine of its newest byte point;
- **the window is the window**: nothing older than ``WINDOW_S`` is reported,
  whatever the injected clock does between two samples (the clock steps past the
  window *and* backwards, as a wall clock's correction does — a sample stamped
  behind an older one still has to leave when it ages out), a model with no
  points left in the window is gone, and the idle supervisor is never a model
  (not even a model named ``idle``);
- **``report()`` is plain data**: JSON-serializable, and reading it leaves the
  windows alone.

Fault rates are per second between two samples of the same tree: a tree is a
set of processes, each named by its ``(pid, starttime)``, so a pid number the
kernel handed to a new process, and a process that joined the tree between the
two samples, have nothing to differ against and add no rate point (a respawned
replica's and a joining worker's lifetime counters never read as a burst, and
the next sample rates them from their own counters), and a process whose
counters went down (it exited) contributes 0, never a negative rate. A model's
rate point is the sum over the processes present in both samples; with none, no
point.

The report's per-card rows are the cards the latest sysfs read answered: a
card whose ``mem_info_vram_used`` answers nothing (a wedged amdgpu), and a card
whose ``mem_info_vram_used`` does not exist at all (a GPU whose driver does not
expose amdgpu's attribute, a card being taken from the box), is in ``device``
nowhere and closes no ledger, so no number read before it stopped answering is
served as its latest; a client on a device with no card under the root is
reported nowhere and closes no ledger either. A crashed idle supervisor listed
by ``inspect()`` with a pid and ``alive=False`` is owed no sample and no
subtraction: its number may be someone else's tree.

The explicit tests at the bottom pin the sequences the machine found.
"""

from __future__ import annotations

import json
import math
import shutil
import tempfile
import threading
from pathlib import Path
from typing import Any

import pytest
from hypothesis import HealthCheck, settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, rule

from core.fakeproc import GPU, IGPU, NO_CARD, KiB, MiB, FakeWorld
from footprint import sampler

pytestmark = pytest.mark.stateful

PORTS = [8080, 8081, 8082]
ROOTS = [200, 300, 400]        # root pids the world hands out (the worker is root + 1)
KIDS = [250, 350, 450]         # extra children forked under a root
# pids a tree's *child* wore: the kernel hands a dead child's number to the next
# process, so it can come back as another tree's root (or the supervisor's)
RECYCLED = [201, 301, 401, 501]
IDLE_PID = 500
MODELS = ["dense", "moe", "idle"]   # "idle": a model wearing the supervisor's name
PDEVS = [GPU, IGPU, NO_CARD]   # NO_CARD: a client on a device sysfs has no card for
ENGINES = ["llama.cpp", "strata"]
# 7201, so a point never lands exactly on the window horizon (the sampler prunes
# points strictly older than WINDOW_S, and no test may depend on that edge).
GAPS = [0, 1, 5, 60, 7201]
# the window's clock is time.time (GPUMonitor keeps its window on it too), a wall
# clock an NTP step moves backwards: no point may be lost, no rate invented
STEPS = [0, 1, 5, 60, 7201, -1, -3600]
# The lifetime minor faults a tree carries after its load, as the P3-0 captures
# measured them (tests/fixtures/proc: llama-vulkan's worker 420384,
# llama-rocm's 5743426, strata's 10497573; a supervisor 11298-52977).
FAULTS = st.sampled_from([200, 420_384, 5_743_426, 10_497_573])
# A spawned tree is two pids (supervisor + worker); `world.faults` bumps both,
# so 5000 minflt each over 5 s is 2000/s for the tree.
TREE_RATE = 2 * 5_000 / 5

SETTINGS = settings(max_examples=40, stateful_step_count=25, deadline=None, derandomize=True,
                    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture])


class FakeClock:
    def __init__(self, now: float) -> None:
        self.now = now


def nearest_rank(values: list) -> Any:
    """The documented p95: the ``ceil(0.95 * n)``-th smallest value (exact
    integer rank, so no float artifact can move it a step)"""
    rank = -(-95 * len(values) // 100)
    return sorted(values)[rank - 1]


class FootprintRecorder(RuleBasedStateMachine):
    """The sampler, sampled once after every mutation of a world it must describe"""

    def __init__(self) -> None:
        super().__init__()
        self.dir = Path(tempfile.mkdtemp(prefix="footprint-"))
        self.world = FakeWorld(self.dir / "proc", self.dir / "drm")
        self.clock = FakeClock(1_000_000.0)
        self.sampler = sampler.FootprintSampler(proc_root=self.dir / "proc",
                                                sysfs_root=self.dir / "drm",
                                                clock=lambda: self.clock.now)
        # The processes the sampler may legitimately differ against:
        # (pid, starttime) -> (t, minflt, majflt), a record living as long as the
        # window.
        self.prev: dict[tuple[int, int], tuple] = {}
        self.points: dict[str, list[dict]] = {}
        # The engine the latest sample named for each model: ``engine`` and
        # ``replicas`` are the latest sample's view of a model (a live one), not
        # the newest byte point's, so a model reloaded on another engine reports
        # the engine it runs on now even while its newest point is the old
        # engine's sample.
        self.latest_engine: dict[str, str | None] = {}
        self.rates: dict[str, list[dict]] = {}
        self.ledger: dict[str, list[dict]] = {}   # pdev -> the ledgers that closed
        self.idle_points: list[dict] = []
        self.latest: Any = None              # what the newest sample had to produce
        self.took = 0                        # samples taken: invariants start with none

    def teardown(self) -> None:
        shutil.rmtree(self.dir, ignore_errors=True)

    # ------------------------------------------------------------------
    # one step: mutate the world, sample once
    # ------------------------------------------------------------------

    def step(self) -> None:
        self.took += 1
        snap = self.world.snapshot()
        now = self.clock.now
        expect = self.world.expect(snap, self.prev, now)
        self.sampler.sample(snap)
        self.prev = {key: rec for key, rec in self.world.records(snap, self.prev, now).items()
                     if rec[0] >= now - sampler.WINDOW_S}
        self.latest = expect
        readable = self.world.readable_cards()
        for pdev in self.world.cards:
            if pdev in readable:                          # a dark card's ledger cannot close
                self.ledger.setdefault(pdev, []).append(
                    {"t": now, "value": self.world.used()[pdev] - self.world.attributed()[pdev]})
        for model, point in expect.points.items():
            self.latest_engine[model] = point["engine"]
            self.points.setdefault(model, []).append(
                {"t": now, "vram_bytes": point["vram_bytes"], "anon_bytes": point["anon_bytes"],
                 "mapped_bytes": point["mapped_bytes"], "engine": point["engine"]})
            if point["rated"]:
                self.rates.setdefault(model, []).append(
                    {"t": now, "minflt_per_s": point["minflt_per_s"],
                     "majflt_per_s": point["majflt_per_s"]})
        if expect.idle is not None:
            self.idle_points.append({"t": now, **expect.idle})

    # ------------------------------------------------------------------
    # the rules driving the world
    # ------------------------------------------------------------------

    @rule(port=st.sampled_from(PORTS), pid=st.sampled_from(ROOTS + RECYCLED + [IDLE_PID]),
          model=st.sampled_from(MODELS), engine=st.sampled_from(ENGINES),
          ready=st.booleans(), worker=st.booleans(),
          vram=st.sampled_from([0, 1 * MiB, 4 * MiB, 31 * MiB]),
          pdev=st.sampled_from(PDEVS), faults=FAULTS)
    def spawn(self, port: int, pid: int, model: str, engine: str, ready: bool, worker: bool,
              vram: int, pdev: str, faults: int) -> None:
        """A replica spawns — onto a free port, and onto a *pid number* the
        kernel may have recycled from a replica, a replica's worker, or the idle
        supervisor that already died (a process of its own, with a lifetime of
        faults of its own), with the worker under it or alone, its VRAM on a
        card the box's sysfs does not report"""
        self.world.spawn(model, port, pid, engine=engine, ready=ready, worker=worker,
                         vram=vram, pdev=pdev, minflt=faults, majflt=faults // 1000)
        self.step()

    @rule(port=st.sampled_from(PORTS))
    def settle(self, port: int) -> None:
        """A loading replica finishes: it enters its model's window"""
        self.world.settle(port)
        self.step()

    @rule(port=st.sampled_from(PORTS))
    def crash(self, port: int) -> None:
        """Its process dies: inspect() says alive=False, its VRAM is freed and
        its pid number goes back to the kernel"""
        self.world.crash(port)
        self.step()

    @rule(model=st.sampled_from(MODELS), engine=st.sampled_from(ENGINES),
          faults=FAULTS, seconds=st.sampled_from(GAPS))
    def dies_then_its_pid_is_recycled(self, model: str, engine: str, faults: int,
                                      seconds: int) -> None:
        """The realistic road to a recycled pid number, sampled at every step: a
        replica's process dies (``inspect()`` marks it alive=False, its VRAM is
        released), the router reaps it (it leaves ``inspect()`` and /proc, so the
        kernel owns the number again), and after a while the next replica that
        spawns is handed that number — a process of its own, with a lifetime of
        faults of its own."""
        live = [port for port, rep in self.world.replicas.items() if rep.alive]
        if not live:
            return
        port = min(live)
        pid = self.world.replicas[port].pid
        self.world.crash(port)
        self.step()
        self.world.unload(port)                                 # reaped: the number is free
        self.step()
        self.clock.now += seconds                               # the number comes back later
        self.step()
        self.world.spawn(model, port, pid, engine=engine, ready=True,
                         minflt=faults, majflt=faults // 1000)
        self.step()

    @rule(port=st.sampled_from(PORTS), pid=st.sampled_from(KIDS),
          seconds=st.sampled_from([1, 5, 60]), faults=FAULTS)
    def a_child_joins_between_two_samples(self, port: int, pid: int, seconds: int,
                                          faults: int) -> None:
        """The cadence's own shape: the 5 s tick moves the clock on, and *between
        two samples* a child spawns under the supervisor (llama.cpp's supervisor
        respawning its worker, Strata's serve wrapper spawning its engine). The
        sample after the join sees the tree's counters jump by that process's
        lifetime counters, which the sample it is differed against never saw."""
        live = [p for p, rep in self.world.replicas.items() if rep.alive and rep.ready]
        if not live:
            return
        self.world.fork_child(min(live), pid)      # the child exists before the next sample
        self.clock.now += seconds
        self.step()

    @rule(port=st.sampled_from(PORTS), seconds=st.sampled_from([1, 5, 60]))
    def worker_respawns_with_its_own_pid_between_two_samples(self, port: int,
                                                             seconds: int) -> None:
        """Two world moves inside one sample gap, the shape llama.cpp's supervisor
        gives: the worker dies, and the respawned worker is handed *its own*
        recycled pid number. The sample before saw (pid, st_old); the next sees
        (pid, st_new) — a process with a lifetime of counters no sample of this
        world has ever seen — and one sample covers both moves, so the tree's
        sum jumping is not a delta of anything."""
        live = [p for p, rep in self.world.replicas.items() if rep.alive and rep.ready]
        if not live:
            return
        port = min(live)
        rep = self.world.replicas[port]
        if rep.pid + 1 not in self.world.procs:
            return                                   # no worker to recycle
        self.world.worker_exits(port)
        self.clock.now += seconds
        self.world.fork_child(port, rep.pid + 1)     # the respawn takes the dead worker's number
        self.step()

    @rule(port=st.sampled_from(PORTS), pdev=st.sampled_from(PDEVS))
    def vram_moves_between_cards(self, port: int, pdev: str) -> None:
        """The tree's VRAM lands on another card (a multi-GPU model gaining a
        second GPU, a ctx resize re-allocating). The ledger is per pdev and each
        card's window is its own: the card that lost the bytes and the card that
        gained them each report their own window — and a device with no card
        under the root closes no ledger at all."""
        self.world.move_client(port, pdev)
        self.step()

    @rule(port=st.sampled_from(PORTS))
    def unload(self, port: int) -> None:
        """It is unloaded: gone from inspect() and from /proc"""
        self.world.unload(port)
        self.step()

    @rule(port=st.sampled_from(PORTS), dmin=st.integers(0, 200_000), dmaj=st.integers(0, 9_000))
    def faults(self, port: int, dmin: int, dmaj: int) -> None:
        """The tree generates faults: a load reading weights, a generation"""
        self.world.faults(port, dmin, dmaj)
        self.step()

    @rule(port=st.sampled_from(PORTS), vram=st.sampled_from([0, 2 * MiB, 8 * MiB, 30 * MiB]))
    def grows(self, port: int, vram: int) -> None:
        """The tree's VRAM changes under a resident replica"""
        self.world.set_client(port, vram)
        self.step()

    @rule(port=st.sampled_from(PORTS))
    def worker_exits(self, port: int) -> None:
        """The VRAM-holding child under the supervisor dies: the tree shrinks
        and its lifetime counters leave the tree's sum"""
        self.world.worker_exits(port)
        self.step()

    @rule(port=st.sampled_from(PORTS), pid=st.sampled_from(KIDS))
    def fork_child(self, port: int, pid: int) -> None:
        """A child with a lifetime of faults of its own joins the tree"""
        self.world.fork_child(port, pid)
        self.step()

    @rule(pid=st.sampled_from(ROOTS + RECYCLED + [IDLE_PID]), vram=st.sampled_from([0, 100 * KiB, 96 * MiB]))
    def idle_up(self, pid: int, vram: int) -> None:
        """The idle metadata supervisor runs — on its reserved number, or on one
        the kernel took back from a replica, a worker, or the supervisor itself
        that died: the control, not a model"""
        self.world.spawn("__idle__", 29999, pid, ready=True, vram=vram, idle=True)
        self.step()

    @rule()
    def idle_crashes(self) -> None:
        """The supervisor's process dies: ``inspect()`` still lists it with its
        pid (``alive=False``, it is reaped lazily) and its number goes back to
        the kernel. Its tree is owed no sample and no subtraction."""
        self.world.idle_crash()
        self.step()

    @rule()
    def idle_down(self) -> None:
        self.world.idle_down()
        self.step()

    @rule(seconds=st.sampled_from(STEPS))
    def advance(self, seconds: int) -> None:
        """The cadence moves on, up to a step past the 2-hour window — and back,
        as a wall clock's clock step does"""
        self.clock.now += seconds
        self.step()

    @rule(pdev=st.sampled_from([GPU, IGPU]), used=st.integers(0, 8 * MiB))
    def foreign(self, pdev: str, used: int) -> None:
        """Something the router was never told about takes VRAM on a card"""
        self.world.set_foreign(pdev, used)
        self.step()

    @rule(pdev=st.sampled_from([GPU, IGPU]), visible=st.booleans())
    def card_loses_its_vram_file(self, pdev: str, visible: bool) -> None:
        """The card's ``mem_info_vram_used`` stops existing (a GPU whose driver
        does not expose amdgpu's attribute; a card being taken from the box). Its
        ``device/uevent`` is still there, so the entry is a card and the read
        answers nothing for it. The VRAM it holds is real: the world's truth
        moves, the read gives nothing."""
        self.world.set_card_visible(pdev, visible)
        self.step()

    @rule(pdev=st.sampled_from([GPU, IGPU]), readable=st.booleans())
    def card_goes_dark(self, pdev: str, readable: bool) -> None:
        """The card stops answering ``mem_info_vram_used`` (a wedged amdgpu
        answers it with a header line), and starts answering again. The VRAM is
        really there — the world's truth moves behind a read that fails."""
        self.world.set_card_readable(pdev, readable)
        self.step()

    # ------------------------------------------------------------------
    # the rules the window must keep, checked after every step
    # ------------------------------------------------------------------

    @invariant()
    def ledger_closes_per_pdev(self) -> None:
        """sysfs used == Σ trees' vram + unattributed, on every card, for the
        whole window — and the report's per-card rows are exactly the cards the
        latest sysfs read answered: a card the read did not answer is in
        ``device`` nowhere and closes no ledger, so no stale number of it is
        passed off as the latest read"""
        if not self.took:
            return
        report = self.sampler.report()
        horizon = self.clock.now - sampler.WINDOW_S
        used, attributed = self.world.used(), self.world.attributed()
        readable = self.world.readable_cards()
        assert set(report["device"]) == readable, (
            f"device is the latest sysfs read: the read answers {sorted(readable)}, "
            f"the report presents {sorted(report['device'])}"
        )
        for pdev in (set(self.world.cards) | set(used) | set(attributed)
                     | set(report["unattributed"])):
            self.ledger[pdev] = [p for p in self.ledger.get(pdev, []) if p["t"] >= horizon]
            values = [p["value"] for p in self.ledger[pdev]]
            row = report["unattributed"].get(pdev)
            if not values:
                assert row is None, f"card {pdev}: no sample closed its ledger, the window reports {row}"
                continue
            assert row is not None, f"card {pdev}: {len(values)} closed ledgers and no window"
            assert row["last"] == values[-1], (
                f"card {pdev}: the last ledger that closed is used {used.get(pdev, 0)} - the trees "
                f"{attributed[pdev]} = {values[-1]}, the window reports last={row['last']}"
            )
            assert row["max"] == max(values), f"card {pdev}.max {row['max']} != {max(values)}"
            assert row["p95"] == nearest_rank(values), (
                f"card {pdev}.p95 {row['p95']} != the nearest rank {nearest_rank(values)}"
            )
            assert row["last"] >= 0, f"card {pdev}: the trees take {attributed[pdev]} of {used.get(pdev, 0)}"
            if pdev in readable:
                assert report["device"][pdev] == {"used_bytes": used[pdev],
                                                  "total_bytes": self.world.cards[pdev]}, (
                    f"card {pdev}: the card says {used.get(pdev, 0)} of {self.world.cards[pdev]}, "
                    f"device reports {report['device'][pdev]}"
                )

    @invariant()
    def rates_are_one_process_deltas(self) -> None:
        """Every rate point is the counter delta of the same *process* between two
        samples, summed over the processes the tree had in both: never negative,
        and never a new process's lifetime counters read as a burst — neither a
        pid the kernel handed to a new process, nor a child that joined the tree
        between the two samples, has a previous sample to differ against"""
        if not self.took:
            return
        report = self.sampler.report()
        horizon = self.clock.now - sampler.WINDOW_S
        for model in set(self.rates) | set(report["models"]):
            self.rates[model] = [r for r in self.rates.get(model, []) if r["t"] >= horizon]
            row = report["models"].get(model)
            if row is None:
                assert not self.rates[model], f"{model} has no window but reports rates"
                continue
            for key in ("minflt_per_s", "majflt_per_s"):
                owed = self.rates[model][-1][key] if self.rates[model] else None
                got = row[key]["last"]
                if owed is None:
                    assert got is None, (
                        f"{model}.{key}: no process in this sample had a previous sample, "
                        f"the window reports {got}/s"
                    )
                else:
                    assert got is not None and abs(got - owed) <= 1e-6, (
                        f"{model}.{key}: the last rate is {got}/s, the same processes' delta "
                        f"is {owed}/s"
                    )
                values = [r[key] for r in self.rates[model]]
                if values:
                    assert abs(row[key]["max"] - max(values)) <= 1e-6, (
                        f"{model}.{key}.max {row[key]['max']} != {max(values)}"
                    )
                    assert abs(row[key]["p95"] - nearest_rank(values)) <= 1e-6, (
                        f"{model}.{key}.p95 {row[key]['p95']} != the nearest rank "
                        f"{nearest_rank(values)}"
                    )
                for value in (row[key]["last"], row[key]["p95"], row[key]["max"]):
                    assert value is None or (math.isfinite(value) and value >= 0), (
                        f"{model}.{key}: {value} is not a rate a sample of the tree justifies"
                    )

    @invariant()
    def points_are_the_world_at_that_sample(self) -> None:
        """``last`` is the newest point, ``samples`` counts the samples with a
        non-empty tree, ``p95``/``max`` are the window's, and no point
        outlives the window"""
        if not self.took:
            return
        report = self.sampler.report()
        horizon = self.clock.now - sampler.WINDOW_S
        for model in set(self.points) | set(report["models"]):
            self.points[model] = [p for p in self.points.get(model, []) if p["t"] >= horizon]
            window = self.points[model]
            row = report["models"].get(model)
            if not window:
                self.latest_engine.pop(model, None)
                assert row is None, f"{model}: its window is empty, the report still lists {row}"
                continue
            assert row is not None, f"{model} has {len(window)} points and is not in the report"
            assert row["samples"] == len(window), f"{model}: samples={row['samples']}, window={len(window)}"
            newest = window[-1]
            for key in ("vram_bytes", "anon_bytes", "mapped_bytes"):
                values = [p[key] for p in window]
                assert row[key]["last"] == newest[key], f"{model}.{key}: {row[key]['last']} != {newest[key]}"
                assert row[key]["max"] == max(values), f"{model}.{key}.max {row[key]['max']} != {max(values)}"
                assert row[key]["p95"] == nearest_rank(values), (
                    f"{model}.{key}.p95 {row[key]['p95']} != the nearest rank {nearest_rank(values)}"
                )
                assert row[key]["max"] >= 0 and row[key]["last"] >= 0
            assert row["replicas"] == self.latest.ready.get(model, 0), (
                f"{model}: replicas={row['replicas']}, the latest sample had "
                f"{self.latest.ready.get(model, 0)} alive and ready replicas"
            )
            assert row["engine"] == self.latest_engine[model], (
                f"{model}: engine {row['engine']} != {self.latest_engine[model]}, the engine "
                "the latest sample named (the base `replicas` is reported on)"
            )

    @invariant()
    def the_idle_supervisor_is_a_control_not_a_model(self) -> None:
        """Sampled apart, never summed into a model, and never confused with a
        model that happens to be named idle"""
        if not self.took:
            return
        report = self.sampler.report()
        horizon = self.clock.now - sampler.WINDOW_S
        self.idle_points = [p for p in self.idle_points if p["t"] >= horizon]
        idle = report["idle"]
        assert all(rep.model != "__idle__" for rep in self.world.replicas.values())
        assert "__idle__" not in report["models"], "the idle supervisor was counted as a model"
        if not self.idle_points:
            assert idle is None, f"no idle supervisor is running, the control reports {idle}"
            return
        assert idle is not None, "the idle supervisor is running and the control is None"
        assert idle["samples"] == len(self.idle_points)
        newest = self.idle_points[-1]
        for key in ("vram_bytes", "anon_bytes", "mapped_bytes"):
            values = [p[key] for p in self.idle_points]
            assert idle[key]["last"] == newest[key], f"idle.{key}: {idle[key]['last']} != {newest[key]}"
            assert idle[key]["max"] == max(values), f"idle.{key}.max {idle[key]['max']} != {max(values)}"
            assert idle[key]["p95"] == nearest_rank(values), (
                f"idle.{key}.p95 {idle[key]['p95']} != the nearest rank {nearest_rank(values)}"
            )

    @invariant()
    def report_is_plain_data_and_reading_it_changes_nothing(self) -> None:
        """P3-6 serves this dict; reading it runs on the event loop beside a
        sample, so it is JSON data and a snapshot"""
        if not self.took:
            return
        first = self.sampler.report()
        json.dumps(first)
        assert first["window_s"] == 7200
        assert set(first) == {"window_s", "models", "idle", "unattributed", "device"}
        again = self.sampler.report()
        assert again == first, "report() consumed part of a window"


TestFootprintRecorder = FootprintRecorder.TestCase
TestFootprintRecorder.settings = SETTINGS


# ---------------------------------------------------------------------------
# the sequences the machine found, pinned
# ---------------------------------------------------------------------------


@pytest.fixture
def sampler_over(tmp_path: Path):
    """(sampler, clock, world) on a fake /proc, fake cards and fake time"""
    clock = FakeClock(1_000_000.0)
    world = FakeWorld(tmp_path / "proc", tmp_path / "drm")
    s = sampler.FootprintSampler(proc_root=tmp_path / "proc", sysfs_root=tmp_path / "drm",
                                 clock=lambda: clock.now)
    return s, clock, world


def sample(s, clock, world) -> dict:
    """One scheduler tick: a snapshot of the world, one sample, the report"""
    world.refresh_sysfs()
    s.sample(world.snapshot())
    return s.report()


def test_a_reused_pid_number_is_not_the_tree_it_replaced(sampler_over) -> None:
    """A replica dies and the kernel hands its pid number to the next process.
    That process has its own lifetime counters, so its model is owed no rate:
    the counters of a process that never existed between the two samples are
    not a fault burst."""
    s, clock, world = sampler_over
    world.spawn("dense", 8080, 200, minflt=1_000, majflt=10)
    sample(s, clock, world)
    clock.now += 5
    world.crash(8080)                                                    # pid 200 is free again
    sample(s, clock, world)
    clock.now += 5
    world.spawn("moe", 8081, 200, minflt=9_000_000, majflt=50_000)        # the recycled number
    moe = sample(s, clock, world)["models"]["moe"]
    assert moe["samples"] == 1
    assert moe["minflt_per_s"]["last"] is None, (
        f"a replica sampled for the first time reports {moe['minflt_per_s']['last']} minflt/s: "
        "its pid number was recycled, so nothing preceded it"
    )
    assert moe["majflt_per_s"]["last"] is None


def test_a_reused_pid_number_does_not_rate_the_model_it_returns_to(sampler_over) -> None:
    """The same number, the same model: the process behind it is a new one, so
    the respawn is a first sighting and adds no rate point — the window keeps
    the real rate as its last and its max — and the sample after it rates the
    new process from its *own* counters, not from the record of whoever wore
    the number before"""
    s, clock, world = sampler_over
    world.spawn("dense", 8080, 200, minflt=1_000, majflt=10)
    sample(s, clock, world)
    clock.now += 5
    world.faults(8080, 5_000, 50)
    sample(s, clock, world)
    real = s.report()["models"]["dense"]["minflt_per_s"]["last"]
    assert real == pytest.approx(TREE_RATE)   # both pids of the tree faulted
    clock.now += 5
    world.crash(8080)                                                    # no tree this sample
    sample(s, clock, world)
    assert s.report()["models"]["dense"]["samples"] == 2
    clock.now += 5
    world.spawn("dense", 8080, 200, minflt=7_000_000, majflt=40_000)      # the recycled number
    dense = sample(s, clock, world)["models"]["dense"]
    assert dense["samples"] == 3
    assert dense["minflt_per_s"]["last"] == pytest.approx(real), (
        f"the respawn added a rate point: last={dense['minflt_per_s']['last']} is not the real "
        f"{real}/s, so the new process's lifetime counters were read as a delta"
    )
    assert dense["minflt_per_s"]["max"] == pytest.approx(real), (
        f"the respawn's lifetime counters read as {dense['minflt_per_s']['max']} minflt/s: a rate "
        "needs two samples of one process, and this process had one"
    )
    clock.now += 5
    world.faults(8080, 5_000, 50)
    dense = sample(s, clock, world)["models"]["dense"]
    assert dense["minflt_per_s"]["last"] == pytest.approx(TREE_RATE), (
        f"the sample after the respawn rates the new process at "
        f"{dense['minflt_per_s']['last']}/s, not the {TREE_RATE}/s its own counters moved: the "
        "baseline it was differed against is not this process's"
    )


def test_a_card_that_stops_answering_is_not_reported_from_a_stale_read(sampler_over) -> None:
    """The cards stop answering ``mem_info_vram_used`` — the wedged-amdgpu answer
    the sampler's own resilience test pins — while the VRAM on them keeps
    moving. ``device`` is the latest sysfs read, so a card the read did not
    answer is not in it: the number read before the card went dark is not its
    latest, and no ledger closes over a ``used`` that was never read. When a
    card answers again, its row and its ledger come back with the read."""
    s, clock, world = sampler_over
    world.spawn("dense", 8080, 200, vram=4 * MiB, pdev=GPU, minflt=1_000, majflt=10)
    report = sample(s, clock, world)
    assert report["device"][GPU]["used_bytes"] == world.used()[GPU]
    assert report["unattributed"][GPU]["last"] == world.used()[GPU] - 4 * MiB
    world.set_card_readable(GPU, False)                                  # one card goes dark
    world.set_client(8080, 9 * MiB)                                      # its VRAM moves
    clock.now += 5
    report = sample(s, clock, world)
    assert IGPU in report["device"], "the card that answers is reported"
    assert GPU not in report["device"], (
        f"the report presents {report['device'].get(GPU)} as {GPU}'s latest sysfs read"
    )
    assert report["unattributed"][GPU]["last"] == world.used()[GPU] - 9 * MiB, (
        f"the ledger for the dark card moved to {report['unattributed'][GPU]['last']}: a ledger "
        "closes from a read, and the read is failing"
    )
    assert report["models"]["dense"]["vram_bytes"]["last"] == 9 * MiB, (
        "the dark card's sysfs read tells nothing about the tree: /proc still does"
    )
    world.set_card_readable(IGPU, False)        # the last card that answered goes dark too
    clock.now += 5
    report = sample(s, clock, world)
    assert report["device"] == {}, (
        f"no card answered this read and the report still presents {report['device']}: those "
        "used_bytes are what the sampler read before the cards went dark"
    )
    clock.now += 7201                                                    # their windows empty
    report = sample(s, clock, world)
    assert report["unattributed"] == {}, (
        f"cards that answered nothing for the whole window still report {report['unattributed']}"
    )
    world.set_card_readable(GPU, True)                                   # one answers again
    clock.now += 5
    report = sample(s, clock, world)
    assert report["device"] == {GPU: {"used_bytes": world.used()[GPU],
                                      "total_bytes": world.cards[GPU]}}
    assert report["unattributed"][GPU]["last"] == world.used()[GPU] - 9 * MiB


def test_a_tree_gone_for_the_window_is_seen_for_the_first_time_again(sampler_over) -> None:
    """A tree absent for the whole window differs against nothing when it comes
    back, even under the same pid number"""
    s, clock, world = sampler_over
    world.spawn("dense", 8080, 200, minflt=1_000, majflt=10)
    sample(s, clock, world)
    clock.now += 5
    world.faults(8080, 5_000, 50)
    sample(s, clock, world)
    assert s.report()["models"]["dense"]["minflt_per_s"]["last"] == pytest.approx(TREE_RATE)
    clock.now += 7201
    world.unload(8080)
    sample(s, clock, world)
    clock.now += 5
    world.spawn("dense", 8080, 200, minflt=8_000_000, majflt=60_000)
    dense = sample(s, clock, world)["models"]["dense"]
    assert dense["samples"] == 1
    assert dense["minflt_per_s"]["last"] is None
    assert dense["majflt_per_s"]["last"] is None


def test_a_clock_step_backwards_keeps_no_stale_point(sampler_over) -> None:
    """The machine's shape, pinned: a sample stamped *behind* the one before it (the
    clock stepped back), then the clock climbs past the window. The point between them
    is older than the window and must not be reported beside the two it left: a
    left-to-right prune stops at the first in-window stamp and keeps everything after
    it, so the model's 2-hour window reports a 7201-second-old 30 MiB sample as if it
    were measured now."""
    s, clock, world = sampler_over
    world.spawn("dense", 8080, 200, vram=4 * MiB, pdev=GPU, minflt=1_000, majflt=10)
    sample(s, clock, world)                                            # 4 MiB, stamped T
    world.set_client(8080, 30 * MiB)
    clock.now -= 1                                                     # the clock steps back
    sample(s, clock, world)                                            # 30 MiB, stamped T-1
    world.set_client(8080, 4 * MiB)
    clock.now += 7201                                                  # T+7200: T-1 is out
    dense = sample(s, clock, world)["models"]["dense"]
    assert dense["samples"] == 2, (
        f"the window reports {dense['samples']} points; the one stamped T-1 is 7201 s old, "
        "outside the 2-hour window"
    )
    assert dense["vram_bytes"]["max"] == 4 * MiB, (
        f"the model's 2-hour window has a max of {dense['vram_bytes']['max']}: the stale "
        "30 MiB sample is still in it"
    )
    assert dense["vram_bytes"]["last"] == 4 * MiB


def test_a_process_joining_the_tree_is_rated_from_its_own_counters(sampler_over) -> None:
    """A child spawns under a live supervisor (llama.cpp's supervisor respawning
    its worker, Strata's serve wrapper spawning its engine): the tree's counter
    sum jumps by that process's *lifetime* counters, which is no delta of
    anything the previous sample saw. The recorder's rule is that a rate is the
    delta of one process present in both samples, so the join is owed no rate
    point — the window's last and max stay the real rate, 250,000 lifetime
    minor faults are never read as 50,000/s — and the sample after it rates the
    new process from its own counters."""
    s, clock, world = sampler_over
    world.spawn("dense", 8080, 200, minflt=1_000, majflt=10)
    sample(s, clock, world)
    clock.now += 5
    world.faults(8080, 5_000, 50)
    dense = sample(s, clock, world)["models"]["dense"]
    assert dense["minflt_per_s"]["last"] == pytest.approx(TREE_RATE)   # both pids of the tree
    real_min, real_maj = dense["minflt_per_s"]["last"], dense["majflt_per_s"]["last"]

    clock.now += 5
    world.fork_child(8080, 250)          # a child joins, with 250,000 lifetime minflt
    dense = sample(s, clock, world)["models"]["dense"]
    assert dense["samples"] == 3
    assert dense["minflt_per_s"]["last"] == pytest.approx(0.0), (
        f"the joining child reads as {dense['minflt_per_s']['last']} minflt/s: its lifetime "
        "counters are not a delta of the previous sample, which never saw this process"
    )
    assert dense["minflt_per_s"]["max"] == pytest.approx(real_min), (
        f"the model's window has a max of {dense['minflt_per_s']['max']} minflt/s: a process "
        "that joined the tree contributed its lifetime counters as a burst"
    )
    assert dense["majflt_per_s"]["last"] == pytest.approx(0.0)
    assert dense["majflt_per_s"]["max"] == pytest.approx(real_maj)

    clock.now += 5
    world.faults(8080, 5_000, 50)        # the tree is three pids now
    dense = sample(s, clock, world)["models"]["dense"]
    assert dense["minflt_per_s"]["last"] == pytest.approx(3 * 5_000 / 5), (
        f"the sample after the join rates the tree at {dense['minflt_per_s']['last']} minflt/s, "
        f"not the {3 * 5_000 / 5}/s its own counters moved: the new process has no baseline"
    )


def test_the_machine_sequence_a_child_joining_a_recycled_pid_one_pid_tree(sampler_over) -> None:
    """The sequence the state machine shrunk to, pinned: a replica with no worker
    (its tree is one process), its process dies, the router reaps it, the kernel
    hands its pid number to the next replica, and one second later a child
    spawns under the new supervisor. The join is the only thing that moved, so
    the model's rate is 0/s — not the child's 250,000 lifetime minor faults read
    over the one second between the two samples."""
    s, clock, world = sampler_over
    world.spawn("dense", 8080, 200, ready=False, worker=False, vram=0, minflt=200)
    sample(s, clock, world)                       # still loading: no point
    world.crash(8080)
    sample(s, clock, world)                       # alive=False: its tree is owed nothing
    world.unload(8080)
    sample(s, clock, world)                       # reaped: the kernel owns the number
    world.spawn("dense", 8080, 200, worker=False, minflt=200)
    sample(s, clock, world)                       # the recycled number, a new process
    clock.now += 1
    world.fork_child(8080, 250)                   # a child joins between the samples
    dense = sample(s, clock, world)["models"]["dense"]
    assert dense["minflt_per_s"]["last"] == pytest.approx(0.0), (
        f"the model's rate is {dense['minflt_per_s']['last']}/s: a process that joined the "
        "tree has no previous sample, so its 250,000 lifetime faults over 1 s are no delta"
    )
    assert dense["minflt_per_s"]["max"] == pytest.approx(0.0), (
        f"the window's max rate is {dense['minflt_per_s']['max']}/s, so a joining child's "
        "lifetime counters sit in the 2-hour window P3-6 serves"
    )


def test_a_sample_in_flight_never_shows_the_loop_a_half_sampled_window(sampler_over) -> None:
    """A model's point, the idle control and the per-card ledger are one sample,
    and ``report()`` runs on the event loop while ``sample()`` runs in a worker
    thread. Stopping the sample inside the idle supervisor's VRAM read — after
    the model's tree is read, before the sysfs read — the loop must be served the
    last *whole* sample of every row: a window published read by read would give
    the loop a model measured with its new tree and a control, a ledger and a
    device map from the sample before it, and P3-6 cannot tell that apart.

    The supervisor's DRM fd is a pipe whose writer is released by the test, so
    the sample stops there: no sleeps."""
    s, clock, world = sampler_over
    world.spawn("dense", 8080, 200, vram=4 * MiB, pdev=GPU, minflt=1_000, majflt=10)
    world.spawn("__idle__", 29999, 500, vram=96 * KiB, idle=True)
    whole = sample(s, clock, world)
    assert whole["models"]["dense"]["vram_bytes"]["last"] == 4 * MiB
    assert whole["idle"]["vram_bytes"]["last"] == 96 * KiB
    assert whole["unattributed"][GPU]["last"] == world.used()[GPU] - 4 * MiB - 96 * KiB

    gate = world.gate_fdinfo(501)                    # the supervisor's VRAM read is next
    world.set_client(8080, 9 * MiB)                  # the world moves behind the sample
    world.set_foreign(GPU, world.foreign[GPU] + 8 * MiB)
    clock.now += 5

    inflight = threading.Thread(target=s.sample, args=(world.snapshot(),), daemon=True)
    inflight.start()
    assert gate.reader_arrived.wait(timeout=10), (
        "the sample never reached the idle supervisor's VRAM read"
    )

    mid = s.report()                                 # the event loop, mid-sample
    json.dumps(mid)
    assert mid["models"]["dense"]["samples"] == 1, (
        f"the loop saw {mid['models']['dense']['samples']} samples for a sample that has "
        "not finished"
    )
    assert mid["models"]["dense"]["vram_bytes"]["last"] == 4 * MiB, (
        f"the loop was served a model point of {mid['models']['dense']['vram_bytes']['last']} "
        "bytes from a sample whose control and ledger are still the previous one's"
    )
    assert mid["idle"]["vram_bytes"]["last"] == 96 * KiB, (
        f"the loop was served a control of {mid['idle']['vram_bytes']['last']} bytes from a "
        "sample that has not read the supervisor's tree yet"
    )
    assert mid["idle"]["samples"] == 1
    assert mid["unattributed"][GPU]["last"] == whole["unattributed"][GPU]["last"], (
        f"the loop was served a card ledger of {mid['unattributed'][GPU]['last']} from a "
        "sample whose sysfs read has not happened yet"
    )
    assert mid["device"] == whole["device"]

    gate.let_through.set()
    inflight.join(timeout=10)
    assert not inflight.is_alive(), "the sample never finished"
    after = s.report()
    assert after["models"]["dense"]["samples"] == 2
    assert after["models"]["dense"]["vram_bytes"]["last"] == 9 * MiB
    assert after["idle"]["samples"] == 2
    assert after["idle"]["vram_bytes"]["last"] == 96 * KiB
    assert after["unattributed"][GPU]["last"] == world.used()[GPU] - 9 * MiB - 96 * KiB


def test_a_model_reloaded_on_another_engine_reports_the_engine_it_runs_now(sampler_over) -> None:
    """``engine`` and ``replicas`` are the latest sample's view of a model — one
    time base for both — while the byte points are the window's. The model is
    reloaded on Strata, and the clock step leaves its llama.cpp point the
    window's newest (the Strata point is stamped behind it and ages out first):
    the row reports the engine the model runs on now, and the window's numbers
    stay the surviving llama.cpp point's. A row that pinned its engine to its
    newest byte point would report llama.cpp for a model that no longer runs on
    it, next to replicas=0 for a model that has live replicas."""
    s, clock, world = sampler_over
    world.spawn("moe", 8080, 200, engine="llama.cpp", vram=8 * MiB, pdev=GPU, minflt=200)
    sample(s, clock, world)                       # a point stamped T, on llama.cpp
    clock.now -= 1                                # the clock steps back
    world.crash(8080)
    sample(s, clock, world)
    world.unload(8080)                            # reaped: pid 200 is the kernel's again
    sample(s, clock, world)
    world.spawn("moe", 8080, 200, engine="strata", vram=2 * MiB, pdev=GPU, minflt=200)
    sample(s, clock, world)                       # a point stamped T-1, on strata
    world.crash(8080)
    sample(s, clock, world)                       # no tree: no point
    clock.now += 7201                             # the strata point (T-1) leaves the window

    moe = s.report()["models"]["moe"]
    assert moe["samples"] == 1, (
        f"the window reports {moe['samples']} points: the strata point stamped T-1 is past it"
    )
    assert moe["vram_bytes"]["last"] == 8 * MiB, (
        f"the window's numbers are {moe['vram_bytes']}, not the surviving llama.cpp point's 8 MiB"
    )
    assert moe["engine"] == "strata", (
        f"the row reports engine={moe['engine']} for a model whose latest sample ran it on "
        "strata: the engine is the latest sample's view, like `replicas`, not the newest "
        "byte point's"
    )
    assert moe["replicas"] == 0, "`replicas` is the latest sample's view too"


def test_the_idle_supervisor_stays_apart_from_a_model_named_idle(sampler_over) -> None:
    """The control and a model of the same name stay apart in both directions:
    the supervisor's VRAM is subtracted from unattributed, its numbers are the
    control's and not the model's window, and its faults never rate the model"""
    s, clock, world = sampler_over
    world.spawn("idle", 8080, 200, vram=4 * MiB, minflt=1_000, majflt=10)
    world.spawn("__idle__", 29999, 500, vram=96 * MiB, idle=True, minflt=40, majflt=4)
    report = sample(s, clock, world)
    assert report["models"]["idle"]["vram_bytes"]["last"] == 4 * MiB
    assert report["idle"]["vram_bytes"]["last"] == 96 * MiB
    assert report["unattributed"][GPU]["last"] == world.used()[GPU] - 4 * MiB - 96 * MiB
    clock.now += 5
    world.idle_down()
    world.faults(8080, 5_000, 50)
    report = sample(s, clock, world)
    assert report["models"]["idle"]["vram_bytes"]["last"] == 4 * MiB
    assert report["models"]["idle"]["minflt_per_s"]["last"] == pytest.approx(TREE_RATE)
    assert report["idle"]["samples"] == 1, "the control's window outlives the supervisor"
    assert report["unattributed"][GPU]["last"] == world.used()[GPU] - 4 * MiB
