"""
Per-GPU readers-writer locks whose acquire returns the only thing that can release

A generation holds the shared (reader) side of every GPU its model spans; a
load or unload holds the exclusive (writer) side of every GPU it mutates and
waits for that GPU's in-flight generations to drain. Readers intentionally
starve writers, to maximize prompt-cache hits.

Release goes through the lease that acquire handed back, never through the
lock: a lease releases once and then is dead, so a reader cannot be released
twice (which would let a writer in under a live generation) or never (which
would wedge the GPU in "swapping" forever). Multi-GPU leases acquire in
ascending GPU order, a global order under which overlapping acquisitions cannot
deadlock, and release in descending order.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterable
from enum import Enum


class LeaseMode(Enum):
    SHARED = "shared"
    EXCLUSIVE = "exclusive"


class AsyncRWLock:
    """One GPU's readers-writer lock; acquire_* return the lease that releases."""

    def __init__(self) -> None:
        self._readers = 0
        self._writer = False
        self._lock = asyncio.Lock()
        self._readers_ok = asyncio.Condition(self._lock)
        self._writer_ok = asyncio.Condition(self._lock)

    @property
    def readers(self) -> int:
        """Shared leases currently held."""
        return self._readers

    @property
    def writer_held(self) -> bool:
        """True while an exclusive lease is held."""
        return self._writer

    async def acquire_shared(self) -> Lease:
        """Waits while a writer is active, then takes a reader slot."""
        async with self._lock:
            while self._writer:
                await self._readers_ok.wait()
            self._readers += 1
        return Lease(self, LeaseMode.SHARED)

    async def acquire_exclusive(self) -> Lease:
        """Waits until no writer is active and every reader has released."""
        async with self._lock:
            while self._writer or self._readers > 0:
                await self._writer_ok.wait()
            self._writer = True
        return Lease(self, LeaseMode.EXCLUSIVE)

    async def _release(self, mode: LeaseMode) -> None:
        async with self._lock:
            if mode is LeaseMode.SHARED:
                self._readers -= 1
                if self._readers == 0:
                    self._writer_ok.notify()
            else:
                self._writer = False
                self._readers_ok.notify_all()
                self._writer_ok.notify()


class Lease:
    """
    A held side of one lock. release() once; a released lease is inert.

    Only the lock's acquire methods build these, so holding one proves the
    lock was taken, and the lock cannot be released without one.
    """

    __slots__ = ("_lock", "mode", "_held")

    def __init__(self, lock: AsyncRWLock, mode: LeaseMode) -> None:
        self._lock = lock
        self.mode = mode
        self._held = True

    @property
    def held(self) -> bool:
        return self._held

    async def release(self) -> None:
        """
        Gives the lock back

        Raises:
            RuntimeError: If this lease was already released
        """
        if not self._held:
            raise RuntimeError(f"{self.mode.value} lease released twice")
        self._held = False
        await self._lock._release(self.mode)


class GpuLease:
    """The leases of one operation over a set of GPUs, released together in descending order."""

    __slots__ = ("gpus", "mode", "_leases", "_held")

    def __init__(self, gpus: tuple[int, ...], mode: LeaseMode, leases: list[Lease]) -> None:
        self.gpus = gpus
        self.mode = mode
        self._leases = leases
        self._held = True

    @property
    def held(self) -> bool:
        return self._held

    async def release(self) -> None:
        """
        Releases every GPU, highest first

        Raises:
            RuntimeError: If already released
        """
        if not self._held:
            raise RuntimeError(f"{self.mode.value} lease on gpus {list(self.gpus)} released twice")
        self._held = False
        for lease in reversed(self._leases):
            await lease.release()


class GpuLocks:
    """One AsyncRWLock per GPU, with multi-GPU leases taken in ascending order."""

    def __init__(self, num_gpus: int) -> None:
        self._locks: dict[int, AsyncRWLock] = {g: AsyncRWLock() for g in range(num_gpus)}

    def lock(self, gpu: int) -> AsyncRWLock:
        """The lock for a GPU, created on demand for an id outside the detected range."""
        lock = self._locks.get(gpu)
        if lock is None:
            lock = self._locks[gpu] = AsyncRWLock()
        return lock

    def readers(self, gpu: int) -> int:
        return self.lock(gpu).readers

    def writer_held(self, gpu: int) -> bool:
        return self.lock(gpu).writer_held

    def gpus(self) -> list[int]:
        return sorted(self._locks)

    async def shared(self, gpus: Iterable[int]) -> GpuLease:
        """Takes the reader side of every GPU, ascending; a writer in between waits it out."""
        return await self._acquire(gpus, LeaseMode.SHARED)

    async def exclusive(self, gpus: Iterable[int]) -> GpuLease:
        """Takes the writer side of every GPU, ascending, draining each GPU's readers."""
        return await self._acquire(gpus, LeaseMode.EXCLUSIVE)

    async def _acquire(self, gpus: Iterable[int], mode: LeaseMode) -> GpuLease:
        ordered = tuple(sorted(set(gpus)))
        leases: list[Lease] = []
        try:
            for g in ordered:
                lock = self.lock(g)
                leases.append(await (lock.acquire_shared() if mode is LeaseMode.SHARED else lock.acquire_exclusive()))
        except BaseException:
            # Cancelled mid-acquisition: give back what was taken, highest first.
            for lease in reversed(leases):
                await asyncio.shield(lease.release())
            raise
        return GpuLease(ordered, mode, leases)
