"""
The per-GPU readers-writer lock and its lease tokens

A lease is the only way to release: it releases once, a second release is an
error, and a writer waits for every reader's lease. Multi-GPU leases take GPUs
in ascending order and give back what they took if cancelled part-way.
"""

import asyncio

import pytest

from rwlock import AsyncRWLock, GpuLocks, LeaseMode

pytestmark = pytest.mark.unit


def run(coro):
    return asyncio.run(coro)


def test_shared_leases_coexist_and_release_once() -> None:
    async def scenario() -> None:
        lock = AsyncRWLock()
        a = await lock.acquire_shared()
        b = await lock.acquire_shared()
        assert lock.readers == 2 and not lock.writer_held
        await a.release()
        assert lock.readers == 1
        with pytest.raises(RuntimeError, match="released twice"):
            await a.release()
        assert lock.readers == 1, "a dead lease must not touch the count"
        await b.release()
        assert lock.readers == 0

    run(scenario())


def test_writer_waits_for_every_reader_lease() -> None:
    async def scenario() -> None:
        lock = AsyncRWLock()
        reader = await lock.acquire_shared()
        writer_task = asyncio.ensure_future(lock.acquire_exclusive())
        await asyncio.sleep(0.01)
        assert not writer_task.done() and not lock.writer_held
        await reader.release()
        writer = await asyncio.wait_for(writer_task, 1.0)
        assert lock.writer_held and writer.mode is LeaseMode.EXCLUSIVE
        # A reader arriving under the writer waits until the writer's lease goes.
        late_reader = asyncio.ensure_future(lock.acquire_shared())
        await asyncio.sleep(0.01)
        assert not late_reader.done()
        await writer.release()
        lease = await asyncio.wait_for(late_reader, 1.0)
        assert lock.readers == 1 and not lock.writer_held
        await lease.release()

    run(scenario())


def test_gpu_lease_spans_gpus_and_releases_together() -> None:
    async def scenario() -> None:
        locks = GpuLocks(3)
        lease = await locks.exclusive([2, 0])
        assert lease.gpus == (0, 2)
        assert locks.writer_held(0) and locks.writer_held(2) and not locks.writer_held(1)
        await lease.release()
        assert not any(locks.writer_held(g) for g in range(3))
        with pytest.raises(RuntimeError, match="released twice"):
            await lease.release()
        # On-demand lock for a GPU past the detected count, as the old code allowed.
        extra = await locks.shared([5])
        assert locks.readers(5) == 1
        await extra.release()

    run(scenario())


def test_cancelled_multi_gpu_acquire_leaks_nothing() -> None:
    async def scenario() -> None:
        locks = GpuLocks(2)
        blocker = await locks.exclusive([1]) # GPU 1 is busy, so a [0, 1] reader takes 0 then waits on 1
        reader_task = asyncio.ensure_future(locks.shared([0, 1]))
        await asyncio.sleep(0.01)
        assert locks.readers(0) == 1 and not reader_task.done()
        reader_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await reader_task
        await asyncio.sleep(0)
        assert locks.readers(0) == 0, "the reader taken on GPU 0 must be given back"
        await blocker.release()
        follow_up = await locks.exclusive([0, 1]) # proves nothing is still held anywhere
        await follow_up.release()

    run(scenario())
