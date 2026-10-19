"""The deterministic loop the in-process router tests run on (core.vtime)"""

from __future__ import annotations

import asyncio
import sqlite3
import threading
import time

import aiosqlite
import pytest

from core.vtime import Deadlock, VirtualLoop, inline_aiosqlite


@pytest.fixture
def loop() -> VirtualLoop:
    vloop = VirtualLoop()
    asyncio.set_event_loop(vloop)
    try:
        yield vloop
    finally:
        vloop.close()


def test_sleep_advances_virtual_time_not_real_time(loop: VirtualLoop) -> None:
    started = time.monotonic()
    loop.run_until_complete(asyncio.sleep(3600))
    assert loop.time() == pytest.approx(3600)
    assert time.monotonic() - started < 1


def test_timers_fire_in_order_whatever_the_host_speed(loop: VirtualLoop) -> None:
    order: list[str] = []

    async def nap(name: str, seconds: float) -> None:
        await asyncio.sleep(seconds)
        order.append(name)

    async def main() -> None:
        await asyncio.gather(nap("b", 0.002), nap("a", 0.001), nap("c", 0.003))

    loop.run_until_complete(main())
    assert order == ["a", "b", "c"]


def test_a_timeout_expires_in_virtual_time(loop: VirtualLoop) -> None:
    async def main() -> None:
        async with asyncio.timeout(2.0):
            await asyncio.Event().wait()

    with pytest.raises(TimeoutError):
        loop.run_until_complete(main())
    assert loop.time() == pytest.approx(2.0)


def test_nothing_ready_and_no_timer_is_a_deadlock_with_every_stack(loop: VirtualLoop) -> None:
    async def stuck() -> None:
        await asyncio.Event().wait()

    async def main() -> None:
        asyncio.ensure_future(stuck(), loop=loop).set_name("the-stuck-task")
        await asyncio.Event().wait()

    with pytest.raises(Deadlock, match="the-stuck-task"):
        loop.run_until_complete(main())
    for task in asyncio.all_tasks(loop):
        task.cancel()
    loop.run_until_complete(asyncio.gather(*asyncio.all_tasks(loop), return_exceptions=True))


def test_to_thread_runs_on_the_loop_thread(loop: VirtualLoop) -> None:
    ran_on = loop.run_until_complete(asyncio.to_thread(threading.get_ident))
    assert ran_on == threading.get_ident()


def test_to_thread_carries_the_exception(loop: VirtualLoop) -> None:
    def boom() -> None:
        raise KeyError("x")

    with pytest.raises(KeyError):
        loop.run_until_complete(asyncio.to_thread(boom))


def test_inline_aiosqlite_starts_no_thread_and_restores(loop: VirtualLoop, tmp_path) -> None:
    db_path = str(tmp_path / "t.db")
    threads_before = threading.active_count()
    original = aiosqlite.core.Connection._execute

    async def use() -> list[tuple]:
        async with aiosqlite.connect(db_path) as db:
            await db.execute("CREATE TABLE t (n INTEGER)")
            await db.execute("INSERT INTO t VALUES (?)", (7,))
            await db.commit()
            assert threading.active_count() == threads_before
            async with db.execute("SELECT n FROM t") as cur:
                return [tuple(r) for r in await cur.fetchall()]

    with inline_aiosqlite():
        assert loop.run_until_complete(use()) == [(7,)]
    assert aiosqlite.core.Connection._execute is original
    assert sqlite3.connect(db_path).execute("SELECT n FROM t").fetchall() == [(7,)]
