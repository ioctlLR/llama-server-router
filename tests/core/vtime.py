"""
A deterministic event loop for the in-process router tests

The stateful machines settle after each step by letting the loop run a few
milliseconds, so what a step reaches used to depend on how fast the host ran
(a replay under load saw a replica the first run did not, and Hypothesis calls
that a flaky strategy). Three things made the run depend on real time or other
threads, and each is replaced here:

- VirtualLoop: loop.time() is virtual. When nothing is ready the loop jumps to
  the next timer instead of sleeping in epoll, so `asyncio.sleep(0.015)` runs
  exactly the callbacks due in 15 virtual milliseconds, in timer order, however
  loaded the machine is. Nothing is ready and no timer is pending means nothing
  can ever wake the loop: a deadlock, raised at once with every task's stack
  instead of blocking in epoll for ever.
- InlineExecutor: `asyncio.to_thread` runs its function on the loop, so its
  result lands where the scheduler's next callback would, not whenever a pool
  thread finishes.
- inline_aiosqlite: aiosqlite's worker thread (the history and loads writes)
  runs each statement in the awaiting task, after one yield to the loop.

The router's own code is untouched: these replace the loop and the two thread
hops under it, which no code in the scheduler's path reaches any other way.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import io
import selectors
from collections.abc import Callable, Iterator
from typing import Any

import aiosqlite.core


class Deadlock(RuntimeError):
    """The virtual loop has nothing ready and no timer pending: nothing will ever run again"""


class _VirtualSelector:
    """
    Wraps the loop's selector: polls without waiting, and turns a wait into a jump of virtual time

    The loop's _run_once asks select(timeout) with the time to its next timer (None
    with no timer, 0 with a callback ready). Real I/O (the self-pipe a
    call_soon_threadsafe writes) is still polled, so nothing is missed.
    """

    def __init__(self, loop: VirtualLoop, real: selectors.BaseSelector) -> None:
        self._loop = loop
        self._real = real

    def __getattr__(self, name: str) -> Any:
        return getattr(self._real, name)

    def select(self, timeout: float | None = None) -> list[Any]:
        events = self._real.select(0)
        if events or timeout == 0:
            return events
        if timeout is None:
            raise Deadlock(self._loop.describe_tasks())
        self._loop.advance(timeout)
        return []


class VirtualLoop(asyncio.SelectorEventLoop):
    """An event loop whose clock is virtual: it moves only when the loop has nothing else to do"""

    def __init__(self) -> None:
        super().__init__()
        self._virtual_now = 0.0
        self._selector = _VirtualSelector(self, self._selector)
        self.set_default_executor(InlineExecutor())

    def time(self) -> float:
        return self._virtual_now

    def advance(self, seconds: float) -> None:
        self._virtual_now += seconds

    def describe_tasks(self) -> str:
        """Every unfinished task and where it waits (what a deadlock was stuck on)"""
        out = io.StringIO()
        out.write(f"virtual loop deadlocked at t={self._virtual_now:.3f}s: nothing ready, no timer pending\n")
        for task in sorted(asyncio.all_tasks(self), key=lambda t: t.get_name()):
            out.write(f"--- {task!r}\n")
            task.print_stack(file=out)
        return out.getvalue()


class InlineExecutor(concurrent.futures.ThreadPoolExecutor):
    """The loop's default executor, running each job at submit on the calling thread"""

    def submit(self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> concurrent.futures.Future:
        future: concurrent.futures.Future = concurrent.futures.Future()
        try:
            future.set_result(fn(*args, **kwargs))
        except BaseException as exc:
            future.set_exception(exc)
        return future


async def _execute(self: aiosqlite.core.Connection, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    if not self._running or not self._connection:
        raise ValueError("Connection closed")
    await asyncio.sleep(0)
    return fn(*args, **kwargs)


async def _connect(self: aiosqlite.core.Connection) -> aiosqlite.core.Connection:
    if self._connection is None:
        try:
            self._connection = self._connector()
        except BaseException:
            self.stop()
            self._connection = None
            raise
    return self


def _stop(self: aiosqlite.core.Connection) -> None:
    self._running = False
    if self._connection is not None:
        self._connection.close()
        self._connection = None


@contextlib.contextmanager
def inline_aiosqlite() -> Iterator[None]:
    """Makes aiosqlite run on the calling thread for the duration (it starts no worker thread)"""
    conn = aiosqlite.core.Connection
    saved = {name: conn.__dict__[name] for name in ("_execute", "_connect", "stop", "__await__")}
    conn._execute = _execute
    conn._connect = _connect
    conn.stop = _stop
    conn.__await__ = lambda self: self._connect().__await__()
    try:
        yield
    finally:
        for name, value in saved.items():
            setattr(conn, name, value)
