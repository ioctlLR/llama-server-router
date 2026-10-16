"""
A spawned child and the one way it may be signalled

A Strata server spawns its engine as a child; SIGKILL on the server alone (or a
SIGTERM arriving before it installs its handler) orphans that engine with the
model still in VRAM. So a Strata child gets its own session and is signalled as
a process group, while a llama-server is signalled by pid. The old router kept
that as a set of pids maintained by hand at three sites; here the signalling
mode is a constructor argument of ProcessGroup, decided once at spawn, and the
same value sets start_new_session on the way in and chooses killpg on the way
out, so the two cannot drift.

The child's stderr is piped through the router (echoed to its own stderr, so
journald still gets every line) and its tail is kept, so a load failure can
report the worker's last error line instead of guessing at the cause.
"""

from __future__ import annotations

import asyncio
import os
import re
import signal
import sys
from collections import deque
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Generic, Protocol, TypeVar

T = TypeVar("T")

STDERR_TAIL = 64 # lines kept per child
_ERROR_LINE = re.compile(r"(?i)\b(error|fatal|failed|invalid|abort(?:ed|ing)?|out of memory|oom|exception|"
                         r"unable|cannot|can't|segmentation fault|killed|not found|no such)\b")


class SignalMode(Enum):
    """How a child is signalled, fixed at spawn."""
    LEADER = "leader"                # signal the pid: llama-server, the idle supervisor
    SESSION_GROUP = "session-group"  # start_new_session, signal the group: Strata (server + engine)


class Child(Protocol):
    """What a spawner hands back: the process handle ProcessGroup wraps."""

    @property
    def pid(self) -> int: ...

    @property
    def returncode(self) -> int | None: ...

    def send_signal(self, sig: int, *, group: bool) -> None:
        """Signals the pid, or its process group when group is set (the child was spawned in its own session)."""
        ...

    async def wait(self) -> int:
        """Waits for exit and returns the exit code."""
        ...

    def stderr_tail(self) -> list[str]:
        """The last lines the child wrote to stderr."""
        ...


class Spawner(Protocol):
    """Starts a child for a command; the mode says whether it leads a new session."""

    async def __call__(self, cmd: Sequence[str], env: Mapping[str, str], mode: SignalMode) -> Child: ...


class ProcessGroup:
    """
    One spawned child, signalled the way it was spawned

    Built only through spawn(), which needs the mode; signal() derives killpg
    versus kill from that same mode. terminate() is the graceful stop used
    for every replica: SIGTERM, a bounded wait, SIGKILL, and for a session
    group a final sweep of whatever the leader left behind.
    """

    def __init__(self, child: Child, mode: SignalMode, cmd: Sequence[str]) -> None:
        self._child = child
        self.mode = mode
        self.cmd = list(cmd)

    @classmethod
    async def spawn(cls, cmd: Sequence[str], env: Mapping[str, str], mode: SignalMode, spawner: Spawner) -> ProcessGroup:
        """
        Starts the command through the spawner, in its own session iff mode says so

        Args:
            cmd (Sequence[str])      : the command line
            env (Mapping[str, str])  : the child's environment
            mode (SignalMode)        : LEADER or SESSION_GROUP
            spawner (Spawner)        : the process factory (asyncio_spawner, or a test fake)

        Returns:
            ProcessGroup: the running child
        """
        return cls(await spawner(cmd, env, mode), mode, cmd)

    @property
    def pid(self) -> int:
        return self._child.pid

    @property
    def returncode(self) -> int | None:
        return self._child.returncode

    @property
    def alive(self) -> bool:
        return self._child.returncode is None

    def signal(self, sig: int) -> None:
        """Sends sig to the pid, or to the whole group for a SESSION_GROUP child; a gone process is fine."""
        try:
            self._child.send_signal(sig, group=self.mode is SignalMode.SESSION_GROUP)
        except ProcessLookupError:
            pass

    async def wait(self) -> int:
        return await self._child.wait()

    async def terminate(self, graceful_timeout: float) -> int:
        """
        Stops the child: SIGTERM, wait up to graceful_timeout, SIGKILL, wait

        A child that already exited is just reaped. A session group gets one
        last SIGKILL after the leader is gone, for any engine it left behind.

        Args:
            graceful_timeout (float): seconds to wait after SIGTERM before SIGKILL

        Returns:
            int: the exit code
        """
        if self.alive:
            self.signal(signal.SIGTERM)
            try:
                async with asyncio.timeout(graceful_timeout):
                    await self.wait()
            except TimeoutError:
                self.signal(signal.SIGKILL)
        code = await self.wait()
        if self.mode is SignalMode.SESSION_GROUP:
            self.signal(signal.SIGKILL)
        return code

    def stderr_tail(self) -> list[str]:
        return self._child.stderr_tail()

    def last_error_line(self) -> str | None:
        """
        The child's own account of what went wrong: its last error-looking stderr line

        Returns:
            The last line matching an error pattern, else the last non-empty line, else None
        """
        lines = [line.strip() for line in self.stderr_tail() if line.strip()]
        for line in reversed(lines):
            if _ERROR_LINE.search(line):
                return line
        return lines[-1] if lines else None


@dataclass(frozen=True)
class Probed(Generic[T]):
    """The probe answered."""
    value: T


@dataclass(frozen=True)
class Exited:
    """The process ended before the probe answered."""
    code: int


@dataclass(frozen=True)
class TimedOut:
    """Neither happened within the budget."""


ProbeOutcome = Probed[T] | Exited | TimedOut


async def await_probe(proc: ProcessGroup, probe: Callable[[], Awaitable[T | None]],
                      interval: float, timeout: float) -> ProbeOutcome[T]:
    """
    Polls probe until it answers, the process exits, or the budget runs out

    The probe is the only way to ask a server whether it is ready (HTTP has no
    push), so it is polled; the deadline is asyncio.timeout and the process's
    exit is raced against each nap, so a child that dies is noticed at once
    rather than at the next tick.

    Args:
        proc (ProcessGroup)  : the process whose exit ends the wait
        probe (Callable)     : returns a value once ready, None to keep polling
        interval (float)     : seconds between probes
        timeout (float)      : the whole budget, in seconds

    Returns:
        Probed(value), Exited(code) or TimedOut()
    """
    exited = asyncio.ensure_future(proc.wait())
    try:
        async with asyncio.timeout(timeout):
            while True:
                if exited.done():
                    return Exited(exited.result())
                value = await probe()
                if value is not None:
                    return Probed(value)
                nap = asyncio.ensure_future(asyncio.sleep(interval))
                try:
                    await asyncio.wait({exited, nap}, return_when=asyncio.FIRST_COMPLETED)
                finally:
                    nap.cancel()
    except TimeoutError:
        return TimedOut()
    finally:
        exited.cancel()


class _ExitAwareProtocol(asyncio.subprocess.SubprocessStreamProtocol):
    """
    The stream protocol plus an event set the moment the process exits

    asyncio's Process.wait() resolves only once every pipe has closed, and a
    descendant that inherited the piped stderr (a Strata engine under its
    server) keeps the pipe open after the child itself is gone. Exit detection
    has to come from process_exited, or a dead child would look alive until
    its whole tree is.
    """

    def __init__(self, limit: int, loop: asyncio.AbstractEventLoop) -> None:
        super().__init__(limit=limit, loop=loop)
        self.exited = asyncio.Event()

    def process_exited(self) -> None:
        super().process_exited()
        self.exited.set()


class AsyncioChild:
    """A real child under asyncio's subprocess support, with its stderr tailed and echoed."""

    def __init__(self, proc: asyncio.subprocess.Process, exited: asyncio.Event, echo: bool) -> None:
        self._proc = proc
        self._exited = exited
        self._tail: deque[str] = deque(maxlen=STDERR_TAIL)
        self._reader = asyncio.ensure_future(self._read_stderr(echo))

    @property
    def pid(self) -> int:
        return self._proc.pid

    @property
    def returncode(self) -> int | None:
        return self._proc.returncode

    def send_signal(self, sig: int, *, group: bool) -> None:
        if group:
            os.killpg(self.pid, sig)
        else:
            self._proc.send_signal(sig)

    async def wait(self) -> int:
        """Resolves when the process has exited, whether or not its pipes are still held open."""
        await self._exited.wait()
        code = self._proc.returncode
        assert code is not None
        return code

    def stderr_tail(self) -> list[str]:
        return list(self._tail)

    async def _read_stderr(self, echo: bool) -> None:
        """
        Drains the child's stderr for as long as it is open, keeping the tail and echoing it

        Reads whatever is available (one write per chunk, not per line), and
        keeps draining even if the echo fails: a reader that stopped would let
        the pipe fill and block the child mid-generation. The echo is a plain
        write to the router's own stderr, the same fd the children wrote to
        directly before their stderr was piped; it blocks only if that fd does.
        """
        stream = self._proc.stderr
        if stream is None:
            return
        partial = b""
        while True:
            chunk = await stream.read(65536)
            if not chunk:
                break
            if echo:
                try:
                    sys.stderr.write(chunk.decode("utf-8", errors="replace"))
                    sys.stderr.flush()
                except Exception:
                    echo = False # the router's stderr is gone; keep draining the child
            lines = (partial + chunk).split(b"\n")
            partial = lines.pop()
            for raw in lines:
                self._tail.append(raw.decode("utf-8", errors="replace"))
        if partial:
            self._tail.append(partial.decode("utf-8", errors="replace"))


async def asyncio_spawner(cmd: Sequence[str], env: Mapping[str, str], mode: SignalMode) -> Child:
    """
    The production Spawner: a real process, stdout inherited, stderr piped and echoed

    Args:
        cmd (Sequence[str])      : the command line
        env (Mapping[str, str])  : the environment
        mode (SignalMode)        : SESSION_GROUP starts a new session

    Returns:
        Child: the running process
    """
    loop = asyncio.get_running_loop()
    transport, protocol = await loop.subprocess_exec(
        lambda: _ExitAwareProtocol(limit=1 << 20, loop=loop),
        *cmd,
        stdin=None,
        stdout=None,                     # inherit the router's stdout -> journald / the router log
        stderr=asyncio.subprocess.PIPE,  # tailed for the error line, echoed to the router's stderr
        env=dict(env),
        start_new_session=mode is SignalMode.SESSION_GROUP,
    )
    proc = asyncio.subprocess.Process(transport, protocol, loop)
    return AsyncioChild(proc, protocol.exited, echo=True)
