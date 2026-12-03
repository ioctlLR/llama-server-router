"""
ProcessGroup: one signalling mode per child, decided at spawn, and the stderr tail

The real spawner is exercised with small python children: a SESSION_GROUP child
leads its own session and goes down with its own child on terminate(); a
LEADER child does not get a new session; a child that dies printing an error
leaves that line as last_error_line().
"""

import asyncio
import os
import signal
import sys

import pytest

from procs import ProcessGroup, SignalMode, asyncio_spawner

pytestmark = pytest.mark.unit

PARENT_WITH_CHILD = """
import os, subprocess, sys, time
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
print(child.pid, flush=True)
sys.stderr.write("engine child %d up\\n" % child.pid); sys.stderr.flush()
time.sleep(60)
"""


def run(coro):
    return asyncio.run(coro)


async def spawn(code: str, mode: SignalMode) -> ProcessGroup:
    return await ProcessGroup.spawn([sys.executable, "-u", "-c", code], dict(os.environ), mode, asyncio_spawner)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_session_group_child_leads_its_session_and_is_killed_as_a_group() -> None:
    async def scenario() -> None:
        group = await spawn(PARENT_WITH_CHILD, SignalMode.SESSION_GROUP)
        try:
            # Wait for the grandchild to announce itself on stderr.
            for _ in range(200):
                if group.stderr_tail():
                    break
                await asyncio.sleep(0.05)
            line = group.stderr_tail()[-1]
            grandchild = int(line.split()[2])
            assert os.getsid(group.pid) == group.pid, "SESSION_GROUP must start a new session"
            assert _alive(grandchild)
            await group.terminate(graceful_timeout=2.0)
            assert not group.alive
            # The grandchild got the group signal too: it is gone (or at most a zombie of init).
            for _ in range(100):
                if not _alive(grandchild):
                    break
                await asyncio.sleep(0.05)
            assert not _alive(grandchild), "terminate() must reach the engine the leader spawned"
        finally:
            group.signal(signal.SIGKILL)
            await group.wait()

    run(scenario())


def test_leader_child_keeps_the_parent_session() -> None:
    async def scenario() -> None:
        group = await spawn("import time; time.sleep(60)", SignalMode.LEADER)
        try:
            assert os.getsid(group.pid) == os.getsid(os.getpid())
            assert group.mode is SignalMode.LEADER
        finally:
            assert (await group.terminate(graceful_timeout=2.0)) == -signal.SIGTERM
            assert not group.alive

    run(scenario())


def test_terminate_escalates_to_sigkill_after_the_grace() -> None:
    async def scenario() -> None:
        stubborn = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)"
        group = await spawn(stubborn, SignalMode.LEADER)
        await asyncio.sleep(0.3) # let the handler install
        code = await group.terminate(graceful_timeout=0.2)
        assert code == -signal.SIGKILL

    run(scenario())


def test_last_error_line_is_the_workers_own_words() -> None:
    async def scenario() -> None:
        code = ("import sys; sys.stderr.write('load_backend: loaded Vulkan backend\\n'); "
                "sys.stderr.write('error: invalid device: Vulkan1\\n'); "
                "sys.stderr.write('srv  load_model: exiting\\n'); sys.exit(1)")
        group = await spawn(code, SignalMode.LEADER)
        assert await group.wait() == 1
        await asyncio.sleep(0.05) # the reader drains the pipe after exit
        assert group.last_error_line() == "error: invalid device: Vulkan1"
        assert group.stderr_tail()[0] == "load_backend: loaded Vulkan backend"

    run(scenario())


def test_last_error_line_falls_back_to_the_last_line_or_none() -> None:
    async def scenario() -> None:
        quiet = await spawn("import sys; sys.exit(3)", SignalMode.LEADER)
        assert await quiet.wait() == 3
        assert quiet.last_error_line() is None
        chatty = await spawn("import sys; sys.stderr.write('plain last words\\n'); sys.exit(2)", SignalMode.LEADER)
        await chatty.wait()
        await asyncio.sleep(0.05)
        assert chatty.last_error_line() == "plain last words"

    run(scenario())


def test_wait_returns_on_exit_even_while_a_grandchild_holds_stderr() -> None:
    """
    asyncio (3.12+) wakes wait() from process_exited, not from the pipes closing, so a
    descendant that inherited the piped stderr does not delay exit detection. Pinned
    because the whole fast-fail path (await_probe) rests on it.
    """
    async def scenario() -> None:
        code = ("import subprocess, sys; "
                "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(5)']); sys.exit(7)")
        group = await spawn(code, SignalMode.LEADER)
        async with asyncio.timeout(2.0):
            assert await group.wait() == 7

    run(scenario())


def test_process_group_needs_a_mode() -> None:
    """The constructor has no default mode: a caller must say how the child is signalled"""
    with pytest.raises(TypeError):
        ProcessGroup(object(), cmd=["x"])  # type: ignore[call-arg]
