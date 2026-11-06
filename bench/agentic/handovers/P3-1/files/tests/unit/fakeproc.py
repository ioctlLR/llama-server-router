"""
Fake /proc trees for the P3-1 ledger tests: synthetic pids, and the real captures as a proc_root

Every writer takes the proc root first and creates what it needs (parents
included), so the writers can be called in any order and again for the same
pid: a second call overwrites that one file and leaves the rest of the pid
alone. The files are written in the kernel's own layout (the same layout as
the captures in tests/fixtures/proc/), so a reader that works here works on
/proc.

Nothing here imports src: a test builds the tree with these writers and hands
the root to the reader under test as its proc_root.

    root = tmp_path / "proc"
    write_stat(root, 40, 1, minflt=57, majflt=2)
    write_smaps_rollup(root, 40, rss=900, anonymous=300)
    write_fdinfo(root, 40, 4, client_id=31, vram=512)
"""

from __future__ import annotations

import shutil
from pathlib import Path

KiB = 1024
GPU = "0000:03:00.0"  # drm-pdev of the R9700, router GPU 0 (card1)
IGPU = "0000:7b:00.0"  # drm-pdev of the iGPU (card2); every engine opens it too

CAPTURES = Path(__file__).resolve().parents[1] / "fixtures" / "proc"
# The router the captures were taken under. It has no directory in any capture.
ROUTER_PID = 738128
# engine -> (the pid the router spawned, its one child), from tests/fixtures/README.md
TREES: dict[str, tuple[int, int]] = {
    "llama-vulkan": (738199, 738249),
    "llama-rocm": (738378, 738420),
    "strata": (738585, 738587),
}

# Filler for the stat fields no reader should take (cminflt, cmajflt, utime, stime):
# values no test writes, so a reader that takes the wrong slot reads a wrong number.
_CMINFLT, _CMAJFLT, _UTIME, _STIME = 900001, 900002, 900003, 900004


def _pid_dir(root: Path, pid: int) -> Path:
    path = Path(root) / str(pid)
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_stat(root: Path, pid: int, ppid: int, comm: str | bytes = "proc", *,
               minflt: int = 0, majflt: int = 0, state: str = "S") -> Path:
    """
    Writes <root>/<pid>/stat: one line, 52 fields, the kernel's layout

    `pid (comm) state ppid pgrp session tty_nr tpgid flags minflt cminflt majflt
    cmajflt utime stime ...`. The comm is written as given between "(" and ")",
    so it may hold spaces, parens and ") " (bytes for a name that is not utf-8).
    Counted from 1 with pid as field 1 (proc(5)): ppid is 4, minflt 10, majflt 12,
    utime 14. cminflt, cmajflt, utime and stime carry 900001..900004.

    Args:
        root: The proc root.
        pid: The pid; its directory is created if missing.
        ppid: The parent pid (field 4).
        comm: The process name.
        minflt: Minor faults (field 10).
        majflt: Major faults (field 12).
        state: The one-letter state (field 3).

    Returns:
        The stat file's path.
    """
    name = comm if isinstance(comm, bytes) else comm.encode()
    rest = (f"{state} {ppid} {pid} {pid} 0 -1 4194304 {minflt} {_CMINFLT} {majflt} {_CMAJFLT} "
            f"{_UTIME} {_STIME} 0 0 20 0 1 0 4980178 10865487872 55126 18446744073709551615 "
            "1 1 0 0 0 0 512 4096 16386 0 0 0 17 13 0 0 0 0 0 1 1 1 1 1 1 1 0\n")
    path = _pid_dir(root, pid) / "stat"
    path.write_bytes(str(pid).encode() + b" (" + name + b") " + rest.encode())
    return path


def write_smaps_rollup(root: Path, pid: int, *, rss: int, anonymous: int, swap: int = 0) -> Path:
    """
    Writes <root>/<pid>/smaps_rollup, every value in kB as the kernel writes it

    The file has the kernel's lines: `Rss`, `Pss*`, `Anonymous`, `Swap` and the
    rest (there is no `RssAnon` line; that name is /proc/<pid>/status's). The
    Pss lines are half of their Rss/Anonymous/Swap counterpart and every other
    line is 0, so a reader that picks the wrong line reads a wrong number.

    Args:
        root: The proc root.
        pid: The pid; its directory is created if missing.
        rss: The `Rss:` line, kB.
        anonymous: The `Anonymous:` line, kB.
        swap: The `Swap:` line, kB.

    Returns:
        The smaps_rollup file's path.
    """
    lines = [
        ("Rss", rss), ("Pss", rss // 2), ("Pss_Dirty", anonymous // 2), ("Pss_Anon", anonymous // 2),
        ("Pss_File", (rss - anonymous) // 2), ("Pss_Shmem", 0), ("Shared_Clean", 0), ("Shared_Dirty", 0),
        ("Private_Clean", 0), ("Private_Dirty", 0), ("Referenced", rss), ("Anonymous", anonymous),
        ("KSM", 0), ("LazyFree", 0), ("AnonHugePages", 0), ("ShmemPmdMapped", 0), ("FilePmdMapped", 0),
        ("Shared_Hugetlb", 0), ("Private_Hugetlb", 0), ("Swap", swap), ("SwapPss", swap // 2), ("Locked", 0),
    ]
    text = "00400000-7ffcc453b000 ---p 00000000 00:00 0                          [rollup]\n"
    text += "".join(f"{key + ':':<16}{value:>8} kB\n" for key, value in lines)
    path = _pid_dir(root, pid) / "smaps_rollup"
    path.write_text(text)
    return path


def _memory(value: int | str) -> str:
    return f"{value} KiB" if isinstance(value, int) else value


def write_fdinfo(root: Path, pid: int, fd: int, *, client_id: int | str | None = None, pdev: str = GPU,
                 vram: int | str = 0, gtt: int | str = 0) -> Path:
    """
    Writes <root>/<pid>/fdinfo/<fd>, a DRM client's fd as amdgpu writes it

    Keys are tab-separated from their values, and `drm-memory-gtt:` has the
    kernel's extra space before the tab. With client_id None the fd is not a
    DRM client: only `pos`, `flags`, `mnt_id` and `ino` are written.

    Args:
        root: The proc root.
        pid: The pid; its directory and fdinfo/ are created if missing.
        fd: The fd number (the file name).
        client_id: `drm-client-id`, or None for a non-DRM fd.
        pdev: `drm-pdev`, a PCI address (GPU or IGPU).
        vram: `drm-memory-vram`: an int is KiB (written "<n> KiB"), a str is written as is
            ("2 MiB", "4096" for bare bytes).
        gtt: `drm-memory-gtt`, same rule as vram.

    Returns:
        The fdinfo file's path.
    """
    text = f"pos:\t0\nflags:\t02100002\nmnt_id:\t41\nino:\t{1400 + fd}\n"
    if client_id is not None:
        text += (f"drm-driver:\tamdgpu\ndrm-client-id:\t{client_id}\ndrm-pdev:\t{pdev}\npasid:\t503\n"
                 f"drm-memory-vram:\t{_memory(vram)}\ndrm-memory-gtt: \t{_memory(gtt)}\n"
                 "drm-memory-cpu: \t0 KiB\namd-evicted-vram:\t0 KiB\n")
    fdinfo = _pid_dir(root, pid) / "fdinfo"
    fdinfo.mkdir(exist_ok=True)
    path = fdinfo / str(fd)
    path.write_text(text)
    return path


def remove_pid(root: Path, pid: int) -> None:
    """Deletes <root>/<pid> as if the process exited; a pid already gone is fine"""
    shutil.rmtree(Path(root) / str(pid), ignore_errors=True)


def capture(engine: str) -> Path:
    """
    The real capture of one engine, itself a proc_root: tests/fixtures/proc/<engine>

    Holds TREES[engine]'s two pids and nothing else (not the router). Read only:
    copy it with copy_captures before writing into it.

    Args:
        engine: "llama-vulkan", "llama-rocm" or "strata".

    Returns:
        The capture directory.
    """
    if engine not in TREES:
        raise KeyError(f"no capture for {engine!r}; engines are {sorted(TREES)}")
    return CAPTURES / engine


def copy_captures(dest: Path, *engines: str) -> Path:
    """
    Copies captures into one writable proc_root (all three when none are named)

    The copies merge: three engines give three sibling trees, each spawned by
    ROUTER_PID, which itself has no directory. Synthetic pids can be written
    into the result.

    Args:
        dest: The proc root to create or add to.
        engines: Engine names, as in TREES.

    Returns:
        dest.
    """
    for engine in engines or tuple(TREES):
        shutil.copytree(capture(engine), dest, dirs_exist_ok=True)
    return Path(dest)
