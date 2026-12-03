#### Interface

`src/footprint/__init__.py` (empty) and `src/footprint/measure.py`. `tests/conftest.py` puts `src/`
on `sys.path`, so tests import `from footprint import measure` (not `src.footprint`, not by file
path). Import it inside a fixture, as `tests/unit/test_pagecache.py` does with its `pc` fixture, so
that while the module is missing each test fails on the ImportError instead of collection failing.

- `PROC_ROOT = Path("/proc")`. Every reader takes `proc_root: str | Path = PROC_ROOT` as its second
  parameter, positional or keyword.
- `tree(pid: int, proc_root=PROC_ROOT) -> list[int]`: *pid* first, then every descendant at any
  depth, from the ppid in every `<proc_root>/<n>/stat`. Only the order of the first element is
  pinned, so compare the rest sorted. Returns `[]` if `<proc_root>/<pid>/stat` is missing.
- `vram_bytes(pids: list[int], proc_root=PROC_ROOT) -> dict`, every number in bytes:
  `{"vram_bytes": int, "gtt_bytes": int, "per_pdev": {pdev: vram bytes}, "duplicates_dropped": int}`.
  `per_pdev` has a key for each device that a counted client is on. `duplicates_dropped` counts
  every repeated sighting of a `(drm-pdev, drm-client-id)` pair that is already counted.
- `ram(pids: list[int], proc_root=PROC_ROOT) -> dict`, summed over *pids*:
  `{"anon_bytes": int, "mapped_bytes": int, "minflt": int, "majflt": int}`. The fault counters
  are part of `ram`'s result. There is no separate fault reader.
- The readers only read files. A pid or file that is missing contributes nothing and raises
  nothing, so `[]` or only absent pids give all zeros and `per_pdev == {}`. A pid with no `fdinfo/`
  directory has no DRM clients.

#### Facts (tests/fixtures/proc/ at the base; values checked by reading the files)

**stat.** The format is `pid (comm) state ppid ...`, one line with 52 fields. The comm can hold
spaces, parens and `") "`, so split on the **last** `") "`. In the list after it (0-based):
`[0]` state, `[1]` ppid, `[7]` minflt, `[8]` cminflt, `[9]` majflt, `[10]` cmajflt, `[11]` utime.
In proc(5)'s 1-based numbering, where pid is field 1, ppid is field 4, minflt 10, majflt 12 and
utime 14.

**smaps_rollup.** A `[rollup]` header, then 22 `Key:   N kB` lines (Rss, Pss, Pss_Anon, ...,
Referenced, Anonymous, ..., Swap, SwapPss, Locked). **No file has an `RssAnon` line**: that is
`/proc/<pid>/status`'s name for the resident anonymous pages, which `smaps_rollup` calls
`Anonymous`. So `anon_bytes = (Anonymous + Swap) * 1024` and `mapped_bytes = (Rss - Anonymous) * 1024`.
Swapped pages are not in Rss, so Swap is not subtracted from mapped. Every capture has `Swap: 0`,
so only a synthetic tree can show the swap terms.

**fdinfo.** Lines are `key:<TAB>value`. `drm-memory-gtt:` and `drm-memory-cpu:` have a space
before the tab, so strip both. The captures give each value as `N KiB`. The kernel's DRM
usage-stats format allows bare bytes, `KiB` or `MiB`. Use `drm-memory-vram` and `drm-memory-gtt`
(P3-0's keys). The files also carry `drm-total-*`/`drm-resident-*`; do not read those. An fd with
no `drm-client-id` is not a DRM client. The dedup key is `(drm-pdev, drm-client-id)` across all
fds of all *pids* passed. The devices are GPU `0000:03:00.0` (R9700) and iGPU `0000:7b:00.0`,
and every engine has a client on both.

**Captures.** Each `tests/fixtures/proc/<engine>/` is a proc_root holding exactly two pids. The
first pid's ppid is the router, 738128, but **no capture has a 738128 directory**, so
`tree(738128)` on a capture is `[]`. Root each tree at the first pid. Copying the three captures
into one root gives three sibling trees. The client ids (508-521) are unique across engines.

| engine | tree (comm) | fd: client, pdev, vram KiB / gtt KiB |
|---|---|---|
| llama-vulkan | 738199 (llama-server) → 738249 | 738199: fd 3+4 = 508 iGPU 12/2048, fd 5+6 = 509 GPU 12/2048; 738249: fd 3+4 = 510 iGPU 12/2048, fd 6+9 = 511 GPU 31258748/1703056 |
| llama-rocm | 738378 (llama-server) → 738420 | 738378: fd 7 = 512 GPU 48/6180, fd 8 = 513 iGPU 28/2088; 738420: fd 9 = 516 GPU 32490748/8268, fd 10 = 517 iGPU 32/2088 |
| strata | 738585 (python, serve wrapper, **no fdinfo/**) → 738587 (strata) | 738587: fd 7 = 520 GPU 32801904/8268, fd 8 = 521 iGPU 32/2088 |

`vram_bytes(tree)` per engine (KiB × 1024 = bytes):
- vulkan: vram 31258784 KiB = 32008994816; gtt 1709200 KiB = 1750220800; per_pdev GPU
  31258760 KiB = 32008970240, iGPU 24 KiB = 24576; duplicates_dropped 4 (2 for either pid
  alone).
- rocm: vram 32490856 KiB = 33270636544; gtt 18624 KiB = 19070976; per_pdev GPU 32490796 KiB =
  33270575104, iGPU 60 KiB = 61440; duplicates_dropped 0.
- strata: vram 32801936 KiB = 33589182464; gtt 10356 KiB = 10604544; per_pdev GPU 32801904 KiB
  = 33589149696, iGPU 32 KiB = 32768; duplicates_dropped 0. The wrapper 738585 alone gives all zeros.
- `<engine>.report.txt` and the fixtures README print rounded MiB (30526.1, 31729.3, 32033.1).
  Those are not exact. Assert from the KiB above.

`ram` per pid (kB from smaps_rollup; faults from stat). Swap is 0 everywhere, and so are cminflt
and cmajflt. The utime column shows what a wrong-slot read of majflt would return:

| pid | Rss | Anonymous | mapped (Rss-Anon) | minflt | majflt | utime |
|---|---|---|---|---|---|---|
| 738199 | 88324 | 11524 | 76800 | 4863 | 0 | 2 |
| 738249 | 1350396 | 325240 | 1025156 | 420384 | 0 | 182 |
| 738378 | 222436 | 27744 | 194692 | 11298 | 4 | 7 |
| 738420 | 23212304 | 445756 | 22766548 | 5743426 | 5 | 346 |
| 738585 | 200348 | 185936 | 14412 | 52977 | 0 | 27 |
| 738587 | 35983312 | 34907560 | 1075752 | 10497573 | 46 | 452 |

Tree sums: vulkan anon 336764 kB = 344846336 B, mapped 1101956 kB = 1128402944 B, minflt 425247,
majflt 0. rocm: 473500 kB = 484864000 B, 22961240 kB = 23512309760 B, 5754724, 9. strata:
35093496 kB = 35935739904 B, 1090164 kB = 1116327936 B, 10550550, 46.

#### Fixture helpers: `tests/unit/fakeproc.py`

`tests/unit` is not a package. pytest puts a test file's own directory on `sys.path`, so tests
import the helper by its bare name: `from fakeproc import write_stat, write_smaps_rollup,
write_fdinfo, remove_pid, capture, copy_captures, TREES, ROUTER_PID, GPU, IGPU, KiB`. It imports
nothing from `src`. Each writer creates the pid's directory, and `fdinfo/` where needed, with
parents. Writers can be called in any order and again for the same pid: a repeat call overwrites
that one file.

- `write_stat(root, pid, ppid, comm="proc", *, minflt=0, majflt=0)` writes the real 52-field
  line. `comm` can be any str, or bytes. cminflt, cmajflt, utime and stime hold 900001-900004, so
  a reader that takes the wrong slot reads a number no test wrote.
- `write_smaps_rollup(root, pid, *, rss, anonymous, swap=0)` takes kB and writes the kernel's
  full line set, with no `RssAnon`. Each Pss line is half its counterpart.
- `write_fdinfo(root, pid, fd, *, client_id=None, pdev=GPU, vram=0, gtt=0)`: an int is written as
  `"<n> KiB"` and a str as is (`"2 MiB"`, or `"4096"` for bytes). `client_id=None` gives a non-DRM fd.
- `remove_pid(root, pid)`. `capture(engine)` returns the read-only capture dir, usable directly as
  a proc_root; never write into it. `copy_captures(dest, *engines)` merges the named captures (all
  three by default) into a writable root and returns `dest`. `TREES = {engine: (first, child)}`.

Build synthetic roots under `tmp_path / "proc"`. Write expected values as literals, from the facts
above or from what the test wrote. Do not recompute them in the test with a parser.

#### Cases to cover

- tree: each capture's first pid gives `[first, child]`, a leaf gives itself, and a pid with no
  directory (or the router 738128 on a capture) gives `[]`.
- tree: on the merged root, each engine's tree holds only its own two pids. Grandchildren and
  deeper are included, a sibling of *pid* is not, and a comm with spaces and `") "` still parses.
- tree and ram default to the real `/proc`: the test's own pid heads its tree, anon > 0, minflt > 0.
- vram: on vulkan, a client seen through two fds of one pid counts once (`duplicates_dropped == 4`).
- vram: each capture's exact `vram_bytes`, `gtt_bytes` and `per_pdev`, including the iGPU. The
  strata wrapper alone has no clients. GTT never leaks into `vram_bytes` or `per_pdev`.
- vram: one client id seen in two pids counts once (the card's last sentence), and so does its GTT.
- vram: the same client id on two pdevs is two clients.
- vram: values in bare bytes, `KiB` and `MiB` all parse, and an fd with no `drm-client-id` adds
  nothing.
- vram: a vanished pid adds nothing next to a live one. `[]` gives all zeros and `per_pdev == {}`.
- ram: each captured pid's exact anon, mapped, minflt and majflt (majflt is not utime). The tree
  sums equal the per-pid sums.
- ram: swapped anonymous pages count as anon and are not subtracted from mapped.
- ram: the fault counters read correctly after a comm with spaces and parens.
- ram: a vanished pid adds nothing, and `[]` gives all zeros.
- together: on the merged root, `tree()` then `vram_bytes()` gives each engine its own capture total.
