"""
P3.5-1 page-cache residency: what is resident of a model's files, and which files those are

resident_bytes measures, per file, how many bytes are in the page cache
(mmap + mincore(2), no subprocess) and sums over files and directories;
model_files resolves a model's weight files from its config so the
scheduler can read residency before a load (and POSIX_FADV_DONTNEED a
model's files to make a reload cold).

The card spec pins: a fully read file reads resident ~= total; after
POSIX_FADV_DONTNEED resident drops (strictly less, not zero: the kernel may
keep some); a directory sums its
files (recursively); missing/unreadable paths are reported in a third
return value, never raised. model_files: llama.cpp's preset model plus its
-00001-of-0000N shards and mmproj; Strata's every existing path-valued arg in
the strata-config JSON.
"""

import configparser
import json
import os
import re
import shutil
import tempfile
import time
from pathlib import Path

import pytest

from config import load_config
from core import tomlw

pytestmark = pytest.mark.unit

# DONTNEED drops nothing on tmpfs (the pages are the file), and /tmp, where
# tmp_path lives, is tmpfs on the dev box. On a disk filesystem (btrfs here)
# 1 MiB and 32 MiB files both read 0 resident right after the call (measured
# 2026-10-08), so the bound below is slack, not a wait for reclamation.
DROP_SIZE = 4 * 1024 * 1024
DROP_DEADLINE_S = 5.0

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
# Gitignored, and on the checkout's own filesystem rather than /tmp.
DISK_SCRATCH = Path(__file__).resolve().parents[1] / ".pytest_cache"


def fs_type(path: Path) -> str:
    """The filesystem type of the mount holding path (longest mount-point prefix)"""
    best, kind = "", ""
    with open("/proc/self/mounts") as mounts:
        for line in mounts:
            _, mount, fstype, *_ = line.split()
            mount = mount.replace("\\040", " ")
            if (str(path) == mount or str(path).startswith(mount.rstrip("/") + "/")) and len(mount) > len(best):
                best, kind = mount, fstype
    return kind


@pytest.fixture
def disk_dir():
    """A scratch directory on a filesystem whose page cache DONTNEED can drop"""
    DISK_SCRATCH.mkdir(exist_ok=True)
    if fs_type(DISK_SCRATCH) in ("tmpfs", "ramfs"):
        pytest.skip(f"{DISK_SCRATCH} is on {fs_type(DISK_SCRATCH)}: DONTNEED drops nothing there")
    path = Path(tempfile.mkdtemp(prefix="pagecache-", dir=DISK_SCRATCH))
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


@pytest.fixture
def pc():
    """The pagecache module; ImportError while it does not exist (the test-first state)"""
    import pagecache
    return pagecache


def write_config(tmp_path: Path, llm: dict, presets: str) -> "object":
    """
    A loaded router.toml + models/ set, the shape model_files takes

    Args:
        llm (dict)      : model id -> {"engine": "strata", "config": path} or {} (llama.cpp)
        presets (str)   : INI text; a section's keys become that llama.cpp model's [args]
    """
    parser = configparser.ConfigParser(interpolation=None)
    parser.optionxform = str
    parser.read_string(presets)
    models_dir = tmp_path / "models"
    models_dir.mkdir(exist_ok=True)
    for mid, entry in llm.items():
        if entry.get("engine") == "strata":
            body = {"engine": "strata", "config": entry["config"]}
        else:
            body = {"engine": "llama", "args": {"np": 1, **(dict(parser[mid]) if parser.has_section(mid) else {})}}
        tomlw.write(models_dir / f"{mid}.toml", body)
    tomlw.write(tmp_path / "router.toml", {
        "router": {"llm_base_port": 30000},
        "engines": {"llama": {"type": "llama.cpp", "binary": "/bin/llama-server"},
                    "strata": {"type": "strata", "venv": "/fake/venv"}},
    })
    return load_config(str(tmp_path / "router.toml"), str(models_dir))


# ---------------------------------------------------------------------------
# resident_bytes
# ---------------------------------------------------------------------------


def test_fully_read_file_reads_resident_as_total(pc, tmp_path: Path) -> None:
    """A file read through to the end is in the page cache: resident ~= total"""
    f = tmp_path / "weights.gguf"
    f.write_bytes(os.urandom(512 * 1024))
    with open(f, "rb") as fh:
        fh.read()
    resident, total, missing = pc.resident_bytes([f])
    assert total == f.stat().st_size
    assert resident == total
    assert missing == []


def test_sub_page_file_resident_total_in_same_scale(pc, tmp_path: Path) -> None:
    """A sub-page file (e.g. 100 bytes) must not report resident > total"""
    f = tmp_path / "tiny.gguf"
    f.write_bytes(b"x" * 100)
    with open(f, "rb") as fh:
        fh.read()
    resident, total, missing = pc.resident_bytes([f])
    assert total == 100
    assert resident <= total
    assert resident > 0  # fully read, so some pages are resident
    assert missing == []


def test_dontneed_drops_residency(pc, disk_dir: Path) -> None:
    """POSIX_FADV_DONTNEED evicts the file's pages: resident drops, strictly less than total"""
    f = disk_dir / "cold.gguf"
    f.write_bytes(os.urandom(DROP_SIZE))
    os.sync()  # dirty pages are not dropped
    with open(f, "rb") as fh:
        fh.read()
    resident, total, _ = pc.resident_bytes([f])
    assert total == DROP_SIZE and resident == total
    fd = os.open(str(f), os.O_RDONLY)
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    os.close(fd)
    # Poll briefly rather than assert once, so a slow writeback is not a failure.
    deadline = time.monotonic() + DROP_DEADLINE_S
    while True:
        resident, total, _ = pc.resident_bytes([f])
        assert total == DROP_SIZE
        if resident < total:
            break
        assert time.monotonic() < deadline, (
            f"POSIX_FADV_DONTNEED never dropped residency: still {resident}/{total} after {DROP_DEADLINE_S}s"
        )
        time.sleep(0.1)


def test_drop_cache_drops_residency_and_reports_missing(pc, disk_dir: Path) -> None:
    """drop_cache is the DONTNEED above over a file list; a missing file is reported, not raised"""
    f = disk_dir / "cold.gguf"
    f.write_bytes(os.urandom(DROP_SIZE))
    os.sync()
    with open(f, "rb") as fh:
        fh.read()
    assert pc.drop_cache([f, disk_dir / "absent.gguf"]) == [str(disk_dir / "absent.gguf")]
    deadline = time.monotonic() + DROP_DEADLINE_S
    while pc.resident_bytes([f])[0] >= DROP_SIZE:
        assert time.monotonic() < deadline, "drop_cache never dropped residency"
        time.sleep(0.1)


def test_directory_sums_its_files_recursively(pc, tmp_path: Path) -> None:
    """A directory's total and residency are the sums over every file under it"""
    (tmp_path / "models").mkdir()
    a = tmp_path / "models" / "a.gguf"
    b = tmp_path / "models" / "nested" / "b.gguf"
    b.parent.mkdir()
    a.write_bytes(os.urandom(64 * 1024))
    b.write_bytes(os.urandom(32 * 1024))
    for f in (a, b):
        with open(f, "rb") as fh:
            fh.read()
    resident, total, missing = pc.resident_bytes([tmp_path / "models"])
    assert total == a.stat().st_size + b.stat().st_size
    assert resident == total
    assert missing == []


def test_missing_path_is_reported_not_raised(pc, tmp_path: Path) -> None:
    """A path that does not exist counts 0/0 and lands in the third return value"""
    missing_path = tmp_path / "no-such-file.gguf"
    resident, total, missing = pc.resident_bytes([missing_path])
    assert (resident, total) == (0, 0)
    assert [Path(m) for m in missing] == [missing_path]


def test_unreadable_path_is_reported_not_raised(pc, tmp_path: Path) -> None:
    """A file that cannot be opened (permission) also counts 0/0 and is listed, not raised"""
    if os.geteuid() == 0:
        pytest.skip("root reads through mode bits, so the unreadable path is not unreadable")
    f = tmp_path / "locked.gguf"
    f.write_bytes(os.urandom(8 * 1024))
    f.chmod(0)
    try:
        resident, total, missing = pc.resident_bytes([f])
        assert (resident, total) == (0, 0)
        assert [Path(m) for m in missing] == [f]
    finally:
        f.chmod(0o644)


def test_no_subprocess_is_used(pc) -> None:
    """The spec bans subprocesses (fincore is not installed): the module uses mmap + mincore through ctypes"""
    source = Path(pc.__file__).read_text()
    assert not re.search(r"^\s*(import|from)\s+subprocess", source, re.MULTILINE)
    assert "mincore" in source
    assert "mmap" in source
    assert "ctypes" in source


# ---------------------------------------------------------------------------
# model_files
# ---------------------------------------------------------------------------


def test_examples_big_model_files(pc) -> None:
    """The examples/ config: a single-file llama.cpp model reports exactly its preset model"""
    loaded = load_config(str(EXAMPLES / "router.toml"), str(EXAMPLES / "models"))
    files = pc.model_files("Big-Model", loaded)
    assert files == [Path("/models/big-model.gguf")]


def test_llama_cpp_model_with_shards_and_mmproj(pc, tmp_path: Path) -> None:
    """llama.cpp: the preset's model plus its -00001-of-0000N siblings, and mmproj if set"""
    weights = tmp_path / "weights"
    weights.mkdir()
    main = weights / "model-00001-of-00002.gguf"
    shard2 = weights / "model-00002-of-00002.gguf"
    mmproj = weights / "model-mmproj.gguf"
    unrelated = weights / "other.gguf"
    for f in (main, shard2, mmproj, unrelated):
        f.write_bytes(b"gguf")
    loaded = write_config(
        tmp_path,
        {"M": {}},
        f"[M]\nmodel = {main}\nmmproj = {mmproj}\n",
    )
    assert pc.model_files("M", loaded) == sorted([main, shard2, mmproj])
    assert unrelated not in pc.model_files("M", loaded)


def test_llama_cpp_shards_that_do_not_exist_are_not_listed(pc, tmp_path: Path) -> None:
    """A sibling named by the -00001-of-0000N pattern but absent on disk is not a file to count"""
    weights = tmp_path / "weights"
    weights.mkdir()
    main = weights / "model-00001-of-00002.gguf"
    main.write_bytes(b"gguf")
    # main exists; model-00002-of-00002.gguf does not
    loaded = write_config(tmp_path, {"M": {}},
                          f"[M]\nmodel = {main}\n")
    assert pc.model_files("M", loaded) == [main]


def test_strata_files_are_the_existing_path_args(pc, tmp_path: Path) -> None:
    """Strata: every path-valued arg in the engine JSON that exists (a named one that is missing is not listed)"""
    data = tmp_path / "strata-data"
    data.mkdir()
    pack = data / "pack.bin"
    native = data / "native.gguf"
    ple = data / "ple.gguf"
    profile = data / "expert-profile.bin"
    for f in (pack, native, ple, profile):
        f.write_bytes(b"")
    strata_cfg = tmp_path / "flash-strata.json"
    strata_cfg.write_text(json.dumps({
        "exe": "/fake/strata",
        "args": [
            "--pack", str(pack),
            "--native", str(native),
            "--ple-gguf", str(ple),
            "--expert-profile", str(profile),
            "--expert-cache", "auto",          # not a path
            "--mtp", str(data / "absent-mtp"),  # a path arg whose file does not exist
            "--spec", "4",                     # not a path
            "--vram-reserve-mib", "620",       # not a path
        ],
        "cwd": str(tmp_path),
        "tokenizer": str(tmp_path / "absent-tokenizer"),  # not in the arg set
        "model_name": "Flash",
        "log": str(tmp_path / "absent.log"),
        "lib_dirs": [str(tmp_path / "absent-libs")],
        "port": 8080,
        "backend": "hip",
        "env": {"STRATA_RESIDENT_PIN": "0"},
        "gpu": 0,
        "gpus_asked": True,
        "parallel": 3,
        "fit_max_tokens": True,
    }))
    loaded = write_config(
        tmp_path,
        {"Flash": {"engine": "strata", "config": str(strata_cfg)}},
        "",
    )
    assert pc.model_files("Flash", loaded) == sorted([pack, native, ple, profile])


def test_strata_split_native_gguf_counts_every_shard(pc, tmp_path: Path) -> None:
    """Strata: a split --native GGUF names its first shard; the later shards are its weights too (Flash-Next's 36 GiB second one)"""
    data = tmp_path / "strata-data"
    data.mkdir()
    pack = data / "pack.bin"
    shard1 = data / "native-00001-of-00002.gguf"
    shard2 = data / "native-00002-of-00002.gguf"
    unrelated = data / "native-00001-of-00003.gguf"  # another split's shard, not this one's
    for f in (pack, shard1, shard2, unrelated):
        f.write_bytes(b"gguf")
    strata_cfg = tmp_path / "flash-strata.json"
    strata_cfg.write_text(json.dumps({
        "exe": "/fake/strata", "args": ["--pack", str(pack), "--native", str(shard1)],
        "cwd": str(tmp_path), "model_name": "Flash", "port": 8080,
    }))
    loaded = write_config(tmp_path, {"Flash": {"engine": "strata", "config": str(strata_cfg)}}, "")
    assert pc.model_files("Flash", loaded) == sorted([pack, shard1, shard2])


def test_cold_file_does_not_report_negative_resident(pc, disk_dir: Path) -> None:
    """A file that is fully cold (both pages DONTNEED) must report resident >= 0"""
    f = disk_dir / "cold.gguf"
    f.write_bytes(os.urandom(8192))  # 2 pages
    os.sync()
    with open(f, "rb") as fh:
        fh.read()
    resident, total, _ = pc.resident_bytes([f])
    assert total == 8192
    assert resident == total
    fd = os.open(str(f), os.O_RDONLY)
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    os.close(fd)
    # After DONTNEED: resident should be >= 0 (never negative).
    deadline = time.monotonic() + DROP_DEADLINE_S
    while True:
        resident, total, _ = pc.resident_bytes([f])
        assert total == 8192
        assert resident >= 0, f"negative resident {resident} for {f}"
        break  # even if still full, the formula must not produce negative
    assert resident >= 0


def test_unreadable_directory_is_reported_not_raised(pc, tmp_path: Path) -> None:
    """An unreadable directory counts 0/0 and is listed in missing"""
    if os.geteuid() == 0:
        pytest.skip("root reads through mode bits")
    locked = tmp_path / "locked"
    locked.mkdir()
    (locked / "weights.gguf").write_bytes(b"gguf")
    locked.chmod(0)
    try:
        resident, total, missing = pc.resident_bytes([locked])
        assert (resident, total) == (0, 0)
        assert [Path(m) for m in missing] == [locked]
    finally:
        locked.chmod(0o755)


def test_mmproj_with_percent_sign_is_not_dropped(pc, tmp_path: Path) -> None:
    """mmproj value containing %% must not be silently dropped by interpolation"""
    weights = tmp_path / "weights"
    weights.mkdir()
    main = weights / "model.gguf"
    mmproj = weights / "model-50%quant.gguf"
    main.write_bytes(b"gguf")
    mmproj.write_bytes(b"gguf")
    loaded = write_config(
        tmp_path,
        {"M": {}},
        f"[M]\nmodel = {main}\nmmproj = {mmproj}\n",
    )
    files = pc.model_files("M", loaded)
    assert mmproj in files


def test_unreadable_directory_in_parent_is_reported(pc, tmp_path: Path) -> None:
    """An unreadable subdirectory inside a parent is reported, not silently swallowed"""
    if os.geteuid() == 0:
        pytest.skip("root reads through mode bits")
    parent = tmp_path / "parent"
    parent.mkdir()
    (parent / "readable.gguf").write_bytes(b"gguf")
    locked = parent / "locked"
    locked.mkdir()
    (locked / "weights.gguf").write_bytes(b"gguf")
    locked.chmod(0)
    try:
        resident, total, missing = pc.resident_bytes([parent])
        # Only readable.gguf is accessible (4 bytes); locked/ is reported as missing.
        assert (resident, total) == (4, 4)
        assert [Path(m) for m in missing] == [locked]
    finally:
        locked.chmod(0o755)


def test_unsearchable_directory_skips_files_not_reported(pc, tmp_path: Path) -> None:
    """A directory with r but no x: files inside are reported in missing, not silently skipped"""
    if os.geteuid() == 0:
        pytest.skip("root reads through mode bits")
    parent = tmp_path / "parent"
    parent.mkdir(mode=0o755)
    f = parent / "w.gguf"
    f.write_bytes(b"gguf")
    # Make parent readable but not searchable (r without x)
    parent.chmod(0o600)
    try:
        resident, total, missing = pc.resident_bytes([parent])
        # The file inside is inaccessible; it should be listed in missing, not silently dropped.
        assert [Path(m) for m in missing] == [f]
    finally:
        parent.chmod(0o755)


def test_empty_mmproj_does_not_become_cwd(pc, tmp_path: Path) -> None:
    """An empty mmproj value in [args] must not produce Path('.') in model_files"""
    weights = tmp_path / "weights"
    weights.mkdir()
    main = weights / "model.gguf"
    main.write_bytes(b"gguf")
    loaded = write_config(
        tmp_path,
        {"M": {}},
        f"[M]\nmodel = {main}\nmmproj = \n",
    )
    files = pc.model_files("M", loaded)
    # Only the preset model should be returned; an empty mmproj is not "set".
    assert files == [main]
    assert not any(str(f) == "." for f in files)


def test_shard_sibling_directory_not_listed(pc, tmp_path: Path) -> None:
    """A directory named like a shard sibling must not be listed by model_files"""
    weights = tmp_path / "weights"
    weights.mkdir()
    shard1 = weights / "model-00001-of-00002.gguf"
    shard1.write_bytes(b"gguf")
    # A directory named like the missing shard
    shard2_dir = weights / "model-00002-of-00002.gguf"
    shard2_dir.mkdir()
    (shard2_dir / "inner.txt").write_bytes(b"inner")
    loaded = write_config(
        tmp_path,
        {"M": {}},
        f"[M]\nmodel = {shard1}\n",
    )
    files = pc.model_files("M", loaded)
    # Only the existing shard file; the directory must not appear.
    assert files == [shard1]
    for f in files:
        assert f.is_file()


# ---------------------------------------------------------------------------
# Symlink handling (Round 6)
# ---------------------------------------------------------------------------


def test_symlinked_directory_inside_walked_dir_is_measured(pc, tmp_path: Path) -> None:
    """A symlinked directory inside a walked directory is descended into and measured"""
    real = tmp_path / "real"
    real.mkdir()
    (real / "w.gguf").write_bytes(b"w" * 100)  # 100 bytes
    link = tmp_path / "linkdir"
    link.symlink_to(real)
    resident, total, missing = pc.resident_bytes([tmp_path])
    assert total == 100
    assert resident == total
    assert missing == []


def test_dangling_symlink_inside_walked_dir_is_reported(pc, tmp_path: Path) -> None:
    """A dangling symlink inside a walked directory is listed in missing, not silently skipped"""
    real_file = tmp_path / "real.gguf"
    real_file.write_bytes(b"aaaa")  # 4 bytes
    dangling = tmp_path / "weights.gguf"
    dangling.symlink_to(tmp_path / "moved-away-target.gguf")
    resident, total, missing = pc.resident_bytes([tmp_path])
    assert total == 4
    assert resident == total
    assert [Path(m) for m in missing] == [dangling]


def test_symlink_cycle_does_not_loop_walk(pc, tmp_path: Path) -> None:
    """A symlink cycle inside a walked directory does not infinite-loop the walk"""
    a = tmp_path / "a"
    b = tmp_path / "b"
    a.mkdir()
    b.mkdir()
    (a / "data.gguf").write_bytes(b"dddddddd")
    (b / "data.gguf").write_bytes(b"eeeeeeee")
    # Create a cycle: a/link -> b, b/link -> a
    (a / "link").symlink_to(b)
    (b / "link").symlink_to(a)
    # This should complete without hanging and report both files.
    resident, total, missing = pc.resident_bytes([tmp_path])
    assert total == 16
    assert resident == total
    assert missing == []


def test_dirs_with_same_inode_on_different_devices_both_measured(pc, tmp_path: Path, monkeypatch) -> None:
    """Directories whose inode numbers collide on different devices must both be measured.

    Inode numbers are only unique per device; the cycle-pruning set must key on
    (st_dev, st_ino), not st_ino alone, or a subtree whose root inode number
    happens to match one already visited (every filesystem root is ino 2, or 1
    on tmpfs) is silently skipped. Two sibling directories are made to report
    (dev=1, ino=1) and (dev=2, ino=1) through a patched os.stat, so the test
    needs no second filesystem.
    """
    root = tmp_path / "root"
    dir_a = root / "a"
    dir_b = root / "b"
    dir_a.mkdir(parents=True)
    dir_b.mkdir()
    (dir_a / "w.gguf").write_bytes(b"a" * 100)
    (dir_b / "w.gguf").write_bytes(b"b" * 50)

    fake_ids = {str(dir_a): (1, 1), str(dir_b): (2, 1)}
    real_stat = os.stat

    class FakeStat:
        """The real stat_result with st_dev/st_ino overridden"""

        def __init__(self, real: os.stat_result, dev: int, ino: int) -> None:
            self._real = real
            self.st_dev = dev
            self.st_ino = ino

        def __getattr__(self, name: str):
            return getattr(self._real, name)

    def fake_stat(path, *args, **kwargs):
        result = real_stat(path, *args, **kwargs)
        ids = fake_ids.get(os.fspath(path))
        return FakeStat(result, *ids) if ids else result

    monkeypatch.setattr(pc.os, "stat", fake_stat)
    resident, total, missing = pc.resident_bytes([root])
    assert total == 150
    assert resident == total
    assert missing == []
