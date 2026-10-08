"""
P3.5-1 page-cache residency: what is resident of a model's files, and which files those are

resident_bytes measures, per file, how many bytes are in the page cache
(mmap + mincore(2), no subprocess) and sums over files and directories;
model_files resolves a model's weight files from its config so the
scheduler can read residency before a load (and POSIX_FADV_DONTNEED a
model's files to make a reload cold).

The card spec pins: a fully read file reads resident ~= total; after
POSIX_FADV_DONTNEED resident drops (strictly less, not zero: the kernel may
keep some pages); a directory sums its
files (recursively); missing/unreadable paths are reported in a third
return value, never raised. model_files: llama.cpp's preset model plus its
-00001-of-0000N shards and mmproj; Strata's every existing path-valued arg in
the strata-config JSON.

The pagecache module does not exist yet: it is imported through the pc
fixture, so these tests fail with ImportError as individual test failures
(not a collection error) until P3.5-1 implements it.
"""

import json
import os
import re
import shutil
import tempfile
import time
from pathlib import Path

import pytest

from config import load_config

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


@pytest.fixture(autouse=True)
def _no_models_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """models.json is looked up beside config.json, not wherever the shell points"""
    monkeypatch.delenv("MODELS_CONFIG_PATH", raising=False)


def write_config(tmp_path: Path, llm: dict, presets: str) -> "object":
    """A loaded config.json + presets.ini pair, the shape model_files takes"""
    config = {
        "LLM": llm,
        "LLM-base-port": 30000,
        "llama-server-executable": "/bin/llama-server",
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    (tmp_path / "presets.ini").write_text(presets)
    return load_config(str(tmp_path / "config.json"), str(tmp_path / "presets.ini"))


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
    loaded = load_config(str(EXAMPLES / "config.json"), str(EXAMPLES / "presets.ini"),
                         str(EXAMPLES / "models.json"))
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
        {"M": {"num_instance": 1, "gpus": [0]}},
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
    loaded = write_config(tmp_path, {"M": {"num_instance": 1, "gpus": [0]}},
                          f"[M]\nmodel = {main}\n")
    assert pc.model_files("M", loaded) == [main]


def test_strata_files_are_the_existing_path_args(pc, tmp_path: Path) -> None:
    """Strata: every path-valued arg in the strata-config JSON that exists (a named one that is missing is not listed)"""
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
        "model_name": "flash",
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
        {"Flash": {"engine": "strata", "venv": "/fake/venv",
                   "strata-config": str(strata_cfg)}},
        "",
    )
    assert pc.model_files("Flash", loaded) == sorted([pack, native, ple, profile])
