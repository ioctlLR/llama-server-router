"""
P3.5-1 page-cache residency: what is resident of a model's files, and which files those are

resident_bytes measures, per file, how many bytes are in the page cache
(mmap + mincore(2), no subprocess) and sums over files and directories;
model_files resolves a model's weight files from its config so the
scheduler can read residency before a load (and POSIX_FADV_DONTNEED a
model's files to make a reload cold).
"""

from __future__ import annotations

import configparser
import ctypes
import os
import re
from pathlib import Path

# Page size for mincore calculations
_PAGE_SIZE = os.sysconf("SC_PAGE_SIZE")

# Load libc for mmap and mincore
_libc = ctypes.CDLL("libc.so.6", use_errno=True)

# Set up mmap signature
_mmap = _libc.mmap
_mmap.argtypes = (
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_longlong,
)
_mmap.restype = ctypes.c_void_p

# Set up munmap signature
_munmap = _libc.munmap
_munmap.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
_munmap.restype = ctypes.c_int

# Set up mincore signature
_mincore = _libc.mincore
_mincore.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_ubyte))
_mincore.restype = ctypes.c_int


def _mincore_pages(addr: int, length: int) -> tuple[int, int]:
    """
    Use mincore to determine how many bytes of a mapped region are resident.

    Args:
        addr: Memory address where the region is mapped
        length: Length of the region in bytes

    Returns:
        (resident_bytes, total_bytes)
    """
    num_pages = (length + _PAGE_SIZE - 1) // _PAGE_SIZE
    # mincore writes one byte per page, not one bit per page
    bitmap = (ctypes.c_ubyte * num_pages)()

    result = _mincore(addr, length, bitmap)
    if result != 0:
        err = ctypes.get_errno()
        raise OSError(err, f"mincore failed: {os.strerror(err)}")

    resident_count = 0
    for i in range(num_pages):
        # Each byte is a flag: non-zero means page is resident
        if bitmap[i] != 0:
            resident_count += 1

    if num_pages == 0:
        return 0, length

    # Count the last partial page as at most the remaining bytes,
    # so resident and total are on the same scale (bytes, not pages).
    # Only add the last page's bytes when its bitmap entry is set;
    # otherwise it contributes 0.
    last_page_bytes = length - (num_pages - 1) * _PAGE_SIZE
    last_bitmap_set = bitmap[num_pages - 1] != 0
    if last_bitmap_set:
        last_page_resident = min(_PAGE_SIZE, last_page_bytes)
    else:
        last_page_resident = 0
    return (resident_count - (1 if last_bitmap_set else 0)) * _PAGE_SIZE + last_page_resident, length


def process_path(path: Path, missing: list[str]) -> tuple[int, int]:
    """Process a path (file or directory). Returns (resident, total)."""
    if not path.exists():
        missing.append(str(path))
        return 0, 0
    try:
        if path.is_file():
            return process_file(path, missing)
        elif path.is_dir():
            # Try to list the directory; a permission error means it is
            # unreadable — report it and return 0/0 (the rglob below would
            # silently swallow the error and return 0/0 with no missing entry).
            try:
                _ = list(path.iterdir())
            except PermissionError:
                missing.append(str(path))
                return 0, 0
            resident = 0
            total = 0
            # Track visited (dev, ino) pairs so symlink cycles cannot loop the
            # walk and cross-branch visits to different filesystems with the
            # same root inode number are not pruned (inode numbers are only
            # unique per device).
            visited: set[tuple[int, int]] = set()
            # Walk with follow_symlinks=True so symlinked directories are
            # descended into (they are real directories when followed).
            # os.walk(follow_symlinks=True) follows them; we still dedup
            # realpaths to avoid cycles.
            for dirpath, dirnames, filenames in os.walk(
                str(path),
                onerror=lambda exc: missing.append(str(Path(exc.filename))),
                followlinks=True,
            ):
                try:
                    dir_real = os.path.realpath(dirpath)
                    st = os.stat(dirpath)
                    dir_id = (st.st_dev, st.st_ino)
                    if dir_id in visited:
                        dirnames.clear()  # prune: already walked this real dir
                        continue
                    visited.add(dir_id)
                except OSError:
                    continue
                try:
                    entries = os.scandir(dirpath)
                except OSError:
                    # Parent dir is readable but not searchable (r without x).
                    # os.walk still yields it, but we cannot stat children.
                    continue
                with entries:
                    for entry in entries:
                        try:
                            # entry.stat() raises FileNotFoundError for a
                            # dangling symlink, and OSError for unreadable
                            # entries.  Derive is_file/is_dir from the
                            # stat_result so we never swallow these errors.
                            stat_result = entry.stat()
                        except OSError:
                            missing.append(entry.path)
                            continue
                        is_dir = stat_result.st_mode & 0o170000 == 0o040000
                        is_file = stat_result.st_mode & 0o170000 == 0o100000
                        if is_dir:
                            continue
                        if not is_file:
                            continue
                        try:
                            r, t = process_file(Path(entry.path), missing)
                            resident += r
                            total += t
                        except PermissionError:
                            missing.append(entry.path)
            return resident, total
    except (OSError, IOError):
        missing.append(str(path))
    return 0, 0


def process_file(path: Path, missing: list[str]) -> tuple[int, int]:
    """Process a single file, returning (resident, total) or adding to missing."""
    fd = None
    addr = None
    try:
        stat = path.stat()
        file_size = stat.st_size

        if file_size == 0:
            return 0, 0

        # Open the file
        fd = os.open(str(path), os.O_RDONLY)

        try:
            # Use libc's mmap to map the file
            addr = _mmap(
                None,
                file_size,
                0x1,  # PROT_READ
                0x02,  # MAP_PRIVATE
                fd,
                0,
            )
            
            if addr == ctypes.c_void_p(-1).value:
                err = ctypes.get_errno()
                raise OSError(err, f"mmap failed: {os.strerror(err)}")
            
            try:
                # Use mincore to check residency
                resident, total = _mincore_pages(int(addr), file_size)
                
                return resident, total
            finally:
                if addr is not None and addr != ctypes.c_void_p(-1).value:
                    _munmap(addr, file_size)

        finally:
            if fd is not None:
                os.close(fd)

    except (OSError, IOError):
        missing.append(str(path))
        return 0, 0

    return 0, 0


def resident_bytes(paths: list[Path | str]) -> tuple[int, int, list[str]]:
    """
    Measure how many bytes of the given paths are in the page cache.

    Uses mmap + mincore(2) through ctypes, no subprocess.

    Args:
        paths: List of file or directory paths to measure

    Returns:
        A tuple (resident, total, missing) where:
            - resident: Total bytes currently in page cache
            - total: Total bytes across all files
            - missing: List of paths that were missing or unreadable (reported, not raised)
    """
    resident = 0
    total = 0
    missing: list[str] = []

    for path in paths:
        p = Path(path)
        r, t = process_path(p, missing)
        resident += r
        total += t

    return resident, total, missing


def model_files(model_id: str, config: object) -> list[Path]:
    """
    Resolve a model's weight files from its config.

    For llama.cpp: the preset's `model` plus its split shards (`-00001-of-0000N`
    siblings) and `mmproj` if set.

    For Strata: every path-valued arg in the `strata-config` JSON that exists
    (`--pack`, `--native`, `--ple-gguf`, `--mtp`, `--expert-profile`).

    Args:
        model_id: The model identifier
        config: A LoadedConfig instance (from config.load_config)

    Returns:
        List of Path objects for the model's weight files (for llama.cpp, the
        preset's model path is always included regardless of existence; only
        shards and mmproj are existence-filtered).
    """
    from config import LoadedConfig

    if isinstance(config, LoadedConfig):
        presets = config.presets
        presets_path = config.presets_path
    else:
        presets = getattr(config, "presets", {})
        presets_path = getattr(config, "presets_path", None)

    if not isinstance(config, LoadedConfig):
        models_dict = getattr(config, "models_dict", lambda: {})()
        router_config = getattr(config, "router", None)
    else:
        models_dict = config.models_dict()
        router_config = config.router

    llm_section = getattr(router_config, "LLM", {}) if router_config else {}
    model_cfg = llm_section.get(model_id)

    if model_cfg is None:
        return []

    if getattr(model_cfg, "is_strata", False) or (hasattr(model_cfg, "engine") and model_cfg.engine == "strata"):
        return _strata_model_files(model_id, config)

    return _llama_cpp_model_files(model_id, config, presets, presets_path)


def _llama_cpp_model_files(model_id: str, config: object, presets: dict, presets_path: str | None) -> list[Path]:
    """Resolve llama.cpp model files: main model, shards, mmproj."""
    preset = presets.get(model_id)
    if preset is None:
        return []

    model_path_str = getattr(preset, "model", None) if preset else None
    if not model_path_str:
        return []

    model_path = Path(model_path_str)
    files: list[Path] = []
    files.append(model_path)

    parent = model_path.parent
    name = model_path.name

    shard_pattern = re.compile(r"^(.+)-(\d{5})-of-(\d{5})\.gguf$")

    match = shard_pattern.match(name)
    if match:
        base = match.group(1)
        total = int(match.group(3))

        for i in range(1, total + 1):
            shard_name = f"{base}-{i:05d}-of-{total:05d}.gguf"
            shard_path = parent / shard_name
            if shard_path.is_file():
                files.append(shard_path)

    # Read mmproj from the presets INI directly, since PresetFacts does not carry it.
    if presets_path:
        try:
            _parser = configparser.ConfigParser(inline_comment_prefixes=("#", ";"), strict=False, interpolation=None)
            _parser.read(presets_path)
            for section in (model_id, "*"):
                if _parser.has_option(section, "mmproj"):
                    mmproj = _parser.get(section, "mmproj")
                    mmproj = mmproj.strip()
                    if mmproj:
                        mmproj_path = Path(mmproj)
                        if mmproj_path.is_file():
                            files.append(mmproj_path)
                    break
        except (OSError, configparser.Error):
            pass

    unique_files = list(dict.fromkeys(files))
    return sorted(unique_files)


def _strata_model_files(model_id: str, config: object) -> list[Path]:
    """Resolve Strata model files from strata-config JSON."""
    import json

    from config import LoadedConfig

    if isinstance(config, LoadedConfig):
        models_dict = config.models_dict()
        presets = config.presets
    else:
        models_dict = getattr(config, "models_dict", lambda: {})()
        presets = getattr(config, "presets", {})

    llm_section = getattr(getattr(config, "router", None), "LLM", {}) if hasattr(config, "router") else {}
    model_cfg = llm_section.get(model_id)
    if model_cfg is None:
        return []

    strata_config_path = getattr(model_cfg, "strata_config", None)
    if not strata_config_path:
        return []

    try:
        with open(strata_config_path, "r") as f:
            strata_cfg = json.load(f)
    except (OSError, json.JSONDecodeError):
        return []

    path_args = {"--pack", "--native", "--ple-gguf", "--mtp", "--expert-profile"}

    files: list[Path] = []
    args = strata_cfg.get("args", [])

    i = 0
    while i < len(args):
        arg = args[i]
        if arg in path_args:
            if i + 1 < len(args):
                path_val = args[i + 1]
                p = Path(path_val)
                if p.exists():
                    files.append(p)
            i += 2
        else:
            i += 1

    unique_files = list(dict.fromkeys(files))
    return sorted(unique_files)
