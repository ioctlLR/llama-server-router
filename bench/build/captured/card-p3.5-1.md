### P3.5-1 page-cache residency

`src/pagecache.py`: `resident_bytes(paths) -> (resident, total)` over files and
directories (recursive), using `mmap` + `mincore(2)` through `ctypes`, no
subprocess (`fincore` is not installed here). Unreadable or missing paths count
0/0 and are listed in a third return value, never raised. Tests: a temp file
read fully reads resident ≈ total; after `os.posix_fadvise(..., POSIX_FADV_DONTNEED)`
resident drops (assert `<`, not `== 0`: the kernel may keep some); a directory
sums its files; a missing path is reported, not raised.

Also `model_files(model_id, config) -> list[Path]`: for llama.cpp, the preset's
`model` plus its split shards (`-00001-of-0000N` siblings) and `mmproj` if set;
for Strata, every path-valued arg in the `strata-config` JSON that exists
(`--pack`, `--native`, `--ple-gguf`, `--mtp`, `--expert-profile`). Tests against
`examples/` and a temp Strata JSON.

