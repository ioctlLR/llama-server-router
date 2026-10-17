"""
Sparse GGUF files with real-sized tensors, for the footprint estimator's tests

The estimator reads weights as tensor bytes (footprint.gguf_meta: the gap from
one tensor's data offset to the next, the last to the end of the file), so a
file whose header declares real-sized tensors and whose data section is a hole
(os.truncate past the header) reads as the real model: an 11 GiB 27B takes a
few KiB on disk. Built with gguf.GGUFWriter (a test dependency only).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

MiB = 1 << 20
ALIGN = 32 # GGUF_DEFAULT_ALIGNMENT; every size below is rounded to it


def mib(x: float) -> int:
    """x MiB in bytes, rounded to the alignment (so the reader's gap is exactly this)."""
    return round(x * MiB / ALIGN) * ALIGN


def write_sparse(path: Path, arch: str, *, kinds: list[str], tensors: dict[str, int],
                 kv: dict[str, Any] | None = None, n_vocab: int | None = None) -> Path:
    """
    A GGUF whose header declares tensors of the given sizes and whose data is a hole

    Args:
        path (Path): Where to write it
        arch (str): general.architecture; <arch>.block_count is len(kinds)
        kinds (list[str]): One "attention" / "recurrent" / "other" per block: an attention
            block gets a 32-byte blk.i.attn_k.weight, a recurrent one blk.i.ssm_a, so the
            reader's layer_kinds come out as given
        tensors (dict[str, int]): Further tensors by name, bytes (a multiple of ALIGN)
        kv (dict[str, Any] | None): <arch>.<key> pairs (ints as uint32, bools, lists of
            ints or bools, strings)
        n_vocab (int | None): The tokenizer.ggml.tokens count

    Returns:
        path
    """
    from gguf import GGMLQuantizationType, GGUFWriter

    w = GGUFWriter(str(path), arch)
    w.add_block_count(len(kinds))
    for key, value in (kv or {}).items():
        name = f"{arch}.{key}"
        if isinstance(value, bool):
            w.add_bool(name, value)
        elif isinstance(value, int):
            w.add_uint32(name, value)
        elif isinstance(value, str):
            w.add_string(name, value)
        elif isinstance(value, list):
            w.add_array(name, value)
        else:
            raise TypeError(f"{key}: {value!r}")
    if n_vocab is not None:
        w.add_tokenizer_model("gpt2")
        w.add_token_list([str(i) for i in range(n_vocab)])
    sizes: dict[str, int] = {}
    for i, kind in enumerate(kinds):
        if kind == "attention":
            sizes[f"blk.{i}.attn_k.weight"] = ALIGN
        elif kind == "recurrent":
            sizes[f"blk.{i}.ssm_a"] = ALIGN
    sizes.update(tensors)
    for name, nbytes in sizes.items():
        assert nbytes % ALIGN == 0, f"{name}: {nbytes} is not a multiple of {ALIGN}"
        w.add_tensor_info(name, (nbytes,), np.dtype(np.uint8), nbytes, raw_dtype=GGMLQuantizationType.I8)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    w.close()
    end = os.path.getsize(path)
    data_start = -(-end // ALIGN) * ALIGN
    os.truncate(path, data_start + sum(sizes.values()))
    return path
