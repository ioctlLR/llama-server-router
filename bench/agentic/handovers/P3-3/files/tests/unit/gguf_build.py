"""
Tiny GGUF files for the P3-3 reader tests, written by ``gguf.GGUFWriter``

Not a test module (pytest collects ``test_*.py`` only). The tests in this
directory import it by its bare name, ``from gguf_build import ...``: pytest
puts ``tests/unit`` (no ``__init__.py``) on ``sys.path`` for them.

Every file is GGUF v3, little-endian, with ``general.architecture`` = *arch*:

- ``arch_kv`` keys are written under the architecture's namespace, so
  ``{"block_count": 4}`` lands as ``<arch>.block_count``; ``kv`` keys are
  written verbatim (``general.*``, ``split.*``, ``tokenizer.*``, another
  namespace). A value's GGUF type follows the Python value: ``bool`` -> BOOL,
  ``int`` -> UINT32 (INT32 when negative, UINT64 past 32 bits), ``float`` ->
  FLOAT32, ``str`` -> STRING, a non-empty ``list`` -> ARRAY of the type the
  writer infers from its elements (bool -> BOOL, int -> INT32, float ->
  FLOAT32, str -> STRING). ``Typed(value, vtype, sub_type)`` forces a type.
- ``tensors`` maps a name to its data: an ``int`` is that many bytes of F32
  (a multiple of 4), a ``Tensor`` gives the bytes and the ggml type (any int,
  unknown ones such as 42 included), an ``np.ndarray`` is written as is.
  Each tensor's data is padded to the alignment (32 unless *alignment* is
  given), so a reader that measures the gap between data offsets sees
  ``padded(nbytes)``; the last tensor's gap runs to the end of the file.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from gguf import GGML_QUANT_SIZES, GGMLQuantizationType, GGUFReader, GGUFValueType, GGUFWriter

ALIGN = 32  # GGUF_DEFAULT_ALIGNMENT
Q2_0 = 42   # Flash-Next's quant type; PyPI gguf 0.19.0 does not know it


@dataclass(frozen=True)
class Typed:
    """A KV value with its GGUF type spelled out (``sub_type``: an array's
    element type), e.g. ``Typed(2, GGUFValueType.UINT16)``"""
    value: Any
    vtype: GGUFValueType
    sub_type: GGUFValueType | None = None


@dataclass(frozen=True)
class Tensor:
    """*nbytes* of tensor data of ggml type *ggml_type*. *shape* (numpy order,
    outermost first, like GGUFWriter's ``raw_shape``) defaults to the element
    count those bytes hold for a type gguf knows, and to ``(nbytes,)`` for one
    it does not (the reader under test reads no type table, so only the bytes
    matter to it)."""
    nbytes: int
    ggml_type: int = GGMLQuantizationType.F32
    shape: tuple[int, ...] | None = None


def padded(nbytes: int, align: int = ALIGN) -> int:
    """*nbytes* rounded up to the alignment: a tensor's gap in the file"""
    return (nbytes + align - 1) // align * align


def _add_kv(w: GGUFWriter, key: str, val: Any) -> None:
    if isinstance(val, Typed):
        w.add_key_value(key, val.value, val.vtype, sub_type=val.sub_type)
    elif isinstance(val, bool):  # before int: bool is an int subclass
        w.add_bool(key, val)
    elif isinstance(val, int):
        if val < 0:
            w.add_int32(key, val)
        elif val > 0xFFFFFFFF:
            w.add_uint64(key, val)
        else:
            w.add_uint32(key, val)
    elif isinstance(val, float):
        w.add_float32(key, val)
    elif isinstance(val, str):
        w.add_string(key, val)
    elif isinstance(val, (list, tuple)):
        if not val:
            raise ValueError(f"{key}: GGUF has no empty arrays")
        w.add_array(key, list(val))
    else:
        raise TypeError(f"{key}: no GGUF type for {type(val).__name__}")


def _add_tensor(w: GGUFWriter, name: str, spec: int | Tensor | np.ndarray) -> None:
    if isinstance(spec, np.ndarray):
        w.add_tensor(name, spec)
        return
    if isinstance(spec, int):
        spec = Tensor(spec)
    if spec.ggml_type == GGMLQuantizationType.F32:
        if spec.nbytes % 4:
            raise ValueError(f"{name}: {spec.nbytes} bytes is not whole F32 elements")
        data = np.zeros(spec.nbytes // 4, dtype=np.float32)
        w.add_tensor(name, data.reshape(spec.shape) if spec.shape is not None else data)
        return
    shape = spec.shape
    if shape is None:
        try:
            sizes = GGML_QUANT_SIZES.get(GGMLQuantizationType(spec.ggml_type))
        except ValueError:  # a type this gguf has no name for
            sizes = None
        if sizes is None:
            shape = (spec.nbytes,)
        else:
            block, type_size = sizes
            if spec.nbytes % type_size:
                raise ValueError(f"{name}: {spec.nbytes} bytes is not whole type-{spec.ggml_type} blocks")
            shape = (spec.nbytes // type_size * block,)
    # int8 bytes with raw_dtype: the writer takes the shape as given and packs the
    # type number as is (a plain int, so a type it has no name for works too)
    w.add_tensor(name, np.zeros(spec.nbytes, dtype=np.int8),
                 raw_shape=shape, raw_dtype=spec.ggml_type)


def _writer(path: Path, arch: str, arch_kv: dict[str, Any] | None,
            kv: dict[str, Any] | None, alignment: int | None, **split: int) -> GGUFWriter:
    w = GGUFWriter(path, arch, **split)  # endianess defaults to GGUFEndian.LITTLE
    if alignment is not None:
        w.add_custom_alignment(alignment)  # general.alignment, and the padding
    for key, val in (arch_kv or {}).items():
        if key.startswith(f"{arch}."):
            raise ValueError(f"{key}: arch_kv keys take no {arch}. prefix, it is added")
        _add_kv(w, f"{arch}.{key}", val)
    for key, val in (kv or {}).items():
        _add_kv(w, key, val)
    return w


def _finish(w: GGUFWriter) -> None:
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def write_gguf(path: Path | str, arch: str = "qwen35", arch_kv: dict[str, Any] | None = None,
               kv: dict[str, Any] | None = None,
               tensors: dict[str, int | Tensor | np.ndarray] | None = None,
               alignment: int | None = None) -> Path:
    """
    Writes one GGUF file at *path* (a file name, e.g. ``tmp_path / "m.gguf"``)

    Returns:
        *path*, as a Path.
    """
    path = Path(path)
    w = _writer(path, arch, arch_kv, kv, alignment)
    for name, spec in (tensors or {}).items():
        _add_tensor(w, name, spec)
    _finish(w)
    return path


def write_split(path: Path | str, shards: list[dict[str, int | Tensor | np.ndarray]],
                arch: str = "qwen35", arch_kv: dict[str, Any] | None = None,
                kv: dict[str, Any] | None = None) -> list[Path]:
    """
    Writes a split model the way GGUFWriter and gguf-split do: *path*'s stem
    becomes ``<stem>-00001-of-0000N.gguf`` .. ``<stem>-0000N-of-0000N.gguf``.
    Every KV pair goes in the first shard; every shard carries ``split.no``
    (UINT16, 0-based), ``split.count`` (UINT16) and ``split.tensors.count``
    (INT32, the whole model's), the types the real Flash-Next shards carry.
    *shards* lists each shard's tensors, in order; each needs at least one.

    Returns:
        The shard paths in order (read the model from the first).
    """
    path = Path(path)
    if len(shards) < 2 or not all(shards):
        raise ValueError("a split needs two or more shards, each with a tensor")
    w = _writer(path, arch, arch_kv, kv, None)
    for i, shard in enumerate(shards):
        for j, (name, spec) in enumerate(shard.items()):
            # the writer starts a new shard when the current one holds
            # split_max_tensors tensors: ask for that at each shard's first tensor
            w.split_max_tensors = len(shards[i - 1]) if i and j == 0 else 0
            _add_tensor(w, name, spec)
    _finish(w)
    return [path.with_name(f"{path.stem}-{i:05d}-of-{len(shards):05d}.gguf")
            for i in range(1, len(shards) + 1)]


def data_offset(path: Path | str) -> int:
    """Where *path*'s tensor data starts (the first aligned offset past the
    tensor infos), from gguf's own reader: cut a file below this to make one
    cut short before its tensor data. Not for a file with an unknown type."""
    return GGUFReader(str(path)).data_offset
