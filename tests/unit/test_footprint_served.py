"""
P3-6 the footprint, served: the two pieces ``GET /router/footprint`` serves from

``src/footprint/served.py``: ``GGUFCache``, the ``read=`` seam of ``estimate()``
that reads each weights file once per file version, and ``Correction``, the
per-model EWMA (alpha 0.2) of measured VRAM over the projected total that P3-7's
fit diff names.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def served():
    """footprint.served, imported per test so a missing module fails these tests, not the collection"""
    import footprint.served
    return footprint.served


class CountingReader:
    """A fake ``read_gguf_meta``: counts its calls, returns one sentinel"""

    def __init__(self, value: object = object()) -> None:
        self.value = value
        self.calls: list[Path] = []

    def __call__(self, path: Path) -> object:
        self.calls.append(Path(path))
        return self.value


def test_alpha_is_0_2(served):
    """The EWMA weight a new sample gets is 0.2"""
    assert served.ALPHA == 0.2


def test_gguf_cache_reads_once_per_file_version(served, tmp_path: Path):
    """read() calls the reader once per (path, size, mtime_ns) and again after the file changes"""
    reader = CountingReader()
    cache = served.GGUFCache(reader=reader)
    f = tmp_path / "w.gguf"
    f.write_bytes(b"GGUF" + b"\x00" * 16)
    assert cache.read(f) is reader.value
    assert cache.read(f) is reader.value
    assert reader.calls == [f], "the unchanged file was read again"
    f.write_bytes(b"GGUF" + b"\x00" * 20)  # the size changes
    st = f.stat()
    os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns + 1))  # and the mtime gets a new ns
    assert cache.read(f) is reader.value
    assert len(reader.calls) == 2, "the changed file was not re-read"


def test_gguf_cache_reader_errors_propagate(served, tmp_path: Path):
    """A file the reader cannot read is not a cache hit: OSError and ValueError come out of read()"""
    f = tmp_path / "w.gguf"
    f.write_bytes(b"x")

    def missing(path: Path) -> object:
        raise OSError("no such file")

    with pytest.raises(OSError):
        served.GGUFCache(reader=missing).read(f)

    def not_a_gguf(path: Path) -> object:
        raise ValueError("not a GGUF")

    with pytest.raises(ValueError):
        served.GGUFCache(reader=not_a_gguf).read(f)


def test_correction_first_update_is_the_ratio(served):
    """The first ratio is the EWMA itself"""
    c = served.Correction()
    c.update("m", 50.0, 100.0)
    assert c.get("m") == {"vram": pytest.approx(0.5), "samples": 1}


def test_correction_second_update_is_the_ewma(served):
    """The second ratio folds in at 0.2, the first keeps 0.8: 0.2 * 0.9 + 0.8 * 0.5 = 0.58"""
    c = served.Correction()
    c.update("m", 50.0, 100.0)
    c.update("m", 90.0, 100.0)
    got = c.get("m")
    assert got["vram"] == pytest.approx(0.58)
    assert got["samples"] == 2


def test_correction_noop_when_projected_missing_or_zero(served):
    """A point with no projection (or a zero one) is skipped, not folded in"""
    c = served.Correction()
    c.update("m", 50.0, None)
    c.update("m", 50.0, 0.0)
    assert c.get("m") is None


def test_correction_forget_resets_only_the_named_models(served):
    """forget() drops the named models' EWMA and leaves the others'"""
    c = served.Correction()
    c.update("A", 10.0, 20.0)
    c.update("B", 30.0, 60.0)
    c.forget(["A"])
    assert c.get("A") is None
    assert c.get("B") == {"vram": pytest.approx(0.5), "samples": 1}


def test_correction_get_of_an_unknown_model_is_none(served):
    """No samples folded in, no correction"""
    assert served.Correction().get("nope") is None
