"""
The llama-fit-params output, pinned against recorded runs

footprint/fit_parse.py turns a llama-fit-params run (the router's oracle for
what the weights and KV really take) into the Fit the P3-7 fit diff names:
the projected line, one row per device from the memory breakdown table, the
Host row, and the no-oracle case (a fit that aborted, e.g. n_gpu_layers set by
the user). The numbers below are read off tests/fixtures/fit/.
"""

from pathlib import Path

import pytest

from footprint.fit_parse import parse

pytestmark = pytest.mark.unit

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "fit"


def fixture(name: str) -> str:
    return (FIXTURES / name).read_text()


def test_fit_35b_a3b() -> None:
    """The 35B-A3B run: the projected line and the Vulkan0 and Host rows"""
    f = parse(fixture("Qwen3.6-35B-A3B.fit.txt"))
    assert f.no_oracle is False and f.reason is None
    assert f.projected_mib == 26493 and f.free_mib == 32367
    assert len(f.devices) == 1
    d = f.devices[0]
    assert d.name == "Vulkan0 (AI PRO R9700 (RADV GFX1201))"
    assert d.total_mib == 32624 and d.free_mib == 32367 and d.self_mib == 26493
    assert d.terms["weights"] == 19399
    assert d.terms["kv"] == 4340
    assert d.terms["compute"] == 2753
    assert d.terms["unaccounted"] == -26236
    assert f.host == {"weights": 515, "kv": 0, "compute": 553}


def test_fit_27b() -> None:
    """The 27B run: the projected line and the Vulkan0 and Host rows"""
    f = parse(fixture("Qwen3.8-27B.fit.txt"))
    assert f.no_oracle is False and f.reason is None
    assert f.projected_mib == 25571 and f.free_mib == 32106
    d = f.devices[0]
    assert d.name == "Vulkan0 (AI PRO R9700 (RADV GFX1201))"
    assert d.total_mib == 32624 and d.free_mib == 32106 and d.self_mib == 25571
    assert d.terms["weights"] == 10827
    assert d.terms["kv"] == 13734
    assert d.terms["compute"] == 1010
    assert d.terms["unaccounted"] == -25054
    assert f.host == {"weights": 388, "kv": 0, "compute": 301}


def test_fit_coder_next() -> None:
    """The Coder-Next run (ROCm): the projected line and the ROCm0 and Host rows"""
    f = parse(fixture("Qwen3-Coder-Next.fit.txt"))
    assert f.no_oracle is False and f.reason is None
    assert f.projected_mib == 29991 and f.free_mib == 32258
    d = f.devices[0]
    assert d.name == "ROCm0 (AI PRO R9700)"
    assert d.total_mib == 32624 and d.free_mib == 32258 and d.self_mib == 29991
    assert d.terms["weights"] == 17816
    assert d.terms["kv"] == 9366
    assert d.terms["compute"] == 2808
    assert d.terms["unaccounted"] == -29625
    assert f.host == {"weights": 18827, "kv": 0, "compute": 1600}


def test_abort_is_no_oracle() -> None:
    """A fit that aborted (n_gpu_layers set by the user): no_oracle, the reason"""
    f = parse(fixture("abort.router-tail.txt"))
    assert f.no_oracle is True
    assert f.reason is not None
    assert "n_gpu_layers already set by user to 99" in f.reason
    assert f.devices == []
    assert f.projected_mib is None and f.free_mib is None
    assert f.host is None


def test_abort_line_prefixes_are_optional() -> None:
    """The same line with the router's "[pid] " echo and the timestamp/level
    prefix stripped still parses"""
    line = "0.00.230.234 W common_fit_params: failed to fit params to free device memory: n_gpu_layers already set by user to 99, abort"
    for text in (line, "[46237] " + line, "common_fit_params: failed to fit params to free device memory: n_gpu_layers already set by user to 99, abort"):
        f = parse(text)
        assert f.no_oracle is True
        assert f.reason is not None
        assert "n_gpu_layers already set by user to 99" in f.reason


def test_empty_and_unrelated_text() -> None:
    """Empty or unrelated text: no_oracle, no reason, nothing else set"""
    for text in ("", "hello world\nnothing to see here\n"):
        f = parse(text)
        assert f.no_oracle is True and f.reason is None
        assert f.devices == []
        assert f.projected_mib is None and f.free_mib is None
        assert f.host is None


# Review round 1 (2026-10-18). These pin defects found in review; the fixer does not edit them.

def test_padded_columns_and_two_devices() -> None:
    """common_memory_breakdown_print pads every column to its widest cell (common/fit.cpp at
    27c7a769d): a nearly full card and a second, smaller device get runs of spaces"""
    text = "\n".join([
        "0.00.191.550 I common_memory_breakdown_print: | memory breakdown [MiB]   | total   free     self   model   context   compute    unaccounted |",
        "0.00.191.552 I common_memory_breakdown_print: |   - ROCm0 (AI PRO R9700) | 32624 =  900 + (29991 = 17816 +    9366 +    2808) +        1733 |",
        "0.00.191.552 I common_memory_breakdown_print: |   - ROCm1 (RX 560)       |  4096 = 3900 + (  150 =   100 +      30 +      20) +          46 |",
        "0.00.191.553 I common_memory_breakdown_print: |   - Host                 |                  20427 = 18827 +       0 +    1600                |",
        "0.00.207.170 I common_params_fit_impl: projected memory use with initial parameters [MiB]:",
        "0.00.207.171 I common_params_fit_impl:   - ROCm0 (AI PRO R9700):  32624 total,  29991 used,  -29091 free vs. target of   1024",
        "0.00.207.172 I common_params_fit_impl:   - ROCm1 (RX 560)      :   4096 total,    150 used,    3750 free vs. target of   1024",
        "0.00.207.179 I common_params_fit_impl: projected to use 30141 MiB of device memory vs. 4800 MiB of free device memory",
    ])
    f = parse(text)
    assert f.no_oracle is False and f.reason is None
    assert (f.projected_mib, f.free_mib) == (30141, 4800)
    assert [d.name for d in f.devices] == ["ROCm0 (AI PRO R9700)", "ROCm1 (RX 560)"]
    a, b = f.devices
    assert (a.total_mib, a.free_mib, a.self_mib) == (32624, 900, 29991)
    assert a.terms == {"weights": 17816, "kv": 9366, "compute": 2808, "unaccounted": 1733}
    assert (b.total_mib, b.free_mib, b.self_mib) == (4096, 3900, 150)
    assert b.terms == {"weights": 100, "kv": 30, "compute": 20, "unaccounted": 46}
    assert f.host == {"weights": 18827, "kv": 0, "compute": 1600}
