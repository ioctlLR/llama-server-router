"""
Contract test for api_addon.pricing_report: the one report field with arithmetic in it

P1 makes pricing a typed config field; this pins the wire shape first: OpenRouter-style
per-token decimal strings, plain decimals, never scientific notation (5992f32).
"""

import pytest

from api_addon import pricing_report

pytestmark = pytest.mark.unit


def test_per_token_is_plain_decimal() -> None:
    """0.4 $/M tokens is 0.0000004 $/token, spelled as a plain decimal."""
    report = pricing_report({"input": 0.4})
    assert report is not None
    assert report["prompt"] == "0.0000004"


def test_no_value_is_ever_scientific_notation() -> None:
    """Every field is a plain decimal string: no 'e', no float repr artifacts."""
    report = pricing_report({
        "input": 0.4,
        "output": 1.6,
        "cached_input": 0.000001,
        "cache_write": 12.5,
    })
    assert report is not None
    assert set(report) == {"prompt", "completion", "input_cache_read", "cache_write"}
    for key, value in report.items():
        assert isinstance(value, str), key
        assert "e" not in value.lower(), f"{key}={value!r} is scientific notation"
    # Decimal, not float: 0.4 / 1e6 as a float stringifies as "4.0000000000000003e-07"
    assert report["prompt"] == "0.0000004"
    assert report["completion"] == "0.0000016"
    assert report["input_cache_read"] == "0.000000000001"
    assert report["cache_write"] == "0.0000125"


def test_missing_keys_read_as_zero() -> None:
    """Absent cost keys become "0", so a pricing block is always complete."""
    report = pricing_report({"input": 0.4})
    assert report is not None
    assert report["completion"] == "0"
    assert report["input_cache_read"] == "0"
    assert report["cache_write"] == "0"


def test_non_dict_config_reports_nothing() -> None:
    """A model with no cost entry (or a malformed one) gets no pricing field at all."""
    assert pricing_report(None) is None
    assert pricing_report("0.4") is None
    assert pricing_report({}) is not None