"""
A minimal TOML writer for the test harnesses' generated router.toml and models/*.toml

tomllib only reads. This covers what the configs hold: scalars, lists of
scalars and nested tables; a test that edits a generated file reads it with
tomllib, changes the dict and writes it back through here.
"""

from __future__ import annotations

import json
import re
import tomllib
from pathlib import Path
from typing import Any, Callable

_BARE = re.compile(r"[A-Za-z0-9_-]+")


def _key(key: str) -> str:
    return key if _BARE.fullmatch(key) else json.dumps(key)


def _value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, list):
        return "[" + ", ".join(_value(v) for v in value) + "]"
    raise TypeError(f"cannot write {value!r} as a TOML value")


def dumps(data: dict[str, Any]) -> str:
    """
    Renders a dict as TOML: scalar keys first, then each sub-table under its dotted header

    Args:
        data (dict): The document

    Returns:
        str: The TOML text
    """
    lines: list[str] = []

    def table(prefix: list[str], body: dict[str, Any]) -> None:
        scalars = {k: v for k, v in body.items() if not isinstance(v, dict)}
        tables = {k: v for k, v in body.items() if isinstance(v, dict)}
        if prefix and (scalars or not tables):
            lines.append("")
            lines.append("[" + ".".join(_key(p) for p in prefix) + "]")
        for k, v in scalars.items():
            lines.append(f"{_key(k)} = {_value(v)}")
        for k, v in tables.items():
            table([*prefix, k], v)

    table([], data)
    return "\n".join(lines).lstrip("\n") + "\n"


def write(path: Path, data: dict[str, Any]) -> Path:
    """Writes data to path as TOML and returns the path."""
    path.write_text(dumps(data))
    return path


def edit(path: Path, change: Callable[[dict[str, Any]], None]) -> None:
    """Reads a TOML file, lets change mutate the dict, writes it back."""
    with open(path, "rb") as f:
        data = tomllib.load(f)
    change(data)
    write(path, data)
