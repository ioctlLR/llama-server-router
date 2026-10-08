"""
Fixtures for unit tests: a router booted over the fake llama-server

The boot plumbing lives in core.fake_boot (a uniquely named module — importing
"conftest" by name breaks when several test dirs are collected together). This
conftest only exposes the module-scoped fake_router fixture and puts
tests/fake on sys.path so tests can import the fake server's shape constants.
"""

import sys
from pathlib import Path

import pytest

from core.fake_boot import RouterProcess, boot_router, fake_cfg

_FAKE_DIR = str(Path(__file__).resolve().parents[1] / "fake")
if _FAKE_DIR not in sys.path:
    sys.path.insert(0, _FAKE_DIR)


@pytest.fixture(scope="module")
def fake_router(tmp_path_factory: pytest.TempPathFactory) -> RouterProcess:
    """
    One router over the fake llama-server, shared by the module's client tests

    Yields:
        The running RouterProcess; stopped at module teardown
    """
    work_dir = tmp_path_factory.mktemp("fake-router")
    proc = boot_router(work_dir, fake_cfg())
    try:
        yield proc
    finally:
        proc.stop()