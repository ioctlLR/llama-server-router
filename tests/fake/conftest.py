"""
Fixtures that run the fake llama-server as a subprocess on a free port

The fake is the tests/fake/llama_server.py FastAPI app; the fixture starts it
like the router starts llama-server (subprocess, flags) and hands back its
base URL.
"""

import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
FAKE_SERVER = REPO_ROOT / "tests" / "fake" / "llama_server.py"

PRESET_INI = """
[FakeModel0]
model = /models/fake0.gguf
c = 1024
np = 2

[FakeModel1]
model = /models/fake1.gguf
c = 2048
np = 4
"""


def free_port() -> int:
    """
    Asks the OS for a port nobody is listening on

    Returns:
        int: a port number free at call time (bind-then-release, so a race is
             possible in theory and irrelevant in practice on a test box)
    """
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def start_fake_server(preset_text: str, tmp_path: Path, port: int | None = None) -> subprocess.Popen:
    """
    Launches one fake llama-server subprocess and waits for /health

    Args:
        preset_text (str)         : INI text naming the models
        tmp_path (Path)           : directory to write the preset into
        port (int | None)         : port to serve on, defaults to a free one

    Returns:
        subprocess.Popen: the running server (caller terminates it)
    """
    preset = tmp_path / f"presets-{port or 'x'}.ini"
    preset.write_text(preset_text)
    port = port or free_port()
    proc = subprocess.Popen(
        [sys.executable, str(FAKE_SERVER), "--host", "127.0.0.1", "--port", str(port),
         "--models-preset", str(preset), "--metrics"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    deadline = time.time() + 15
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"fake llama-server exited early with {proc.returncode}")
        try:
            if httpx.get(f"http://127.0.0.1:{port}/health", timeout=1).status_code == 200:
                return proc
        except httpx.HTTPError:
            time.sleep(0.05)
    proc.terminate()
    raise RuntimeError(f"fake llama-server on port {port} never became healthy")


@pytest.fixture
def fake_server(tmp_path: Path) -> str:
    """
    One fake llama-server on a free port, serving the two-model preset

    Returns:
        str: the base URL, e.g. "http://127.0.0.1:41234"
    """
    port = free_port()
    proc = start_fake_server(PRESET_INI, tmp_path, port)
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        proc.terminate()
        proc.wait(timeout=10)
