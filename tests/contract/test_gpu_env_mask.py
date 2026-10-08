"""
The GPU mask the router hands its llama-server children

CUDA_VISIBLE_DEVICES and HIP_VISIBLE_DEVICES carry the router's GPU ids: the
pinned mask for replicas, empty for the idle metadata supervisor. Vulkan numbers
devices its own way (an iGPU can be Vulkan0), so GGML_VK_VISIBLE_DEVICES goes
through ROUTER.VULKAN_DEVICES: translated when the map is set, inherited when it
is not, and always empty for the idle supervisor. A shim that records its
environment before exec'ing the fake server proves it.
"""

import json
import sys
import time
from pathlib import Path

import httpx
import pytest

from core.fake_boot import FAKE_SERVER, boot_router, fake_cfg

pytestmark = pytest.mark.contract

# ${VAR-unset} distinguishes an unset variable from an empty one.
ENV_SHIM = """#!/bin/sh
port=""
args="$@"
while [ $# -gt 0 ]; do
    if [ "$1" = "--port" ]; then port="$2"; shift 2; else shift; fi
done
if [ -n "$port" ]; then
    printf '%s\\n' "{{\\"port\\": \\"$port\\", \\"cuda\\": \\"$CUDA_VISIBLE_DEVICES\\", \\"hip\\": \\"$HIP_VISIBLE_DEVICES\\", \\"vk\\": \\"${{GGML_VK_VISIBLE_DEVICES-unset}}\\"}}" >> "{dump}"
fi
exec "{python}" "{server}" $args
"""


def read_entries(dump: Path) -> list[dict]:
    """
    Reads the shim's recorded launches, tolerating partially written lines

    Args:
        dump (Path): the file the shim appends one JSON object per launch to

    Returns:
        list[dict]: the parsed launch records
    """
    if not dump.exists():
        return []
    entries = []
    for line in dump.read_text().splitlines():
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return entries


def write_shim(tmp_path: Path) -> tuple[Path, Path]:
    """
    Writes the env-recording shim

    Args:
        tmp_path (Path): scratch directory

    Returns:
        tuple[Path, Path]: the shim and the file it records launches to
    """
    dump = tmp_path / "env-dump.jsonl"
    shim = tmp_path / "env-recording-llama-server.sh"
    shim.write_text(ENV_SHIM.format(dump=dump, python=sys.executable, server=FAKE_SERVER))
    shim.chmod(0o755)
    return shim, dump


def launches(tmp_path: Path, settings: dict | None = None) -> tuple[list[dict], list[dict], str]:
    """
    Boots a router over the shim, loads one model, and returns what was spawned

    Args:
        tmp_path (Path)         : scratch directory
        settings (dict | None)  : ROUTER overrides

    Returns:
        tuple: (idle supervisor launches, replica launches, router log tail)
    """
    shim, dump = write_shim(tmp_path)
    proc = boot_router(tmp_path, fake_cfg(llama_server=str(shim), settings=settings))
    try:
        # The first request follows the idle supervisor's launch at start, then
        # loads the model: one launch with an empty mask, one with the pinned mask.
        resp = httpx.post(
            f"{proc.base_url}/v1/chat/completions",
            json={"model": "FakeModel0-p2", "messages": [{"role": "user", "content": "hi"}]},
            timeout=60.0,
        )
        assert resp.status_code == 200, proc.tail_log()
        deadline = time.monotonic() + 10.0
        entries: list[dict] = []
        while time.monotonic() < deadline:
            entries = read_entries(dump)
            if any(e["cuda"] == "" for e in entries) and any(e["cuda"] == "0" for e in entries):
                break
            time.sleep(0.2)
        idle = [e for e in entries if e["cuda"] == ""]
        replicas = [e for e in entries if e["cuda"] == "0"]
        assert idle, f"idle supervisor never launched through the shim: {entries}"
        assert replicas, f"no replica launch recorded with the pinned mask: {entries}"
        return idle, replicas, proc.tail_log(200)
    finally:
        proc.stop()


def test_without_vulkan_map_the_vulkan_mask_is_inherited(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """No map: replicas get CUDA/HIP only and Vulkan picks its own device; idle hides all"""
    monkeypatch.delenv("GGML_VK_VISIBLE_DEVICES", raising=False)
    idle, replicas, _ = launches(tmp_path)
    assert idle[0]["hip"] == "" and idle[0]["vk"] == ""
    assert replicas[0]["hip"] == "0" and replicas[0]["vk"] == "unset"


def test_vulkan_map_translates_router_gpu_to_vulkan_index(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """VULKAN_DEVICES [1]: router GPU 0 is Vulkan1 for the replica, and the map is logged"""
    monkeypatch.delenv("GGML_VK_VISIBLE_DEVICES", raising=False)
    idle, replicas, log = launches(tmp_path, {"VULKAN_DEVICES": [1]})
    assert idle[0]["vk"] == ""
    assert replicas[0]["cuda"] == "0" and replicas[0]["hip"] == "0" and replicas[0]["vk"] == "1"
    assert "GPU 0 -> Vulkan1 (Fake dGPU" in log


def test_vulkan_map_missing_a_pinned_gpu_fails_startup(tmp_path: Path) -> None:
    """A map with no entry for a pinned GPU stops the router instead of guessing"""
    shim, _ = write_shim(tmp_path)
    with pytest.raises(RuntimeError, match="VULKAN_DEVICES"):
        boot_router(tmp_path, fake_cfg(llama_server=str(shim), settings={"VULKAN_DEVICES": []}))
