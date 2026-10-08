"""
The GPU mask the router hands its llama-server children

CUDA_VISIBLE_DEVICES, HIP_VISIBLE_DEVICES and GGML_VK_VISIBLE_DEVICES must
agree: the pinned mask for replicas, empty for the idle metadata supervisor.
A shim that records its environment before exec'ing the fake server proves it.
"""

import json
import time
from pathlib import Path

import httpx
import pytest

from core.fake_boot import RouterProcess, boot_router, fake_cfg

pytestmark = pytest.mark.contract

ENV_SHIM = """#!/bin/sh
port=""
args="$@"
while [ $# -gt 0 ]; do
    if [ "$1" = "--port" ]; then port="$2"; shift 2; else shift; fi
done
printf '%s\\n' "{{\\"port\\": \\"$port\\", \\"cuda\\": \\"$CUDA_VISIBLE_DEVICES\\", \\"hip\\": \\"$HIP_VISIBLE_DEVICES\\", \\"vk\\": \\"$GGML_VK_VISIBLE_DEVICES\\"}}" >> "{dump}"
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


def test_replicas_and_idle_supervisor_get_matching_gpu_masks(tmp_path: Path) -> None:
    """Idle supervisor: all three masks empty. Loaded replica: all three the pinned mask"""
    from core.fake_boot import FAKE_SERVER

    dump = tmp_path / "env-dump.jsonl"
    shim = tmp_path / "env-recording-llama-server.sh"
    shim.write_text(ENV_SHIM.format(dump=dump, python=__import__("sys").executable,
                                    server=FAKE_SERVER))
    shim.chmod(0o755)

    proc = boot_router(tmp_path, fake_cfg(llama_server=str(shim)))
    try:
        # The first request reconciles the idle metadata supervisor, then loads
        # the model: one launch with an empty mask, one with the pinned mask.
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
        assert idle[0]["hip"] == "" and idle[0]["vk"] == ""
        assert replicas[0]["hip"] == "0" and replicas[0]["vk"] == "0"
    finally:
        proc.stop()