"""
Engine-level environment variables the router hands its llama-server children

An [engines.<name>] env table sets variables on every process the router
spawns for that engine, over the router's own environment. The per-replica
GPU masks (CUDA_VISIBLE_DEVICES, HIP_VISIBLE_DEVICES, and
GGML_VK_VISIBLE_DEVICES when vulkan_devices is set) are refused in env:
they are the router's to assign, and a mask key in env is a ConfigError at
load. A shim that records its environment before exec'ing the fake server
proves the env reaches the replica and the masks always win.
"""

import json
import sys
import time
from pathlib import Path

import httpx
import pytest

from core import tomlw
from core.fake_boot import FAKE_SERVER, boot_router, fake_cfg

pytestmark = pytest.mark.contract

ENV_SHIM = """#!/bin/sh
port=""
args="$@"
while [ $# -gt 0 ]; do
    if [ "$1" = "--port" ]; then port="$2"; shift 2; else shift; fi
done
if [ -n "$port" ]; then
    printf '%s\\n' "{{\\"port\\": \\"$port\\", \\"cuda\\": \\"$CUDA_VISIBLE_DEVICES\\", \\"hip\\": \\"$HIP_VISIBLE_DEVICES\\", \\"vk\\": \\"${{GGML_VK_VISIBLE_DEVICES-unset}}\\", \\"engine\\": \\"${{ROUTER_TEST_ENGINE_ENV-unset}}\\"}}" >> "{dump}"
fi
exec "{python}" "{server}" $args
"""


def read_entries(dump: Path) -> list[dict]:
    """Reads the shim's recorded launches, tolerating partially written lines"""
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
    """Writes the env-recording shim; returns (shim_path, dump_path)"""
    dump = tmp_path / "env-dump.jsonl"
    shim = tmp_path / "env-recording-llama-server.sh"
    shim.write_text(ENV_SHIM.format(dump=dump, python=sys.executable, server=FAKE_SERVER))
    shim.chmod(0o755)
    return shim, dump


def env_patch(env: dict[str, str], vulkan: list[int] | None = None):
    """A boot patch setting the engine's env table (and optionally vulkan_devices)"""
    def patch(router_path: Path, _models_dir: Path) -> None:
        tomlw.edit(router_path, lambda d: d["engines"]["llama"].__setitem__("env", env))
        if vulkan is not None:
            tomlw.edit(router_path, lambda d: d["engines"]["llama"].__setitem__("vulkan_devices", vulkan))
    return patch


def boot_and_load(tmp_path: Path, env: dict[str, str], vulkan: list[int] | None = None) -> list[dict]:
    """Boots a router with the given engine env, loads one model, returns replica entries"""
    shim, dump = write_shim(tmp_path)
    proc = boot_router(tmp_path, fake_cfg(llama_server=str(shim)), patch=env_patch(env, vulkan))
    try:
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
            if any(e.get("cuda") == "0" for e in entries):
                break
            time.sleep(0.2)
        replicas = [e for e in entries if e.get("cuda") == "0"]
        assert replicas, f"no replica launch recorded: {entries}"
        return replicas
    finally:
        proc.stop()


def test_engine_env_reaches_the_replica(tmp_path: Path) -> None:
    """An engine env variable is visible in the spawned replica's environment"""
    replicas = boot_and_load(tmp_path, {"ROUTER_TEST_ENGINE_ENV": "from-engine"})
    assert replicas[0]["engine"] == "from-engine"


def test_the_router_mask_wins_over_its_own_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The router's per-replica GPU masks override its own environment and the engine env"""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "7")
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "7")
    replicas = boot_and_load(tmp_path, {"ROUTER_TEST_ENGINE_ENV": "from-engine"})
    assert replicas[0]["cuda"] == "0"
    assert replicas[0]["hip"] == "0"
    assert replicas[0]["engine"] == "from-engine"


@pytest.mark.parametrize(
    "env, vulkan, refused",
    [
        pytest.param({"CUDA_VISIBLE_DEVICES": "1"}, None, True, id="cuda-mask-refused"),
        pytest.param({"HIP_VISIBLE_DEVICES": "1"}, None, True, id="hip-mask-refused"),
        pytest.param({"GGML_VK_VISIBLE_DEVICES": "1"}, [0], True, id="vk-mask-refused-with-vulkan"),
        pytest.param({"GGML_VK_VISIBLE_DEVICES": "1"}, None, False, id="vk-mask-accepted-without-vulkan"),
        pytest.param({"LLAMA_API_KEY": "k"}, None, True, id="engine-key-refused"),
    ],
)
def test_a_mask_key_in_engine_env_is_refused_at_load(
    tmp_path: Path, env: dict[str, str], vulkan: list[int] | None, refused: bool
) -> None:
    """A GPU mask key in engine env is a ConfigError at load; GGML_VK is only a mask when vulkan_devices is set"""
    if refused:
        shim, _ = write_shim(tmp_path)
        with pytest.raises(RuntimeError) as err:
            boot_router(tmp_path, fake_cfg(llama_server=str(shim)), patch=env_patch(env, vulkan))
        key = next(iter(env))
        assert f"engines.llama.env.{key}" in str(err.value)
        assert "router.toml" in str(err.value)
    else:
        # Without a Vulkan map the router leaves GGML_VK_VISIBLE_DEVICES alone, so env may set it.
        replicas = boot_and_load(tmp_path, env, vulkan)
        assert replicas[0]["vk"] == "1"
