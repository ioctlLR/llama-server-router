"""
scripts/convert-config.py: the one-shot move from config.json + models.json + presets.ini

The converted set loads with the router's own loader, and each model's
generated preset carries the same effective options as its old section over
[*] (the script's --check, run here on the pre-P2.5 examples kept in
tests/fixtures/old-config); comment lines come across; a Strata model
references its engine JSON; an existing output is never overwritten unasked.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from config import load_config

pytestmark = pytest.mark.unit

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "convert-config.py"
OLD = REPO / "tests" / "fixtures" / "old-config"


def convert(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True, timeout=60)


def test_old_examples_convert_and_check(tmp_path: Path) -> None:
    """--check passes: every model's preset, instances, gpus and binary survive the conversion"""
    out = tmp_path / "new"
    run = convert("--config", str(OLD / "config.json"), "--presets", str(OLD / "presets.ini"), "--out", str(out), "--check")
    assert run.returncode == 0, run.stdout + run.stderr
    for mid in ("GPT-OSS-20B", "GLM-4.7-Flash", "Qwen3.8-27B", "Big-Model"):
        assert f"OK {mid}" in run.stdout
    # sections and entries for models config.json does not configure were unused: skipped, said so
    assert "[Qwen3-4B-Instruct]' not in config.json LLM; skipped" in run.stdout
    assert "'nex-n2.5-mini' not in config.json LLM; skipped" in run.stdout

    loaded = load_config(str(out / "router.toml"))
    big = loaded.models["Big-Model"]
    assert big.preset_items()["cram"] == "32768", "the model's own cram over [*]'s"
    assert big.preset_items()["ctk"] == "q4_0" and big.gpus == "all"
    assert loaded.models["Qwen3.8-27B"].openai.pricing is not None
    assert loaded.models["Qwen3.8-27B"].instances == 2

    text = (out / "models" / "Big-Model.toml").read_text()
    assert "# Long window and a cache that grows on most layers, so it gets its own cap" in text
    defaults = (out / "router.toml").read_text()
    assert "# Prompt cache. \"cram\" is the host-memory cap" in defaults
    assert "# cache-reuse = 256" in defaults


def test_strata_model_references_its_json_and_vulkan_map_moves_to_the_vulkan_engine(tmp_path: Path) -> None:
    """The deployed shape: a Vulkan default build with VULKAN_DEVICES, a ROCm override, a Strata model"""
    old = tmp_path / "old"
    old.mkdir()
    strata_cfg = old / "flash.json"
    strata_cfg.write_text(json.dumps({"model_name": "Flash", "args": ["--native", "/n.gguf"]}))
    (old / "config.json").write_text(json.dumps({
        "LLM": {"Dense": {"num_instance": 1, "gpus": [0]},
                "Moe": {"gpus": [0], "llama-server-executable": "/opt/llama/rocm/bin/llama-server"},
                "Flash": {"gpus": [0], "engine": "strata", "venv": "/opt/strata/.venv",
                          "strata-config": str(strata_cfg)}},
        "ROUTER": {"NUM_GPUS": 2, "VULKAN_DEVICES": [1]},
        "API-port": 11434, "LLM-base-port": 30000,
        "llama-server-executable": "/opt/llama/vulkan/bin/llama-server",
    }))
    (old / "presets.ini").write_text(
        "[*]\njinja = true\n\n[Dense]\nmodel = /d.gguf\nfa = on\n# commented\n#c = 400000\nc = 8192\n\n"
        "[Moe]\n; semicolon note\nmodel = /m.gguf\nkv-unified = true\n\n[Flash]\n\n")
    out = tmp_path / "new"
    run = convert("--config", str(old / "config.json"), "--presets", str(old / "presets.ini"), "--out", str(out), "--check")
    assert run.returncode == 0, run.stdout + run.stderr
    assert "VULKAN_DEVICES=[1] assigned to ['vulkan']" in run.stdout

    loaded = load_config(str(out / "router.toml"))
    assert loaded.engines["vulkan"].vulkan_devices == [1]
    assert loaded.engines["rocm"].vulkan_devices is None
    assert (loaded.models["Dense"].engine, loaded.models["Moe"].engine, loaded.models["Flash"].engine) == (
        "vulkan", "rocm", "strata")
    assert loaded.models["Dense"].preset_items() == {"jinja": "true", "model": "/d.gguf", "fa": "on", "c": "8192"}
    assert loaded.models["Flash"].strata.config == str(strata_cfg)
    dense = (out / "models" / "Dense.toml").read_text()
    assert "# commented\n#c = 400000\nc = 8192" in dense and 'fa = "on"' in dense
    assert "# semicolon note" in (out / "models" / "Moe.toml").read_text()


def test_existing_output_is_not_overwritten_without_force(tmp_path: Path) -> None:
    out = tmp_path / "new"
    out.mkdir()
    (out / "router.toml").write_text("# mine\n")
    run = convert("--config", str(OLD / "config.json"), "--presets", str(OLD / "presets.ini"), "--out", str(out))
    assert run.returncode == 1 and (out / "router.toml").read_text() == "# mine\n"
