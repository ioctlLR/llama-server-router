"""
Shared plumbing for the router-level contract tests: cfg builder, launcher, boot

The router boots for real (src/main.py subprocess, via core.harness.RouterProcess)
against the fake llama-server, so these tests see exactly what an API client sees.
"""

import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any, Callable

import pytest

from core.harness import RouterProcess, free_port, write_configs

REPO_ROOT = Path(__file__).resolve().parents[2]
FAKE_SERVER = REPO_ROOT / "tests" / "fake" / "llama_server.py"

# Fast polls, short timeouts: the fake answers instantly, so anything slower
# than this is a real hang and should fail the test, not paper over it.
FAST_SETTINGS = {
    "MAX_MODELS_PER_GPU": 1,
    "EVICTION_POLICY": "lru",
    "QUEUE_HEAD_GRACE": 0.0,
    "QUEUE_FORCE_LOAD_TIMEOUT": 86400.0,
    "HEALTH_CHECK_INTERVAL": 0.1,
    "HEALTH_CHECK_TIMEOUT": 15.0,
    "LOAD_POLL_INTERVAL": 0.1,
    "LOAD_POLL_TIMEOUT": 30.0,
    "UNLOAD_POLL_INTERVAL": 0.1,
    "UNLOAD_POLL_TIMEOUT": 30.0,
    "START_RETRIES": 1,
    "GRACEFUL_KILL_TIMEOUT": 1.0,
    "NUM_GPUS": 1,
    # P2.9 off: test_protections.py turns it on; the rest pin swap-at-once ordering.
    "EVICTION_COOLDOWN": 0.0,
    "EVICTION_GRACE": 0.0,
}


def launcher_script(work_dir: Path, executable: str | None = None) -> Path:
    """
    Writes a shim that makes the fake server answer llama-server's flags

    Args:
        work_dir (Path)               : directory to write the shim into
        executable (str | None)       : interpreter, defaults to this pytest's

    Returns:
        Path: the executable shim to name as the engine's binary
    """
    path = work_dir / "fake-llama-server.sh"
    exe = executable or sys.executable
    path.write_text(f'#!/bin/sh\nexec "{exe}" "{FAKE_SERVER}" "$@"\n')
    path.chmod(0o755)
    return path


def fake_cfg(llama_server: str | None = None, settings: dict[str, Any] | None = None) -> dict[str, Any]:
    """
    Builds a harness cfg for two fake models at two slots on one GPU

    Args:
        llama_server (str | None)     : shim path, filled in by boot_router if None
        settings (dict | None)        : overrides merged into router.toml's [router] table

    Returns:
        dict[str, Any]: a cfg ready for core.harness.write_configs
    """
    merged = dict(FAST_SETTINGS)
    merged.update(settings or {})
    return {
        "Router": {
            "host": "127.0.0.1",
            "api_port": 0,
            "llm_base_port": 0,
            "llama_server": llama_server or "fake-llama-server",
            "startup_timeout": 30.0,
            "shutdown_timeout": 15.0,
            "load_timeout": 30.0,
            "min_free_vram_mib": 0,
            "settings": merged,
        },
        "Presets": {"jinja": True, "fa": True, "ngl": 0},
        "Prompt": {"file": "prompt.txt", "variant": "[{index}]"},
        "Models": {
            "slot_counts": [2],
            "per_slot_ctx": 512,
            "model_0": {"id": "FakeModel0", "dir": "/models", "weights": "fake0.gguf",
                        "gpus": [0], "b": 512, "ub": 512},
            "model_1": {"id": "FakeModel1", "dir": "/models", "weights": "fake1.gguf",
                        "gpus": [0], "b": 512, "ub": 512},
        },
    }


class PatchedRouterProcess(RouterProcess):
    """
    RouterProcess with a hook to edit the generated router.toml and model files before boot

    Lets a test add a model the cfg builder cannot express (a model with no
    [args]), edit one's [openai] table or flip a [router] flag, without forking
    the harness (core.tomlw.edit rewrites a file through a dict).
    """

    def __init__(self, cfg: dict[str, Any], work_dir: Path,
                 patch: Callable[[Path, Path], None] | None = None,
                 stdin: Any = subprocess.DEVNULL, stdout: Any = None) -> None:
        super().__init__(cfg, work_dir)
        self._patch = patch
        # stdin decides what SIGHUP means to the router (a tty: hangup, else reload), so it is
        # /dev/null, as under systemd, unless a test hands it a terminal; stdout None is the log file.
        self._stdin = stdin
        self._stdout = stdout

    def start(self) -> None:
        """Generates router.toml and the model files, applies the patch, spawns and waits like the parent"""
        router_path, models_dir = write_configs(self.cfg, self.work_dir)
        if self._patch is not None:
            self._patch(router_path, models_dir)
        with open(router_path, "rb") as f:
            self.port = int(tomllib.load(f)["router"]["api_port"])
        env = dict(os.environ)
        env["ROUTER_CONFIG_PATH"] = str(router_path)
        env["MODELS_DIR"] = str(models_dir)
        env["ROUTER_HOST"] = self.host
        env["HISTORY_DB_PATH"] = str(self.work_dir / "monitor" / "history.db")
        self._log = open(self.log_path, "wb")
        self._proc = subprocess.Popen(
            [sys.executable, str(REPO_ROOT / "src" / "main.py")],
            cwd=str(REPO_ROOT),
            env=env,
            stdin=self._stdin,
            stdout=self._log if self._stdout is None else self._stdout,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        self._wait_ready()


def boot_router(work_dir: Path, cfg: dict[str, Any],
                patch: Callable[[Path, Path], None] | None = None,
                stdin: Any = subprocess.DEVNULL, stdout: Any = None) -> PatchedRouterProcess:
    """
    Boots a router on free ports over the fake llama-server shim

    Args:
        work_dir (Path)   : scratch directory for configs, logs and the history DB
        cfg (dict)        : cfg from fake_cfg (ports are assigned here)
        patch (Callable)  : called with (router.toml, models directory) before spawn
        stdin             : the router's stdin (default /dev/null; a pty makes SIGHUP a hangup)
        stdout            : the router's stdout and stderr (default: the log file)

    Returns:
        RouterProcess: the running router; the caller must stop() it
    """
    cfg = json.loads(json.dumps(cfg))
    cfg["Router"]["api_port"] = free_port()
    cfg["Router"]["llm_base_port"] = free_port()
    if cfg["Router"]["llama_server"] == "fake-llama-server":
        cfg["Router"]["llama_server"] = str(launcher_script(work_dir))
    proc = PatchedRouterProcess(cfg, work_dir, patch, stdin=stdin, stdout=stdout)
    proc.start()
    return proc


@pytest.fixture(scope="module")
def fake_router(tmp_path_factory: pytest.TempPathFactory) -> RouterProcess:
    """
    One router over the fake llama-server, shared by the module's client tests
    """
    work_dir = tmp_path_factory.mktemp("fake-router")
    proc = boot_router(work_dir, fake_cfg())
    try:
        yield proc
    finally:
        proc.stop()