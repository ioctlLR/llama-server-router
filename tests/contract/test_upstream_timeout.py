"""
The forward timeouts are router tunables (UPSTREAM_READ_TIMEOUT, UPSTREAM_STREAM_READ_TIMEOUT)

A stream that goes longer than UPSTREAM_STREAM_READ_TIMEOUT without a chunk ends
with an SSE error event, well before the engine would have finished.
"""
from __future__ import annotations

import time
from pathlib import Path

import httpx

from core import tomlw
from core.fake_boot import boot_router, fake_cfg

MODEL = "FakeModel0-p2"
CHAT = {"model": MODEL, "messages": [{"role": "user", "content": "ping"}], "stream": True}


def _slow_engine_short_timeout(router_path: Path, models_dir: Path) -> None:
    tomlw.edit(router_path, lambda d: d["router"].__setitem__("UPSTREAM_STREAM_READ_TIMEOUT", 0.3))
    for model_file in models_dir.glob("*.toml"):
        # fake-stream-s 6 puts ~2 s between chunks, far past the 0.3 s read timeout
        tomlw.edit(model_file, lambda d: d["args"].__setitem__("fake-stream-s", 6))


def test_a_silent_stream_ends_at_the_stream_read_timeout(tmp_path: Path) -> None:
    proc = boot_router(tmp_path, fake_cfg(), patch=_slow_engine_short_timeout)
    try:
        start = time.monotonic()
        with httpx.stream("POST", f"{proc.base_url}/v1/chat/completions", json=CHAT, timeout=60.0) as resp:
            body = b"".join(resp.iter_bytes()).decode()
        took = time.monotonic() - start
        assert '"error"' in body, body
        assert took < 5.0, f"the stream ran {took:.1f} s; the 6 s fake engine should have been cut off"
    finally:
        proc.stop()
