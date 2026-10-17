"""
Only the router can talk to a replica

Each replica listens on loopback and wants the key the router draws at start
(LLAMA_API_KEY / STRATA_API_KEY in its environment), which the router sends on
its own calls and the dashboard's /instance/{port}/ proxy adds. A client's own
Authorization is the router's business and is not forwarded, and a
client-chosen id_slot is stripped: on a shared replica it would evict another
client's KV.
"""

from pathlib import Path

import httpx
import pytest

from core.fake_boot import boot_router, fake_cfg

pytestmark = pytest.mark.contract

CHAT = {"model": "FakeModel0-p2", "messages": [{"role": "user", "content": "ping"}]}


def test_a_replica_refuses_everyone_but_the_router(tmp_path: Path) -> None:
    """Straight to the replica's port is a 401; through the router, and through /instance/{port}/, it answers"""
    proc = boot_router(tmp_path, fake_cfg())
    try:
        chat = httpx.post(f"{proc.base_url}/v1/chat/completions", json=CHAT,
                          headers={"Authorization": "Bearer a-client-key"}, timeout=60.0)
        assert chat.status_code == 200, proc.tail_log()
        assert chat.json()["fake_received"]["id_slot"] is False

        port = next(iter(httpx.get(f"{proc.base_url}/router", timeout=10.0).json()["instances"]))
        direct = httpx.get(f"http://127.0.0.1:{port}/props", params={"model": "FakeModel0-p2"}, timeout=10.0)
        assert direct.status_code == 401
        assert httpx.get(f"http://127.0.0.1:{port}/health", timeout=10.0).status_code == 200, "health stays open"

        proxied = httpx.get(f"{proc.base_url}/instance/{port}/props", params={"model": "FakeModel0-p2"},
                            headers={"Authorization": "Bearer a-client-key"}, timeout=10.0)
        assert proxied.status_code == 200 and proxied.json()["model_alias"] == "FakeModel0-p2"
    finally:
        proc.stop()


def test_a_client_chosen_slot_is_stripped(tmp_path: Path) -> None:
    """id_slot never reaches the replica"""
    proc = boot_router(tmp_path, fake_cfg())
    try:
        chat = httpx.post(f"{proc.base_url}/v1/chat/completions", json={**CHAT, "id_slot": 1}, timeout=60.0)
        assert chat.status_code == 200, proc.tail_log()
        assert chat.json()["fake_received"]["id_slot"] is False
    finally:
        proc.stop()
