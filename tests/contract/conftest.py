"""
Contract tests: the real router (src/main.py subprocess) over the fake llama-server

The boot plumbing and the module-scoped fake_router fixture live in
core.fake_boot; importing the fixture here registers it for this directory.
"""

from core.fake_boot import fake_router  # noqa: F401  (pytest fixture)
