"""
The router's own web UIs: what /chat and /dash ask for, and the borrowed files' notice

P2.8-1's exit: /chat and /dash make no /instance request (they read the
router's /status and talk to /v1/*), so P2.8-2 can delete the proxy. Every
URL their scripts fetch must be one the router serves. The chat and the
replica panels start from Strata's MIT web app, so each borrowed file keeps
its notice and names the version it was copied from.
"""

import re
from pathlib import Path

import pytest
from starlette.routing import Mount

import api
import routes

pytestmark = pytest.mark.unit

SRC = Path(__file__).resolve().parents[2] / "src"
PAGES = {
    "chat": [SRC / "chat" / "index.html", *sorted((SRC / "chat" / "assets").glob("*.js"))],
    "dash": [SRC / "dash" / "index.html", *sorted((SRC / "dash" / "assets" / "js").glob("*.js"))],
}
BORROWED = [SRC / "chat" / "assets" / "app.js", SRC / "chat" / "assets" / "app.css",
            SRC / "chat" / "assets" / "sprite.svg", SRC / "dash" / "assets" / "js" / "replicas.js",
            SRC / "dash" / "assets" / "css" / "replicas.css"]
FETCH = re.compile(r"""(?:fetch|getJson)\(\s*[`'"]([^`'"]*)""")


def _served(path: str) -> bool:
    """True when a route other than the catch-all (or a static mount) serves this path's prefix"""
    for route in api.app.routes:
        if isinstance(route, Mount):
            if path.startswith(route.path + "/"):
                return True
            continue
        pattern = getattr(route, "path", "")
        if pattern == "/{full_path:path}":
            continue
        regex = "^" + re.sub(r"\{[^}]+\}", "[^/]+", pattern) + "$"
        if re.match(regex, path):
            return True
    return False


@pytest.mark.parametrize("page", sorted(PAGES))
def test_the_ui_never_reaches_a_replica(page: str) -> None:
    """No /instance/ URL anywhere in the page or its scripts"""
    for f in PAGES[page]:
        assert "/instance" not in f.read_text(), f"{f.relative_to(SRC)} still names /instance"


@pytest.mark.parametrize("page", sorted(PAGES))
def test_every_fetch_is_a_router_route(page: str) -> None:
    """Each fetch() literal is a route of the router's own, or an inference path of its route table"""
    seen = []
    for f in PAGES[page]:
        for url in FETCH.findall(f.read_text()):
            path = url.split("?")[0].split("${")[0]
            if not path.startswith("/"):
                continue # a variable (api.js's getJson(url)); its callers' literals are checked
            seen.append(path)
            if path.endswith("/"):
                assert any(getattr(r, "path", "").startswith(path) for r in api.app.routes), (f.name, url)
            else:
                assert _served(path) or path in routes.INFERENCE, (f.name, url)
    assert seen, f"no fetch found in {page}"


def test_borrowed_files_keep_strata_notice() -> None:
    """MIT notice and the version copied, in every borrowed file; the full license in NOTICE.md"""
    for f in BORROWED:
        head = f.read_text()[:2000]
        assert "Niko1221 and the Strata contributors" in head, f.name
        assert "MIT" in head and "0.1.41" in head and "fb58e0db" in head, f.name
    notice = (SRC / "chat" / "assets" / "NOTICE.md").read_text()
    assert "Permission is hereby granted, free of charge" in notice and "fb58e0db" in notice
