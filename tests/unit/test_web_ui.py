"""
The router's own web UIs: what /chat and /dash ask for, and the borrowed files' notice

P2.8-1's exit: /chat and /dash make no /instance request (they read the
router's /status and talk to /v1/*), so P2.8-2 can delete the proxy. Every
URL their scripts fetch must be one the router serves. The chat and the
replica panels start from Strata's MIT web app, so each borrowed file keeps
its notice and names the version it was copied from.
"""

import json
import re
import shutil
import subprocess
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
BORROWED = [SRC / "chat" / "assets" / "app.js", SRC / "chat" / "assets" / "history.js", SRC / "chat" / "assets" / "app.css",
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


def test_dash_reads_the_footprint_fields() -> None:
    """The popover's footprint block reads the /status fields; renderReplicas puts it in both branches"""
    fp = (SRC / "dash" / "assets" / "js" / "footprint.js").read_text()
    for field in ("projected_vram_mib", "measured_vram_p95_mib", "correction", "unattributed", "used_mib", "total_mib"):
        assert field in fp, f"footprint.js does not read {field}"
    assert "footprintBlock" in (SRC / "dash" / "assets" / "js" / "replicas.js").read_text()


def test_dash_model_rows_show_the_footprint() -> None:
    """P3-8's card: the model rows show the footprint too, not only the popover

    The popover opens only for a model with replicas (index.html's details
    button is disabled on `!m.replicas`), so without the footprint on the row
    an unloaded model's projection, and its measured p95 and correction as
    history, are never shown (P3-8 review 1)."""
    app = (SRC / "dash" / "assets" / "js" / "app.js").read_text()
    rows = app[app.index("const rows = computed("):]
    rows = rows[:rows.index("\n    });\n")]
    html = (SRC / "dash" / "index.html").read_text()
    rows_html = html[html.index('class="model-row'):html.index("rp-pop-backdrop")]
    assert "footprint" in rows or "footprint" in rows_html.lower(), \
        "the /dash model rows read no footprint from /status"


def test_dash_footprint_line_keeps_its_width_when_unloaded() -> None:
    """An unloaded row's footprint line is no wider than a loaded one's (P3-8 review 2)

    The model column is 268 px wide. Rendered over the fake, the unloaded
    line's ' (last window)' suffix overflows it by 10 px with dashes and by
    58 px with 18.4 GiB / 19.7 GiB / x1.07, so the correction is clipped at
    the card edge. The dim class and the title already mark the history; the
    line's text must not grow with it."""
    html = (SRC / "dash" / "index.html").read_text()
    start = html.index("m.footprint.history")
    line = html[html.rindex("<div", 0, start):html.index("</div>", start)]
    texts = re.findall(r"\{\{(.*?)\}\}", line, re.S)
    assert texts, "no footprint line found in index.html"
    for expr in texts:
        assert "history" not in expr, f"the footprint line's text changes when unloaded: {{{{{expr.strip()}}}}}"


def _history(messages: list[dict], pending: int | None = None) -> list[dict]:
    """Runs history.js's apiMessages under node (pending: the index of the answer being asked for now)"""
    script = ("const h = require(process.argv[1]); const d = JSON.parse(process.argv[2]);"
              "const p = d.pending === null ? null : d.messages[d.pending];"
              "console.log(JSON.stringify(h.apiMessages(d.messages, p, (m) => m.text)));")
    out = subprocess.run(["node", "-e", script, str(SRC / "chat" / "assets" / "history.js"),
                          json.dumps({"messages": messages, "pending": pending})],
                         capture_output=True, text=True, check=True, timeout=30)
    return json.loads(out.stdout)


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node to run the page's script")
def test_history_alternates_after_a_failed_reply() -> None:
    """A failed answer is left out with its question; a stopped one goes back, empty; the pending one is not history"""
    u = lambda t: {"role": "user", "text": t}
    msgs = [u("one"), {"role": "assistant", "text": "first"},
            u("two"), {"role": "assistant", "text": "", "error": "409 model_leased"},
            u("three"), {"role": "assistant", "text": "", "stopped": True, "reasoning": "hm"},
            u("four"), {"role": "assistant", "text": ""}]
    sent = _history(msgs, pending=7)
    assert [m["role"] for m in sent] == ["user", "assistant", "user", "assistant", "user"]
    assert [m["content"] for m in sent] == ["one", "first", "three", "", "four"]
    assert sent[3]["reasoning_content"] == "hm"
    roles = [m["role"] for m in sent]
    assert all(a != b for a, b in zip(roles, roles[1:])), "two turns of one role in a row"
