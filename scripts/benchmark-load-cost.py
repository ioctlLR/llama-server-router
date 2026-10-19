#!/usr/bin/env python3
"""
P3.5 reload cost: warm and cold unload/load cycles per model, and the cost table from the router's own rows

Per model, the script loads it once (a prime, not counted), then runs
--cycles rounds of a warm cycle (POST /models/unload, POST /models/load) and,
for an mmap'd llama.cpp model (load mode unset, auto, mmap or mmap+mlock), a
cold cycle: unload, POSIX_FADV_DONTNEED on the model's files
(pagecache.model_files, so a split GGUF's every shard), then load. It
signals no process: the router's admin routes do every unload and load.

The numbers are the router's, never the script's: after each operation it
reads back the row the operation wrote (GET /router/loads, trigger
explicit; GET /router/unloads, trigger unload), matched by row id. A load's
cost is total_s - wait_s, the wait for the GPUs' lock taken out, so a load
that queued behind someone's generation is not charged for it.

Residency, not the cycle's intent, classes a row: for an mmap'd llama.cpp
model a row whose files were >= 90% in the page cache at the decision is
warm, <= 10% cold, else partial (a drop that did not take, on tmpfs say,
shows up as a warm "cold" cycle and a warning), and unread when the router
could not read the files at all. For Strata and a
load-mode none model, residency is not a cost signal (Strata does not leave
its weights in the page cache; load-mode none reads them in), so their rows
are classed "any" and the table says so.

Progress goes to stderr and the table to stdout. The table, per engine (the config's engine name) and model: the loads, the
median cost and its range, seconds per GiB of the model's files, the
median spawn_s, load_s, evict_s and wait_s, and the median kill_s of the
model's unloads; then per engine and class the median cost and s/GiB.
--report-only builds the same table from every ok row the router already
has that carries wait_s (rows from before the split have none and are
skipped), without loading anything.

RUNNING the cycles takes the GPU for the duration and swaps out whatever
else shares a model's GPUs; a model a lease pins elsewhere answers 409 and
its cycles are reported failed. It needs an admin key (ROUTER_API_KEY) and
read access to the model files and the config. Its own residency check is
truthful only for files it owns or could write (the kernel's rule for
mincore), so run it as the user that owns the weights.

Usage:
    scripts/benchmark-load-cost.py [--instance-url URL] [--config PATH] [--cycles N]
                                   [--output-dir DIR] [--report-only] [MODEL ...]
"""

# No ``from __future__ import annotations``: the tests load this module with
# importlib without registering it in sys.modules (see scripts/fit-diff.py).
import argparse
import json
import os
import ssl
import statistics
import sys
import time
import urllib.error
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from config import ConfigError, LoadedConfig, load_config  # noqa: E402
import pagecache  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
REQUEST_TIMEOUT = 900 # a cold Strata load is ~30 s; a load stuck behind the queue can be far longer
WARM_AT = 0.9 # residency fraction at or above which a row is warm
COLD_AT = 0.1 # at or below which it is cold
MMAP_MODES = (None, "auto", "mmap", "mmap+mlock") # footprint.estimate's rule for mapped host-side weights
GIB = 1024 ** 3

# (method, path with query, JSON body or None) -> (status, decoded JSON or the raw text)
Http = Callable[[str, str, dict[str, Any] | None], tuple[int, Any]]


def say(msg: str) -> None:
    """Progress and warnings, on stderr: stdout is the table"""
    print(f"[load-cost] {msg}", file=sys.stderr, flush=True)


def urllib_http(base_url: str, api_key: str | None) -> Http:
    """The production Http: urllib against base_url, the key as a bearer token"""
    auth = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    ctx = ssl._create_unverified_context() if base_url.startswith("https") else None

    def call(method: str, path: str, body: dict[str, Any] | None) -> tuple[int, Any]:
        data = json.dumps(body).encode() if body is not None else None
        req = Request(f"{base_url}{path}", data=data, method=method,
                      headers={"Content-Type": "application/json", **auth})
        try:
            with urlopen(req, timeout=REQUEST_TIMEOUT, context=ctx) as resp:
                status, raw = resp.status, resp.read()
        except urllib.error.HTTPError as exc:
            status, raw = exc.code, exc.read()
        try:
            return status, json.loads(raw)
        except ValueError:
            return status, raw.decode(errors="replace")

    return call


def is_mmapped(config: LoadedConfig, model: str) -> bool:
    """Whether the model's host-side weights are mapped, so its page-cache residency prices a reload"""
    cfg = config.models[model]
    return not cfg.is_strata and cfg.facts.load_mode in MMAP_MODES


def residency_class(row: dict[str, Any], mmapped: bool) -> str:
    """warm / cold / partial by the row's residency at the decision; "any" where residency is no signal

    "unread" when the router measured no bytes (its files missing or unreadable to it).
    """
    if not mmapped:
        return "any"
    total = row.get("cache_total_bytes") or 0
    if not total:
        return "unread"
    frac = (row.get("cache_resident_bytes") or 0) / total
    return "warm" if frac >= WARM_AT else "cold" if frac <= COLD_AT else "partial"


def cost(row: dict[str, Any]) -> float:
    """A load's own cost: decision to ready, the wait for the GPUs' lock taken out"""
    return row["total_s"] - (row.get("wait_s") or 0.0)


class Rows:
    """Reads the router's loads and unloads rows, and the ones an operation adds"""

    def __init__(self, http: Http) -> None:
        self.http = http

    def all(self, table: str, model: str = "") -> list[dict[str, Any]]:
        """Every row of /router/<table> (loads or unloads), newest first"""
        status, body = self.http("GET", f"/router/{table}?model={model}&limit=0", None)
        if status != 200 or not isinstance(body, list):
            raise RuntimeError(f"GET /router/{table}: {status} {body}")
        return body

    def last_id(self, table: str, model: str) -> int:
        status, body = self.http("GET", f"/router/{table}?model={model}&limit=1", None)
        if status != 200 or not isinstance(body, list):
            raise RuntimeError(f"GET /router/{table}: {status} {body}")
        return body[0]["id"] if body else 0

    def added(self, table: str, model: str, after: int, trigger: str) -> dict[str, Any] | None:
        """The newest row of model with the trigger and an id past after: the one the operation wrote"""
        status, body = self.http("GET", f"/router/{table}?model={model}&limit=20", None)
        if status != 200 or not isinstance(body, list):
            raise RuntimeError(f"GET /router/{table}: {status} {body}")
        return next((r for r in body if r["id"] > after and r["trigger"] == trigger), None)


def cycle(http: Http, rows: Rows, model: str, kind: str, files: list[Path],
          drop: Callable[[list[Path]], list[str]],
          residency: Callable[[list[Path]], tuple[int, int, list[str]]]) -> dict[str, Any]:
    """
    One unload/load cycle of model; kind "cold" drops its files from the page cache in between

    Returns:
        {model, kind, unload: row | None, load: row | None, resident_before: fraction | None, error}
    """
    rec: dict[str, Any] = {"model": model, "kind": kind, "unload": None, "load": None,
                           "resident_before": None, "error": None}
    before = rows.last_id("unloads", model)
    status, body = http("POST", "/models/unload", {"model": model})
    if status != 200 or not (isinstance(body, dict) and body.get("success")):
        rec["error"] = f"unload: {status} {body}"
        return rec
    rec["unload"] = rows.added("unloads", model, before, "unload")
    if kind == "cold":
        missing = drop(files)
        if missing:
            say(f"{model}: could not drop {missing}")
    if files:
        resident, total, _missing = residency(files)
        rec["resident_before"] = resident / total if total else None
    before = rows.last_id("loads", model)
    status, body = http("POST", "/models/load", {"model": model})
    rec["load"] = rows.added("loads", model, before, "explicit")
    if status != 200 or not (isinstance(body, dict) and body.get("success")):
        rec["error"] = f"load: {status} {body}"
    elif rec["load"] is None:
        rec["error"] = "load: no loads row (was it still resident?)"
    return rec


def run(http: Http, config: LoadedConfig, models: list[str], cycles: int,
        drop: Callable[[list[Path]], list[str]] = pagecache.drop_cache,
        residency: Callable[[list[Path]], tuple[int, int, list[str]]] = pagecache.resident_bytes,
        ) -> list[dict[str, Any]]:
    """The cycles, model by model: a prime load, then cycles x (warm, and cold for an mmap'd model)"""
    rows = Rows(http)
    out: list[dict[str, Any]] = []
    for model in models:
        files = pagecache.model_files(model, config)
        kinds = ("warm", "cold") if is_mmapped(config, model) else ("warm",)
        say(f"{model}: prime load, then {cycles} x {'/'.join(kinds)} ({len(files)} file(s))")
        status, body = http("POST", "/models/load", {"model": model})
        if status != 200 or not (isinstance(body, dict) and body.get("success")):
            say(f"{model}: prime load failed ({status} {body}); skipping it")
            out.append({"model": model, "kind": "prime", "unload": None, "load": None,
                        "resident_before": None, "error": f"prime load: {status} {body}"})
            continue
        for i in range(cycles):
            for kind in kinds:
                rec = cycle(http, rows, model, kind, files, drop, residency)
                rec["cycle"] = i
                out.append(rec)
                load = rec["load"]
                if rec["error"]:
                    say(f"{model} {kind} #{i}: {rec['error']}")
                elif load is not None:
                    got = residency_class(load, is_mmapped(config, model))
                    if kind == "cold" and got not in ("cold", "unread"):
                        say(f"{model} cold #{i}: the drop did not take, residency read {got} at the decision")
                    kill = (rec["unload"] or {}).get("kill_s")
                    say(f"{model} {kind} #{i} ({got}): cost {cost(load):.2f}s (total {load['total_s']:.2f}, "
                        f"wait {load.get('wait_s') or 0:.2f}), kill {_fmt(kill)}s")
    return out


def _median(values: list[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return statistics.median(present) if present else None


def _fmt(value: float | None, digits: int = 2) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def cost_table(loads: list[dict[str, Any]], unloads: list[dict[str, Any]], config: LoadedConfig) -> str:
    """
    The Markdown cost table: per engine and model and class, then per engine and class

    Takes ok loads rows that carry wait_s, and ok unloads rows; a model the
    config no longer has is listed under its row's engine type.
    """
    usable = [r for r in loads if r.get("outcome") == "ok" and r.get("wait_s") is not None
              and r.get("total_s") is not None]

    def engine_of(model: str, row: dict[str, Any]) -> str:
        return config.models[model].engine if model in config.models else row.get("engine", "?")

    def mmapped(model: str) -> bool:
        return model in config.models and is_mmapped(config, model)

    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for r in usable:
        key = (engine_of(r["model"], r), r["model"], residency_class(r, mmapped(r["model"])))
        groups.setdefault(key, []).append(r)
    kills: dict[str, list[float | None]] = {}
    for u in unloads:
        if u.get("outcome") == "ok":
            kills.setdefault(u["model"], []).append(u.get("kill_s"))

    def per_gib(rs: list[dict[str, Any]]) -> float | None:
        return _median([cost(r) / (r["cache_total_bytes"] / GIB) if r.get("cache_total_bytes") else None
                        for r in rs])

    lines = [
        "| engine | model | class | loads | cost s (median) | min-max | s/GiB | spawn_s | load_s | evict_s "
        "| wait_s | kill_s |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for (engine, model, cls), rs in sorted(groups.items()):
        costs = [cost(r) for r in rs]
        lines.append(
            f"| {engine} | {model} | {cls} | {len(rs)} | {_fmt(statistics.median(costs))} "
            f"| {_fmt(min(costs))}-{_fmt(max(costs))} | {_fmt(per_gib(rs))} "
            f"| {_fmt(_median([r.get('spawn_s') for r in rs]))} | {_fmt(_median([r.get('load_s') for r in rs]))} "
            f"| {_fmt(_median([r.get('evict_s') for r in rs]))} | {_fmt(_median([r.get('wait_s') for r in rs]))} "
            f"| {_fmt(_median(kills.get(model, [])))} |")
    by_engine: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for (engine, _model, cls), rs in groups.items():
        by_engine.setdefault((engine, cls), []).extend(rs)
    lines += ["", "| engine | class | loads | models | cost s (median) | s/GiB |", "|---|---|---|---|---|---|"]
    for (engine, cls), rs in sorted(by_engine.items()):
        lines.append(f"| {engine} | {cls} | {len(rs)} | {len({r['model'] for r in rs})} "
                     f"| {_fmt(statistics.median([cost(r) for r in rs]))} | {_fmt(per_gib(rs))} |")
    skipped = len([r for r in loads if r.get("outcome") == "ok"]) - len(usable)
    lines += ["", f"cost = total_s - wait_s. Class: page-cache residency of the model's files at the decision "
                  f"(warm >= {WARM_AT:.0%}, cold <= {COLD_AT:.0%}); \"any\": residency is no cost signal "
                  f"(Strata, load-mode none). kill_s: the model's unloads."]
    if skipped:
        lines.append(f"{skipped} ok load row(s) without wait_s (recorded before the split) left out.")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None, *, http: Http | None = None,
         drop: Callable[[list[Path]], list[str]] = pagecache.drop_cache,
         residency: Callable[[list[Path]], tuple[int, int, list[str]]] = pagecache.resident_bytes) -> int:
    """
    The command line

    Returns:
        int: 0 when every cycle recorded its rows, 1 when any failed, 2 for a
        config or usage error, or a router that cannot be read (nothing run)
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--instance-url", default="http://127.0.0.1:11434", help="the router's base URL")
    parser.add_argument("--config", default=os.environ.get("ROUTER_CONFIG_PATH")
                        or str(REPO / "configs" / "router.toml"))
    parser.add_argument("--cycles", type=int, default=3, help="rounds per model (default 3)")
    parser.add_argument("--output-dir", default=str(REPO / "outputs"),
                        help="where the run's JSON and table are written (default outputs/)")
    parser.add_argument("--report-only", action="store_true",
                        help="build the table from the rows the router has; load nothing")
    parser.add_argument("models", nargs="*", help="the model ids (default: every configured model)")
    args = parser.parse_args(argv)
    if args.cycles < 1:
        parser.error("--cycles must be at least 1")
    try:
        config = load_config(args.config)
    except ConfigError as exc:
        say(f"config: {exc}")
        return 2
    models = args.models or list(config.models)
    unknown = [m for m in models if m not in config.models]
    if unknown:
        say(f"unknown model id(s): {unknown}")
        return 2
    http = http or urllib_http(args.instance_url.rstrip("/"), os.environ.get("ROUTER_API_KEY"))
    rows = Rows(http)

    if args.report_only:
        try:
            loads = [r for r in rows.all("loads") if not args.models or r["model"] in models]
            unloads = [r for r in rows.all("unloads") if not args.models or r["model"] in models]
        except RuntimeError as exc:
            say(str(exc))
            return 2
        print(cost_table(loads, unloads, config), end="")
        return 0

    status, body = http("GET", "/router/leases", None)
    if status != 200:
        say(f"GET /router/leases: {status} {body} (ROUTER_API_KEY set to an admin key?)")
        return 2
    granted = [l for l in body.get("leases", []) if l.get("state") == "granted"]
    for lease in granted:
        say(f"warning: {lease.get('holder')} holds a lease on {lease.get('model')}; "
            "a load that would evict it answers 409")
    status, body = http("GET", "/status?stats=0", None)
    resident_at_start = sorted(m for m, v in (body.get("models", {}) if status == 200 else {}).items()
                               if v.get("state") == "ready")

    started = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    try:
        records = run(http, config, models, args.cycles, drop, residency)
    except RuntimeError as exc:
        say(str(exc))
        return 2
    loads = [r["load"] for r in records if r["load"] is not None]
    unloads = [r["unload"] for r in records if r["unload"] is not None]
    table = cost_table(loads, unloads, config)
    print(table, end="")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base = out_dir / f"benchmark-load-cost-{started}"
    base.with_suffix(".json").write_text(json.dumps({
        "meta": {"instance_url": args.instance_url, "models": models, "cycles": args.cycles,
                 "started": started, "finished": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
                 "resident_at_start": resident_at_start},
        "cycles": records,
    }, indent=2))
    base.with_suffix(".md").write_text(table)
    say(f"wrote {base}.json and {base}.md")
    if resident_at_start:
        say(f"loaded at the start: {resident_at_start}; a request loads them back")
    return 1 if any(r["error"] for r in records) else 0


if __name__ == "__main__":
    sys.exit(main())
