#!/usr/bin/env python3
"""
P2.9's thrash test: two agentic users on two models that can't share a GPU, per knob setting

Each arm sets EVICTION_GRACE and EVICTION_COOLDOWN in the deployment's
router.toml, applies them with POST /router/reload, unloads both models so
every arm starts from an empty GPU, and runs two users for --duration
seconds. A user is a tool loop: one conversation that opens with
--start-tokens of "tool output" (text cut from this repository's files) and
grows by one assistant reply plus --turn-tokens of tool output per turn,
started afresh once it would pass --max-context. Between a reply and its next
request the user sleeps a gap drawn from the router's own history (the gaps
between one model's requests, from the end of the last one in flight to the
next arrival, capped at --gap-cap; rows sent with --key-name, an earlier
run's own, are left out). The draws and the text are seeded per
user and turn, so every arm sees the same sequence. Thinking is switched off
(chat_template_kwargs.enable_thinking false) and replies are capped at
--max-tokens, so a turn's cost does not drift with what the model says.

--mode pair runs both users for the whole arm; --mode control runs user A for
the whole arm and user B for --control-turns turns only (the user who stops),
which prices the held-idle term: B's grace holds A's load back while B has
nothing in flight.

The waste W (docs/phased-plan.md, P2.9) per arm:
- load: each swap's load cost, total_s - wait_s of the loads rows that evicted something;
- kill: kill_s of the unloads rows with trigger swap;
- lost cache: on a turn whose model was swapped out since the conversation's
  previous reply, the previous turn's prompt plus reply tokens that the
  engine did not reuse (cache_n), priced at the model's prefill rate in this
  arm (prompt_n / prompt_ms over its requests with >= 64 tokens processed);
- held idle: the growth of llama_router_protection_held_idle_seconds_total.
Beside W: mean latency per user, model-weighted throughput (each model's
generated tokens per second of wall time, averaged over the models), and the
longest request, against the pass bound, per request: EVICTION_COOLDOWN +
the arm's longest uncontended request (the drain of what was in flight) +
its longest swap load + the request's own prefill at its model's rate.

The router must be otherwise idle: a history row from another key inside an
arm's window is reported as contamination. The script restores router.toml
and reloads it on the way out, however it ends.

It takes the GPU for the duration, needs an admin key (ROUTER_API_KEY) and
write access to router.toml. Per-request rows go to <output-dir>/thrash-<ts>.jsonl,
the per-arm summary to thrash-<ts>.json, and the table to stdout.

Usage:
    scripts/thrash-test.py --models A B --config PATH/router.toml
                           [--arms off g5c120 g15c120 ...] [--mode pair|control ...]
                           [--duration S] [--seed N] [--history-db PATH] [--output-dir DIR]
"""

import argparse
import asyncio
import json
import os
import random
import re
import sqlite3
import statistics
import sys
import time
import tomllib
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

REPO = Path(__file__).resolve().parent.parent
CHARS_PER_TOKEN = 4.2 # this repository's code and prose under the Qwen tokenizers (measured on the box, 2026-10-19)
KNOBS = ("EVICTION_COOLDOWN", "EVICTION_GRACE")
HELD_IDLE = "llama_router_protection_held_idle_seconds_total"
MIN_PREFILL = 64 # tokens processed for a request to count toward a prefill rate (the router's RATE_MIN_PREFILL)
REQUEST_TIMEOUT = 3600.0


def say(msg: str) -> None:
    """Progress, on stderr: stdout is the table"""
    print(f"[thrash] {msg}", file=sys.stderr, flush=True)


@dataclass(frozen=True)
class Arm:
    name: str
    grace: float
    cooldown: float


def parse_arm(spec: str) -> Arm:
    """'off' or 'g<grace>c<cooldown>' (seconds)"""
    if spec == "off":
        return Arm("off", 0.0, 0.0)
    m = re.fullmatch(r"g(\d+(?:\.\d+)?)c(\d+(?:\.\d+)?)", spec)
    if not m or float(m.group(2)) <= 0:
        raise argparse.ArgumentTypeError(f"arm {spec!r}: 'off' or g<grace>c<cooldown> with cooldown > 0")
    return Arm(spec, float(m.group(1)), float(m.group(2)))


def set_knobs(text: str, grace: float, cooldown: float) -> str:
    """router.toml's text with [router]'s EVICTION_* set (any old lines dropped, the new ones under the header)"""
    out: list[str] = []
    section = None
    placed = False
    for line in text.splitlines(keepends=True):
        header = re.match(r"\s*\[([^\[\]]+)\]\s*(#.*)?$", line)
        if header:
            section = header.group(1).strip()
        if section == "router" and re.match(rf"\s*({'|'.join(KNOBS)})\s*=", line):
            continue
        out.append(line if line.endswith("\n") else line + "\n")
        if header and section == "router" and not placed:
            out.append(f"EVICTION_COOLDOWN = {cooldown}\nEVICTION_GRACE = {grace}\n")
            placed = True
    if not placed:
        raise ValueError("router.toml has no [router] table")
    new = "".join(out)
    router = tomllib.loads(new)["router"]
    assert (router["EVICTION_COOLDOWN"], router["EVICTION_GRACE"]) == (cooldown, grace)
    return new


def history_gaps(db_path: Path, cap: float, exclude_key: str | None = None) -> list[float]:
    """
    The gaps between one model's requests in the router's history (end of the last in flight to the next arrival), capped

    Rows sent with exclude_key (the test's own key) are left out: an earlier
    run's synthetic gaps must not become the next run's distribution.
    """
    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        rows = db.execute("SELECT model, request_time, response_time FROM history WHERE key_name IS NOT ? "
                          "ORDER BY model, request_time", (exclude_key,)).fetchall()
    finally:
        db.close()
    gaps: list[float] = []
    model, end = None, 0.0
    for m, start, stop in rows:
        if m != model:
            model, end = m, stop
            continue
        gaps.append(min(cap, max(0.0, start - end)))
        end = max(end, stop)
    if len(gaps) < 100:
        raise SystemExit(f"{db_path}: only {len(gaps)} gaps, too few to draw from")
    return gaps


def corpus() -> str:
    """Deterministic tool output: this repository's sources and docs, concatenated"""
    files = sorted(REPO.glob("src/**/*.py")) + sorted(REPO.glob("docs/*.md")) + sorted(REPO.glob("tests/**/*.py"))
    parts = [f"=== {p.relative_to(REPO)} ===\n{p.read_text(errors='replace')}" for p in files]
    return "\n".join(parts)


@dataclass
class Row:
    arm: str
    mode: str
    user: str
    model: str
    conv: int
    turn: int
    t_send: float
    t_done: float = 0.0
    status: int = 0
    error: str | None = None
    prompt_n: int = 0
    cache_n: int = 0
    predicted_n: int = 0
    prompt_ms: float = 0.0
    predicted_ms: float = 0.0
    expected_prefix: int = 0 # the conversation's previous prompt + reply tokens, what a kept cache would reuse
    gap_after: float = 0.0

    @property
    def latency(self) -> float:
        return self.t_done - self.t_send


@dataclass
class User:
    name: str
    model: str
    seed: str
    stop_after: int | None = None # turns; None runs to the deadline
    rows: list[Row] = field(default_factory=list)


class Router:
    """The router's admin and client routes the test uses"""

    def __init__(self, base_url: str, api_key: str | None) -> None:
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.client = httpx.AsyncClient(base_url=base_url, headers=headers, timeout=REQUEST_TIMEOUT)

    async def call(self, method: str, path: str, body: dict[str, Any] | None = None) -> Any:
        r = await self.client.request(method, path, json=body)
        if r.status_code >= 400:
            raise RuntimeError(f"{method} {path}: {r.status_code} {r.text[:500]}")
        return r.json() if r.headers.get("content-type", "").startswith("application/json") else r.text

    async def held_idle(self) -> float:
        text = await self.call("GET", "/metrics")
        return sum(float(line.rsplit(" ", 1)[1]) for line in text.splitlines()
                   if line.startswith(HELD_IDLE + "{") or line.startswith(HELD_IDLE + " "))

    async def rows(self, table: str, since: float) -> list[dict[str, Any]]:
        rows = await self.call("GET", f"/router/{table}?limit=0")
        return [r for r in rows if r["ts"] >= since]

    async def wait_idle(self, models: list[str], timeout: float = 600.0) -> None:
        """Until neither model has anything queued or in flight"""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            status = await self.call("GET", "/status?stats=0")
            busy = [m for m in models if status["models"][m].get("inflight") or status["models"][m].get("queued")]
            if not busy:
                return
            await asyncio.sleep(1.0)
        raise RuntimeError(f"{models} still busy after {timeout:.0f}s")


class Conversation:
    """One user's growing tool-loop conversation, deterministic per (seed, conversation)"""

    def __init__(self, text: str, seed: str, conv: int, start_tokens: int, turn_tokens: int) -> None:
        self.text = text
        self.rng = random.Random(f"{seed}/conv{conv}")
        self.turn_chars = int(turn_tokens * CHARS_PER_TOKEN)
        self.messages: list[dict[str, str]] = [
            {"role": "system", "content": "You are a coding agent working in a Python repository. Tools return file "
                                          "excerpts. After each tool result, reply with two or three sentences on what "
                                          "you learned and which file you will read next. Do not write code."},
            {"role": "user", "content": "Task: find where a swap decides which model to evict, and why. "
                                        "Here is what the first searches returned.\n\n"
                                        + self._excerpt(int(start_tokens * CHARS_PER_TOKEN))},
        ]

    def _excerpt(self, chars: int) -> str:
        start = self.rng.randrange(0, max(1, len(self.text) - chars))
        return self.text[start:start + chars]

    def add_turn(self, reply: str) -> None:
        self.messages.append({"role": "assistant", "content": reply or "(no reply)"})
        self.messages.append({"role": "user", "content": "Tool result:\n" + self._excerpt(self.turn_chars)})


async def run_user(router: Router, user: User, arm: Arm, mode: str, args: argparse.Namespace,
                   text: str, gaps: list[float], deadline: float) -> None:
    gap_rng = random.Random(f"{user.seed}/gaps")
    draws = [gap_rng.choice(gaps) for _ in range(10000)]
    conv_n, conv, prev = 0, None, None
    turn = 0
    while time.time() < deadline and (user.stop_after is None or turn < user.stop_after):
        prev_total = prev.prompt_n + prev.cache_n + prev.predicted_n if prev is not None and prev.status == 200 else 0
        if conv is None or prev is None or prev.status != 200 or prev_total + args.turn_tokens + args.max_tokens > args.max_context:
            conv_n += 1
            conv = Conversation(text, user.seed, conv_n, args.start_tokens, args.turn_tokens)
            expected = 0
        else:
            conv.add_turn(reply)
            expected = prev_total
        row = Row(arm.name, mode, user.name, user.model, conv_n, turn, time.time(), expected_prefix=expected)
        body = {"model": user.model, "messages": conv.messages, "max_tokens": args.max_tokens,
                "chat_template_kwargs": {"enable_thinking": False}, "stream": False}
        reply = ""
        try:
            r = await router.client.post("/v1/chat/completions", json=body)
            row.status = r.status_code
            if r.status_code == 200:
                data = r.json()
                reply = (data["choices"][0]["message"].get("content") or "").strip()
                t = data.get("timings") or {}
                row.prompt_n, row.cache_n = int(t.get("prompt_n", 0)), int(t.get("cache_n", 0))
                row.predicted_n = int(t.get("predicted_n", 0))
                row.prompt_ms, row.predicted_ms = float(t.get("prompt_ms", 0.0)), float(t.get("predicted_ms", 0.0))
            else:
                row.error = r.text[:300]
        except httpx.HTTPError as e:
            row.status, row.error = -1, f"{type(e).__name__}: {e}"
        row.t_done = time.time()
        row.gap_after = draws[turn % len(draws)]
        user.rows.append(row)
        say(f"  {arm.name}/{mode} {user.name} turn {turn} conv {conv_n}: {row.status} {row.latency:.1f}s "
            f"prompt {row.prompt_n}+{row.cache_n} cached (expected {expected}), gap {row.gap_after:.1f}s")
        prev = row
        turn += 1
        if row.status != 200:
            await asyncio.sleep(5.0) # a refused request is not a turn's work; don't spin
        if time.time() + row.gap_after >= deadline:
            break
        await asyncio.sleep(row.gap_after)


def summarize(arm: Arm, mode: str, rows: list[Row], loads: list[dict[str, Any]], unloads: list[dict[str, Any]],
              held_idle: float, wall: float, models: list[str], foreign: int) -> dict[str, Any]:
    ok = [r for r in rows if r.status == 200]
    swaps_out = {m: sorted(u["ts"] for u in unloads if u["model"] == m and u["trigger"] == "swap") for m in models}
    rate: dict[str, float | None] = {}
    for m in models:
        rs = [r for r in ok if r.model == m and r.prompt_n >= MIN_PREFILL and r.prompt_ms > 0]
        rate[m] = sum(r.prompt_n for r in rs) / (sum(r.prompt_ms for r in rs) / 1000.0) if rs else None
    lost_tokens = {m: 0 for m in models}
    unexplained = 0
    by_user: dict[str, list[Row]] = {}
    for r in rows:
        by_user.setdefault(r.user, []).append(r)
    for urows in by_user.values():
        for prev, r in zip(urows, urows[1:]):
            if r.status != 200 or not r.expected_prefix:
                continue
            missed = max(0, r.expected_prefix - r.cache_n)
            if any(prev.t_done <= ts <= r.t_done for ts in swaps_out[r.model]):
                lost_tokens[r.model] += missed
            elif missed > r.expected_prefix // 2:
                unexplained += 1
    lost_s = sum(n / rate[m] for m, n in lost_tokens.items() if n and rate[m])
    swap_loads = [l for l in loads if l["model"] in models and l.get("evicted") and l["outcome"] == "ok"]
    load_s = sum((l["total_s"] or 0.0) - (l.get("wait_s") or 0.0) for l in swap_loads)
    kill_s = sum(u.get("kill_s") or 0.0 for u in unloads if u["model"] in models and u["trigger"] == "swap")
    waste = load_s + kill_s + lost_s + held_idle
    per_user = {u: {"requests": len(rs), "ok": sum(r.status == 200 for r in rs),
                    "mean_latency_s": statistics.fmean(r.latency for r in rs) if rs else None,
                    "max_latency_s": max((r.latency for r in rs), default=None)}
                for u, rs in sorted(by_user.items())}
    throughput = {m: sum(r.predicted_n for r in ok if r.model == m) / wall for m in models}
    # The pass bound, per request: the cooldown, plus the drain of what was in flight (the longest
    # request here that waited on no swap), plus one swap (the longest swap load here), plus the
    # request's own prefill at its model's rate (cold after a swap: the lost cache is its own wait).
    plain = [r.latency for r in ok if not any(r.t_send <= ts <= r.t_done for m in models for ts in swaps_out[m])]
    base = arm.cooldown + max(((l["total_s"] or 0.0) - (l.get("wait_s") or 0.0) for l in swap_loads), default=0.0) \
        + max(plain, default=0.0)

    def bound_of(r: Row) -> float:
        return base + (r.prompt_n / rate[r.model] if rate.get(r.model) else 0.0)

    worst = max(rows, key=lambda r: r.latency, default=None)
    longest = worst.latency if worst is not None else 0.0
    bound = bound_of(worst) if worst is not None else base
    return {
        "arm": arm.name, "mode": mode, "grace": arm.grace, "cooldown": arm.cooldown, "wall_s": wall,
        "waste_s": waste, "waste_share": waste / wall if wall else None,
        "terms": {"load_s": load_s, "kill_s": kill_s, "lost_cache_s": lost_s, "held_idle_s": held_idle},
        "swaps": len(swap_loads), "lost_cache_tokens": lost_tokens, "prefill_tok_s": rate,
        "unexplained_misses": unexplained, "users": per_user,
        "throughput_tok_s": throughput, "model_weighted_tok_s": statistics.fmean(throughput.values()),
        "longest_s": longest, "bound_s": bound if arm.cooldown else None,
        "within_bound": all(r.latency <= bound_of(r) for r in rows) if arm.cooldown else None,
        "foreign_requests": foreign,
    }


async def run_arm(router: Router, arm: Arm, mode: str, args: argparse.Namespace, config_path: Path,
                  original: str, text: str, gaps: list[float]) -> tuple[dict[str, Any], list[Row]]:
    a, b = args.models
    say(f"arm {arm.name} ({mode}): grace {arm.grace}s, cooldown {arm.cooldown}s")
    config_path.write_text(set_knobs(original, arm.grace, arm.cooldown))
    await router.call("POST", "/router/reload")
    for m in (a, b):
        await router.call("POST", "/models/unload", {"model": m})
    users = [User("A", a, f"{args.seed}/A"),
             User("B", b, f"{args.seed}/B", stop_after=args.control_turns if mode == "control" else None)]
    held0 = await router.held_idle()
    start = time.time()
    await asyncio.gather(*(run_user(router, u, arm, mode, args, text, gaps, start + args.duration) for u in users))
    end = time.time()
    held = await router.held_idle() - held0
    await router.wait_idle([a, b])
    loads = [l for l in await router.rows("loads", start) if l["ts"] <= end + 1]
    unloads = [u for u in await router.rows("unloads", start) if u["ts"] <= end + 1]
    history = await router.call("GET", f"/router/history?limit=0&since={start}&until={end}") \
        if args.check_foreign else []
    foreign = sum(1 for h in history if h.get("key_name") != args.key_name)
    rows = [r for u in users for r in u.rows]
    summary = summarize(arm, mode, rows, loads, unloads, held, end - start, [a, b], foreign)
    say(f"arm {arm.name} ({mode}): W {summary['waste_s']:.0f}s ({100 * (summary['waste_share'] or 0):.0f}% of "
        f"{summary['wall_s']:.0f}s), {summary['swaps']} swaps, longest {summary['longest_s']:.0f}s")
    return summary, rows


def table(summaries: list[dict[str, Any]]) -> str:
    head = ("| arm | mode | W s | W % | load | kill | lost cache | held idle | swaps | lat A | lat B "
            "| tok/s (model-wtd) | longest | bound | foreign |")
    out = [head, "|" + "---|" * (head.count("|") - 1)]
    for s in summaries:
        t, u = s["terms"], s["users"]

        def lat(name: str) -> str:
            v = u.get(name, {}).get("mean_latency_s")
            return f"{v:.1f}" if v is not None else "-"

        out.append(f"| {s['arm']} | {s['mode']} | {s['waste_s']:.0f} | {100 * (s['waste_share'] or 0):.0f} "
                   f"| {t['load_s']:.0f} | {t['kill_s']:.0f} | {t['lost_cache_s']:.0f} | {t['held_idle_s']:.0f} "
                   f"| {s['swaps']} | {lat('A')} | {lat('B')} | {s['model_weighted_tok_s']:.1f} "
                   f"| {s['longest_s']:.0f} | {s['bound_s'] if s['bound_s'] is None else round(s['bound_s'])} "
                   f"| {s['foreign_requests']} |")
    return "\n".join(out)


async def amain(args: argparse.Namespace) -> int:
    config_path = Path(args.config)
    original = config_path.read_text()
    set_knobs(original, 0.0, 0.0) # fails early on a file it can't edit
    gaps = history_gaps(Path(args.history_db), args.gap_cap, args.key_name)
    say(f"{len(gaps)} gaps from {args.history_db}: median {statistics.median(gaps):.1f}s, "
        f"{100 * sum(g < 5 for g in gaps) / len(gaps):.0f}% under 5s, {100 * sum(g < 60 for g in gaps) / len(gaps):.0f}% under 60s")
    text = corpus()
    router = Router(args.instance_url.rstrip("/"), os.environ.get("ROUTER_API_KEY"))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows_path, summary_path = out_dir / f"thrash-{stamp}.jsonl", out_dir / f"thrash-{stamp}.json"
    summaries: list[dict[str, Any]] = []
    try:
        await router.call("GET", "/router/leases") # an admin key, or this fails before anything moves
        for mode in args.mode:
            for arm in args.arms:
                summary, rows = await run_arm(router, arm, mode, args, config_path, original, text, gaps)
                summaries.append(summary)
                with rows_path.open("a") as f:
                    for r in rows:
                        f.write(json.dumps(asdict(r)) + "\n")
                summary_path.write_text(json.dumps({"args": {k: (v if not isinstance(v, list) else [str(x) for x in v])
                                                             for k, v in vars(args).items()},
                                                    "arms": summaries}, indent=2, default=str))
    finally:
        config_path.write_text(original)
        try:
            await router.call("POST", "/router/reload")
            say("router.toml restored and reloaded")
        except Exception as e: # noqa: BLE001 - report, the file is back either way
            say(f"router.toml restored; its reload failed ({e}): POST /router/reload by hand")
        await router.client.aclose()
    print(table(summaries))
    say(f"rows: {rows_path}, summary: {summary_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--instance-url", default="http://127.0.0.1:11434")
    p.add_argument("--config", required=True, help="the deployment's router.toml (edited per arm, restored after)")
    p.add_argument("--models", nargs=2, required=True, metavar=("A", "B"))
    p.add_argument("--arms", nargs="+", type=parse_arm, default=[parse_arm(s) for s in ("off", "g5c120", "g15c120", "g60c120")])
    p.add_argument("--mode", nargs="+", choices=("pair", "control"), default=["pair"])
    p.add_argument("--duration", type=float, default=1200.0, help="seconds per arm (default 1200)")
    p.add_argument("--control-turns", type=int, default=4, help="turns user B makes in a control arm before stopping")
    p.add_argument("--start-tokens", type=int, default=12000)
    p.add_argument("--turn-tokens", type=int, default=1500)
    p.add_argument("--max-context", type=int, default=44000, help="tokens; a conversation restarts before passing it")
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--gap-cap", type=float, default=180.0)
    p.add_argument("--seed", default="thrash")
    p.add_argument("--history-db", default=os.environ.get("HISTORY_DB_PATH", "/opt/llama-server-router/webui/history.db"))
    p.add_argument("--key-name", default="thrash", help="the test key's name, to tell other traffic apart in the history")
    p.add_argument("--no-check-foreign", dest="check_foreign", action="store_false")
    p.add_argument("--output-dir", default=str(REPO / "outputs"))
    return asyncio.run(amain(p.parse_args(argv)))


if __name__ == "__main__":
    sys.exit(main())
