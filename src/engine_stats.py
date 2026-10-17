"""
Each ready replica's live stats, read by the router and put into one shape

The route table 404s the engines' own read endpoints (/metrics, /slots,
Strata's /status), so the router reads them itself, with its key, and serves
the result as GET /status, GET /metrics and the dashboard's replica panels.
One adapter per engine turns what it reports into the same dict
(replica_stats below):

- llama.cpp (verified against 27c7a769d, tools/server): GET /metrics?model=<id>
  is Prometheus text (`llamacpp:` names, server-task.cpp to_metrics; replicas
  run --metrics) and GET /slots?model=<id> is one object per slot
  (server-context.cpp server_slot::to_json with only_metrics: id, n_ctx,
  speculative, is_processing, n_prompt_tokens, n_prompt_tokens_processed,
  n_prompt_tokens_cache, next_token[0].n_decoded / n_remain). A replica runs
  in router mode, so both need ?model= (proxy_get) and neither loads anything
  under --no-models-autoload. llama.cpp keeps no KV-usage metric at this
  commit: a slot's fill is n_prompt_tokens (prompt.tokens, which the generated
  tokens are appended to) over its n_ctx. Its throughput gauges are averaged
  over the window between two scrapes and each scrape starts a new window,
  which is why StatsReader caches a read (one window per TTL, whoever asks).
- Strata (serve/server.py at 0.1.41, fb58e0db): GET /metrics is the
  Monitor's JSON (Service.metrics: live, requests, totals, engine,
  conversation_cache; hardware is left out, the router has its own GPU
  monitor) and GET /slots is llama.cpp's slot shape (id, n_ctx,
  is_processing, n_prompt_tokens). GET /metrics?format=prometheus is its
  Prometheus text (serve/prometheus.py, vLLM's names), read only for the
  router's /metrics.

Reads go straight to the replica's port through Scheduler.client (the key,
and the tests' transport): never through the queue or the GPU locks (a reader
there would starve the writer an unload needs), and only from replicas that
are ready, so a read can never trigger a load.
"""

from __future__ import annotations

import asyncio
import math
import re
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

import httpx

from routes import LLAMA_CPP, STRATA # the engine types, one spelling (a replica's engine ClassVar matches)

PROMETHEUS_CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"

# A Strata request row as the dashboard shows it (the rest of the row is the engine's debugging)
STRATA_REQUEST_KEYS = ("time", "finish", "prompt_tokens", "reused", "output_tokens", "decode_tok_s",
                       "hit_rate", "pcie_share", "duration_s", "prompt_ms", "decode_ms",
                       "drafts_offered", "drafts_accepted")


# ---------------------------------------------------------------- Prometheus text

@dataclass
class Family:
    """One metric family: its HELP and TYPE and every sample of it, labels included."""
    name: str
    type: str = "untyped"
    help: str = ""
    samples: list[tuple[str, dict[str, str], float]] = field(default_factory=list)


_SAMPLE = re.compile(r"^([A-Za-z_:][A-Za-z0-9_:]*)(\{(.*)\})?\s+(\S+)(\s+\S+)?\s*$")
_LABEL = re.compile(r'\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*"((?:[^"\\]|\\.)*)"\s*,?')
_SUFFIXES = ("_bucket", "_sum", "_count", "_total", "_created", "_info")


def _unescape(value: str) -> str:
    return value.replace('\\"', '"').replace("\\n", "\n").replace("\\\\", "\\")


def _escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def parse_prometheus(text: str) -> dict[str, Family]:
    """
    Parses Prometheus text exposition into families by name, in order of appearance

    A sample belongs to the family its HELP/TYPE named when its name is that
    name or that name plus a histogram/summary/counter suffix; any other sample
    starts an untyped family of its own. Malformed lines are skipped.

    Args:
        text (str): The exposition text

    Returns:
        dict[str, Family]: family name -> family
    """
    families: dict[str, Family] = {}
    current: Family | None = None

    def family(name: str) -> Family:
        fam = families.get(name)
        if fam is None:
            fam = families[name] = Family(name)
        return fam

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#"):
            parts = line.split(None, 3)
            if len(parts) >= 3 and parts[1] in ("HELP", "TYPE"):
                current = family(parts[2])
                rest = parts[3] if len(parts) > 3 else ""
                if parts[1] == "HELP":
                    current.help = rest
                else:
                    current.type = rest or "untyped"
            continue
        m = _SAMPLE.match(line)
        if not m:
            continue
        name, labels_text, value_text = m.group(1), m.group(3) or "", m.group(4)
        try:
            value = float(value_text)
        except ValueError:
            continue
        labels = {k: _unescape(v) for k, v in _LABEL.findall(labels_text)}
        if current is not None and (name == current.name or
                                    any(name == current.name + s for s in _SUFFIXES)):
            fam = current
        else:
            fam = families.get(name) or family(name)
        fam.samples.append((name, labels, value))
    return families


def _value_text(value: float) -> str:
    if math.isnan(value):
        return "NaN"
    if math.isinf(value):
        return "+Inf" if value > 0 else "-Inf"
    if value == int(value) and abs(value) < 1e15:
        return str(int(value))
    return repr(value)


def render_prometheus(families: Iterable[Family]) -> str:
    """Renders families as exposition text: HELP and TYPE once per family, then its samples."""
    out: list[str] = []
    for fam in families:
        if not fam.samples:
            continue
        if fam.help:
            out.append(f"# HELP {fam.name} {fam.help}")
        out.append(f"# TYPE {fam.name} {fam.type}")
        for name, labels, value in fam.samples:
            lab = ",".join(f'{k}="{_escape(str(v))}"' for k, v in labels.items())
            out.append(f"{name}{{{lab}}} {_value_text(value)}" if lab else f"{name} {_value_text(value)}")
    return "\n".join(out) + ("\n" if out else "")


def relabel(families: dict[str, Family], labels: dict[str, str]) -> dict[str, Family]:
    """A copy of families with labels set on every sample (these win over the engine's own of the same name)."""
    return {name: Family(fam.name, fam.type, fam.help,
                         [(n, {**l, **labels}, v) for n, l, v in fam.samples])
            for name, fam in families.items()}


def merge_families(groups: Iterable[dict[str, Family]]) -> dict[str, Family]:
    """Merges several replicas' families into one per name (the first one's HELP and TYPE), samples kept in order."""
    merged: dict[str, Family] = {}
    for group in groups:
        for name, fam in group.items():
            into = merged.get(name)
            if into is None:
                merged[name] = Family(fam.name, fam.type, fam.help, list(fam.samples))
            else:
                into.samples.extend(fam.samples)
    return merged


def _gauge(families: dict[str, Family], name: str) -> float | None:
    """The value of a family's unlabelled sample, or None when the engine did not report it."""
    fam = families.get(name)
    if fam is None:
        return None
    for sample_name, labels, value in fam.samples:
        if sample_name == name and not labels:
            return None if math.isnan(value) else value
    return None


# ---------------------------------------------------------------- the one shape

def _num(value: Any) -> float | None:
    """A finite number, else None (a bool, a string, NaN or an infinity from an engine is not one)"""
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return value
    return None


def _int(value: Any) -> int | None:
    v = _num(value)
    return int(v) if v is not None else None


def _slot_list(slots: Any) -> list[dict[str, Any]]:
    return [s for s in slots if isinstance(s, dict)] if isinstance(slots, list) else []


def _fill(tokens: int | None, n_ctx: int | None) -> float | None:
    return round(min(1.0, tokens / n_ctx), 4) if tokens is not None and n_ctx else None


def _slots_summary(items: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not items:
        return None
    return {"total": len(items), "busy": sum(1 for s in items if s["busy"]), "items": items}


def _draft(drafted: float | None, accepted: float | None) -> dict[str, Any] | None:
    if not drafted:
        return None
    return {"drafted": int(drafted), "accepted": int(accepted or 0),
            "acceptance": round((accepted or 0) / drafted, 4)}


def llamacpp_stats(metrics_text: str | None, slots: Any) -> dict[str, Any]:
    """
    A llama.cpp replica's stats from its /metrics text and /slots list

    phase: generating if a slot is processing and has decoded a token, else
    reading if one is processing, else idle. tok_s and prefill_tok_s are the
    predicted/prompt throughput gauges (averaged since the previous scrape),
    tok_s only while a slot generates. totals are the counters, prompt_tokens
    net of the cache like the history's prompt_n; draft is the speculative
    counters, when it drafted. kv_fill is the fullest slot's tokens / n_ctx.

    Args:
        metrics_text (str | None)   : GET /metrics?model=<id>, or None if unread
        slots (Any)                 : GET /slots?model=<id>, or None if unread

    Returns:
        dict: the replica_stats shape (see the module docstring)
    """
    fams = parse_prometheus(metrics_text) if metrics_text else {}
    g = lambda name: _gauge(fams, "llamacpp:" + name)
    items: list[dict[str, Any]] = []
    for s in _slot_list(slots):
        nxt = s.get("next_token")
        nxt = nxt[0] if isinstance(nxt, list) and nxt and isinstance(nxt[0], dict) else {}
        busy = bool(s.get("is_processing"))
        decoded = _int(nxt.get("n_decoded"))
        tokens = _int(s.get("n_prompt_tokens"))
        n_ctx = _int(s.get("n_ctx"))
        items.append({
            "id": s.get("id"), "n_ctx": n_ctx, "busy": busy,
            "phase": ("generating" if decoded else "reading") if busy else "idle",
            "tokens": tokens, "fill": _fill(tokens, n_ctx),
            "prompt_processed": _int(s.get("n_prompt_tokens_processed")),
            "prompt_cached": _int(s.get("n_prompt_tokens_cache")),
            "generated": decoded, "remaining": _int(nxt.get("n_remain")),
            "speculative": bool(s.get("speculative")),
        })
    phases = {s["phase"] for s in items}
    phase = "generating" if "generating" in phases else "reading" if "reading" in phases else "idle"
    fills = [s["fill"] for s in items if s["fill"] is not None]
    per_pos = fams.get("llamacpp:spec_decode_num_accepted_tokens_per_pos_total")
    return {
        "phase": phase,
        "tok_s": g("predicted_tokens_seconds") if phase == "generating" else None,
        "prefill_tok_s": g("prompt_tokens_seconds") if phase != "idle" else None,
        "processing": _int(g("requests_processing")),
        "queued": _int(g("requests_deferred")),
        "slots": _slots_summary(items),
        "kv_fill": max(fills) if fills else None,
        "totals": {"requests": None,
                   "prompt_tokens": _int(g("prompt_tokens_total")),
                   "cached_tokens": _int(g("prompt_tokens_cached_total")),
                   "predicted_tokens": _int(g("tokens_predicted_total")),
                   "prompt_s": g("prompt_seconds_total"),
                   "predicted_s": g("tokens_predicted_seconds_total")},
        "draft": _draft(g("spec_decode_num_draft_tokens_total"), g("spec_decode_num_accepted_tokens_total")),
        "extras": {
            "predicted_tokens_seconds": g("predicted_tokens_seconds"),
            "prompt_tokens_seconds": g("prompt_tokens_seconds"),
            "n_busy_slots_per_decode": g("n_busy_slots_per_decode"),
            "n_decode_total": _int(g("n_decode_total")),
            "n_tokens_max": _int(g("n_tokens_max")),
            "spec_drafts": _int(g("spec_decode_num_drafts_total")),
            "accepted_per_position": [int(v) for _, _, v in sorted(
                per_pos.samples, key=lambda x: int(x[1].get("position", 0)))] if per_pos else [],
        },
    }


def strata_stats(metrics: Any, slots: Any) -> dict[str, Any]:
    """
    A Strata replica's stats from its JSON /metrics and its /slots list

    phase is live.state (reading, generating, idle, unloaded); tok_s and
    prefill_tok_s are live.tok_s and live.prefill_tok_s_mean; queued is
    live.queued plus live.waiting (requests waiting for a batch slot). totals
    come from its totals (prompt_tokens net of reused, like the history's
    prompt_n), draft from its MTP drafts. extras carry what only Strata
    reports: the recent-request table (VRAM expert hit rate, PCIe share), the
    conversation cache, the engine's facts (experts in VRAM, KV, context).

    Args:
        metrics (Any)   : GET /metrics as JSON, or None if unread
        slots (Any)     : GET /slots, or None if unread

    Returns:
        dict: the replica_stats shape (see the module docstring)
    """
    m = metrics if isinstance(metrics, dict) else {}
    live = m.get("live") if isinstance(m.get("live"), dict) else {}
    totals = m.get("totals") if isinstance(m.get("totals"), dict) else {}
    engine = m.get("engine") if isinstance(m.get("engine"), dict) else {}
    live_slots = {s.get("slot"): s for s in live.get("slots") or [] if isinstance(s, dict)}
    items: list[dict[str, Any]] = []
    for s in _slot_list(slots):
        tokens = _int(s.get("n_prompt_tokens"))
        n_ctx = _int(s.get("n_ctx"))
        busy = bool(s.get("is_processing"))
        ls = live_slots.get(s.get("id"), {})
        state = ls.get("state")
        items.append({"id": s.get("id"), "n_ctx": n_ctx, "busy": busy,
                      "phase": state if state in ("reading", "generating", "idle") else
                      (live.get("state") if busy and live.get("state") in ("reading", "generating") else
                       "generating" if busy else "idle"),
                      "tokens": tokens, "fill": _fill(tokens, n_ctx),
                      "generated": _int(ls.get("generated")), "tok_s": _num(ls.get("tok_s"))})
    fills = [s["fill"] for s in items if s["fill"] is not None]
    state = live.get("state") if isinstance(live.get("state"), str) else "unknown"
    busy = state in ("reading", "generating")
    queued = (_int(live.get("queued")) or 0) + (_int(live.get("waiting")) or 0) if live else None
    prompt_tokens = _int(totals.get("prompt_tokens"))
    reused = _int(totals.get("reused"))
    rows = [{k: (r.get(k) if k in ("finish",) else _num(r.get(k))) for k in STRATA_REQUEST_KEYS}
            for r in m.get("requests") or [] if isinstance(r, dict)] # numbers or None, so a page can format them
    return {
        "phase": state,
        "tok_s": _num(live.get("tok_s")),
        "prefill_tok_s": _num(live.get("prefill_tok_s_mean")),
        "processing": _int(live.get("running")) if live.get("running") is not None else (int(busy) if live else None),
        "queued": queued,
        "slots": _slots_summary(items),
        "kv_fill": max(fills) if fills else None,
        "totals": {"requests": _int(totals.get("requests")),
                   "prompt_tokens": prompt_tokens - (reused or 0) if prompt_tokens is not None else None,
                   "cached_tokens": reused,
                   "predicted_tokens": _int(totals.get("output_tokens")),
                   "prompt_s": (_num(totals.get("prompt_ms")) or 0) / 1000 if "prompt_ms" in totals else None,
                   "predicted_s": (_num(totals.get("decode_ms")) or 0) / 1000 if "decode_ms" in totals else None},
        "draft": _draft(_num(totals.get("drafts_offered")), _num(totals.get("drafts_accepted"))),
        "extras": {
            "phase": live.get("phase"),
            "tok_s_mean": _num(live.get("tok_s_mean")),
            "prompt_tokens": _int(live.get("prompt_tokens")),
            "prompt_read": _int(live.get("prompt_read")), "prompt_total": _int(live.get("prompt_total")),
            "generated": _int(live.get("generated")), "max_tokens": _int(live.get("max_tokens")),
            "elapsed_s": _num(live.get("elapsed_s")),
            "requests": rows, "requests_kept": _int(m.get("requests_kept")),
            "totals_since": _num(totals.get("since")),
            "conversation_cache": m.get("conversation_cache") if isinstance(m.get("conversation_cache"), dict) else None,
            "engine": {k: v for k, v in engine.items() if isinstance(v, (str, int, float, bool)) or v is None},
        },
    }


# ---------------------------------------------------------------- reading the replicas

@dataclass(frozen=True)
class ReplicaRef:
    """A ready replica the router reads: its port, its model's id and its engine type."""
    port: int
    model: str
    engine: str


@dataclass
class _Read:
    at: float
    result: dict[str, Any]
    metrics_text: str | None = None # the Prometheus text as read (llama.cpp's /metrics, Strata's ?format=prometheus)


class StatsReader:
    """
    Reads ready replicas' stats with the router's client, caching each read for ttl_s

    The cache is what lets /status, /metrics and every open dashboard poll at
    once without each scrape starting a new llama.cpp throughput window (and
    without one request per viewer reaching the replica). Concurrent reads of
    one replica share one fetch. Strata's Prometheus text (read only for the
    router's /metrics) is cached and shared the same way.

    Args:
        client (Callable)   : makes the httpx client that reaches a replica (Scheduler.client: the key, the transport)
        ttl_s (float)       : how long a read is reused
        timeout_s (float)   : each request's timeout
        clock (Callable)    : monotonic clock (tests pass their own)
    """

    def __init__(self, client: Callable[..., httpx.AsyncClient], *, ttl_s: float = 1.0, timeout_s: float = 2.0,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self._client = client
        self.ttl_s = ttl_s
        self.timeout_s = timeout_s
        self._clock = clock
        # keyed (what, replica): "stats" (both endpoints, the adapter's result) or "prom" (Strata's text)
        self._cache: dict[tuple[str, ReplicaRef], _Read] = {}
        self._pending: dict[tuple[str, ReplicaRef], asyncio.Task[_Read]] = {}

    async def read(self, replicas: Iterable[ReplicaRef]) -> list[dict[str, Any]]:
        """
        Each replica's stats, in the order given

        Returns:
            list[dict]: per replica {port, model, engine, ok, error, read_at, stats}; stats is the
                adapter's shape, or None when nothing could be read (error says why)
        """
        refs = list(replicas)
        self._forget_others(refs)
        reads = await asyncio.gather(*(self._get(ref) for ref in refs))
        return [r.result for r in reads]

    def _forget_others(self, refs: list[ReplicaRef]) -> None:
        for key in [k for k in self._cache if k[1] not in refs]:
            del self._cache[key] # a replica that went away is not kept

    async def prometheus(self, replicas: Iterable[ReplicaRef]) -> dict[str, Family]:
        """
        The replicas' own Prometheus families, relabelled with model and port, merged by name

        llama.cpp's text is the one the stats read (cached), Strata's is its
        ?format=prometheus. A replica that cannot be read contributes nothing.
        """
        refs = list(replicas)
        self._forget_others(refs)
        groups: list[dict[str, Family]] = []

        async def one(ref: ReplicaRef) -> dict[str, Family]:
            if ref.engine == STRATA:
                text = (await self._cached("prom", ref, self._fetch_prom)).metrics_text
            else:
                text = (await self._get(ref)).metrics_text
            fams = parse_prometheus(text) if text else {}
            return relabel(fams, {"model": ref.model, "port": str(ref.port)})

        for fams in await asyncio.gather(*(one(ref) for ref in refs)):
            groups.append(fams)
        return merge_families(groups)

    async def _get(self, ref: ReplicaRef) -> _Read:
        return await self._cached("stats", ref, self._fetch)

    async def _cached(self, what: str, ref: ReplicaRef, fetch: Callable[[ReplicaRef], Any]) -> _Read:
        """A read younger than ttl_s, else one fetch shared by every caller waiting for it"""
        key = (what, ref)
        cached = self._cache.get(key)
        if cached is not None and self._clock() - cached.at < self.ttl_s:
            return cached
        task = self._pending.get(key)
        if task is None:
            task = self._pending[key] = asyncio.ensure_future(fetch(ref))
            task.add_done_callback(lambda _t, key=key: self._pending.pop(key, None))
        read = await asyncio.shield(task)
        self._cache[key] = read
        return read

    async def _fetch_prom(self, ref: ReplicaRef) -> _Read:
        """Strata's ?format=prometheus text (None when it cannot be read: no families from it)"""
        text: str | None = None
        try:
            async with self._client(timeout=self.timeout_s) as http:
                resp = await http.get(f"http://127.0.0.1:{ref.port}/metrics", params={"format": "prometheus"})
            text = resp.text if resp.status_code == 200 else None
        except Exception: # an unreadable replica contributes no families
            text = None
        return _Read(self._clock(), {}, text)

    async def _fetch(self, ref: ReplicaRef) -> _Read:
        base = f"http://127.0.0.1:{ref.port}"
        params = {"model": ref.model} if ref.engine == LLAMA_CPP else {}
        errors: list[str] = []
        metrics: Any = None
        slots: Any = None
        text: str | None = None
        try:
            async with self._client(timeout=self.timeout_s) as http:
                m_resp, s_resp = await asyncio.gather(http.get(f"{base}/metrics", params=params),
                                                      http.get(f"{base}/slots", params=params),
                                                      return_exceptions=True)
            for what, resp in (("metrics", m_resp), ("slots", s_resp)):
                if isinstance(resp, BaseException):
                    errors.append(f"/{what}: {type(resp).__name__}: {resp}")
                elif resp.status_code != 200:
                    errors.append(f"/{what}: HTTP {resp.status_code}")
                elif what == "metrics":
                    if ref.engine == LLAMA_CPP:
                        text = resp.text
                    else:
                        metrics = resp.json()
                else:
                    slots = resp.json()
        except Exception as exc: # a replica dying mid-read, a bad reply: reported, never a failed /status
            errors.append(f"{type(exc).__name__}: {exc}")
        stats: dict[str, Any] | None = None
        if text is not None or metrics is not None or slots is not None:
            stats = llamacpp_stats(text, slots) if ref.engine == LLAMA_CPP else strata_stats(metrics, slots)
        result = {"port": ref.port, "model": ref.model, "engine": ref.engine,
                  "ok": not errors, "error": "; ".join(errors) or None,
                  "read_at": round(time.time(), 3), "stats": stats}
        return _Read(self._clock(), result, text)
