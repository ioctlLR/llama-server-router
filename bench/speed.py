#!/usr/bin/env python3
"""Speed sweep through the router: prefill and decode tok/s by context depth and user count.

usage: ROUTER_API_KEY=... speed.py MODEL [--depths 0,8000,32000] [--users 1,N] [--out FILE]
Appends one JSON row per (depth, users) cell. Numbers come from the engine's own `timings`.
"""
import argparse, asyncio, json, os, pathlib, random, statistics, time
import httpx

URL = os.environ.get("ROUTER_URL", "http://127.0.0.1:11434")
REPO = pathlib.Path(__file__).resolve().parent.parent
# Padding text: the repo's own source, so it tokenizes like real agent context.
PAD = "\n".join(p.read_text() for p in sorted((REPO / "src").rglob("*.py")))


def prompt(depth_tok: int) -> str:
    nonce = f"run {random.random():.12f}\n"  # first tokens differ, so nothing is reused from cache
    body = PAD[: int(depth_tok * 3.2)] if depth_tok else ""
    return nonce + body + "\n\nWrite a 300-word story about a lighthouse keeper. Do not stop early."


async def one(client, model, depth, effort):
    body = {"model": model, "messages": [{"role": "user", "content": prompt(depth)}],
            "max_tokens": 400, "temperature": 0.7, "stream": False}
    if effort:
        body["reasoning_effort"] = effort
    t0 = time.monotonic()
    r = await client.post(f"{URL}/v1/chat/completions", json=body)
    r.raise_for_status()
    t = r.json().get("timings", {})
    return {"wall_s": time.monotonic() - t0, "prompt_n": t.get("prompt_n"), "cache_n": t.get("cache_n"),
            "prompt_ms": t.get("prompt_ms"), "predicted_n": t.get("predicted_n"), "predicted_ms": t.get("predicted_ms"),
            "draft_n": t.get("draft_n"), "draft_n_accepted": t.get("draft_n_accepted")}


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--depths", default="0,8000,32000")
    ap.add_argument("--users", default="1")
    ap.add_argument("--effort", default=None, help="reasoning_effort to send (lowest keeps output short)")
    ap.add_argument("--out", default=str(REPO / "bench/results/speed.jsonl"))
    a = ap.parse_args()
    headers = {"Authorization": f"Bearer {os.environ['ROUTER_API_KEY']}"}
    async with httpx.AsyncClient(headers=headers, timeout=1800) as c:
        await one(c, a.model, 0, a.effort)  # warm-up: load the model and compile shaders
        for depth in map(int, a.depths.split(",")):
            for users in map(int, a.users.split(",")):
                t0 = time.monotonic()
                rs = await asyncio.gather(*(one(c, a.model, depth, a.effort) for _ in range(users)))
                span = time.monotonic() - t0
                dec = [r["predicted_n"] / r["predicted_ms"] * 1000 for r in rs if r["predicted_ms"]]
                pre = [r["prompt_n"] / r["prompt_ms"] * 1000 for r in rs if r["prompt_ms"] and r["prompt_n"]]
                row = {"kind": "speed", "model_id": a.model, "depth": depth, "users": users,
                       "prompt_n": statistics.median(r["prompt_n"] or 0 for r in rs),
                       "decode_tok_s_per_user": round(statistics.median(dec), 1) if dec else None,
                       "decode_tok_s_total": round(sum(r["predicted_n"] or 0 for r in rs) / span, 1),
                       "prefill_tok_s": round(statistics.median(pre), 1) if pre else None,
                       "wall_s_max": round(max(r["wall_s"] for r in rs), 1),
                       "draft_accept": [r["draft_n_accepted"] for r in rs if r["draft_n"]][:1] and
                           round(sum(r["draft_n_accepted"] for r in rs if r["draft_n"]) / max(1, sum(r["draft_n"] for r in rs if r["draft_n"])), 2),
                       "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
                print(json.dumps(row), flush=True)
                with open(a.out, "a") as f:
                    f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    asyncio.run(main())
