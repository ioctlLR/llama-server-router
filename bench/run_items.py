#!/usr/bin/env python3
"""Run single-shot bench items against one model through the router.

usage: ROUTER_API_KEY=... run_items.py MODEL [--effort LEVEL] [--reps N] [--items GLOB] [--only ID,...]
Item file (bench/items/<suite>/<id>.json):
  {"id": str, "role": str, "messages": [{"role", "content"}...], "max_tokens": int (optional),
   "score": "planted|quiz|classify|style|judge|...", "key": {...}}   # key is never sent to the model
Each answer is one JSON line in bench/results/answers/<model>[@effort].jsonl.
"""
import argparse, asyncio, glob, json, os, pathlib, time
import httpx

URL = os.environ.get("ROUTER_URL", "http://127.0.0.1:11434")
BENCH = pathlib.Path(__file__).resolve().parent


async def ask(c, model, effort, item, rep, sampling):
    # streamed: the router's forwarder times out a reply that sends nothing for 300 s
    body = {"model": model, "messages": item["messages"], "max_tokens": item.get("max_tokens", 16000),
            "stream": True, **sampling}
    if effort:
        body["reasoning_effort"] = effort
    t0 = time.monotonic()
    try:
        content, reasoning, finish, t = [], 0, None, {}
        async with c.stream("POST", f"{URL}/v1/chat/completions", json=body) as r:
            if r.status_code >= 400:
                await r.aread()
                r.raise_for_status()
            async for line in r.aiter_lines():
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                d = json.loads(line[6:])
                t = d.get("timings") or t
                for ch in d.get("choices") or []:
                    delta = ch.get("delta") or {}
                    content.append(delta.get("content") or "")
                    reasoning += len(delta.get("reasoning_content") or "")
                    finish = ch.get("finish_reason") or finish
        return {"content": "".join(content), "reasoning_chars": reasoning,
                "finish_reason": finish, "prompt_n": t.get("prompt_n"), "cache_n": t.get("cache_n"),
                "predicted_n": t.get("predicted_n"), "wall_s": round(time.monotonic() - t0, 1)}
    except Exception as e:  # recorded, not fatal: a refusal or overflow is itself a result
        return {"error": f"{type(e).__name__}: {getattr(e, 'response', None) and e.response.text[:300] or e}",
                "wall_s": round(time.monotonic() - t0, 1)}


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--effort")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--items", default=str(BENCH / "items/*/*.json"))
    ap.add_argument("--only", help="comma-separated item ids or roles")
    ap.add_argument("--sampling", default="{}", help="JSON merged into each request")
    ap.add_argument("--concurrency", type=int, default=1)
    a = ap.parse_args()
    items = [json.load(open(p)) for p in sorted(glob.glob(a.items))]
    if a.only:
        want = set(a.only.split(","))
        items = [i for i in items if i["id"] in want or i["role"] in want]
    tag = a.model + (f"@{a.effort}" if a.effort else "")
    out = BENCH / "results/answers" / f"{tag}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for line in open(out):
            r = json.loads(line)
            if "error" not in r:
                done.add((r["id"], r["rep"]))
    sem = asyncio.Semaphore(a.concurrency)
    async with httpx.AsyncClient(headers={"Authorization": f"Bearer {os.environ['ROUTER_API_KEY']}"},
                                 timeout=httpx.Timeout(3600, connect=30)) as c:
        async def job(item, rep):
            async with sem:
                res = await ask(c, a.model, a.effort, item, rep, json.loads(a.sampling))
            row = {"id": item["id"], "role": item["role"], "model": a.model, "effort": a.effort, "rep": rep,
                   "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **res}
            with open(out, "a") as f:
                f.write(json.dumps(row) + "\n")
            print(f"{item['id']} rep{rep} {res.get('finish_reason') or res.get('error','')[:80]} "
                  f"{res.get('predicted_n')} tok {res['wall_s']}s", flush=True)
        await asyncio.gather(*(job(i, r) for i in items for r in range(a.reps) if (i["id"], r) not in done))


if __name__ == "__main__":
    asyncio.run(main())
