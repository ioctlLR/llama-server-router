#!/usr/bin/env python3
"""Local models as judges: run them on the same blind prompts Opus judged, then compare.

  local_judge.py run MODEL NAME [--roles drafter,chapter-notes,...] [--rep 0]
      For each Opus judge prompt (results/judge-queue/opus/<model>/<id>-r<rep>.md) that Opus answered,
      asks MODEL (through the router, streamed) and writes results/judge-local/NAME/<same path>.out.md.
  local_judge.py compare NAME...
      Parses each local verdict's JSON block and Opus's, and reports per judge: n, mean |score diff|,
      Spearman rank correlation over all prompts, and per-role mean diff. Writes results/judge-agreement.md.
Scores are recomputed the way score.py does: the judge's own "score" field, else (mean criterion - 1) / 4.
"""
import argparse, asyncio, json, os, pathlib, re, statistics, sys
import httpx

B = pathlib.Path(__file__).resolve().parent
OPUS = B / "results/judge-queue/opus"
LOCAL = B / "results/judge-local"
URL = os.environ.get("ROUTER_URL", "http://127.0.0.1:11434")


def verdict(text):
    blocks = re.findall(r"```(?:json)?\s*\n(.*?)```", text, re.S)
    for b in reversed(blocks):  # the spec puts the block last; judges often echo the spec first
        try:
            d = json.loads(b)
        except Exception:
            continue
        if isinstance(d, dict):
            return d
    return None


def score_of(d):
    crit = d.get("criteria")
    if isinstance(crit, dict):
        vals = [v for v in crit.values() if isinstance(v, (int, float)) and not isinstance(v, bool)]
        if vals and all(1 <= v <= 5 for v in vals):
            return (statistics.mean(vals) - 1) / 4
    s = d.get("score")
    return float(s) if isinstance(s, (int, float)) else None


def prompts(roles, rep):
    for p in sorted(OPUS.rglob(f"*-r{rep}.md")):
        if p.name.endswith(".out.md") or not p.with_suffix(".out.md").exists():
            continue
        role = re.sub(r"^fic-|^swe-|-\d+$", "", p.stem.rsplit("-r", 1)[0])
        if roles and role not in roles:
            continue
        yield p, role


async def run(a):
    roles = set(a.roles.split(",")) if a.roles else None
    todo = [(p, r) for p, r in prompts(roles, a.rep)
            if not (LOCAL / a.name / p.relative_to(OPUS)).with_suffix(".out.md").exists()]
    print(f"{len(todo)} prompts for {a.model}", flush=True)
    async with httpx.AsyncClient(headers={"Authorization": f"Bearer {os.environ['ROUTER_API_KEY']}"},
                                 timeout=httpx.Timeout(3600, connect=30)) as c:
        sem = asyncio.Semaphore(a.concurrency)

        async def one(p, role):
            body = {"model": a.model, "stream": True, "max_tokens": 20000,
                    "messages": [{"role": "user", "content": p.read_text()}]}
            out = []
            async with sem:
                try:
                    async with c.stream("POST", f"{URL}/v1/chat/completions", json=body) as r:
                        r.raise_for_status()
                        async for line in r.aiter_lines():
                            if line.startswith("data: ") and line != "data: [DONE]":
                                for ch in json.loads(line[6:]).get("choices") or []:
                                    out.append((ch.get("delta") or {}).get("content") or "")
                except Exception as e:
                    print(f"ERR {p.relative_to(OPUS)} {e}", flush=True)
                    return
            dst = (LOCAL / a.name / p.relative_to(OPUS)).with_suffix(".out.md")
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text("".join(out))
            print(f"done {p.relative_to(OPUS)}", flush=True)

        await asyncio.gather(*(one(p, r) for p, r in todo))


def ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2
        i = j + 1
    return r


def spearman(x, y):
    if len(x) < 3:
        return None
    rx, ry = ranks(x), ranks(y)
    mx, my = statistics.mean(rx), statistics.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else None


def compare(a):
    # both sides go through score.py's own finalize(), so a checklist or quiz verdict scores the same way
    sys.path.insert(0, str(B))
    import score as S
    items = S.load_items(str(B / "items/*/*.json"))
    ans_by = {(r["id"], r["model"], r.get("effort"), r["rep"], r.get("ts")): r for r in S.answers(B / "results")}
    ix_by = {ix["prompt"]: ix for ix in S.read_jsonl(OPUS / "index.jsonl")}

    def final(text, rel):
        ix = ix_by.get(str(rel)[:-len(".out.md")] + ".md")
        ans = ix and ans_by.get((ix["id"], ix["model"], ix["effort"], ix["rep"], ix["answer_ts"]))
        try:
            j = S.json_block(text, dict, last=True)
            return S.finalize(items[ix["id"]], ans, j["criteria"])[0]
        except Exception:
            return None

    lines = ["| judge | n | unparsable | mean abs diff vs Opus | Spearman vs Opus | mean bias (local - Opus) |",
             "|---|---|---|---|---|---|"]
    per_role = {}
    for name in a.names:
        xs, ys, bad = [], [], 0
        for o in sorted((LOCAL / name).rglob("*.out.md")):
            rel = o.relative_to(LOCAL / name)
            so, sl = final((OPUS / rel).read_text(), rel), final(o.read_text(), rel)
            if sl is None:
                bad += 1
                continue
            if so is None:
                continue
            xs.append(so); ys.append(sl)
            role = re.sub(r"^fic-|^swe-|-\d+$", "", rel.name.rsplit("-r", 1)[0])
            per_role.setdefault((name, role), []).append(sl - so)
        if xs:
            mad = statistics.mean(abs(p - q) for p, q in zip(xs, ys))
            bias = statistics.mean(q - p for p, q in zip(xs, ys))
            rho = spearman(xs, ys)
            lines.append(f"| {name} | {len(xs)} | {bad} | {mad:.3f} | {rho if rho is None else round(rho, 2)} | {bias:+.3f} |")
        else:
            lines.append(f"| {name} | 0 | {bad} | | | |")
    lines += ["", "| judge | role | n | mean diff (local - Opus) |", "|---|---|---|---|"]
    for (name, role), ds in sorted(per_role.items()):
        lines.append(f"| {name} | {role} | {len(ds)} | {statistics.mean(ds):+.3f} |")
    text = "\n".join(lines) + "\n"
    (B / "results/judge-agreement.md").write_text(text)
    print(text)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run"); r.add_argument("model"); r.add_argument("name")
    r.add_argument("--roles", default="drafter,chapter-notes,review-writer,bible-updater")
    r.add_argument("--rep", type=int, default=0); r.add_argument("--concurrency", type=int, default=1)
    c = sub.add_parser("compare"); c.add_argument("names", nargs="+")
    a = ap.parse_args()
    asyncio.run(run(a)) if a.cmd == "run" else compare(a)
