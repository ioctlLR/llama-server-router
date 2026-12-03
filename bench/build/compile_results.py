#!/usr/bin/env python3
"""Write bench/results/data-appendix.md: the bench's numbers as tables, no interpretation."""
import json, re, statistics, time
from pathlib import Path

R = Path(__file__).resolve().parent.parent / "results"
MODELS = ["gpt-oss-20b", "Qwen3.6-35B-A3B", "Qwen3-Coder-Next", "Devstral-Small-2", "Qwen3.8-27B",
          "Gemma-4-31B", "Heretic", "Qwen3.8-Flash-Next", "Qwen3.8-Flash-Next-Q4"]
SOFTWARE = ["reviewer", "triage", "qa"]
EXCLUDED = {"dry-gptoss-impl-P3-1": "dry run, 8-min cap",
            "a-gptoss-impl-P3-3": "card defect (header-only rule missing); rerun as a2-*",
            "a-35b-impl-P3-3": "card defect (header-only rule missing); rerun as a2-*"}
# config changed: 27B 3 x 73,728 slots, no unified KV (11-05 15:51); Gemma 2 x 64Ki (11-05 22:29)
SPEED_SINCE = {"Qwen3.8-27B": "2026-11-06T01:00", "Gemma-4-31B": "2026-11-06T01:00"}


def jsonl(name):
    return [json.loads(l) for l in (R / name).read_text().splitlines() if l.strip()]


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    return out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]


def frac(t):
    return f"{t['passed']}/{t['total']}" if t else "-"


summary = json.loads((R / "summary.json").read_text())
agentic, speed = jsonl("agentic.jsonl"), jsonl("speed.jsonl")
judge = R / "judge-agreement.md"
foot = [l.rstrip() for l in (R / "run-all.log").read_text().splitlines() if l.startswith("FOOTPRINT")]

out = ["# Bench data appendix", "", f"Generated {time.strftime('%Y-%m-%d %H:%M %z')}.", "",
       f"- summary.json: {len(summary['rows'])} rows (judge {summary['judge']})",
       f"- agentic.jsonl: {len(agentic)} rows", f"- speed.jsonl: {len(speed)} rows",
       f"- judge-agreement.md: {'present' if judge.exists() else 'absent'}",
       f"- run-all.log: {len(foot)} FOOTPRINT lines", ""]

# A: role scores
cell = {(r["role"], r["model"]): r for r in summary["rows"]}
roles = sorted({r["role"] for r in summary["rows"]})
roles = [x for x in SOFTWARE if x in roles] + [x for x in roles if x not in SOFTWARE]
out += ["## A. Role scores: mean [90% CI] (n)", ""]
rows = []
for role in roles:
    row = [("software: " if role in SOFTWARE else "fiction: ") + role]
    for m in MODELS:
        c = cell.get((role, m))
        row.append(f"{c['mean']:.3f} [{c['ci90'][0]:.3f}–{c['ci90'][1]:.3f}] ({c['n']})"
                   if c and c.get("mean") is not None else "-")
    rows.append(row)
out += table(["role"] + MODELS, rows) + ["", "### A2. Mean wall_s / predicted_n", ""]
out += table(["role"] + MODELS, [[role] + [f"{c['wall_s']} / {c['predicted_n']}" if (c := cell.get((role, m))) else "-"
                                          for m in MODELS] for role in roles]) + [""]

# B: agentic runs
out += ["## B. Agentic runs", ""]
rows = []
for r in sorted(agentic, key=lambda r: (r["task"], r["card"], MODELS.index(r["model"]) if r["model"] in MODELS else 99, r["run_id"])):
    rows.append([r["task"], r["card"], r["model"], r["run_id"], r.get("effort", "-"), r["ended"],
                 frac(r.get("given")), frac(r.get("ref")),
                 r.get("kill_rate") if r["task"] == "test-write" else "",
                 (r.get("minimal") or {}).get("lines_outside", "-") if r["task"] == "fix" else "",
                 f"{r['wall_s'] / 60:.1f}", "excluded: " + EXCLUDED[r["run_id"]] if r["run_id"] in EXCLUDED
                 else "tight-tests prompt variant" if r["run_id"].startswith("c-") else ""])
out += table(["task", "card", "model", "run_id", "effort", "ended", "given", "ref", "kill_rate",
              "minimal (lines outside planted)", "wall min", "note"], rows)
out += ["", "### B2. Per model (excluded runs left out)", ""]
rows = []
for m in MODELS:
    rs = [r for r in agentic if r["model"] == m and r["run_id"] not in EXCLUDED]
    if not rs:
        continue
    g = [r["given"] for r in rs]
    allpass = sum(1 for t in g if t["total"] and t["passed"] == t["total"] - t.get("skipped", 0))
    fr = [t["passed"] / t["total"] for t in g if t["total"]]
    rows.append([m, len(rs), allpass, f"{statistics.mean(fr):.3f}" if fr else "-"])
out += table(["model", "runs", "all given passing", "mean given pass fraction"], rows)
out += ["", "Given pass fraction is over runs with a nonzero given total.", ""]

# C: speed
latest, dropped = {}, set()
for r in speed:
    m = r["model_id"]
    if m in SPEED_SINCE and r["ts"][:16] < SPEED_SINCE[m]:  # ts all in local -0600
        dropped.add(m)
        continue
    k = (m, r["depth"], r["users"])
    if k not in latest or r["ts"] > latest[k]["ts"]:
        latest[k] = r
out += ["## C. Speed (tok/s)", ""]
out += table(["model", "depth", "users", "decode/user", "decode total", "prefill"],
             [[m, d, u, r["decode_tok_s_per_user"], r["decode_tok_s_total"], r["prefill_tok_s"]]
              for (m, d, u), r in sorted(latest.items(), key=lambda kv: (MODELS.index(kv[0][0]) if kv[0][0] in MODELS else 99, kv[0][1], kv[0][2]))])
notes = {"Qwen3.8-27B": "config changed to 3 x 73,728 slots without unified KV on 11-05 15:51",
         "Gemma-4-31B": "config changed to 2 x 64Ki on 11-05 22:29"}
out += [""] + [f"- {m}: rows before {SPEED_SINCE[m]} dropped ({notes[m]})." for m in sorted(dropped)]
out += ["- Where several rows share (model, depth, users), the latest is shown.", ""]

if judge.exists():
    out += ["## Local models as judges (vs Opus)", "", judge.read_text().rstrip(), ""]
out += ["## Footprint (run-all.log)", "", "```"] + foot + ["```", ""]

(R / "data-appendix.md").write_text("\n".join(out))
print(f"wrote {R / 'data-appendix.md'} ({len(out)} lines)")
