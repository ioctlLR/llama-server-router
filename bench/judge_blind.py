#!/usr/bin/env python3
"""Blind the judge queue's paths (they name the model) for a judge session, and bring the verdicts back.

  judge_blind.py out JUDGE      copies every prompt with no .out.md to results/judge-work/JUDGE/<hash>.md
  judge_blind.py in JUDGE       copies each <hash>.out.md back beside its prompt as <prompt>.out.md
"""
import hashlib, json, pathlib, random, shutil, sys

R = pathlib.Path(__file__).resolve().parent / "results"
mode, judge = sys.argv[1], sys.argv[2]
q, w = R / "judge-queue" / judge, R / "judge-work" / judge
w.mkdir(parents=True, exist_ok=True)
mp = w / "map.json"
m = json.loads(mp.read_text()) if mp.exists() else {}
if mode == "out":
    prompts = [p for p in q.rglob("*.md") if not p.name.endswith(".out.md") and not p.with_suffix(".out.md").exists()]
    random.shuffle(prompts)
    n = 0
    for p in prompts:
        h = hashlib.sha256(str(p.relative_to(q)).encode()).hexdigest()[:12]
        if not (w / f"{h}.md").exists():
            shutil.copy(p, w / f"{h}.md"); n += 1
        m[h] = str(p.relative_to(q))
    mp.write_text(json.dumps(m, indent=1))
    print(f"{n} new blinded prompts in {w}")
else:
    n = 0
    for o in w.glob("*.out.md"):
        h = o.name[:-len(".out.md")]
        dst = (q / m[h]).with_suffix(".out.md")
        if not dst.exists():
            shutil.copy(o, dst); n += 1
    print(f"{n} verdicts copied back")
