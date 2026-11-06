#!/usr/bin/env python3
"""Write each item's model-visible prompt (system + user; no key) to results/prompts/<suite>/<id>.md."""
import json, pathlib
B = pathlib.Path(__file__).resolve().parent.parent
for p in sorted(B.glob("items/*/*.json")):
    it = json.loads(p.read_text())
    out = B / "results/prompts" / p.parent.name / f"{it['id']}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    parts = [f"<!-- role: {it['role']}; scored: {it['score']}; max_tokens: {it.get('max_tokens')} -->"]
    parts += [f"## {m['role']}\n\n{m['content']}" for m in it["messages"]]
    out.write_text("\n\n".join(parts) + "\n")
print("exported")
