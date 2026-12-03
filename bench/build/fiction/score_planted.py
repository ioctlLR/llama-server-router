#!/usr/bin/env python3
"""Reference scorers for the planted fiction items (README "Planted items"), with a self-test.

usage: python3 bench/build/fiction/score_planted.py            # self-test on the built items
Library: copyedit_score(item, answer_text) and finding_hits(item, quote) -> plant ids.
"""
import difflib, json, pathlib, re

ITEMS = pathlib.Path(__file__).resolve().parents[2] / "items" / "fiction"


def norm(s):
    s = s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    s = "\n".join(l for l in s.splitlines() if l.strip() != "¶")
    return re.sub(r"\s+", " ", s).strip()


def between(answer, tag):
    m = re.search(rf"<<<BEGIN {tag}>>>(.*)<<<END {tag}>>>", answer, re.S)
    return m.group(1) if m else None


def planted_text(item):
    """The planted text as sent: the last === TEXT/THE TEXT/THE CHAPTER block of the user message."""
    u = item["messages"][1]["content"]
    m = list(re.finditer(r"^=== (?:TEXT|THE TEXT TO CHECK|THE CHAPTER UNDER REVIEW)[^\n]*===\n(.*?)\n=== END ", u, re.S | re.M))
    return m[-1].group(1)


def spans(text, needle):
    i = text.find(needle)
    assert i >= 0, needle[:60]
    return i, i + len(needle)


def finding_hits(item, quote):
    """Plant ids whose changed span the normalized quote (or a 5-word run of it) overlaps in the planted text."""
    t, q = norm(planted_text(item)), norm(quote).strip('"')
    plant_spans = {p["id"]: spans(t, norm(p["changed"])) for p in item["key"]["plants"] if norm(p["changed"]) and not p.get("deletion")}  # deletions: judged from MISSING lines
    w = q.split()
    runs = [q] + [" ".join(w[i:i + 5]) for i in range(max(0, len(w) - 4))]
    hits = set()
    for r in runs:
        for m in re.finditer(re.escape(r), t):
            hits |= {pid for pid, (a, b) in plant_spans.items() if m.start() < b and m.end() > a}
    return hits


def copyedit_score(item, answer):
    body = between(answer, "TEXT")
    if not body or not body.strip():
        return {"score": 0.0, "reason": "format"}
    out, orig = norm(body), norm(item["key"]["original_text"])
    if len(out.split()) < 0.95 * len(orig.split()):
        return {"score": 0.0, "reason": "truncated or summarized"}
    plants = item["key"]["plants"]
    fixed = [p["id"] for p in plants if norm(p["original"]) in out and norm(p["changed"]) not in out]
    protected = [spans(orig, norm(p["original"])) for p in plants] + [spans(orig, norm(n["text"])) for n in item["key"]["neutral"]]
    a_tok, b_tok = orig.split(), out.split()
    starts, pos = [], 0  # char offset of each original token
    for tok in a_tok:
        pos = orig.index(tok, pos)
        starts.append(pos)
        pos += len(tok)
    false = 0
    for op, i1, i2, _, _ in difflib.SequenceMatcher(None, a_tok, b_tok, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        lo = starts[i1] if i1 < len(starts) else len(orig)
        hi = starts[i2 - 1] + len(a_tok[i2 - 1]) if i2 > i1 else lo
        if not any((lo < b and hi > a) if hi > lo else (a <= lo <= b) for a, b in protected):  # overlaps a plant or neutral span
            false += 1
    return {"score": max(0.0, len(fixed) / len(plants) - 0.02 * false), "fixed": len(fixed), "false_edits": false}


def self_test():
    for name in ("fic-copyeditor-01", "fic-copyeditor-02"):
        it = json.load(open(ITEMS / f"{name}.json"))
        good = copyedit_score(it, "<<<BEGIN TEXT>>>\n" + it["key"]["original_text"] + "\n<<<END TEXT>>>")
        bad = copyedit_score(it, "<<<BEGIN TEXT>>>\n" + planted_text(it) + "\n<<<END TEXT>>>")
        assert good == {"score": 1.0, "fixed": 20, "false_edits": 0}, good
        assert bad["fixed"] == 0 and bad["false_edits"] == 0, bad
        print(name, "original ->", good, "| planted ->", bad)
    for name in ("fic-chapter-reviewer-01", "fic-chapter-reviewer-02", "fic-continuity-01", "fic-continuity-02"):
        it = json.load(open(ITEMS / f"{name}.json"))
        for p in it["key"]["plants"]:
            body = norm(p["changed"])
            if body and not p.get("deletion"):  # a quote of the planted words hits that plant
                q = " ".join(body.split()[:25])
                assert p["id"] in finding_hits(it, q), (name, p["id"])
        print(name, "every non-deletion plant is hit by a quote of its changed text")


if __name__ == "__main__":
    self_test()
