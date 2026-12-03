"""bench/score.py on synthetic answers: perfect answers score 1, garbage 0, auto is idempotent, judge prompts are
blind and complete, and a judge reply ingests into a final score.
Run: .venv/bin/python -m pytest bench/test_score.py
"""
import json, pathlib, sys

import pytest

BENCH = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(BENCH))
import score  # noqa: E402

ITEMS = score.load_items(str(BENCH / "items/*/*.json"))
MODEL = "Secret-Model-X"
# the fiction items come from a private manuscript and are gitignored; their tests skip without them
FICTION = any(i.startswith("fic-") for i in ITEMS)
needs_fiction = pytest.mark.skipif(not FICTION, reason="bench/items/fiction is private")


def perfect(item):
    k, role = item["key"], item["role"]
    if role == "copyeditor":
        return f"<<<BEGIN TEXT>>>\n{k['original_text']}\n<<<END TEXT>>>"
    if role in ("continuity", "chapter-reviewer"):
        f = []
        for p in k["plants"]:
            if p.get("deletion"):
                f.append(f"MISSING: {p['explanation']}\n   RULE: brief")
            else:
                f.append(f'QUOTE: "{" ".join(score.sp.norm(p["changed"]).split()[:25])}"\n   RULE: canon')
        head = "VERDICT: REVISE\n" if role == "chapter-reviewer" else ""
        return head + "FINDINGS:\n" + "\n".join(f"{i}. {x}" for i, x in enumerate(f, 1))
    if role == "reviewer":
        if not k["plants"]:
            return "VERDICT: approve\nFINDINGS: none"
        return "VERDICT: send back\nFINDINGS:\n" + "\n".join(
            f"{i}. {p['file']}:{p['line']} | major | {p['function']} is wrong | breaks it" for i, p in enumerate(k["plants"], 1))
    if role == "qa":
        d = {"defects": [{"tests": c["tests"], "likely_cause_file": c["file"]} for c in k["defects"]],
             "environment": [{"tests": g["tests"], "cause": "env"} for g in k["environment"]]}
        return "```json\n" + json.dumps(d) + "\n```"
    if role == "triage":
        head = {m: g[0] for g in k["groups"] for m in g[1:]}
        return "```json\n" + json.dumps([{"id": i, "class": c, "duplicate_of": head.get(i)} for i, c in k["classes"].items()]) + "\n```"
    return None


def write_answers(res, rows):
    (res / "answers").mkdir(parents=True, exist_ok=True)
    with open(res / "answers" / f"{MODEL}@high.jsonl", "a") as f:
        for i, (item_id, content, extra) in enumerate(rows):
            f.write(json.dumps({"id": item_id, "role": ITEMS[item_id]["role"], "model": MODEL, "effort": "high", "rep": 0,
                                "ts": f"t{i}", "content": content, "finish_reason": "stop", "predicted_n": 100,
                                "wall_s": 1.0, **extra}) + "\n")


def scores(res):
    return score.read_jsonl(res / "scores.jsonl")


@needs_fiction
def test_style_copy_matches_the_anchor_measures():
    t = score.style.clean(ITEMS["fic-copyeditor-01"]["key"]["original_text"])
    asl, fk, short = score.style.measure(t)
    assert (round(score.style.owners_per_1k(t), 1), round(asl, 1), round(fk, 1), round(short, 2)) == (3.5, 17.8, 6.0, 0.27)


def test_perfect_auto_answers_score_one_and_garbage_zero(tmp_path):
    auto_ids = [i for i in ITEMS if perfect(ITEMS[i]) is not None]
    write_answers(tmp_path, [(i, perfect(ITEMS[i]), {}) for i in auto_ids])
    score.main(["auto", "--results", str(tmp_path)])
    got = {r["id"]: r for r in scores(tmp_path)}
    for i in auto_ids:
        m = got[i]["metric"]
        if m["needs_judge"]:  # chapter-reviewer: the deletion plants wait for the judge
            assert ITEMS[i]["role"] == "chapter-reviewer" and m["unmatched"] and not m["fp_quote"], (i, m)
        else:
            assert got[i]["score"] == 1.0, (i, got[i])
    n = len(scores(tmp_path))
    score.main(["auto", "--results", str(tmp_path)])
    assert len(scores(tmp_path)) == n  # idempotent

    # garbage, an error and an empty reply, now as later answers (new ts) of the same rows
    bad = [(i, "lol no", {}) for i in ITEMS if i not in ("swe-qa-01", "fic-copyeditor-01")] + [("swe-qa-01", "", {"error": "HTTPError"})] + ([("fic-copyeditor-01", "", {"finish_reason": "length"})] if FICTION else [])
    (tmp_path / "answers" / f"{MODEL}@high.jsonl").unlink()
    write_answers(tmp_path, bad)
    score.main(["auto", "--results", str(tmp_path)])
    new = scores(tmp_path)[n:]
    judged = {"fic-bible-writer-01", "fic-bible-writer-02", "fic-bible-updater-01", "fic-bible-updater-02",
              "fic-chapter-notes-01", "fic-review-writer-01"}  # no markers to check: garbage goes to the judge
    assert {r["id"] for r in new} == set(ITEMS) - judged and all(r["score"] == 0 and r["metric"].get("reason") for r in new
                                          if r["id"] not in ("fic-continuity-01", "fic-continuity-02", "fic-chapter-reviewer-01", "fic-chapter-reviewer-02"))
    assert all(r["score"] == 0 for r in new)  # unparseable findings: no hits
    reasons = {r["id"]: r["metric"].get("reason") for r in new}
    assert reasons["swe-qa-01"] == "error" and reasons["swe-reviewer-01"] == "format"
    if FICTION:
        assert reasons["fic-copyeditor-01"] == "length" and reasons["fic-bible-summarizer-01"] == "format"


@needs_fiction
def test_judge_prompts_are_blind_complete_and_ingest(tmp_path):
    rev, quiz, upd = ITEMS["fic-chapter-reviewer-02"], ITEMS["fic-bible-summarizer-02"], ITEMS["fic-bible-updater-02"]
    summary = "<<<BEGIN SUMMARY>>>\nThe keeper is 58.\n<<<END SUMMARY>>>"
    write_answers(tmp_path, [(rev["id"], perfect(rev), {}), (quiz["id"], summary, {}), (upd["id"], "## New rulings\n| D26 | x |", {})])
    score.main(["auto", "--results", str(tmp_path)])
    score.main(["judge-prompts", "--results", str(tmp_path)])
    root = tmp_path / "judge-queue" / "opus"
    idx = score.read_jsonl(root / "index.jsonl")
    assert {r["id"] for r in idx} == {rev["id"], quiz["id"], upd["id"]} and all(r["model"] == MODEL for r in idx)
    prompts = {r["id"]: (root / r["prompt"]).read_text() for r in idx}
    for t in prompts.values():
        assert MODEL not in t and "high" not in t.split("## Your output")[1] and "```json" in t
    assert all(p["explanation"] in prompts[rev["id"]] for p in rev["key"]["plants"] if p.get("deletion"))
    assert "The keeper is 58." in prompts[quiz["id"]] and quiz["key"]["questions"][5]["a"] in prompts[quiz["id"]]
    assert upd["key"]["rubric"][1]["anchors"]["5"] in prompts[upd["id"]] and upd["key"]["checklist"][0] in prompts[upd["id"]]
    assert "| D26 | x |" in prompts[upd["id"]]
    score.main(["judge-prompts", "--results", str(tmp_path)])
    assert len(score.read_jsonl(root / "index.jsonl")) == 3  # no duplicate index rows

    out = {r["id"]: root / (r["prompt"][:-3] + ".out.md") for r in idx}
    # the reviewer's MISSING findings credit the two deleted plants -> F1 = 1 with REVISE
    ms = next(r for r in scores(tmp_path) if r["id"] == rev["id"])["metric"]["unmatched"]
    dels = [p["id"] for p in rev["key"]["plants"] if p.get("deletion")]
    out[rev["id"]].write_text('echo:\n```json\n{"criteria": {"F1": "<plant id>"}}\n```\nmine:\n```json\n' + json.dumps({"criteria": dict(zip(ms, dels)), "score": 1, "notes": ""}) + "\n```\n")
    qs = {f"Q{i}": {"answer": "x", "mark": "correct" if i == 1 else "incorrect"} for i in range(1, 29)}
    out[quiz["id"]].write_text("```json\n" + json.dumps({"criteria": qs, "score": 0.03, "notes": ""}) + "\n```")
    out[upd["id"]].write_text("no json here")
    bad = score.main(["judge-ingest", "--results", str(tmp_path)])
    assert len(bad) == 1 and upd["id"] in bad[0]
    j = {r["id"]: r for r in scores(tmp_path) if r["scorer"] == "judge:opus"}
    assert j[rev["id"]]["score"] == 1.0 and abs(j[quiz["id"]]["score"] - 1 / 28) < 1e-3
    score.main(["judge-ingest", "--results", str(tmp_path)])
    assert len([r for r in scores(tmp_path) if r["scorer"] == "judge:opus"]) == 2  # idempotent

    score.main(["report", "--results", str(tmp_path)])
    rows = {r["role"]: r for r in json.loads((tmp_path / "summary.json").read_text())["rows"]}
    assert rows["chapter-reviewer"]["mean"] == 1.0 and rows["bible-updater"]["pending"] == 1
    assert (tmp_path / "role-table.md").read_text().startswith("| role |")


@needs_fiction
def test_bold_markdown_parses_like_plain():
    """**VERDICT:**, **QUOTE:**, **file:line** and a bold verdict word score as the plain forms; no verdict is recorded."""
    for i in ("fic-chapter-reviewer-01", "fic-continuity-02", "swe-reviewer-01", "swe-reviewer-03"):
        it, plain = ITEMS[i], perfect(ITEMS[i])
        bold = (plain.replace("VERDICT: REVISE", "**VERDICT:** **REVISE**").replace("QUOTE:", "**QUOTE:**")
                .replace("VERDICT: send back", "**VERDICT:** **send back**").replace("VERDICT: approve", "__VERDICT:__ approve"))
        if it["role"] == "reviewer":
            bold = "\n".join(score.re.sub(r"^(\d+\. )(\S+:\d+)", r"\1**\2**", l) for l in bold.splitlines())
        assert bold != plain
        a, b = ({"id": i, "content": c, "finish_reason": "stop"} for c in (plain, bold))
        assert score.auto_part(it, a) == score.auto_part(it, b), i
    it = ITEMS["fic-chapter-reviewer-01"]
    s, m = score.auto_part(it, {"id": it["id"], "content": perfect(it).replace("VERDICT: REVISE\n", ""), "finish_reason": "stop"})
    assert m["verdict"] is None and m["verdict_missing"]
