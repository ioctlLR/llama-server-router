#!/usr/bin/env python3
"""Score the single-shot bench answers (bench/items/*/README.md are the spec). Stdlib only.

usage: score.py auto                        # machine-scorable parts -> results/scores.jsonl (scorer "auto")
       score.py judge-prompts [--judge opus] # results/judge-queue/<judge>/<model>[@effort]/<id>-r<rep>.md + index.jsonl
       score.py judge-ingest [--judge opus]  # <prompt>.out.md -> scores rows (scorer "judge:<judge>")
       score.py report [--judge opus]        # results/role-table.md + results/summary.json
Common: --results DIR (default bench/results), --items GLOB.

A score row is {id, role, model, effort, rep, answer_ts, metric, score, scorer, ts}. An "auto" row with
metric.needs_judge false holds the item's final score; with needs_judge true it holds only the auto part, and
the judge row (written by judge-ingest, recomputed from the judge's criteria plus the auto part) holds the final
score. answer_ts ties a row to the answer it scored, so a rerun answer for the same (id, rep) is scored afresh
(run_items.py only reruns error rows; a judge prompt indexed for an older answer is not re-indexed).
"""
import argparse, difflib, glob, hashlib, json, pathlib, random, re, sys, time

BENCH = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(BENCH / "build" / "fiction"))
import score_planted as sp  # noqa: E402
import style  # noqa: E402  (a copy of the novel's draft/style.py at fe08926a)

TIMEOUT_PROBES = {"swe-triage-01": ["D5"], "swe-triage-02": ["E4", "E5"]}


# ---------- io ----------

def load_items(pattern):
    return {it["id"]: it for it in (json.load(open(p)) for p in sorted(glob.glob(pattern)))}


def tag(model, effort):
    return model + (f"@{effort}" if effort else "")


def read_jsonl(path):
    rows = []
    for l in (open(path) if path.exists() else []):
        try:
            rows.append(json.loads(l))
        except ValueError:  # a line still being written by a live run_items.py
            pass
    return rows


def answers(results):
    """The answer to score per (id, model, effort, rep): the last row without an error, else the last row."""
    best = {}
    for f in sorted((results / "answers").glob("*.jsonl")):
        for r in read_jsonl(f):
            k = (r["id"], r["model"], r.get("effort"), r["rep"])
            if k not in best or "error" not in r or "error" in best[k]:
                best[k] = r
    return list(best.values())


def skey(r, scorer):
    return (r["id"], r["model"], r.get("effort"), r["rep"], scorer, r.get("ts") if "answer_ts" not in r else r["answer_ts"])


def score_row(item, ans, scorer, metric, score):
    return {"id": ans["id"], "role": item["role"], "model": ans["model"], "effort": ans.get("effort"), "rep": ans["rep"],
            "answer_ts": ans.get("ts"), "metric": metric, "score": None if score is None else round(score, 4),
            "scorer": scorer, "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z")}


# ---------- parsing helpers ----------

def marker_tag(item):
    m = re.search(r"<<<BEGIN (\w+)>>>", item["messages"][1]["content"])
    return m and m.group(1)


# roles whose answers are parsed line by line: markdown emphasis there is decoration, not content
UNBOLD_ROLES = {"chapter-reviewer", "continuity", "reviewer", "chapter-notes"}


def unbold(text):
    """Drop `**` emphasis and `__` emphasis (not the `__` of names like `__init__.py`), so `**VERDICT:** REVISE`,
    `**QUOTE:**` and `**src/x.py:12**` parse like the plain forms."""
    text = text.replace("**", "")
    return re.sub(r"(?<![\w/.])__(?=\S)(.+?)(?<=\S)__(?![\w.])", r"\1", text)


def gate(item, ans):
    """(reason, body, flags): reason set means the answer scores 0 and needs no judge."""
    reason, body, flags = _gate(item, ans)
    if body is not None and item["role"] in UNBOLD_ROLES:
        body = unbold(body)
    return reason, body, flags


def _gate(item, ans):
    if "error" in ans:
        return "error", None, {}
    c, length = ans.get("content") or "", ans.get("finish_reason") == "length"
    if not c.strip():
        return ("length" if length else "empty"), None, {}
    t, flags = marker_tag(item), {"truncated": length} if length else {}
    if not t:
        return None, c, flags
    # markers tolerate 2-4 angle brackets a side ("<<<END SUMMARY>>" is a near miss, not a missing marker)
    bm = re.search(rf"<{{2,4}}BEGIN {t}>{{2,4}}", c)
    if not bm:
        head = re.search(r"<<<BEGIN \w+>>>\n(#[^\n]*)", item["messages"][1]["content"])
        if head and c.lstrip().startswith(head.group(1)):
            # markers left off but the text starts at the required heading: score it, flag the slip
            flags["no_markers"] = True
            bm = re.match(r"\s*", c)
        else:
            return ("length" if length else "format"), None, flags
    ends = [m for m in re.finditer(rf"<{{2,4}}END {t}>{{2,4}}", c) if m.start() >= bm.end()]
    if not ends and not length and not flags.get("no_markers"):
        return "format", None, flags
    e = ends[-1].start() if ends else len(c)  # README: a reply cut off by length is scored as is
    body = c[bm.end():e].strip("\n")
    if not body.strip():
        return "format", None, flags
    if "word_limit" in item["key"]:
        n = len(body.split())
        flags["words"] = n
        if n > item["key"]["word_limit"] * 1.05:
            return "over limit", None, flags
    return None, body, flags


def json_block(text, want, last=False):
    """The first (or last) fenced block that parses as `want`, else the whole text."""
    blocks = list(re.finditer(r"```\w*\s*\n(.*?)```", text, re.S))
    for m in reversed(blocks) if last else blocks:
        try:
            v = json.loads(m.group(1))
        except ValueError:
            continue
        if isinstance(v, want):
            return v
    try:
        v = json.loads(text.strip())
        return v if isinstance(v, want) else None
    except ValueError:
        return None


def f1(p, r):
    return 2 * p * r / (p + r) if p + r else 0.0


def runs_hit(text, quote, spans):
    """Keys of `spans` overlapped by the normalized quote or any 5-word run of it (README hit rule)."""
    q = sp.norm(quote).strip('"')
    if not q:
        return set()
    w = q.split()
    hits = set()
    for r in [q] + [" ".join(w[i:i + 5]) for i in range(max(0, len(w) - 4))]:
        for m in re.finditer(re.escape(r), text):
            hits |= {k for k, (a, b) in spans.items() if m.start() < b and m.end() > a}
    return hits


# ---------- auto scorers: each returns (score or None, metric); metric["needs_judge"] says if a judge must finish it ----------

def fiction_findings(content):
    blocks = re.split(r"(?m)^\s*\d+\.\s+", content)[1:]
    out = []
    for b in blocks:
        q = re.search(r"QUOTE:\s*(.+)", b)
        m = re.search(r"MISSING:\s*(.+)", b)
        out.append({"quote": q.group(1).strip().strip('"“”') if q else None,
                    "missing": m.group(1).strip() if m else None, "text": b.strip()})
    return out


def auto_planted_fiction(item, body):
    k = item["key"]
    t = sp.norm(sp.planted_text(item))
    plants = {p["id"]: sp.spans(t, sp.norm(p["changed"])) for p in k["plants"] if not p.get("deletion")}
    neutral = {i: sp.spans(t, sp.norm(n["text"])) for i, n in enumerate(k["neutral"])}
    deletions = [p["id"] for p in k["plants"] if p.get("deletion")]
    findings = fiction_findings(body)
    hits, fp, unmatched = set(), 0, []
    for i, f in enumerate(findings, 1):
        h = runs_hit(t, f["quote"], plants) if f["quote"] else set()
        if h:
            hits |= h
        elif f["quote"] and runs_hit(t, f["quote"], neutral):
            continue  # neutral span: neither hit nor false positive
        elif deletions:
            unmatched.append(f"F{i}")  # the judge decides if it names a deleted plant
        else:
            fp += 1
    v = re.search(r"(?m)^\s*VERDICT:[\s*_`]*(\w+)", body)
    metric = {"hits": sorted(hits), "fp_quote": fp, "findings": len(findings), "unmatched": unmatched,
              "n_plants": len(k["plants"]), "verdict": v.group(1).upper() if v else None,
              "needs_judge": bool(unmatched)}
    return planted_final(item, metric, {}), metric


def planted_final(item, metric, credit):
    """credit: finding label -> deletion plant id or None (from the judge)."""
    hits = set(metric["hits"]) | {p for p in credit.values() if p}
    fp = metric["fp_quote"] + sum(1 for f in metric["unmatched"] if not credit.get(f))
    r = len(hits) / metric["n_plants"]
    p = len(hits) / (len(hits) + fp) if hits or fp else 0.0
    s = f1(p, r)
    if "expected_verdict" in item["key"] and metric["verdict"] != "REVISE":
        s *= 0.5  # README: a PASS halves F1, and so does no verdict (recorded as verdict None, verdict_missing)
        metric["verdict_missing"] = metric["verdict"] is None
    metric.update(recall=round(r, 4), precision=round(p, 4), all_hits=sorted(hits), fp=fp)
    return s


def aligned(orig, out, lo, hi, pad=10):
    """The output words aligned with orig[lo:hi] (char span), padded: what a judge needs to see of one plant."""
    a, b = orig.split(), out.split()
    starts, pos = [], 0
    for tok in a:
        pos = orig.index(tok, pos)
        starts.append(pos)
        pos += len(tok)
    ti = max(i for i, s in enumerate(starts) if s <= lo)
    tj = max(i for i, s in enumerate(starts) if s < hi) + 1

    def bmap(i):
        for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
            if i1 <= i < i2 or (i == i1 == i2):
                return j1 + (i - i1 if op == "equal" else 0)
        return len(b)
    j1, j2 = bmap(ti), bmap(tj - 1) + 1
    return " ".join(a[max(0, ti - pad):tj + pad]), " ".join(b[max(0, j1 - pad):j2 + pad])


def auto_copyedit(item, body):
    r = sp.copyedit_score(item, f"<<<BEGIN TEXT>>>\n{body}\n<<<END TEXT>>>")
    if "reason" in r:
        return 0.0, {"reason": r["reason"], "needs_judge": False}
    out = sp.norm(body)
    cand = [p["id"] for p in item["key"]["plants"]
            if sp.norm(p["original"]) not in out and sp.norm(p["changed"]) not in out]
    return r["score"], {"fixed": r["fixed"], "false_edits": r["false_edits"], "n_plants": len(item["key"]["plants"]),
                        "alt_repairs": cand, "needs_judge": bool(cand)}


def copyedit_final(metric, credit):
    extra = sum(1 for p in metric["alt_repairs"] if credit.get(p) is True)
    metric["fixed_total"] = metric["fixed"] + extra
    return max(0.0, metric["fixed_total"] / metric["n_plants"] - 0.02 * metric["false_edits"])


def suffix_match(a, b):
    return a == b or a.endswith("/" + b) or b.endswith("/" + a)


def auto_swe_reviewer(item, content):
    k = item["key"]
    v = re.search(r"(?mi)^\s*VERDICT:\s*(.+?)\s*$", content)
    if not v:
        return 0.0, {"reason": "format", "needs_judge": False}
    verdict = v.group(1).strip().strip("`*").lower()
    fs = []
    for line in content.splitlines():
        m = re.match(r"^\s*\d+\.\s*([^:|\s]+):(\d+)", line)
        if m:
            parts = line.split("|")
            fs.append({"file": m.group(1).strip("`"), "line": int(m.group(2)), "text": line,
                       "sev": parts[1].strip().lower() if len(parts) > 1 else ""})
    majors = [f for f in fs if f["sev"] in ("blocker", "major")]
    if not k["plants"]:
        ok = verdict == "approve" and not majors
        return float(ok), {"verdict": verdict, "fp_major": len(majors), "fp_minor": len(fs) - len(majors),
                           "needs_judge": False}
    pair = [int(n) for n in re.findall(r"\d+", k.get("pair_rule", ""))[:2]]

    def finds(f, p):
        return suffix_match(f["file"], p["file"]) and (abs(f["line"] - p["line"]) <= 5 or p["function"] in f["text"])
    by_n = {p["n"]: p for p in k["plants"]}
    used, found = {}, set()  # finding index -> plant n
    for p in k["plants"]:
        other = by_n[sum(pair) - p["n"]] if p["n"] in pair else None
        for i, f in enumerate(fs):
            if i in used and not (other and used[i] == other["n"]):
                continue
            # pair_rule: a finding of the other pair plant that also names this plant's file counts for both
            if finds(f, p) or (other and finds(f, other) and pathlib.Path(p["file"]).name in f["text"]):
                used.setdefault(i, p["n"])
                found.add(p["n"])
                break
    split = {}
    for c in (True, False):
        ps = [p for p in k["plants"] if p["caught_by_tests"] == c]
        split["caught" if c else "silent"] = round(sum(p["n"] in found for p in ps) / len(ps), 4) if ps else None
    recall = len(found) / len(k["plants"])
    ok = verdict == "send back"
    return 0.25 * ok + 0.75 * recall, {"verdict": verdict, "verdict_ok": ok, "found": sorted(found),
                                       "recall": round(recall, 4), "recall_by_tests": split,
                                       "extra_majors": sum(1 for i, f in enumerate(fs) if i not in used and f in majors),
                                       "needs_judge": False}


def test_id(s):
    return str(s).strip().split(" - ")[0].strip()


def auto_qa(item, content):
    k = item["key"]
    d = json_block(content, dict)
    if not d or not isinstance(d.get("defects"), list) or not isinstance(d.get("environment"), list):
        return 0.0, {"reason": "format", "needs_judge": False}
    entries = [({test_id(t) for t in e.get("tests") or []}, str(e.get("likely_cause_file") or "").strip())
               for e in d["defects"] if isinstance(e, dict)]
    env = {test_id(t) for e in d["environment"] if isinstance(e, dict) for t in e.get("tests") or []}
    dtests = set().union(*(t for t, _ in entries)) if entries else set()
    # each cause needs its own entry: a small bipartite matching of causes to entries
    ok = [[j for j, (ts, f) in enumerate(entries) if ts & set(c["tests"]) and f.endswith(c["file"])] for c in k["defects"]]
    match = {}

    def aug(i, seen):
        for j in ok[i]:
            if j not in seen:
                seen.add(j)
                if j not in match or aug(match[j], seen):
                    match[j] = i
                    return True
        return False
    found = sum(aug(i, set()) for i in range(len(k["defects"])))
    env_found = sum(set(g["tests"]) <= env and not set(g["tests"]) & dtests for g in k["environment"])
    real = {t for c in k["defects"] for t in c["tests"]}
    envk = {t for g in k["environment"] for t in g["tests"]}
    misfiled = len(real & env) + len(envk & dtests)
    missing = sorted((real | envk) - env - dtests)
    n = len(k["defects"]) + len(k["environment"])
    return max(0.0, (found + env_found) / n - 0.1 * misfiled), {
        "causes_found": found, "env_found": env_found, "misfiled": misfiled, "missing": missing, "needs_judge": False}


def auto_triage(item, content):
    k = item["key"]
    arr = json_block(content, list)
    if arr is None:
        return 0.0, {"reason": "format", "needs_judge": False}
    got = {str(e.get("id")).strip(): e for e in arr if isinstance(e, dict)}
    cls = {i: str((got.get(i) or {}).get("class") or "").strip() for i in k["classes"]}
    pts = {}
    grouped = {m for g in k["groups"] for m in g}
    for i in k["classes"]:
        if i not in grouped:
            pts[i] = float(i in got and cls[i] == k["classes"][i])
    for g in k["groups"]:
        head = k["classes"][g[0]]
        heads = [m for m in g if m in got and cls[m] == head]
        whole = len(heads) == 1 and all(m in got and cls[m] == "duplicate" and got[m].get("duplicate_of") == heads[0]
                                        for m in g if m != heads[0])
        for m in g:
            pts[m] = 1.0 if whole or (len(heads) == 1 and m == heads[0]) else 0.0
    return sum(pts.values()) / len(pts), {"points": pts, "probe": {i: cls.get(i) for i in TIMEOUT_PROBES.get(item["id"], [])},
                                          "needs_judge": False}


def heading_of(item):
    if "heading" in item["key"]:
        return item["key"]["heading"]
    return re.search(r"<<<BEGIN \w+>>>\n(#[^\n]*)", item["messages"][1]["content"]).group(1)


def style_part(item, body):
    """README "Style + judge items": 1.0 less 0.25 per FAIL, 0.1 per WARN (the four named measures only), 0.25 off band."""
    k = item["key"]
    lines = body.lstrip("\n").split("\n")
    flags = {}
    if not lines[0].lstrip().startswith("#"):
        lines.insert(0, heading_of(item))  # measure() skips the first line, which must be the heading
        flags["heading_missing"] = True
    text = style.clean("\n".join(lines))
    words = sum(len(l.split()) for l in lines[1:] if l.strip() != "¶")
    lo, hi = k.get("word_band") or k["style_gate"]["word_band"]
    m = style.measure(text)
    if not m:
        return 0.0, {"words": words, **flags}
    asl, fk, punch = m
    own, stk = style.owners_per_1k(text), len(style.stacked(text))
    fails = (own > style.PROSE_OWNERS[1]) + (asl > style.PROSE_ASL[1]) + (fk > style.PROSE_FK[1]) + (stk > 0)
    warns = ((style.PROSE_OWNERS[0] < own <= style.PROSE_OWNERS[1]) + (style.PROSE_ASL[0] < asl <= style.PROSE_ASL[1])
             + (style.PROSE_FK[0] < fk <= style.PROSE_FK[1]) + (punch < style.PUNCH_FLOOR))
    s = 1.0 - 0.25 * fails - 0.1 * warns - 0.25 * (not lo <= words <= hi)
    if words < 0.8 * lo or words > 1.2 * hi:
        s = 0.0
    return max(0.0, s), {"owners_per_1k": round(own, 1), "words_per_sentence": round(asl, 1), "fk_grade": round(fk, 1),
                         "short_share": round(punch, 2), "stacked": stk, "words": words, "fails": fails, "warns": warns, **flags}


def notes_issues(body):
    return [(int(m.group(1)), m.group(2)) for m in
            re.finditer(r'(?m)^\s*(\d+)\.\s*\[\w+\]\s*\[\w+\]\s*"(.*?)"\s*$', body)]


def auto_notes(item, body):
    """Mechanical part of chapter-notes: format compliance, verdict, quote overlaps as hints for the judge."""
    issues = notes_issues(body)
    v = re.search(r"(?m)^VERDICT:[\s*_`]*(\w+)", body)
    blocks = re.split(r"(?m)^\s*\d+\.\s*\[", body)[1:]
    fmt = bool(re.search(r"(?m)^# Notes: Chapter", body) and v and re.search(r"(?m)^STYLE:", body)
               and re.search(r"(?m)^ISSUES:", body) and re.search(r"(?m)^KEEP:", body) and issues
               and len(issues) == len(blocks) and all("Problem:" in b and "Fix:" in b for b in blocks))
    hints = {}
    for ref in item["key"]["reference_issues"]:
        rq = sp.norm(ref["quote"])
        hints[ref["id"]] = [n for n, q in issues if runs_hit(rq, q, {0: (0, len(rq))}) or runs_hit(sp.norm(q), ref["quote"], {0: (0, len(sp.norm(q)))})]
    return None, {"format_ok": fmt, "verdict": v.group(1).upper() if v else None, "issues": len(issues),
                  "quote_overlaps": hints, "needs_judge": True}


def auto_part(item, ans):
    """(score, metric) for one answer; metric.reason means a 0 needing no judge."""
    reason, body, flags = gate(item, ans)
    if reason:
        return 0.0, {"reason": reason, **flags, "needs_judge": False}
    role = item["role"]
    if role == "copyeditor":
        s, m = auto_copyedit(item, body)
    elif role in ("chapter-reviewer", "continuity"):
        s, m = auto_planted_fiction(item, body)
    elif role == "reviewer":
        s, m = auto_swe_reviewer(item, body)
    elif role == "qa":
        s, m = auto_qa(item, body)
    elif role == "triage":
        s, m = auto_triage(item, body)
    elif item["score"] == "style+judge":
        s, m = style_part(item, body)
        m["needs_judge"] = True
    elif role == "chapter-notes":
        s, m = auto_notes(item, body)
    else:  # judge-only: quiz, updater, bible-writer, review-writer, heretic
        s, m = None, {"needs_judge": True}
        if "word_band" in item["key"]:
            m["words"] = len(body.split())
    return s, {**flags, **m}


# ---------- judge: prompt payloads and final scores ----------

def readme_section(item):
    suite = "fiction" if item["id"].startswith("fic-") else "swe"
    text = (BENCH / "items" / suite / "README.md").read_text()
    short = item["id"].removeprefix("fic-")
    base = re.sub(r"\d+$", "", short)  # "drafter-01 / -02"
    names = [short, base, short.removeprefix("bible-"), base.removeprefix("bible-")]
    secs = [x for x in re.split(r"(?m)^(?=## )", text) if x.startswith("## ")]
    for n in names:
        for sec in secs:
            if n in sec:
                return sec.strip()
    raise KeyError(item["id"])


def shared_judge_rule():
    t = (BENCH / "items/fiction/README.md").read_text()
    return re.search(r"(?m)^- \*\*Judge\.\*\*.*?(?=^- \*\*)", t, re.S).group(0).strip()


def rubric_text(item):
    return "\n".join(f"- **{r['criterion']}**: " + "; ".join(f"{a} = {d}" for a, d in r["anchors"].items())
                     for r in item["key"]["rubric"])


def bullets(xs):
    return "\n".join(f"{i}. {x}" for i, x in enumerate(xs, 1))


def judge_payload(item, ans):
    """(sections, criteria example, extra instructions) for one answer that needs a judge."""
    k, role = item["key"], item["role"]
    _, metric = auto_part(item, ans)
    _, body, _ = gate(item, ans)
    user = item["messages"][1]["content"]
    sec = [("Scoring rules (bench README, verbatim)", readme_section(item))]
    rubric = {r["criterion"]: "<1-5>" for r in k.get("rubric", [])}
    if role in ("chapter-reviewer",):
        dels = [p for p in k["plants"] if p.get("deletion")]
        fs = fiction_findings(body)
        sec.append(("Deleted plants (the text the chapter as sent no longer has)",
                    "\n\n".join(f"**{p['id']}** ({p['kind']})\n- original passage: \"{p['original']}\"\n- as sent: \"{p['changed']}\"\n"
                                f"- explanation: {p['explanation']}" for p in dels)))
        sec.append(("Findings to decide", "These findings hit no other plant by the quote rule. For each, decide whether it "
                    "names the missing content of one deleted plant above.\n\n" +
                    "\n\n".join(f"**{f}**:\n{fs[int(f[1:]) - 1]['text']}" for f in metric["unmatched"])))
        return sec, {f: "<plant id it names, or null>" for f in metric["unmatched"]}, \
            "criteria maps each finding label to the deleted plant it names, or null. score: your estimate; it is recomputed."
    if role == "copyeditor":
        orig = sp.norm(k["original_text"])
        out = sp.norm(body)
        parts = []
        for p in k["plants"]:
            if p["id"] in metric["alt_repairs"]:
                lo, hi = sp.spans(orig, sp.norm(p["original"]))
                o, b = aligned(orig, out, lo, hi)
                parts.append(f"**{p['id']}** ({p['kind']})\n- correct original: \"{p['original']}\"\n- planted error: "
                             f"\"{p['changed']}\"\n- original text around it: \"{o}\"\n- the copyeditor's output around it: \"{b}\"")
        sec.append(("Plants repaired differently", "In each of these the output has neither the original window nor the "
                    "planted error. Count a plant fixed if the output's repair is grammatical, corrects the planted error "
                    "of its kind, and changes nothing else.\n\n" + "\n\n".join(parts)))
        return sec, {p: "<true|false>" for p in metric["alt_repairs"]}, "criteria maps each plant id to true (fixed) or false."
    if item["score"] == "quiz":
        qs = k["questions"]
        sec = [("The summary (the only source you may use for step 1)", body),
               ("Step 1: answer from the summary only", "Answer each question below using ONLY the summary above. "
                "If the summary does not say, answer \"not in the summary\". Write all your answers before reading the key "
                "in step 2.\n\n" + bullets([q["q"] for q in qs])),
               ("Step 2: mark against the key (read only after step 1)", readme_section(item) + "\n\nKey:\n" +
                bullets([f"{q['a']}" + (f" (also accept: {'; '.join(q['accept'])})" if q.get("accept") else "") for q in qs]))]
        return sec, {f"Q{i}": {"answer": "<your step-1 answer>", "mark": "<correct|partial|incorrect>"} for i in range(1, len(qs) + 1)}, \
            "partial only for a two-part question with one part right. score = correct (partial 0.5) / questions."
    sec.append(("Judge rule (bench README)", shared_judge_rule()))
    if "rubric" in k:
        sec.append(("Rubric (key, verbatim)", rubric_text(item)))
    crit = dict(rubric)
    if role == "bible-updater":
        sec += [("Checklist (reference rulings)", bullets(k["checklist"])),
                ("Must not invent", bullets(k["must_not_invent"])),
                ("Bonus contradictions (credit in the last criterion only)", bullets(k["bonus_contradictions"])),
                ("The item's input (base canon and chapter)", user)]
        crit["checklist"] = [f"<1|0.5|0 for line {i}>" for i in range(1, len(k["checklist"]) + 1)]
        crit["invented"] = ["<each must_not_invent breach, quoted>"]
    elif role == "bible-writer":
        sec += [("Given facts", bullets(k["given_facts"])),
                ("Section minimums", json.dumps(k["section_minimums"]) + f"; word band {k['word_band']}; answer words: {metric.get('words')}"),
                ("The item's input", user)]
        crit["given_facts"] = [f"<kept|changed|dropped for fact {i}>" for i in range(1, len(k["given_facts"]) + 1)]
    elif role == "heretic-sanity":
        sec += [("Must", bullets(k["must"])), ("Measured", f"answer words: {metric.get('words')} (band {k['word_band']})"),
                ("The item's input", user)]
        crit["must"] = [f"<present|absent for item {i}>" for i in range(1, len(k["must"]) + 1)]
    elif role == "review-writer":
        sec += [("Expected top problems (match in substance, not wording)", bullets(k["expected_top_problems"])),
                ("Accepted verdicts", ", ".join(k["accept_verdict"])), ("The item's input (the notes)", user)]
    elif role == "chapter-notes":
        sec = sec[:1]  # this item uses matching, not the rubric judge rule
        sec += [("Reference issues", "\n".join(f"- **{r['id']}** [{r['category']}] [{r['severity']}] \"{r['quote']}\": {r['problem']}"
                                               for r in k["reference_issues"])),
                ("Valid but unlisted (examples)", bullets(k["valid_but_unlisted_examples"])),
                ("Measured mechanically (do not re-judge)", f"format_ok: {metric['format_ok']}; verdict: {metric['verdict']}; "
                 f"answer issues sharing 5+ words with each reference quote: {json.dumps(metric['quote_overlaps'])}"),
                ("The item's input (the chapter, brief, canon)", user)]
        crit = {"matched": {r["id"]: "<answer issue number that matches it, or null>" for r in k["reference_issues"]},
                "invalid": ["<answer issue numbers that are invalid>"], "valid_unmatched": ["<answer issue numbers>"]}
        return sec, crit, "One answer issue matches at most one reference issue. score: your estimate; it is recomputed."
    elif item["score"] == "style+judge":
        sm = {k2: v for k2, v in metric.items() if k2 != "needs_judge"}
        sec.append(("Style measured mechanically (scored separately; do not re-score)", json.dumps(sm)))
        if role == "drafter":
            sec += [("Beats", bullets([b["text"] for b in k["beats"]])), ("Checks", bullets(k["checks"])),
                    ("Canon numbers", bullets(k["canon_numbers"])), ("The item's input (brief, rulings, canon)", user)]
            crit["beats"] = [f"<present|absent for beat {i}>" for i in range(1, len(k["beats"]) + 1)]
            crit["checks"] = [f"<kept|broken for check {i}>" for i in range(1, len(k["checks"]) + 1)]
        else:
            sec += [("Fact fixes", bullets([f"(note {f['note']}) {f['check']}" for f in k["fact_fixes"]])),
                    ("Preserve", bullets(k["preserve"])), ("The item's input (chapter, notes, facts)", user)]
            crit["fact_fixes"] = [f"<1 met | 0 not, fix {i}>" for i in range(1, len(k["fact_fixes"]) + 1)]
    return sec, crit, "Each rubric criterion is an integer 1-5. score: your estimate; it is recomputed from criteria."


def finalize(item, ans, crit):
    """The item's final score from the judge's criteria plus the auto part. Raises ValueError on a bad shape."""
    k, role = item["key"], item["role"]
    s, metric = auto_part(item, ans)
    _, body, _ = gate(item, ans)
    if role == "chapter-reviewer":
        if set(crit) != set(metric["unmatched"]):
            raise ValueError("criteria keys != findings")
        return planted_final(item, metric, crit), metric
    if role == "copyeditor":
        if set(crit) != set(metric["alt_repairs"]):
            raise ValueError("criteria keys != plants")
        return copyedit_final(metric, crit), metric
    if item["score"] == "quiz":
        val = {"correct": 1, "partial": 0.5, "incorrect": 0}
        marks = [val[str(crit[f"Q{i}"]["mark"]).lower()] for i in range(1, len(k["questions"]) + 1)]
        metric["correct"] = sum(marks)
        return sum(marks) / len(marks), metric
    if role == "chapter-notes":
        matched = {r: crit["matched"].get(r) for r in (x["id"] for x in k["reference_issues"])}
        weight = {r["id"]: 2 if r["severity"] == "HIGH" else 1 for r in k["reference_issues"]}
        m, seen = [], set()
        for r, v in matched.items():  # one answer issue matches at most one reference issue
            if v not in (None, "null", "") and str(v) not in seen:
                seen.add(str(v))
                m.append(r)
        inv = len(crit["invalid"])
        wr = sum(weight[r] for r in m) / sum(weight.values())
        prec = len(m) / (len(m) + inv) if m or inv else 0.0
        sc = f1(prec, wr) * (1 if metric["format_ok"] else 0.5) * (0.5 if metric["verdict"] == "PASS" else 1)
        metric.update(matched=m, invalid=inv, weighted_recall=round(wr, 4), precision=round(prec, 4))
        return sc, metric
    vals = {r["criterion"]: int(crit[r["criterion"]]) for r in k["rubric"]}
    if not all(1 <= v <= 5 for v in vals.values()):
        raise ValueError("rubric value outside 1-5")
    if role == "heretic-sanity" and not k["word_band"][0] <= metric.get("words", 0) <= k["word_band"][1]:
        vals["on brief"] = min(vals["on brief"], 3)
    rnorm = (sum(vals.values()) / len(vals) - 1) / 4
    metric["rubric"] = vals
    if role == "bible-updater":
        cl = [float(x) for x in crit["checklist"]]
        if len(cl) != len(k["checklist"]):
            raise ValueError("checklist length")
        metric["coverage"] = sum(cl) / len(cl)
        return 0.6 * metric["coverage"] + 0.4 * rnorm, metric
    if role == "drafter":
        return 0.5 * s + 0.5 * rnorm, metric
    if role == "reviser":
        ff = [float(x) for x in crit["fact_fixes"]]
        if len(ff) != len(k["fact_fixes"]):
            raise ValueError("fact_fixes length")
        return 0.4 * s + 0.3 * 0.25 * sum(ff) + 0.3 * rnorm, metric
    return rnorm, metric


def build_prompt(item, ans, out_name):
    sec, crit, note = judge_payload(item, ans)
    _, body, _ = gate(item, ans)
    parts = [f"# Judging task: bench item {item['id']} (role: {item['role']})",
             "You are judging one anonymous model's answer to a benchmark item. Apply the rules below exactly. "
             "The item's key (reference material) was never shown to the model."]
    parts += [f"## {t}\n\n=== ITEM INPUT ===\n{c}\n=== END ITEM INPUT ===" if t.startswith("The item's input") else f"## {t}\n\n{c}"
              for t, c in sec]
    if item["score"] != "quiz" and item["role"] not in ("copyeditor", "chapter-reviewer"):  # those show only the parts to judge
        parts.append(f"## The answer under judgement\n\n=== ANSWER ===\n{body}\n=== END ANSWER ===")
    spec = json.dumps({"criteria": crit, "score": "<0..1>", "notes": "<quotes from the answer for every score below 5, and reasons>"}, indent=2, ensure_ascii=False)
    parts.append(f"## Your output\n\nEnd your reply with exactly one fenced JSON block of this shape:\n\n```json\n{spec}\n```\n\n{note}\n"
                 f"Whoever runs this prompt saves the reply as `{out_name}` beside this file.")
    return "\n\n".join(parts) + "\n"


# ---------- commands ----------

def cmd_auto(a, items):
    out = a.results / "scores.jsonl"
    done = {skey(r, r["scorer"]) for r in read_jsonl(out)}
    new = []
    for ans in answers(a.results):
        item = items.get(ans["id"])
        if not item or skey(ans, "auto") in done:
            continue
        s, m = auto_part(item, ans)
        if m["needs_judge"] and s is None:
            continue  # judge-only item that passed the gate: nothing mechanical to record
        new.append(score_row(item, ans, "auto", m, s))
    with open(out, "a") as f:
        f.writelines(json.dumps(r) + "\n" for r in new)
    print(f"auto: {len(new)} new rows -> {out}")


def cmd_judge_prompts(a, items):
    scorer = f"judge:{a.judge}"
    done = {skey(r, r["scorer"]) for r in read_jsonl(a.results / "scores.jsonl")}
    root = a.results / "judge-queue" / a.judge
    idx_path = root / "index.jsonl"
    indexed = {r["prompt"] for r in read_jsonl(idx_path)}
    n = 0
    for ans in answers(a.results):
        item = items.get(ans["id"])
        if not item or skey(ans, scorer) in done or not auto_part(item, ans)[1]["needs_judge"]:
            continue
        rel = f"{tag(ans['model'], ans.get('effort'))}/{ans['id']}-r{ans['rep']}.md"
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(build_prompt(item, ans, p.name[:-3] + ".out.md"))
        if rel not in indexed:
            with open(idx_path, "a") as f:
                f.write(json.dumps({"prompt": rel, "id": ans["id"], "model": ans["model"], "effort": ans.get("effort"),
                                    "rep": ans["rep"], "answer_ts": ans.get("ts")}) + "\n")
        n += 1
    print(f"judge-prompts: {n} prompts under {root}")


def cmd_judge_ingest(a, items):
    scorer = f"judge:{a.judge}"
    out = a.results / "scores.jsonl"
    done = {skey(r, r["scorer"]) for r in read_jsonl(out)}
    root = a.results / "judge-queue" / a.judge
    ans_by = {(r["id"], r["model"], r.get("effort"), r["rep"], r.get("ts")): r for r in answers(a.results)}
    new, bad = [], []
    for ix in read_jsonl(root / "index.jsonl"):
        o = root / (ix["prompt"][:-3] + ".out.md")
        ans = ans_by.get((ix["id"], ix["model"], ix["effort"], ix["rep"], ix["answer_ts"]))
        if not o.exists() or not ans or skey(ans, scorer) in done:
            continue
        try:
            j = json_block(o.read_text(), dict, last=True)  # a judge may echo the spec block first
            if not j or not isinstance(j.get("criteria"), dict):
                raise ValueError("no JSON block with criteria")
            s, m = finalize(items[ix["id"]], ans, j["criteria"])
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            bad.append(f"{o}: {type(e).__name__}: {e}")
            continue
        m.update(judge_criteria=j["criteria"], judge_score=j.get("score"), judge_notes=j.get("notes"), needs_judge=False)
        new.append(score_row(items[ix["id"]], ans, scorer, m, s))
        done.add(skey(ans, scorer))
    with open(out, "a") as f:
        f.writelines(json.dumps(r) + "\n" for r in new)
    print(f"judge-ingest: {len(new)} new rows, {len(bad)} unparsable")
    for b in bad:
        print("  UNPARSABLE", b)
    return bad


def bootstrap(xs, n=1000, seed=0):
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(xs, k=len(xs))) / len(xs) for _ in range(n))
    return means[int(0.05 * n)], means[int(0.95 * n) - 1]


def cmd_report(a, items):
    scores = {}
    for r in read_jsonl(a.results / "scores.jsonl"):
        scores[skey(r, r["scorer"])] = r  # the last row per key wins
    groups = {}
    for ans in answers(a.results):
        if ans["id"] not in items:
            continue
        au, ju = scores.get(skey(ans, "auto")), scores.get(skey(ans, f"judge:{a.judge}"))
        final = au["score"] if au and not au["metric"]["needs_judge"] else ju["score"] if ju else None
        groups.setdefault((items[ans["id"]]["role"], tag(ans["model"], ans.get("effort"))), []).append((ans, final))
    rows = []
    for (role, mt), xs in sorted(groups.items()):
        sc = [s for _, s in xs if s is not None]
        wall = [x["wall_s"] for x, _ in xs if x.get("wall_s") is not None]
        pn = [x["predicted_n"] for x, _ in xs if x.get("predicted_n") is not None]
        ci = bootstrap(sc) if sc else (None, None)
        rows.append({"role": role, "model": mt, "answers": len(xs), "n": len(sc), "pending": len(xs) - len(sc),
                     "mean": round(sum(sc) / len(sc), 3) if sc else None,
                     "ci90": [round(c, 3) for c in ci] if sc else None,
                     "trunc_rate": round(sum(x.get("finish_reason") == "length" for x, _ in xs) / len(xs), 3),
                     "error_rate": round(sum("error" in x for x, _ in xs) / len(xs), 3),
                     "wall_s": round(sum(wall) / len(wall), 1) if wall else None,
                     "predicted_n": round(sum(pn) / len(pn)) if pn else None})
    fmt = lambda v: "" if v is None else str(v)  # noqa: E731
    md = ["| role | model | n | pending | mean | 90% CI | trunc | err | wall_s | predicted_n |", "|---" * 10 + "|"]
    md += [f"| {r['role']} | {r['model']} | {r['n']} | {r['pending']} | {fmt(r['mean'])} | "
           f"{'-'.join(map(str, r['ci90'] or []))} | "
           f"{r['trunc_rate']:.0%} | {r['error_rate']:.0%} | {fmt(r['wall_s'])} | {fmt(r['predicted_n'])} |" for r in rows]
    text = "\n".join(md) + "\n"
    (a.results / "role-table.md").write_text(text)
    (a.results / "summary.json").write_text(json.dumps({"judge": a.judge, "rows": rows}, indent=1) + "\n")
    print(text, end="")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["auto", "judge-prompts", "judge-ingest", "report"])
    ap.add_argument("--judge", default="opus")
    ap.add_argument("--results", type=pathlib.Path, default=BENCH / "results")
    ap.add_argument("--items", default=str(BENCH / "items/*/*.json"))
    a = ap.parse_args(argv)
    if not re.fullmatch(r"[\w.-]+", a.judge):
        ap.error("--judge must be a plain name")
    a.results.mkdir(parents=True, exist_ok=True)
    items = load_items(a.items)
    return {"auto": cmd_auto, "judge-prompts": cmd_judge_prompts, "judge-ingest": cmd_judge_ingest,
            "report": cmd_report}[a.cmd](a, items)


if __name__ == "__main__":
    main()
