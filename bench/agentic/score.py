#!/usr/bin/env python3
"""
Scores one session of bench/agentic and prints its results row

    score.py <run-id>    # reads results/agentic/<run-id>/run.json, writes score.json there,
                         # prints the agentic.jsonl row (drive.sh appends it)

implement, fix  (the session's tree p3-bench-runs/<run-id>, each pytest in a 6G memory scope
                under `timeout 300`, with the tree's own .venv)
    given   the card's committed tests (eval/cards.json ref_tests) on the tree as the session left it
    ref     the reference commit's whole tests/ laid over a copy of the tree, its ref_tests run
            (so a session that edited a test is scored against the unedited one)
    suite   the full non-gpu suite of the tree as the session left it
    fix also: minimal = lines the session changed outside the planted spots (fix/<card>/bugs.patch;
            a changed line within 3 lines of a planted hunk counts as at the spot), tests/ excluded
test-write (eval/runner.py score on the draft, in its own 6G scope)
    given   the draft's tests that fail on the base for the right reason (valid red), of all of them
    ref     the draft's tests green on the reference implementation, of all of them
    kill_rate  the mutants (eval/<card>/mutants) the draft kills, as a percentage
"""

import json
import re
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

G = Path(__file__).resolve().parent
RESULTS = G.parent / "results" / "agentic"
RUNS = Path.home() / "src/vendor/p3-bench-runs"
DEV = Path.home() / "src/vendor/llama-server-router"
CARDS = json.loads((G / "eval" / "cards.json").read_text())
SCOPE = ["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=6G", "-p", "MemorySwapMax=0",
         "-p", "OOMPolicy=continue"]


def pytest(tree: Path, junit: Path, targets: list[str]) -> dict:
    with open(f"{junit}.log", "w") as log:
        p = subprocess.run([*SCOPE, "timeout", "300", ".venv/bin/python", "-m", "pytest", "-q",
                            "-p", "no:cacheprovider", "-m", "not gpu",
                            # a random seed made P3-3's mutation fuzz test OOM about 1 run in 4 (STATUS.md, 11-25)
                            "--hypothesis-seed=0", f"--junitxml={junit}", *targets],
                           cwd=tree, stdout=log, stderr=subprocess.STDOUT)
    try:
        root = ET.parse(junit).getroot()
        s = root if root.tag == "testsuite" else root.find("testsuite")
        t, f, e, sk = (int(s.get(a, 0)) for a in ("tests", "failures", "errors", "skipped"))
        return {"passed": t - f - e - sk, "total": t, "failed": f, "errors": e, "skipped": sk,
                **({"timeout": True} if p.returncode == 124 else {})}
    except (ET.ParseError, FileNotFoundError, AttributeError) as x:
        return {"passed": 0, "total": 0, "error": f"exit {p.returncode}: {x}"}


def hunks(diff: str, side: str) -> list[tuple[str, int, int, int]]:
    """(file, start, length, changed lines) per -U0 hunk, start/length on the old (-) or new (+) side"""
    out, f = [], None
    for line in diff.splitlines():
        if line.startswith(("--- a/", "+++ b/")):  # a deletion's +++ is /dev/null: keep the old path
            f = line[6:]
        elif m := re.match(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", line):
            o, ol, n, nl = int(m[1]), int(m[2] or 1), int(m[3]), int(m[4] or 1)
            start, length = (o, ol) if side == "-" else (n, nl)
            out.append((f, start, length, ol + nl))
    return out


def minimal(wt: Path, card: str) -> dict:
    planted = hunks((G / "fix" / card / "bugs.patch").read_text(), "+")
    diff = subprocess.run(["git", "-C", str(wt), "diff", "-U0", "HEAD", "--", ".", ":!tests", ":!docs/reviews"],
                          capture_output=True, text=True).stdout
    # an untracked new file is all outside the planted spots
    new = subprocess.run(["git", "-C", str(wt), "ls-files", "--others", "--exclude-standard", "--", ".",
                          ":!tests", ":!docs/reviews"], capture_output=True, text=True).stdout.split()
    outside = sum(len((wt / f).read_text(errors="replace").splitlines()) for f in new if (wt / f).is_file())
    at = 0
    for f, start, length, n in hunks(diff, "-"):
        near = any(f == pf and start <= ps + pl + 3 and ps - 3 <= start + max(length, 1) - 1
                   for pf, ps, pl, _ in planted)
        at, outside = (at + n, outside) if near else (at, outside + n)
    return {"lines_at_planted": at, "lines_outside": outside, "new_files": new}


def score_tree(run: dict) -> dict:
    card, wt, R = run["card"], RUNS / run["run_id"], RESULTS / run["run_id"]
    cfg = CARDS[card]
    out = {"given": pytest(wt, R / "given.xml", cfg["ref_tests"])}
    if out["given"].get("timeout"):
        # the same code hangs the other two runs as well: 10 more idle GPU minutes for no information
        skip = {"passed": 0, "total": 0, "error": "not run: the given tests hung (timeout 300)"}
        out.update(suite=skip, ref=skip)
        if run["task"] == "fix":
            out["minimal"] = minimal(wt, card)
        return out
    out["suite"] = pytest(wt, R / "suite.xml", ["tests"])
    cp = RUNS / f"{run['run_id']}-refcheck"
    shutil.rmtree(cp, ignore_errors=True)
    shutil.copytree(wt, cp, symlinks=True)
    try:
        arc = subprocess.run(["git", "-C", str(DEV), "archive", cfg["ref"], "tests"], capture_output=True, check=True)
        subprocess.run(["tar", "-x", "-C", str(cp)], input=arc.stdout, check=True)
        out["ref"] = pytest(cp, R / "ref.xml", cfg["ref_tests"])
    finally:
        shutil.rmtree(cp, ignore_errors=True)
    if run["task"] == "fix":
        out["minimal"] = minimal(wt, card)
    return out


def score_tests(run: dict) -> dict:
    R = RESULTS / run["run_id"]
    if not any((R / "draft" / "tests").rglob("test_*.py")):  # the runner would run pytest on no targets
        none = {"passed": 0, "total": 0}
        return {"given": none, "ref": none, "kill_rate": 0.0, "error": "no test files in the draft"}
    with open(R / "runner.log", "w") as log:
        subprocess.run([*SCOPE, sys.executable, str(G / "eval" / "runner.py"), "score", run["card"],
                        str(R / "draft"), str(R / "runner.json")], stdout=log, stderr=subprocess.STDOUT)
    try:
        s = json.loads((R / "runner.json").read_text())["summary"]
    except (FileNotFoundError, KeyError, json.JSONDecodeError) as x:
        return {"given": None, "ref": None, "kill_rate": None, "error": str(x)}
    return {"given": {"passed": s["red_right"], "total": s["tests"], "red_wrong": s["red_wrong"],
                      "red_passes": s["red_passes"], "broke_existing": s["red_broke_existing"]},
            "ref": {"passed": s["ref_green"], "total": s["ref_total"], "fixture_errors": s["ref_fixture_errors"]},
            "kill_rate": s["kill_rate"]}


def transcript(R: Path) -> dict:
    turns = tokens = 0
    stop = None
    try:
        for line in (R / "session.jsonl").open():
            d = json.loads(line)
            m = d.get("message") if d.get("type") == "message" else None
            if isinstance(m, dict) and m.get("role") == "assistant":
                turns += 1
                tokens += (m.get("usage") or {}).get("output", 0)
                stop = m.get("stopReason")
    except FileNotFoundError:
        pass
    return {"turns": turns, "tokens_out": tokens, "last_stop": stop}


def main(run_id: str) -> None:
    R = RESULTS / run_id
    run = json.loads((R / "run.json").read_text())
    sc = score_tree(run) if run["task"] in ("implement", "fix") else score_tests(run)
    (R / "score.json").write_text(json.dumps(sc, indent=1))
    tr = transcript(R)
    # pi -p exits 0 when the agent ends its turn; a stop on length or error is not a finished session
    ended = ("timeout" if run["exit"] == 124 else
             "done" if run["exit"] == 0 and tr["last_stop"] not in ("length", "error", "aborted") else "crash")
    row = {"kind": "agentic", "task": run["task"], "card": run["card"], "model": run["model"],
           "effort": run["effort"], "run_id": run_id, "given": sc.get("given"), "ref": sc.get("ref"),
           "suite": sc.get("suite"), "kill_rate": sc.get("kill_rate"), "wall_s": run["wall_s"],
           "turns": tr["turns"], "tokens_out": tr["tokens_out"], "ended": ended,
           "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(run["start"])),
           "last_stop": tr["last_stop"], "minimal": sc.get("minimal"),
           "escapes": {k: run[k] for k in ("venv_changed", "dev_changed", "guard_blocks")}}
    print(json.dumps(row))


if __name__ == "__main__":
    main(sys.argv[1])
