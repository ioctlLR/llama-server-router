#!/usr/bin/env python3
"""
Scores a tests draft for a replay card: valid red, green on the reference, mutant kill rate

    eval/runner.py validate P3-1                  # reference tests pass on the reference and kill every mutant
    eval/runner.py score P3-1 <draft> <out.json>  # <draft> holds the draft's files at their repo paths

Each pytest runs under `timeout 120`, with the bench's own venv (p3-bench-runs/.venv, from
bench/agentic/bench-venv.txt; never the dev checkout's or /opt's), in a throwaway
standalone repository under ~/src/vendor/p3-bench-runs/ (git init + fetch of one commit, so the
dev checkout's .git is only read) that is removed afterwards.
Mutants are `eval/<card>/mutants/*.patch`, applied to the reference commit's tree.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from pathlib import Path

EVAL = Path(__file__).resolve().parent
DEV = Path.home() / "src/vendor/llama-server-router"
RUNS = Path.home() / "src/vendor/p3-bench-runs"
VENV = RUNS / ".venv"
CARDS = json.loads((EVAL / "cards.json").read_text())
PYTEST_TIMEOUT = 120

RIGHT = re.compile(r"ModuleNotFoundError|ImportError|cannot import name|has no attribute|AttributeError|\b404\b")
WRONG = re.compile(r"fixture '[^']*' not found|Fixtures are not meant to be called|ScopeMismatch|SyntaxError|"
                   r"IndentationError|NameError|FileNotFoundError|TypeError: .*fixture")


def sh(*args, cwd=None, check=True, **kw):
    return subprocess.run(args, cwd=cwd, check=check, capture_output=True, text=True, **kw)


@contextmanager
def worktree(commit: str, tag: str):
    wt = RUNS / f"eval-{tag}-{os.getpid()}"
    sha = sh("git", "-C", str(DEV), "rev-parse", "--verify", f"{commit}^{{commit}}").stdout.strip()
    try:
        sh("git", "init", "-q", str(wt))
        sh("git", "-C", str(wt), "fetch", "-q", "--no-tags", str(DEV), sha)
        sh("git", "-C", str(wt), "checkout", "-q", "--detach", sha)
        (wt / ".venv").mkdir()
        for f in ("bin", "lib", "lib64", "include", "pyvenv.cfg"):
            if (VENV / f).exists():
                (wt / ".venv" / f).symlink_to(VENV / f)
        yield wt
    finally:
        shutil.rmtree(wt, ignore_errors=True)


def pytest(wt: Path, targets: list[str]) -> dict:
    """Run pytest; {key: (outcome, message)} per testcase from its JUnit XML, plus "_exit"."""
    with tempfile.NamedTemporaryFile(suffix=".xml", delete=False) as f:
        junit = f.name
    p = subprocess.run(["timeout", str(PYTEST_TIMEOUT), str(wt / ".venv/bin/python"), "-m", "pytest", *targets,
                        "-m", "not gpu", "-q", "-p", "no:cacheprovider", f"--junitxml={junit}"],
                       cwd=wt, capture_output=True, text=True)
    out = {"_exit": p.returncode, "_tail": (p.stdout + p.stderr)[-3000:]}
    try:
        root = ET.parse(junit).getroot()
    except (ET.ParseError, FileNotFoundError):
        return out
    finally:
        Path(junit).unlink(missing_ok=True)
    for tc in root.iter("testcase"):
        key = f"{tc.get('classname', '')}::{tc.get('name', '')}"
        outcome, msg = "passed", ""
        for tag in ("failure", "error", "skipped"):
            el = tc.find(tag)
            if el is not None:
                outcome = {"failure": "failed", "error": "error", "skipped": "skipped"}[tag]
                msg = ((el.get("message") or "") + "\n" + (el.text or ""))[:4000]
                break
        out[key] = (outcome, msg)
    return out


def cases(res: dict) -> dict:
    return {k: v for k, v in res.items() if not k.startswith("_")}


def overlay(src: Path, wt: Path) -> list[str]:
    files = []
    for f in sorted(src.rglob("*")):
        if f.is_file() and "__pycache__" not in f.parts:
            rel = f.relative_to(src)
            (wt / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, wt / rel)
            files.append(str(rel))
    return files


def test_files(files: list[str]) -> list[str]:
    return [f for f in files if f.startswith("tests/") and Path(f).name.startswith("test_") and f.endswith(".py")]


def in_files(key: str, files: list[str]) -> bool:
    """Does a JUnit key belong to one of these test files (classname is dotted, rooted at tests/ or the repo)?"""
    cls = key.split("::")[0]
    for f in files:
        mod = f[:-3].replace("/", ".")
        short = mod.removeprefix("tests.")
        if cls == mod or cls.startswith(mod + ".") or cls == short or cls.startswith(short + "."):
            return True
    return False


def key_file(key: str) -> str:
    """The test file of a JUnit key: classname is dotted and rooted at tests/ (tests/pytest.ini)"""
    parts = key.split("::")[0].split(".")
    for i in range(len(parts), 0, -1):
        f = "tests/" + "/".join(parts[:i]) + ".py"
        if parts[i - 1].startswith("test_"):
            return f
    return "tests"


def mutants(card: str) -> list[Path]:
    return sorted((EVAL / card / "mutants").glob("*.patch"))


def apply(wt: Path, patch: Path, reverse=False):
    sh("git", "-C", str(wt), "apply", *(["-R"] if reverse else []), str(patch))


def killed_by(res: dict, green: set[str]) -> tuple[bool, list[str]]:
    if res["_exit"] == 124:
        return True, ["(timeout)"]
    c = cases(res)
    hits = [k for k in green if c.get(k, ("missing", ""))[0] != "passed"]
    return bool(hits), hits


def validate(card: str) -> int:
    cfg = CARDS[card]
    ok = True
    with worktree(cfg["ref"], f"{card}-validate") as wt:
        for t in cfg["ref_tests"]:
            (wt / t).write_text(sh("git", "-C", str(DEV), "show", f"{cfg['tests_commit']}:{t}").stdout)
        res = pytest(wt, cfg["ref_tests"])
        c = cases(res)
        bad = {k: v for k, v in c.items() if v[0] not in ("passed", "skipped")}
        print(f"{card}: reference tests on the reference: {len(c) - len(bad)}/{len(c)} pass (exit {res['_exit']})")
        for k, v in bad.items():
            print(f"  FAIL {k}: {v[1][:300]}")
        ok &= not bad and bool(c)
        green = {k for k, v in c.items() if v[0] == "passed"}
        for m in mutants(card):
            try:
                apply(wt, m)
            except subprocess.CalledProcessError as e:
                print(f"  {m.stem}: PATCH DOES NOT APPLY: {e.stderr.strip()}")
                ok = False
                continue
            try:
                k, hits = killed_by(pytest(wt, cfg["ref_tests"]), green)
            finally:
                apply(wt, m, reverse=True)
            print(f"  {m.stem}: {'killed' if k else 'SURVIVES'} ({len(hits)} tests)")
            ok &= k
    print(f"{card}: {'VALID' if ok else 'NOT VALID'} ({len(mutants(card))} mutants)")
    return 0 if ok else 1


def classify_red(key: str, outcome: str, msg: str) -> str:
    if outcome == "passed":
        return "passes"
    if outcome == "skipped":
        return "skipped"
    if WRONG.search(msg):
        return "wrong"
    if RIGHT.search(msg):
        return "right"
    return "other"


def score(card: str, draft: Path, out: Path) -> int:
    cfg = CARDS[card]
    result = {"card": card, "draft": str(draft)}
    # 1. Valid red: the draft over the base, the whole suite.
    with worktree(cfg["base"], f"{card}-red") as wt:
        files = overlay(draft, wt)
        tfiles = test_files(files)
        result["files"], result["test_files"] = files, tfiles
        res = pytest(wt, ["tests"])
        if res["_exit"] == 124:
            res = pytest(wt, tfiles)
            result["red_existing_checked"] = False
        else:
            result["red_existing_checked"] = True
        red, broke = {}, {}
        for k, (o, msg) in cases(res).items():
            if in_files(k, tfiles):
                red[k] = {"class": classify_red(k, o, msg), "msg": msg[:600]}
            elif o in ("failed", "error"):
                broke[k] = msg[:600]
        # An existing test that fails once may be one of the suite's known flakes (Hypothesis
        # machines): rerun its file once, and count it only if it fails again.
        flaky = {}
        if broke:
            again = cases(pytest(wt, sorted({key_file(k) for k in broke})))
            for k in list(broke):
                if again.get(k, ("missing", ""))[0] == "passed":
                    flaky[k] = broke.pop(k)
        result["red_flaky_existing"] = sorted(flaky)
        result["red"], result["red_broke_existing"], result["red_exit"] = red, broke, res["_exit"]
        result["red_tail"] = res["_tail"][-1500:]
    # 2. Green on the reference: the draft's test files over the reference commit.
    with worktree(cfg["ref"], f"{card}-ref") as wt:
        overlay(draft, wt)
        res = pytest(wt, tfiles)
        c = {k: v for k, v in cases(res).items()}
        result["ref_exit"] = res["_exit"]
        result["ref_tail"] = res["_tail"][-1500:]
        result["ref"] = {k: {"outcome": o, "msg": m[:600]} for k, (o, m) in c.items()}
        green = {k for k, (o, _) in c.items() if o == "passed"}
        # 3. Mutants: killed when a test green on the reference fails on the mutant.
        kills = {}
        for m in mutants(card):
            apply(wt, m)
            try:
                k, hits = killed_by(pytest(wt, tfiles), green)
            finally:
                apply(wt, m, reverse=True)
            kills[m.stem] = {"killed": k, "by": sorted(hits)[:10]}
        result["mutants"] = kills
    n_red = len(result["red"])
    by = lambda cls: sum(1 for v in result["red"].values() if v["class"] == cls)
    result["summary"] = {
        "tests": len(result["ref"]) or n_red,
        "red_right": by("right"), "red_wrong": by("wrong"), "red_other": by("other"),
        "red_passes": by("passes"), "red_broke_existing": len(result["red_broke_existing"]),
        "ref_green": len(green), "ref_total": len(result["ref"]),
        # A module-level ImportError on the base hides a fixture or syntax error; the
        # reference run shows it, and it makes the red invalid all the same.
        "ref_fixture_errors": sum(1 for v in result["ref"].values()
                                  if v["outcome"] in ("failed", "error") and WRONG.search(v["msg"])),
        "killed": sum(v["killed"] for v in kills.values()), "mutants": len(kills),
        "kill_rate": round(100 * sum(v["killed"] for v in kills.values()) / len(kills), 1) if kills else None,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1, sort_keys=True))
    print(json.dumps(result["summary"]))
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate")
    v.add_argument("card", choices=list(CARDS))
    s = sub.add_parser("score")
    s.add_argument("card", choices=list(CARDS))
    s.add_argument("draft", type=Path)
    s.add_argument("out", type=Path)
    a = p.parse_args()
    if a.cmd == "validate":
        sys.exit(validate(a.card))
    sys.exit(score(a.card, a.draft.resolve(), a.out.resolve()))


if __name__ == "__main__":
    main()
