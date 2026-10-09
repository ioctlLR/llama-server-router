#!/usr/bin/env python3
"""
Starts one phase of one P3/P3.5 card as a fresh Hermes session on its model

The card's spec, the guardrails and the tier for each phase come from
docs/p3-local-build.md, so the doc stays the single source; TIERS below maps
a tier to the model serving it, so a model swap is one line here:

    scripts/p3-session.py P3.5-2 tests        # the card's tests tier writes the failing tests
    scripts/p3-session.py P3.5-2 implement    # its implement tier makes them pass
    scripts/p3-session.py P3.5-2 review       # its review tier reviews the diff
    scripts/p3-session.py P3.5-2 fix          # the implement tier answers the review
    scripts/p3-session.py P3.5-1 review --print   # show the prompt, start nothing

It refuses to start unless the checkout is on p3-footprint with a clean tree,
so a session never begins on top of another one's uncommitted work.
"""

import argparse
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PLAN = REPO / "docs" / "p3-local-build.md"
BRANCH = "p3-footprint"
PROVIDER = "llama-server-router"  # the providers: key in ~/.hermes/config.yaml
# tier -> (model id, Hermes --reasoning level or None for the model's default).
# fast is meant to become Qwen3.6-35B-A3B with "none" once it is benchmarked
# (its preset is roughed in, commented out, in /opt's presets.ini).
TIERS: dict[str, tuple[str, str | None]] = {
    "strong": ("Qwen3.8-Flash-Next", None),
    "mid": ("Qwen3.8-27B", None),
    "fast": ("Qwen3.6-35B-A3B", "qwen"),
}
PHASES = ("tests", "implement", "review", "fix")

PHASE_TASK = {
    "tests": """\
Phase: TESTS for card {card}. Write failing tests from the spec below and
nothing else: do not write the implementation, not even a stub. Put them where
the repo's test tiers say (CLAUDE.md, "tests/ has three tiers"). Run the suite:
your new tests must fail because the code does not exist yet (ImportError,
AttributeError, 404), and every existing test must still pass. Commit as
`(test) {card} tests: <what they pin>`.""",
    "implement": """\
Phase: IMPLEMENT card {card}. Find the card's test commit with
`git log --oneline --grep '{card}'` and make those tests pass. Do not edit a
test unless it contradicts the spec below; if you do, say which and why in the
commit message. If the card has no test commit, write the tests you need with
the implementation. Run the full suite; everything passes. Commit as
`(feat) {card} implement: <what it does>`.""",
    "review": """\
Phase: REVIEW card {card}. Do not change any code. Read the card's commits
(`git log -p --grep '{card}'`) against the spec below. Write
`docs/reviews/{card}.md`: one numbered finding per real defect, each with
file:line, what is wrong, and a concrete input or sequence that shows it. A
style preference is not a finding. If there are none, say so and why you are
confident. Commit as `(docs) {card} review: <n> findings`.""",
    "fix": """\
Phase: FIX card {card}. Read `docs/reviews/{card}.md`. For each finding, fix it
with a test that would have caught it, or answer it under the finding if it is
wrong (say why). Append `Outcome: fixed in <sha>` or `Outcome: declined, <why>`
under each one. Run the full suite; everything passes. Commit as
`(fix) {card} fix: <summary>`.""",
}


def section(text: str, heading: str) -> str:
    """The body under a markdown heading, up to the next heading of the same or higher level"""
    level = len(heading) - len(heading.lstrip("#"))
    m = re.search(rf"^{re.escape(heading)}\b.*$", text, re.M)
    if not m:
        sys.exit(f"{PLAN.name}: no section {heading!r}")
    rest = text[m.end():]
    end = re.search(rf"^#{{1,{level}}} ", rest, re.M)
    return (m.group(0) + rest[:end.start() if end else len(rest)]).strip()


def card_row(text: str, card: str) -> dict[str, str]:
    """The card's row in the Order table: who writes tests, implements, reviews"""
    for line in text.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 5 and cells[1].split(" ")[0] == card:
            return {"tests": cells[2], "implement": cells[3], "review": cells[4]}
    sys.exit(f"{PLAN.name}: card {card} is not in the Order table")


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, check=True).stdout.strip()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("card", help="card id from the Order table, e.g. P3.5-1")
    p.add_argument("phase", choices=PHASES)
    p.add_argument("--print", action="store_true", help="print the prompt and model, start nothing")
    a = p.parse_args()

    text = PLAN.read_text()
    row = card_row(text, a.card)
    who = row["implement"] if a.phase == "fix" else row[a.phase]
    if who not in TIERS:
        sys.exit(f"card {a.card} has no {a.phase} phase ({who!r} in the Order table)")
    model, reasoning = TIERS[who]

    prompt = "\n\n".join([
        f"You are working on the llama-server-router repo, card {a.card}, as {model}.",
        PHASE_TASK[a.phase].format(card=a.card),
        section(text, "## Guardrails"),
        section(text, f"### {a.card}"),
        "Background, read only what the card needs: docs/p3-local-build.md (this plan), "
        "docs/phased-plan.md (P3 / P3.5 scope and exit criteria), docs/scheduler-budgets.md "
        "(footprint terms and the VRAM ledger). CLAUDE.md is already in your context.",
    ])

    if a.print:
        print(f"# model: {model}\n\n{prompt}")
        return
    branch = git("rev-parse", "--abbrev-ref", "HEAD")
    if branch != BRANCH:
        sys.exit(f"checkout is on {branch}, not {BRANCH}")
    if git("status", "--porcelain"):
        sys.exit("working tree is not clean; commit or stash the previous session's work first")

    fd, path = tempfile.mkstemp(prefix=f"{a.card}-{a.phase}-", suffix=".md")
    with os.fdopen(fd, "w") as f:
        f.write(prompt)
    print(f"[p3-session] {a.card} {a.phase} on {model} (prompt: {path})", flush=True)
    # Only the toolsets a phase needs: the full set's schemas cost ~8k prompt tokens,
    # and browser/delegation/cron would let a session act outside its card.
    argv = ["hermes", "chat", "--provider", PROVIDER, "-m", model,
            "--in", str(REPO), "--query-file", path, "--checkpoints",
            "-t", "terminal,file,todo"]
    if reasoning is not None:
        argv += ["--reasoning", reasoning]
    os.execvp("hermes", argv)


if __name__ == "__main__":
    main()
