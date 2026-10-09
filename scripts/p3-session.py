#!/usr/bin/env python3
"""
Starts one phase of one P3/P3.5 card as a fresh pi session on its model (--hermes for Hermes)

The card's spec, the guardrails and the tier for each phase come from
docs/p3-local-build.md, so the doc stays the single source; TIERS below maps
a tier to the model serving it, so a model swap is one line here:

    scripts/p3-session.py P3.5-2 tests        # the card's tests tier writes the failing tests
    scripts/p3-session.py P3.5-2 implement    # its implement tier makes them pass
    scripts/p3-session.py P3.5-2 review       # its review tier reviews the uncommitted work
    scripts/p3-session.py P3.5-2 fix          # the implement tier answers the review
    scripts/p3-session.py P3.5-1 review --print   # show the prompt, start nothing

Only a review round with no findings commits. The tests are left uncommitted
for Claude to review and commit; implement, then review and fix rounds as many
as it takes, work on one uncommitted tree, and the round that finds nothing
commits it with its review file. So tests and implement need a clean tree
(the previous step committed), review and fix need a dirty one (there is work
to review), and fix needs a review round to answer. The round number is the
count of `## Round` headings in docs/reviews/<card>.md.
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
HERMES_PROVIDER = "llama-server-router"  # the providers: key in ~/.hermes/config.yaml
PI_PROVIDER = "local-model"  # pi-local-models' provider, pointed at the router (~/.pi/agent/models.json)
# tier -> (model id, Hermes --reasoning level or None for the model's default).
# Under pi, "none" becomes P3_THINKING=off, which the p3-guard extension turns into
# chat_template_kwargs.enable_thinking=false on every request (pi-local-models has no knob).
TIERS: dict[str, tuple[str, str | None]] = {
    "strong": ("Qwen3.8-Flash-Next", None),
    "mid": ("Qwen3.8-27B", None),
    "fast": ("Qwen3.6-35B-A3B", "none"),
}
PI_THINKING = {"none": "off"}
# pi: only the tools a phase needs (Hermes's terminal,file,todo). The todo tool and the
# guardrail enforcement (bash/path blocks, commit gating by P3_PHASE) are
# ~/.pi/agent/extensions/todo.ts and p3-guard.ts; the guard activates on P3_CARD.
PI_TOOLS = "read,bash,edit,write,grep,find,ls,todo"
PHASES = ("tests", "implement", "review", "fix")

PHASE_TASK = {
    "tests": """\
Phase: TESTS for card {card}. Write failing tests from the spec below and
nothing else: do not write the implementation, not even a stub. Put them where
the repo's test tiers say (CLAUDE.md, "tests/ has three tiers"). Run the suite:
your new tests must fail because the code does not exist yet (ImportError,
AttributeError, 404), and every existing test must still pass. Do not commit:
the tests are reviewed, and fixed up if needed, before they are committed. End
with a short list of what each test pins.""",
    "implement": """\
Phase: IMPLEMENT card {card}. Its tests are committed; find them with
`git log --stat --grep '{card}'` and make them pass. Do not edit a test unless
it contradicts the spec below; if you do, say which and why in a comment beside
the change. If the card has no tests, write the tests you need with the
implementation. Run the full suite; everything passes. Do not commit: the work
is reviewed before it is committed.""",
    "review": """\
Phase: REVIEW card {card}, round {round}. Do not change any code. The work under
review is uncommitted: `git status` lists it, `git diff` shows the changes to
tracked files, and an untracked file is new (read it whole). Read it against the
spec below and run the full suite.{earlier} Append `## Round {round}` to
`docs/reviews/{card}.md` with one numbered finding per real defect, each with
file:line, what is wrong, and a concrete input or sequence that shows it; a
failing test is a finding. A style preference is not a finding. If there are no
findings and the suite passes, say under the heading why you are confident, then
commit everything (the work and the review file) as
`(feat) {card}: <what it does>`. Otherwise do not commit.""",
    "fix": """\
Phase: FIX card {card}, round {round}. Read `## Round {round}` in
`docs/reviews/{card}.md`. For each finding, fix it with a test that would have
caught it, or answer it under the finding if it is wrong (say why). Append
`Outcome: fixed, <what changed>` or `Outcome: declined, <why>` under each one.
Run the full suite; everything passes. Do not commit: the next review round
checks the outcomes.""",
}
EARLIER_ROUNDS = """ The earlier rounds are in `docs/reviews/{card}.md`:
check each `Outcome:` against the code, then review the whole of the work
again, not only what the fixes changed."""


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
    p.add_argument("--hermes", action="store_true", help="run the phase under Hermes instead of pi")
    a = p.parse_args()

    text = PLAN.read_text()
    row = card_row(text, a.card)
    who = row["implement"] if a.phase == "fix" else row[a.phase]
    if who not in TIERS:
        sys.exit(f"card {a.card} has no {a.phase} phase ({who!r} in the Order table)")
    model, reasoning = TIERS[who]

    review = REPO / "docs" / "reviews" / f"{a.card}.md"
    # Only "## Round <n>" counts: a fix session may add a heading like "## Round 1 Outcomes".
    rounds = len(re.findall(r"^## Round \d+[ \t]*$", review.read_text(), re.M)) if review.exists() else 0
    rnd = rounds + 1 if a.phase == "review" else rounds
    task = PHASE_TASK[a.phase].format(
        card=a.card, round=rnd,
        earlier=EARLIER_ROUNDS.format(card=a.card) if a.phase == "review" and rounds else "")

    prompt = "\n\n".join([
        f"You are working on the llama-server-router repo, card {a.card}, as {model}.",
        task,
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
    dirty = bool(git("status", "--porcelain"))
    if a.phase in ("tests", "implement") and dirty:
        sys.exit(f"working tree is not clean; {a.phase} starts from the previous step's commit")
    if a.phase in ("review", "fix") and not dirty:
        sys.exit(f"working tree is clean; there is no uncommitted work to {a.phase}")
    if a.phase == "fix" and not rounds:
        sys.exit(f"{review.relative_to(REPO)} has no review round to answer")

    fd, path = tempfile.mkstemp(prefix=f"{a.card}-{a.phase}-", suffix=".md")
    with os.fdopen(fd, "w") as f:
        f.write(prompt)
    agent = "hermes" if a.hermes else "pi"
    print(f"[p3-session] {a.card} {a.phase} on {model} via {agent} (prompt: {path})", flush=True)
    if a.hermes:
        # Only the toolsets a phase needs: the full set's schemas cost ~8k prompt tokens,
        # and browser/delegation/cron would let a session act outside its card.
        argv = ["hermes", "chat", "--provider", HERMES_PROVIDER, "-m", model,
                "--in", str(REPO), "--query-file", path, "--checkpoints",
                "-t", "terminal,file,todo"]
        if reasoning is not None:
            argv += ["--reasoning", reasoning]
        os.execvp("hermes", argv)
    # pi resolves project config, CLAUDE.md and sessions from the cwd; the prompt is the
    # first message (an @file would arrive as an attachment, not the task).
    os.chdir(REPO)
    os.environ["P3_CARD"] = a.card
    os.environ["P3_PHASE"] = a.phase
    if reasoning is not None:
        os.environ["P3_THINKING"] = PI_THINKING[reasoning]
    argv = ["pi", "--provider", PI_PROVIDER, "--model", model, "--tools", PI_TOOLS,
            "--name", f"{a.card} {a.phase} r{rnd}", "--", prompt]
    os.execvp("pi", argv)


if __name__ == "__main__":
    main()
