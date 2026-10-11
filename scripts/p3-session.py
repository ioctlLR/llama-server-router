#!/usr/bin/env python3
"""
Starts one phase of one P3/P3.5 card as a fresh pi session on its model (--hermes for Hermes)

The card's spec, the guardrails and the tier for each phase come from
docs/p3-local-build.md, so the doc stays the single source; TIERS below maps
a tier to the model serving it, so a model swap is one line here:

    scripts/p3-session.py P3.5-2 tests        # the card's tests tier writes the failing tests
    scripts/p3-session.py P3.5-2 implement    # its implement tier makes them pass
    scripts/p3-session.py P3.5-2 review       # its review tier pins each defect as a failing test
    scripts/p3-session.py P3.5-2 fix          # the implement tier makes them pass, tests untouched
    scripts/p3-session.py P3.5-1 review --print   # show the prompt, start nothing
    scripts/p3-session.py P3.5-2 tests --headless # run the phase to the end with no TUI, then exit
    scripts/p3-session.py P3.5-2 snapshot         # retake the tests/ snapshot after a hand-made fix

Only a review round with no findings commits. The tests are left uncommitted
for Claude to review and commit; implement, then review and fix rounds as many
as it takes, work on one uncommitted tree, and the round that finds nothing
commits it with its review file. So tests and implement need a clean tree
(the previous step committed), review and fix need a dirty one (there is work
to review), and fix needs a review round to answer. The round number is the
count of `## Round` headings in docs/reviews/<card>.md.
"""

import argparse
import hashlib
import json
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
# tier -> (model id, Hermes --reasoning level or None for the model's default,
#          per-request sampling overrides or None for the preset's).
# Under pi, "none" becomes P3_THINKING=off, which the p3-guard extension turns into
# chat_template_kwargs.enable_thinking=false on every request (pi-local-models has no knob),
# and the sampling dict travels as P3_SAMPLING (JSON), which the guard merges into every
# request body; llama.cpp takes a request's sampling over the preset's. Hermes gets neither
# sampling knob, only --reasoning.
# fast thinks: writing tests from a spec and reviewing are reasoning work. fast-nothink is
# the same model for the fully specified implement cards, with Qwen's non-thinking sampling
# (temp 0.7, top-p 0.8; the 35B-A3B preset carries the thinking-mode 0.6 / 0.95).
TIERS: dict[str, tuple[str, str | None, dict[str, float] | None]] = {
    "strong": ("Qwen3.8-Flash-Next", None, None),
    "mid": ("Qwen3.8-27B", None, None),
    "fast": ("Qwen3.6-35B-A3B", None, None),
    "fast-nothink": ("Qwen3.6-35B-A3B", "none", {"temperature": 0.7, "top_p": 0.8}),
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
Phase: REVIEW card {card}, round {round}. You own the tests and nothing else:
write only under `tests/` and to `docs/reviews/{card}.md`, never the
implementation. The work under review is uncommitted:
`git status` lists it, `git diff` shows the changes to tracked files, and an
untracked file is new (read it whole, except `docs/reviews/{card}.md`). Read it
against the spec below and run the full suite.{tampered}{earlier}

Probe in the test tree, not in /tmp: a randomized probe is a Hypothesis machine
or an invariant added to the ones under `tests/stateful/`, written there from
the start, so it stays for the next round instead of being rebuilt; first see
whether the invariants already there cover what you want to probe. /tmp is
only for a one-off check you will not keep.

Each real defect becomes a test that fails because of it, in the tier CLAUDE.md
names. Where the defect is one case of a rule the state should always keep (a
scheduler or recorder invariant), state the rule as an invariant in the
Hypothesis machines under `tests/stateful/`, so the whole class is caught, and
pin the sequence you found only as a regression example beside it. Assert on
what the system does (rows written, HTTP responses, `inspect()`) rather than on
private state, so the fix is free to choose its shape; if the defect is in
private state, say so in the finding. Make each test deterministic with the
harness's holds, gates and crashes, never with sleeps; extend
`tests/core/inproc.py` if it lacks the lever. Run the suite again: your new
tests fail on this tree, and nothing else does.

Append `## Round {round}` to `docs/reviews/{card}.md` with one numbered finding
per defect: file:line, what is wrong, the test(s) that pin it with the line of
failure output each one gives now, and why it matters. Do not prescribe the fix;
the tests are the requirement. A defect no test can show (prose, docs) is a
finding only with the reason no test can show it. A style preference is not a
finding. If there are no findings and the suite passes, say under the heading
why you are confident, then commit everything (the work, the tests and the
review file) as `(feat) {card}: <what it does>`. Otherwise do not commit.""",
    "fix": """\
Phase: FIX card {card}, round {round}. Read `## Round {round}` in
`docs/reviews/{card}.md`, and only that round: `grep -n '^## '` on the file
gives its first line, then read from there to the next heading. Each finding
names the tests that pin it, and they fail now. Make them pass by changing the
implementation. Do not touch anything under `tests/`, by any tool: the reviewer
owns the tests, and the next round is told about any change there. If a test is
wrong (it contradicts the spec, or forbids every correct fix), leave it failing
and answer under the finding `Outcome: disputed, <test>: <why>`; the next review
round decides. Otherwise append `Outcome: fixed, <what changed>` under each one;
a finding without a test is fixed or `Outcome: declined, <why>`. Run the full
suite; everything passes except the tests you disputed. Do not commit: the next
review round checks the outcomes.""",
}
EARLIER_ROUNDS = """ Read only the latest round of `docs/reviews/{card}.md`
(`grep -n '^## '` gives its first line; read from there to the end), not the
earlier ones: every earlier finding is pinned by a test, so the suite checks
those outcomes, and the round after each one already read it. For each finding
of the latest round, its tests passing is the check; read the fix's diff only
to see that it fixes the rule rather than special-casing the test's input
(that is a finding). Decide each `Outcome: disputed`: if the fix round is
right, correct or remove the test and say so; if not, say why the test stands
(it stays a finding). Then review the whole of the work again, not only what
the fixes changed."""
TAMPERED = """ These files under `tests/` changed after the fix round
started, and a fix round may not touch tests: {files}. Read `git diff` of each
first; restore what weakened a test, and treat the change as a finding."""


def tests_snapshot() -> dict[str, str]:
    """Hash of every file under tests/ that differs from HEAD (deleted ones as "-")"""
    # -z: unquoted paths, and a rename's origin as its own entry after the new path.
    out = subprocess.run(["git", "-C", str(REPO), "status", "-z", "--untracked-files=all", "--", "tests"],
                         capture_output=True, text=True, check=True).stdout
    snap = {}
    entries = iter(out.split("\0")[:-1])
    for entry in entries:
        if entry[0] in "RC":
            next(entries)
        path = entry[3:]
        f = REPO / path
        snap[path] = hashlib.sha256(f.read_bytes()).hexdigest() if f.is_file() else "-"
    return snap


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
    p.add_argument("phase", choices=PHASES + ("snapshot",),
                   help="a phase, or snapshot: retake the tests/ snapshot the next review compares against")
    p.add_argument("--print", action="store_true", help="print the prompt and model, start nothing")
    p.add_argument("--hermes", action="store_true", help="run the phase under Hermes instead of pi")
    p.add_argument("--headless", action="store_true",
                   help="no TUI: run the phase to its end, print the final answer and exit "
                        "(pi -p, Hermes --oneshot); the session is still saved")
    a = p.parse_args()

    if a.phase == "snapshot":
        # A round fixed by hand rather than by a fix session: the next review compares tests/
        # with the snapshot the last fix session took, so without a retake it reports the
        # previous review's own test changes as tampering.
        snap = REPO / git("rev-parse", "--git-path", f"p3-tests-{a.card}.json")
        snap.write_text(json.dumps(tests_snapshot(), indent=1, sort_keys=True))
        print(f"[p3-session] {a.card}: tests/ snapshot retaken ({snap})", flush=True)
        return

    text = PLAN.read_text()
    row = card_row(text, a.card)
    who = row["implement"] if a.phase == "fix" else row[a.phase]
    if who not in TIERS:
        sys.exit(f"card {a.card} has no {a.phase} phase ({who!r} in the Order table)")
    model, reasoning, sampling = TIERS[who]

    review = REPO / "docs" / "reviews" / f"{a.card}.md"
    # Only "## Round <n>" counts: a fix session may add a heading like "## Round 1 Outcomes".
    rounds = len(re.findall(r"^## Round \d+[ \t]*$", review.read_text(), re.M)) if review.exists() else 0
    rnd = rounds + 1 if a.phase == "review" else rounds
    # The fix phase may not touch tests/; the guard blocks its write/edit tools, and this
    # snapshot (taken when a fix starts, compared when the next review starts) catches bash.
    snap_file = REPO / git("rev-parse", "--git-path", f"p3-tests-{a.card}.json")
    tampered = ""
    if a.phase == "review" and snap_file.exists():
        old, new = json.loads(snap_file.read_text()), tests_snapshot()
        if changed := sorted(p for p in old.keys() | new.keys() if old.get(p) != new.get(p)):
            tampered = TAMPERED.format(files=", ".join(f"`{p}`" for p in changed))
    task = PHASE_TASK[a.phase].format(
        card=a.card, round=rnd, tampered=tampered,
        earlier=EARLIER_ROUNDS.format(card=a.card) if a.phase == "review" and rounds else "")

    prompt = "\n\n".join([
        f"You are working on the llama-server-router repo, card {a.card}, as {model}.",
        task,
        section(text, "## Guardrails"),
        section(text, f"### {a.card}"),
        "Background, read only what the card needs: docs/p3-local-build.md (this plan), "
        "docs/phased-plan.md (P3 / P3.5 scope and exit criteria), docs/scheduler-budgets.md "
        "(footprint terms and the VRAM ledger). CLAUDE.md is already in your context.",
        "Reading files: these documents and the source files are long, and a read stops "
        "at 50 KB, so a plain read of a large file shows only its start. Grep first "
        "(`grep -n '^#' <doc>` for a document's headings, `grep -n <name>` for a symbol), "
        "then read only the lines you need with an offset and limit. Never read a whole "
        "document up front.",
    ])

    if a.print:
        print(f"# model: {model} (tier {who}; thinking {'off' if reasoning == 'none' else 'default'}; "
              f"sampling {json.dumps(sampling) if sampling else 'preset'})\n\n{prompt}")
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
    if a.phase == "fix":
        snap_file.write_text(json.dumps(tests_snapshot(), indent=1, sort_keys=True))

    fd, path = tempfile.mkstemp(prefix=f"{a.card}-{a.phase}-", suffix=".md")
    with os.fdopen(fd, "w") as f:
        f.write(prompt)
    agent = "hermes" if a.hermes else "pi"
    print(f"[p3-session] {a.card} {a.phase} on {model} (tier {who}) via {agent}"
          f"{' headless' if a.headless else ''} (prompt: {path})", flush=True)
    if a.headless:
        # A headless agent may read a piped stdin as more prompt; it gets nothing.
        devnull = os.open(os.devnull, os.O_RDONLY)
        os.dup2(devnull, 0)
        os.close(devnull)
    if a.hermes:
        if sampling:
            print(f"[p3-session] Hermes has no sampling override; {who}'s {sampling} is not applied", flush=True)
        # Only the toolsets a phase needs: the full set's schemas cost ~8k prompt tokens,
        # and browser/delegation/cron would let a session act outside its card.
        argv = ["hermes", "chat", "--provider", HERMES_PROVIDER, "-m", model,
                "--in", str(REPO), "--query-file", path, "--checkpoints",
                "-t", "terminal,file,todo"]
        if reasoning is not None:
            argv += ["--reasoning", reasoning]
        if a.headless:
            argv.append("--oneshot")
        os.execvp("hermes", argv)
    # pi resolves project config, CLAUDE.md and sessions from the cwd; the prompt is the
    # first message (an @file would arrive as an attachment, not the task).
    os.chdir(REPO)
    os.environ["P3_CARD"] = a.card
    os.environ["P3_PHASE"] = a.phase
    # Only this tier's knobs reach the guard, not whatever a parent shell exported.
    os.environ.pop("P3_THINKING", None)
    os.environ.pop("P3_SAMPLING", None)
    if reasoning is not None:
        os.environ["P3_THINKING"] = PI_THINKING[reasoning]
    if sampling:
        os.environ["P3_SAMPLING"] = json.dumps(sampling)
    argv = ["pi", "--provider", PI_PROVIDER, "--model", model, "--tools", PI_TOOLS,
            "--name", f"{a.card} {a.phase} r{rnd}"]
    if a.headless:
        argv.append("--print")
    argv += ["--", prompt]
    os.execvp("pi", argv)


if __name__ == "__main__":
    main()
