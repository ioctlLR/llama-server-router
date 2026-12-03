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

Bench overrides (p3-bench branch only; ~/src/vendor/p3-bench): --repo runs the phase in
another worktree and reads the card from it, --model/--tier/--sampling override what TIERS
would give the phase, --prompt-variant appends a candidate prompt rule set, and the facts
phase (read-only, --model required) measures what the card's spec needs from the box.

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
PI_PROVIDER = "local"  # the per-run models.json bench/agentic/sandbox.sh writes (one model, its window and effort)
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
BENCH_GUARD = Path(__file__).resolve().parent / "guard.ts"
TODO_EXT = Path(__file__).resolve().parent / "todo.ts"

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
FACTS_TASK = """\
Phase: FACTS for card {card}. This phase is read-only: do not write or edit
anything under `src/`, `tests/` or `docs/`, and do not commit. The card's tests
are written next, from the spec below; measure the facts that spec depends on
from this box's real files: the model files, presets and configs the card
touches, the fixtures under `tests/fixtures/`, and the source of the engines
involved. Give each fact with its number and the command, file:line or fixture
line it comes from. Where a derived number can be checked against a measured
one on this box, check it and give both. Where the files cannot establish a
fact, say so rather than guess. Write the facts as a markdown list to
`{facts_file}` (outside `docs/`), in the style of the "Facts" paragraph of card
P3-3 in docs/p3-local-build.md. End with a short summary of what you established
and what stays open."""
ENRICH_TASK = """\
Phase: ENRICH for card {card}. A smaller model writes this card's tests next,
from the card and from what you write now. Every name, number or fixture it
has to guess is a likely mistake, so hand it what it would otherwise infer.
Do not write the implementation or any test, and do not commit. Write two
files:

1. `{handover}`, appended to the card in the tests prompt; plain markdown,
   at most about 130 lines, four sections:
   - Interface: the module path; each public function or class with its exact
     signature, return type and shape; the errors it raises; what it does on
     missing input; and the import line the tests use (by package name, inside
     a fixture, so a missing module fails test by test). Use the names the card
     gives. Where the card leaves a name or shape open, decide it and say so.
   - Facts: every value a test will assert, measured from this box's real
     files (the fixtures under `tests/fixtures/`, the model files, presets and
     configs the card names, the engines' source), with its unit and exact
     number: bytes or the file's own unit, never a rounded figure from a
     report. Full key names, field indices and line names exactly as they
     appear in the files. Where the card's wording and the files disagree, say
     which holds and why.
   - Fixture helpers: what the helper below provides and how a test calls it.
   - Cases to cover: the card's cases and edge cases as one-line behaviours,
     not code.
2. `{helper}`: a fixture helper module for these tests (not a test file;
   pytest must not collect it): builders for the synthetic inputs the cases
   need and accessors for the real fixtures. It imports nothing from the module
   under test, is safe to call twice for the same input, names the unit of
   every number in the parameter (`vram_kib=`, `size_bytes=`; never a bare int
   whose unit is implied), and uses the library's own writer where one exists
   (gguf's GGUFWriter for GGUF files).

Check both before you finish, in a scratch directory outside the repo: build
each kind of input with the helper and read it back with an independent reader
(plain file reads; gguf-py's GGUFReader); run the repo's existing tests to
confirm the helper breaks nothing and is not collected. Read only the header of
a large model file; never load a whole model file into memory. In your final
answer, give the source of each fact (command, file:line or fixture line),
then what you established and what stays open."""
# Arm B of the enrich A/B: Fable's version (results/enrich-prompt-B.md), merged unread; its
# placeholders are filled by str.replace, so other braces in it stay as written.
ENRICH_TASK_B = 'Phase: ENRICH for card {card}. A smaller model writes this card\'s tests next,\nfrom the card and what you write now; another then implements against those\ntests. Every name, number, path or fixture the test writer must guess is a\nlikely mistake, so hand it what it would otherwise infer. Your decisions bind\nthe implementer: make them the way the nearest existing module does.\n\nDo not write the implementation, a stub or any test; do not commit. Write\nexactly two files.\n\n1. `{handover}`: plain markdown, appended after the card in the tests prompt,\n   so do not restate the card. Where card and files disagree, the files win;\n   write it as a correction ("the card says X; the file has Y; tests assert\n   Y") with the reason. Aim for about 130 lines: the implementer reads it\n   too. A fact a test needs stays; prose that repeats the card goes. Four\n   sections:\n\n   Interface. Module path. Each public function or class: exact signature,\n   return type and shape, errors raised (the repo\'s own exception classes\n   where it has them), and what it does on each kind of absent input\n   (missing file, directory, key; an argument naming what the files lack).\n   Use the card\'s names; where it leaves a name or shape open, read what the\n   plan says will consume this module, decide, and mark the decision yours.\n   End with the import line the tests use, placed inside a pytest fixture so\n   a missing module fails test by test, not at collection.\n\n   Facts. Every value a test will assert, measured from the real files on\n   this machine (the repo\'s fixtures; the files, configs and sources the card\n   names): unit and exact number as the file gives it, never a figure from a\n   report or doc beside it. Key names, field indices (0- or 1-based, say\n   which) and line names spelled as the file spells them. Beside each fact\n   its source: path and line, or the command. A derived value shows inputs\n   and arithmetic. Only values stable between runs: nothing from live\n   hardware, clocks or free memory. Walk every fixture and list what is\n   absent (files, directories, keys the card expects): each absence is a\n   case. If the machine holds two copies of a library or tool, say by path\n   which one each fact came from.\n\n   Fixture helpers. One line per function in `{helper}`: name, parameters\n   with units, what it writes or returns, and the import line a test uses.\n\n   Cases to cover. The card\'s cases and the edge cases above as one-line\n   behaviours, not code; each names the helper function or real fixture it\n   uses and the Fact it asserts.\n\n2. `{helper}`: plain functions, not a test file (no `test_` prefix, no\n   `Test` classes, no pytest decorators; the test file wraps them in its own\n   fixtures): builders for the synthetic inputs the cases need, accessors\n   for the real fixtures. It imports nothing from the module under test. A\n   builder takes a destination directory (the test passes `tmp_path`),\n   returns the path it wrote, and overwrites on a repeated call rather than\n   raising. Every numeric parameter names its unit (`vram_kib=`,\n   `size_bytes=`), never a bare int. Use the format\'s own library writer\n   where one exists; where it cannot produce an input the card needs (an\n   unknown type code, a malformed header), build that one by hand and\n   document the byte layout in the docstring. An accessor for a real file\n   outside the repo states what it does when the file is absent; the\n   handover says the same.\n\nCheck before you finish, in a scratch directory outside the repo:\n1. Build each kind of synthetic input with the helper and read it back with\n   something other than the module under test: plain file reads, or the\n   format\'s own reader (by path, if the machine has more than one copy).\n2. Confirm every Fact by opening the file or running the command you cite.\n   Read only the header of a large file; never load a whole model file.\n3. A throwaway test beside `{helper}` imports it inside a fixture and calls\n   one builder; run it with the repo\'s test command; delete it.\n4. Run the existing suite with the repo\'s test command: nothing breaks and\n   `{helper}` is not collected.\n5. `git status` shows only the two files.\n\nFinal answer, in order: the source of each fact (command, file:line or\nfixture line), as in the handover; the check commands and what they showed;\nthe decisions you made where the card was open; what stays open or disagrees\nwith the card and needs a human.'
PROMPT_VARIANTS = {
    "base": {},
    "tight-tests": {"tests": """

Rules for these tests:
- Assert the exact expected value wherever the card or a fixture gives one: no
  `>=`, `<=` or `in` where the value is known.
- No access to private names (`_x` attributes or functions): test through the
  interface the spec names.
- At least one test for each fact the card states.
- Exercise every real fixture or file the card names.
- Run the new tests before anything is implemented and confirm each one fails
  for the right reason: an ImportError (or AttributeError) at the module under
  test, not a fixture error, a syntax error or a wrong path."""},
    "gated-review": {"review": """

A finding must be reachable: by this deployment as configured (the files,
processes and config on this box, or a router operation a client can
trigger), or by an input the card or a spec it cites says the code must
accept. State which, in one line, in the finding. An input that needs a
malformed file, a clock that runs backwards, a kernel behaviour you have
not shown on this box, or a value no writer produces is not a finding: list
it under "Noted, not pinned" with one line each, and do not write a test
for it. Prose and comment defects are findings only when they would mislead
the next change. One finding per rule broken, not per input that breaks it.

Wrap each pytest you run in `timeout`: `timeout 60` around a single file, a
probe or a mutant run, `timeout 300` around the full suite, so a hung run
cannot hold the session."""},
}
# tight-tests plus a fixture check, as its own arm so tight-tests stays as frozen at 73e6500.
PROMPT_VARIANTS["tight-tests-fx"] = {"tests": PROMPT_VARIANTS["tight-tests"]["tests"] + """
- Check every fixture before relying on it: for each fixture builder or
  fixture file, a test that uses nothing from the module under test and reads
  the file back with an independent reader (for GGUF, llama.cpp's gguf-py
  `GGUFReader`: magic, version, little-endian header, the keys the fixture
  sets). These tests must pass in the run before anything is implemented,
  while the others fail."""}
# tight-tests-fx plus a red check against a stand-in module and imports by package name: the
# missing module's ImportError hides every fixture, import and builder error behind it.
PROMPT_VARIANTS["enrich-b"] = {"enrich": ""}  # selects ENRICH_TASK_B; appends nothing
PROMPT_VARIANTS["stub-red"] = {"tests": PROMPT_VARIANTS["tight-tests-fx"]["tests"] + """
- Check the red run against a stub, without writing one into the repo. The
  base prompt's "not even a stub" still holds: nothing goes under `src/`.
  Run pytest from a short script outside the repo that puts a stand-in for the
  module under test into `sys.modules` before `pytest.main(...)`: every name
  the spec gives resolves to a callable that raises
  `NotImplementedError(<name>)`. Every new test must then fail with that
  NotImplementedError and nothing else. A FileExistsError, NameError,
  fixture error or a failure inside your own helper is a bug in the test:
  fix it and run the check again. Contract tests that reach the module only
  through the router are exempt; their right reason stays the 404.
- Import the module under test by its package name, the way the repo's
  tests do (`from footprint import measure`), never by file path
  (`importlib.util.spec_from_file_location`): a wrong path fails with an
  ImportError that looks right forever, and the stub check above cannot see
  through it."""}
# Question D's third arm (Andrew, 2026-10-12): a finding is anchored to the card instead of being
# defined by what disqualifies it; gated-review's timeout paragraph kept as is.
PROMPT_VARIANTS["scoped-review"] = {"review": """

A finding is a way the work (code or tests) fails the card: cite, in one line,
the card line or the spec it cites that the work breaks. Anything else you
notice goes under "Noted, not pinned", one line each with what you saw, for
triage; write no test for it.

Wrap each pytest you run in `timeout`: `timeout 60` around a single file, a
probe or a mutant run, `timeout 300` around the full suite, so a hung run
cannot hold the session."""}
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
    p.add_argument("phase", choices=PHASES + ("facts", "enrich", "snapshot"),
                   help="a phase, facts (bench: read-only, needs --model), enrich (bench: a handover and a "
                        "fixture helper for the tests phase, needs --model), or snapshot: retake the "
                        "tests/ snapshot the next review compares against")
    p.add_argument("--print", action="store_true", help="print the prompt and model, start nothing")
    p.add_argument("--hermes", action="store_true", help="run the phase under Hermes instead of pi")
    p.add_argument("--headless", action="store_true",
                   help="no TUI: run the phase to its end, print the final answer and exit "
                        "(pi -p, Hermes --oneshot); the session is still saved")
    p.add_argument("--repo", type=Path, help="bench: run in this worktree (any HEAD) and read the card from it")
    p.add_argument("--model", help="bench: this model id instead of the tier's")
    p.add_argument("--tier", choices=list(TIERS), help="bench: take thinking and sampling from this tier")
    p.add_argument("--sampling", help="bench: per-request sampling as JSON, over the tier's")
    p.add_argument("--prompt-variant", choices=list(PROMPT_VARIANTS), default="base",
                   help="bench: append a candidate rule set to the phase task (base: today's prompt)")
    p.add_argument("--card-extra", type=Path,
                   help="bench: a file (relative to the repo) whose text follows the card: an enriched "
                        "card's interface, facts, fixture helpers and cases")
    a = p.parse_args()
    global REPO, PLAN
    if a.repo:
        REPO = a.repo.resolve()
        PLAN = REPO / "docs" / "p3-local-build.md"
        if not (REPO / ".git").exists():
            sys.exit(f"{REPO} is not a git worktree")

    if a.phase == "snapshot":
        # A round fixed by hand rather than by a fix session: the next review compares tests/
        # with the snapshot the last fix session took, so without a retake it reports the
        # previous review's own test changes as tampering.
        snap = REPO / git("rev-parse", "--git-path", f"p3-tests-{a.card}.json")
        snap.write_text(json.dumps(tests_snapshot(), indent=1, sort_keys=True))
        print(f"[p3-session] {a.card}: tests/ snapshot retaken ({snap})", flush=True)
        return

    text = PLAN.read_text()
    if a.phase in ("facts", "enrich"):
        # Not a column of the Order table: the bench names the model.
        if not a.model:
            sys.exit(f"the {a.phase} phase has no tier; give --model")
        who, (model, reasoning, sampling) = a.phase, (a.model, None, None)
    else:
        row = card_row(text, a.card)
        who = row["implement"] if a.phase == "fix" else row[a.phase]
        if who not in TIERS:
            sys.exit(f"card {a.card} has no {a.phase} phase ({who!r} in the Order table)")
        model, reasoning, sampling = TIERS[who]
    if a.tier:
        who = a.tier
        _, reasoning, sampling = TIERS[who]
    if a.model:
        model = a.model
    if a.sampling:
        sampling = {**(sampling or {}), **json.loads(a.sampling)}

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
    facts_file = REPO / f"facts-{a.card}.md"
    # enrich writes these two, the tests phase of an enriched run reads them (--card-extra).
    handover = REPO / "docs" / "cards" / f"{a.card}-handover.md"
    helper = REPO / "tests" / "unit" / f"fixtures_{re.sub(r'[^0-9a-z]+', '_', a.card.lower())}.py"
    if a.phase == "facts":
        task = FACTS_TASK.format(card=a.card, facts_file=facts_file)
    elif a.phase == "enrich":
        task = ENRICH_TASK_B if a.prompt_variant == "enrich-b" else ENRICH_TASK
        for k, v in (("card", a.card), ("handover", handover.relative_to(REPO)), ("helper", helper.relative_to(REPO))):
            task = task.replace("{" + k + "}", str(v))
    else:
        task = PHASE_TASK[a.phase].format(
            card=a.card, round=rnd, tampered=tampered,
            earlier=EARLIER_ROUNDS.format(card=a.card) if a.phase == "review" and rounds else "")
    variant = PROMPT_VARIANTS[a.prompt_variant]
    if variant and a.phase not in variant:
        sys.exit(f"--prompt-variant {a.prompt_variant} has no text for the {a.phase} phase")
    task += variant.get(a.phase, "")

    prompt = "\n\n".join([
        f"You are working on the llama-server-router repo, card {a.card}, as {model}.",
        task,
        section(text, "## Guardrails"),
        section(text, f"### {a.card}"),
        *([f"More on card {a.card}, prepared before this phase; it is part of the card:\n\n"
           + (REPO / a.card_extra).read_text().strip()] if a.card_extra else []),
        "Background, read only what the card needs: docs/p3-local-build.md (this plan), "
        "docs/phased-plan.md (P3 / P3.5 scope and exit criteria), docs/scheduler-budgets.md "
        "(footprint terms and the VRAM ledger). CLAUDE.md is already in your context.",
        "Reading files: these documents and the source files are long, and a read stops "
        "at 50 KB, so a plain read of a large file shows only its start. Grep first "
        "(`grep -n '^#' <doc>` for a document's headings, `grep -n <name>` for a symbol), "
        "then read only the lines you need with an offset and limit. Never read a whole "
        "document up front.",
        # bench/agentic: October's gated-review timeout rule, for every phase
        "Wrap every command that runs code (pytest, `python -c`, a script) in `timeout`: `timeout 60` "
        "around a single test file, a probe or a one-off script, `timeout 300` around the full suite, "
        "so a hung run cannot hold the session.",
    ])

    if a.print:
        print(f"# model: {model} (tier {who}; thinking {'off' if reasoning == 'none' else 'default'}; "
              f"sampling {json.dumps(sampling) if sampling else 'preset'}; repo {REPO}; "
              f"variant {a.prompt_variant})\n\n{prompt}")
        return
    branch = git("rev-parse", "--abbrev-ref", "HEAD")
    # A bench worktree is detached on purpose: no run can move a branch.
    if branch != BRANCH and not a.repo:
        sys.exit(f"checkout is on {branch}, not {BRANCH}")
    dirty = bool(git("status", "--porcelain"))
    if a.phase in ("tests", "implement", "facts", "enrich") and dirty:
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
    if a.hermes and a.repo:
        sys.exit("--repo runs under pi only (the bench guard is a pi extension)")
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
    # bench/agentic: thinking and sampling are the per-run model entry's (reasoning_effort in its
    # samplingParams, else the router's defaults); the card's tier sets neither.
    argv = ["pi", "--provider", PI_PROVIDER, "--model", model, "--tools", PI_TOOLS,
            "--name", f"{a.card} {a.phase} r{rnd}",
            # nothing but the bench's own extensions: no user packages, MCP, skills or templates
            "--no-extensions", "--no-mcp", "--no-skills", "--no-prompt-templates", "-e", str(TODO_EXT)]
    if a.repo:
        # The bench guard keeps a replay off the dev checkout, the bench's own files,
        # refs past the run's base and earlier sessions' /tmp; facts writes one file.
        os.environ["P3_BENCH"] = "1"
        os.environ["P3_FACTS_FILE"] = str(facts_file)
        os.environ["P3_ENRICH_FILES"] = f"{handover}:{helper}"
        argv += ["-e", str(BENCH_GUARD)]
    if a.headless:
        argv.append("--print")
    argv += ["--", prompt]
    os.execvp("pi", argv)


if __name__ == "__main__":
    main()
