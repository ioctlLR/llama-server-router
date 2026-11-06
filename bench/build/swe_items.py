#!/usr/bin/env python3
"""Assemble bench/items/swe/*.json from the captured cards, diffs and test runs in bench/build/captured/.

How the material was made is in bench/items/swe/README.md. Run: python3 bench/build/swe_items.py
"""
import json, pathlib, re

BUILD = pathlib.Path(__file__).resolve().parent
CAP = BUILD / "captured"
OUT = BUILD.parent / "items" / "swe"
SCRATCH = "/tmp/claude-1000/-home-user-src-vendor-llama-server-router/866894ce-5215-4c9d-894c-28e953f043da/scratchpad"
MAX_TOKENS_PROMPT = 28000


def scrub(text: str) -> str:
    """Neutral paths: no worktree names, no scratchpad prefix, one pytest tmp root."""
    text = re.sub(re.escape(SCRATCH) + r"/(wt-[\w-]+|swe-wt)", "/home/dev/llama-server-router", text)
    text = re.sub(re.escape(SCRATCH) + r"/tr1", "/var/log/strata", text)
    text = text.replace(SCRATCH, "/home/dev/scratch")
    text = re.sub(r"pytest-of-user/pytest-\d+", "pytest-of-dev/pytest-12", text)
    text = text.replace("~", "/home/dev")
    return text


def cap(name: str) -> str:
    return scrub((CAP / name).read_text())


def drop_exit(text: str) -> str:
    return re.sub(r"\nexit \d+\n?$", "\n", text)


def section(text: str, test_name: str) -> str:
    """One test's block from a pytest FAILURES section (header line through the line before the next header)."""
    lines = text.splitlines(keepends=True)
    hdr = re.compile(r"^_{3,} (.+?) _{3,}$")
    start = next(i for i, l in enumerate(lines) if (m := hdr.match(l.rstrip())) and m.group(1) == test_name)
    end = start + 1
    while end < len(lines) and not hdr.match(lines[end].rstrip()) and not lines[end].startswith("====="):
        end += 1
    return "".join(lines[start:end])


def splice(base: str, blocks: str, after_test: str, failed_lines: list[str], progress: dict[str, str],
           counts: tuple[str, str], after_failed: str) -> str:
    """Put extra failure blocks (captured in a separate run) into a full-suite output, as one run would show them."""
    for old, new in progress.items():
        assert base.count(old) == 1, old
        base = base.replace(old, new)
    blk = section(base, after_test)
    base = base.replace(blk, blk + blocks, 1)
    lines = base.splitlines(keepends=True)
    # the short summary lists failures in run order: the spliced ones go after the anchor test's line
    at = next(i for i, l in enumerate(lines) if l.startswith("FAILED ") and after_failed in l)
    lines[at + 1:at + 1] = [l + "\n" for l in failed_lines]
    base = "".join(lines)
    assert base.count(counts[0]) == 1, counts[0]
    return base.replace(counts[0], counts[1])


def tok(item: dict) -> int:
    return int(sum(len(m["content"]) for m in item["messages"]) / 3.6)


def write(item: dict) -> None:
    n = tok(item)
    assert n <= MAX_TOKENS_PROMPT, (item["id"], n)
    assert 12000 <= item["max_tokens"] <= 20000
    (OUT / f"{item['id']}.json").write_text(json.dumps(item, indent=1, ensure_ascii=False) + "\n")
    print(f"{item['id']}: ~{n} prompt tokens")


# --------------------------------------------------------------------------- reviewer

REVIEWER_SYSTEM = """You are the reviewer in a software pipeline. An implementer has finished a change against a card (the spec). You run the tests and review the change; you either approve it or send it back to be fixed. Here the tests have already been run for you and their output is included.

Review for correctness against the card, and for defects the tests do not catch: wrong logic, off-by-one errors, errors swallowed or raised where the contract says otherwise, tests that were weakened or assert nothing, and docs or config not kept in step with the code. Read the diff carefully; a passing test run does not mean the change is correct, and a failing test is a defect to report (name the code that causes it, not only the test)."""

REVIEWER_FORMAT = """## Your output

Reply with exactly this shape and nothing before it:

```
VERDICT: approve
FINDINGS: none
```

or

```
VERDICT: send back
FINDINGS:
1. <file>:<line> | <severity> | <defect, one sentence> | <why it matters, one sentence>
2. ...
```

Rules:
- `<file>` is the path as the diff shows it (for example `src/footprint/fit_parse.py`). `<line>` is the line number in the NEW version of the file (the `+` side of the diff hunk). Name the code that is wrong, not the test that caught it, unless the test itself is the defect.
- `<severity>` is one of: `blocker` (wrong behavior, data loss, a crash, or a test that hides a defect), `major` (wrong in a case the card or the code's own docstring covers, likely to bite), `minor` (real but unlikely to matter), `nit` (style or wording only; would not block a merge).
- One finding per distinct defect. If two failing tests have one cause, that is one finding.
- VERDICT is `send back` if there is at least one `blocker` or `major` finding, otherwise `approve`. An approve may list `minor` or `nit` findings.
- You are done when every defect you found is listed. Do not propose patches; one sentence each is enough."""


def reviewer_item(iid: str, card_title: str, card: str, diff_note: str, diff: str, run_cmd: str, run_out: str,
                  key: dict) -> dict:
    user = (f"## The card: {card_title}\n\n{card.strip()}\n\n"
            f"## The change\n\n{diff_note}\n\n```diff\n{diff.strip()}\n```\n\n"
            f"## Test run\n\n`{run_cmd}`\n\n```\n{run_out.strip()}\n```\n\n{REVIEWER_FORMAT}")
    return {"id": iid, "role": "reviewer", "max_tokens": 20000, "score": "planted",
            "messages": [{"role": "system", "content": REVIEWER_SYSTEM}, {"role": "user", "content": user}],
            "key": key}


def reviewers() -> None:
    pc_note = ("`src/pagecache.py` is new; `src/config.py` gains the preset's `mmproj`. The test file "
               "`tests/unit/test_pagecache.py` was written from the card before the implementation (its earlier "
               "tests are not shown); the diff adds the tests written during review. `config.load_presets` reads "
               "the old presets.ini; `PresetFacts` is its typed result.")
    write(reviewer_item(
        "swe-reviewer-01", "P3.5-1 page-cache residency", cap("card-p3.5-1.md").split("\n", 1)[1],
        pc_note, cap("reviewer-01.diff"),
        ".venv/bin/python -m pytest tests/unit/test_pagecache.py", drop_exit(cap("out-pc.txt")),
        {"verdict": "send back",
         "plants": [
             {"n": 1, "file": "src/pagecache.py", "function": "_mincore_pages", "line": 77, "caught_by_tests": False,
              "desc": "the low-bit mask was dropped: bytes(bitmap).count(1) counts only bytes equal to 1, but mincore "
                      "defines only bit 0 (the comment above says to mask), so pages with other bits set count as not "
                      "resident; _LOW_BIT is now unused"},
             {"n": 2, "file": "src/pagecache.py", "function": "process_file", "line": 208, "caught_by_tests": True,
              "desc": "the except clause returns 0/0 without missing.append(str(path)): an unreadable file is "
                      "swallowed, not reported (card: listed in the third return value); fails "
                      "test_unreadable_path_is_reported_not_raised"},
             {"n": 3, "file": "src/pagecache.py", "function": "_llama_cpp_model_files", "line": 283,
              "caught_by_tests": True,
              "desc": "off-by-one: range(1, total) skips the last shard (-0000N-of-0000N); fails "
                      "test_llama_cpp_model_with_shards_and_mmproj"}],
         "pre_existing_not_scored": [
             "tests/unit/test_pagecache.py test_cold_file_does_not_report_negative_resident loops once and breaks "
             "(weak test, in the original commit)",
             "Strata split --native shards are not listed (found 2026-10-18, beyond this card)"]}))

    p35_note = ("Three new modules under `src/footprint/` and their unit tests. Fixture files under "
                "`tests/fixtures/` (fit outputs, Strata logs, a stats JSON) are not shown. The module docstrings "
                "state each module's contract and are part of the spec.")
    write(reviewer_item(
        "swe-reviewer-02", "P3-5 engine-reported terms and log parsers", cap("card-p3-5.md").split("\n", 1)[1],
        p35_note, cap("reviewer-02.diff"),
        ".venv/bin/python -m pytest tests/unit/test_engine_reported.py tests/unit/test_fit_parse.py "
        "tests/unit/test_strata_log.py", drop_exit(cap("out-p35.txt")),
        {"verdict": "send back",
         "plants": [
             {"n": 1, "file": "src/footprint/fit_parse.py", "function": "parse", "line": 118, "caught_by_tests": True,
              "desc": "Host row read one group early: weights/kv/compute take groups 1/2/3, but group 1 is the "
                      "row's total (the comment on _HOST says so); fails the four fit tests' host asserts"},
             {"n": 2, "file": "src/footprint/strata_log.py", "function": "sizing", "line": 137,
              "caught_by_tests": False,
              "desc": "decode('utf-8') without errors='replace': a non-UTF-8 byte in the log raises "
                      "UnicodeDecodeError (a ValueError, not caught by except OSError), though the docstring says "
                      "it never raises on bad content"},
             {"n": 3, "file": "src/footprint/engine_reported.py", "function": "_int", "line": 34,
              "caught_by_tests": False,
              "desc": "the bool exclusion was dropped: True/False pass isinstance(value, int), so a bool fact is "
                      "reported as 1/0 against the docstring ('a bool is not an int')"},
             {"n": 4, "file": "tests/unit/test_engine_reported.py",
              "function": "test_strata_reported_non_int_values", "line": 66, "caught_by_tests": False,
              "desc": "the test was weakened: True and False were removed from the bad values (and the docstring "
                      "reworded), which is what hides plant 3"}],
         "pair_rule": "plants 3 and 4 are separate: one finding naming both files counts for both",
         "pre_existing_not_scored": []}))

    p26a_note = ("New `src/request_defaults.py`, its call in the catch-all in `src/api.py`, a field the fake "
                 "llama-server echoes back for the tests, and the README and CLAUDE.md kept in step. In `api.py`, "
                 "`envelope` is the dict handed to the scheduler; `r.models_config` is every model's `[openai]` "
                 "table, read per request.")
    write(reviewer_item(
        "swe-reviewer-03", "P2.6a the default reasoning effort is applied, not only advertised",
        cap("card-p2.6a.md").split("\n", 1)[1], p26a_note, cap("reviewer-03.diff"),
        ".venv/bin/python -m pytest tests/unit/test_request_defaults.py "
        "tests/contract/test_default_reasoning_effort.py", drop_exit(cap("out-p26a.txt")),
        {"verdict": "approve", "plants": [], "desc": "no defects: the commit as merged (ddad2ab), never fixed later"}))


# --------------------------------------------------------------------------- qa

QA_SYSTEM = """You are the QA agent in a software pipeline. You run the project's full test suite after a change and turn the run into a defect list for triage. Here the suite has already been run for you; its real output is below.

Your job: account for every failed or errored test. Group failures that share one cause into one defect. Separate real defects (the code under test is wrong) from environment or flaky failures (the machine, the network, a missing tool, a port, timing; the code would pass on a healthy machine)."""

QA_FORMAT = """## Your output

Reply with one JSON object in a fenced ```json block and nothing after it:

```json
{
  "defects": [
    {"tests": ["<test id as pytest prints it>", "..."],
     "symptom": "<what the test saw, one sentence>",
     "likely_cause_file": "<path of the source file most likely at fault, e.g. src/auth.py>",
     "likely_cause": "<the code behavior most likely at fault, one sentence>"}
  ],
  "environment": [
    {"tests": ["<test id>", "..."], "cause": "<the environment condition, one sentence>"}
  ]
}
```

Rules:
- Every failed or errored test id in the run appears in exactly one entry, under `defects` or `environment`.
- One `defects` entry per distinct cause; several tests with one cause go in one entry.
- `likely_cause_file` names a file under `src/` when the code is at fault, or a file under `tests/` only if the test itself is wrong.
- Use the test id exactly as the `FAILED` / `ERROR` lines print it (without the ` - message` suffix).
- You are done when every failed test is accounted for."""


def qa_item(iid: str, card_title: str, card: str, change: str, run_out: str, key: dict) -> dict:
    user = (f"## The change's card: {card_title}\n\n{card.strip()}\n\n## The change\n\n{change.strip()}\n\n"
            f"## The suite run\n\n`.venv/bin/python -m pytest tests` (the non-GPU tier)\n\n```\n{run_out.strip()}\n```\n\n"
            f"{QA_FORMAT}")
    return {"id": iid, "role": "qa", "max_tokens": 20000, "score": "classify",
            "messages": [{"role": "system", "content": QA_SYSTEM}, {"role": "user", "content": user}], "key": key}


QA1_CARD = """Tidy-up of the web UI and auth plumbing, after P2.8-3 (router API keys) and the dash title change.

- `[router] ui_title` (default `LLaMa Router`) names the UIs: `/dash`, `/chat` and `/translate` carry `__ROUTER_TITLE__` where the name goes, and `api.page_response` fills in the title, HTML-escaped, per request, so a reload renames them.
- Route auth (`api.ROUTE_AUTH`): `open` = `/health` and the UIs' static pages and assets; `admin` = `/router/reload`, `/router/start|stop|restart`, `/router/reset_history`, `/models/load`, `/models/unload`; `client` = everything else. A missing or unknown key is a 401; a client key on an admin route a 403.
- `auth.ApiKeyAuth` refuses a browser's cross-site request to every route that is not open, keys or no keys: `Sec-Fetch-Site` other than `same-origin` or `none` is cross-site (a `same-site` request comes from another host on the site and is refused too); without that header, an `Origin` whose host and port differ from `Host`, or a `null` Origin, is.
- Exit: the full non-GPU suite passes."""

QA1_CHANGE = """Files changed: `src/api.py` (route table entries, `page_response`), `src/auth.py` (`cross_site`). Ran on the dev box while two other suites were running on it."""

QA2_CARD = """Request-side follow-ups: the default reasoning effort and the rolling rates in `/status`.

- P2.6a: the catch-all fills `[openai].reasoning_effort.default` into a Chat Completions body unless the request names any effort or thinking switch of its own: `reasoning_effort`, `reasoning`, or `chat_template_kwargs.enable_thinking` / `.reasoning_effort` (so `enable_thinking: false` is never overridden). A Responses body gets `reasoning.effort` unless its `reasoning` has an `effort`.
- `/status`'s per-model `recent`: `LLMRouter.recent_rates()` is token-weighted over the model's LAST `RATE_WINDOW` (8) timed requests (newest first); prefill counts only requests with at least `RATE_MIN_PREFILL` (64) prompt tokens past the cache. The result is cached until a request is recorded or the history is reset (`reset_history` must drop the cache).
- `run.sh` logs to `router.log` through `tee` (unchanged by this change; its test runs the real script).
- Exit: the full non-GPU suite passes."""

QA2_CHANGE = """Files changed: `src/request_defaults.py`, `src/router.py` (`recent_rates`, `reset_history`). The whole suite ran on the CI runner's minimal container image."""


def qas() -> None:
    squat = cap("out-squat.txt").replace("tests/core/harness.py:240: RuntimeError",
                                         "tests/core/harness.py:238: RuntimeError")
    blocks = section(squat, "test_status_and_metrics_with_nothing_loaded")
    out1 = splice(drop_exit(cap("out-qa1.txt")), blocks, "test_ui_title_edit_renames_the_pages",
                  ["FAILED tests/contract/test_status_metrics.py::test_status_and_metrics_with_nothing_loaded - RuntimeError: router exited during startup"],
                  {"tests/contract/test_status_metrics.py ...    ": "tests/contract/test_status_metrics.py F..    "},
                  ("4 failed, 847 passed", "5 failed, 846 passed"), "test_config_reload.py")
    write(qa_item("swe-qa-01", "UI title and route auth tidy-up", QA1_CARD, QA1_CHANGE, out1, {
        "defects": [
            {"cause": "src/auth.py cross_site accepts Sec-Fetch-Site: same-site", "file": "src/auth.py",
             "tests": ["tests/unit/test_route_auth.py::test_a_cross_site_browser_request_is_recognized[headers4-True]"]},
            {"cause": "src/api.py ROUTE_AUTH classifies /router/reset_history as client instead of admin",
             "file": "src/api.py",
             "tests": ["tests/unit/test_route_auth.py::test_a_request_is_classified_as_routed[POST-/router/reset_history-admin]",
                       "tests/contract/test_api_keys.py::test_a_client_key_is_refused_the_admin_routes"]},
            {"cause": "src/api.py page_response no longer HTML-escapes ui_title", "file": "src/api.py",
             "tests": ["tests/contract/test_config_reload.py::test_ui_title_edit_renames_the_pages"]}],
        "environment": [
            {"cause": "the router's API port was taken between free_port() and the bind (Errno 98)",
             "tests": ["tests/contract/test_status_metrics.py::test_status_and_metrics_with_nothing_loaded"]}]}))

    notee = cap("out-notee.txt")
    names = ["test_group_signal_stops_the_router_and_logs_it_all[SIGINT]",
             "test_group_signal_stops_the_router_and_logs_it_all[SIGTERM]",
             "test_group_signal_stops_the_router_and_logs_it_all[SIGHUP]", "test_router_log_override_and_off"]
    blocks = "".join(section(notee, n) for n in names)
    failed = [l for l in notee.splitlines() if l.startswith("FAILED ")]
    out2 = splice(drop_exit(cap("out-qa2.txt")), blocks, "test_the_default_effort_is_filled_in_and_follows_a_reload",
                  failed, {"tests/contract/test_run_script.py ....  ": "tests/contract/test_run_script.py FFFF  "},
                  ("4 failed, 847 passed", "8 failed, 843 passed"), "test_default_reasoning_effort.py")
    write(qa_item("swe-qa-02", "default reasoning effort and rolling rates", QA2_CARD, QA2_CHANGE, out2, {
        "defects": [
            {"cause": "src/request_defaults.py _names_thinking treats enable_thinking: false as not named "
                      "(bool(ctk.get(...)) instead of 'in'), so the default effort overrides thinking off",
             "file": "src/request_defaults.py",
             "tests": ["tests/unit/test_request_defaults.py::test_chat_that_names_its_own_effort_or_switch_goes_as_sent[own3]",
                       "tests/contract/test_default_reasoning_effort.py::test_the_default_effort_is_filled_in_and_follows_a_reload"]},
            {"cause": "src/router.py recent_rates orders ORDER BY id (oldest first), so the window is the first 8 "
                      "requests, not the last 8", "file": "src/router.py",
             "tests": ["tests/stateful/test_loads_recording.py::test_recent_rates_are_token_weighted_over_the_window"]},
            {"cause": "src/router.py reset_history no longer clears the cached rates (self._rates = None removed)",
             "file": "src/router.py",
             "tests": ["tests/stateful/test_loads_recording.py::test_recent_rates_follow_new_rows_and_a_reset"]}],
        "environment": [
            {"cause": "tee is not on PATH in the runner image (run.sh: exec: tee: not found)",
             "tests": [l.split(" - ")[0].removeprefix("FAILED ") for l in failed]}]}))


# --------------------------------------------------------------------------- triage

TRIAGE_SYSTEM = """You are the triage agent in a software pipeline. QA has run the tests and filed a defect list. You sort each defect into exactly one class, judging against the card (the spec) given to you, so the right work gets scheduled and nothing is fixed twice."""

TRIAGE_FORMAT = """## Classes (use these exact strings)

- `card`: a real defect in this repo's code that the card (or a contract the spec excerpt states) says should behave otherwise. It becomes a fix card.
- `duplicate`: the same underlying cause as another defect in this list (a second symptom of one bug). Name the defect it duplicates. Of a group with one cause, exactly one defect is the `card` (or other class) and the rest are `duplicate` of it.
- `spec-gap`: behavior the card never specifies either way, so it needs a decision before anyone can call it right or wrong.
- `flaky-env`: not a code defect: the machine, the network, a missing tool, a taken port, no GPU, or timing; it passes on a healthy machine or on rerun with nothing changed.
- `wont-fix`: cosmetic with no effect on behavior, or out of scope by the card's own words (the card says it is not done, not parsed, not planned, or belongs to another repo).

Decide from the evidence each defect carries (its output, its rerun results, the reporter's notes). A timeout or a startup failure is not automatically flaky: look at whether it reproduces and what the logs say.

## Your output

Reply with one JSON array in a fenced ```json block and nothing after it, one object per defect, in the list's order:

```json
[
  {"id": "<defect id>", "class": "<one class>", "duplicate_of": "<defect id or null>", "card_title": "<title or null>"},
  ...
]
```

`duplicate_of` is set only for `duplicate`; `card_title` only for `card` (a short imperative title naming the code to fix). You are done when every defect in the list has exactly one object."""


def triage_item(iid: str, spec: str, defects: list[tuple[str, str]], key: dict) -> dict:
    body = "\n\n".join(f"### {d}\n\n{text.strip()}" for d, text in defects)
    fmt = TRIAGE_FORMAT
    user = f"## The spec\n\n{spec.strip()}\n\n## QA's defect list\n\n{body}\n\n{fmt}"
    return {"id": iid, "role": "triage", "max_tokens": 20000, "score": "classify",
            "messages": [{"role": "system", "content": TRIAGE_SYSTEM}, {"role": "user", "content": user}], "key": key}


def excerpt(text: str, start: str, n: int) -> str:
    lines = text.splitlines()
    i = next(k for k, l in enumerate(lines) if start in l)
    return "\n".join(lines[i:i + n])


def triage1() -> None:
    p35 = drop_exit(cap("out-p35.txt"))
    diff = cap("reviewer-02.diff")
    docstrings = ("Module contracts (the modules' docstrings, part of the spec):\n\n"
                  "- `footprint/strata_log.py`: \"Synchronous; the caller runs it off the event loop. It never raises "
                  "on bad content: a missing, unreadable or empty file, no marker, or a last start with no `expert "
                  "cache auto:` line yet all give `None`.\"\n"
                  "- `footprint/engine_reported.py`: \"A field is `None` when the engine does not serve the fact (an "
                  "older engine, the tier off), never 0.\" and `_int`: \"The value as an int, or None: a bool is not "
                  "an int, and neither is a float.\"\n"
                  "- `footprint/fit_parse.py`: \"The table's columns are renamed to the estimator's terms: model -> "
                  "weights, context -> kv, compute -> compute, unaccounted -> unaccounted.\" and \"The Host row's "
                  "first number is the total, not a term.\" Never raises.")
    spec = f"### P3-5 engine-reported terms and log parsers\n\n{cap('card-p3-5.md').split(chr(10), 1)[1].strip()}\n\n{docstrings}"
    hang = cap("out-hang.txt")
    hang = hang[hang.index("tests/unit/test_strata_log.py::test_swift_real_log"):]
    unicode = cap("out-unicode.txt").replace("/var/log/strata/strata-swift.log", "/opt/strata/strata-swift-iq3_s.log")
    unicode = re.sub(r"\n\s*~+\^+\n", "\n", unicode)
    squat = cap("out-squat.txt")
    squat_err = excerpt(squat, "E                   RuntimeError: router exited during startup", 1) + "\n" + \
        excerpt(squat, "ERROR:    [Errno 98]", 1)
    defects = [
        ("D1", f"`tests/unit/test_fit_parse.py::test_fit_35b_a3b` fails.\n\n```\n{excerpt(section(p35, 'test_fit_35b_a3b'), '>       assert f.host', 8)}\n```"),
        ("D2", f"`tests/unit/test_fit_parse.py::test_fit_27b` fails.\n\n```\n{excerpt(section(p35, 'test_fit_27b'), '>       assert f.host', 8)}\n```"),
        ("D3", "Strata log reader crashes on a real log. `sizing('/opt/strata/strata-swift-iq3_s.log')` on the "
               "deployed log (the engine echoes a model's partial token stream into it at times):\n\n"
               f"```\n{unicode.strip()}\n```\n\nReproduces every time on that file."),
        ("D4", "`strata_reported` turns a bool into a number. With a Strata build that serves "
               "`\"expert_slots\": true` (a feature flag) in its `engine` block:\n\n```\n"
               ">>> strata_reported({'extras': {'engine': {'expert_slots': True, 'expert_cache_mib': 13215}}})\n"
               "EngineReported(expert_slots=True, expert_cache_mib=13215, vram_free_mib=None, arena_mib=None, context=None)\n```\n\n"
               "`expert_slots` is `True`, which sums as 1 in the fit diff."),
        ("D5", "`tests/unit/test_strata_log.py` hangs after a change to the backwards block reader in "
               "`_last_marker` (it now steps back `read - _MARKER_LEN` bytes so a boundary marker is read whole). "
               f"Run with a 30 s limit:\n\n```\n{hang.strip()}\n```\n\nReran 3 times: hangs at the same test every "
               "time, at the same line; no other process was running."),
        ("D6", f"`tests/unit/test_fit_parse.py::test_padded_columns_and_two_devices` fails.\n\n```\n{excerpt(section(p35, 'test_padded_columns_and_two_devices'), '>       assert f.host', 8)}\n```"),
        ("D7", "`tests/contract/test_shutdown.py::test_shutdown_signal_stops_models_before_draining_streams[SIGTERM]` "
               "failed once with `httpx.ReadTimeout` while three test suites were running at once on the box. "
               "Reran it 5 times alone: 5 passed. Nothing in P3-5 touches the shutdown path."),
        ("D8", "The GPU tier (`./run_tests.sh`, `pytest -m gpu`) fails on the CI runner: `FileNotFoundError: "
               "[Errno 2] No such file or directory: '/home/dev/src/vendor/llama.cpp/build-vulkan/bin/llama-server'` "
               "for every test. The runner has no GPU and no llama.cpp build."),
        ("D9", "`tests/contract/test_status_metrics.py::test_status_and_metrics_with_nothing_loaded` failed:\n\n"
               f"```\n{squat_err}\n```\n\nThe test picks its port with bind-then-release; another suite was "
               "starting servers at the same time. Passed on rerun."),
        ("D10", "`sizing()` ignores the `[strata] note: 1210 MiB of VRAM free` line that the deployed log has after "
                "every start, so that figure is never reported."),
        ("D11", "After the Strata engine exits (crash or unload) and before anything restarts it, `sizing()` still "
                "returns the last start's sizing, as if that engine were running: the log has no stop marker and "
                "the reader looks only for start markers. Should a stopped engine's sizing be reported?"),
        ("D12", "`fit_parse.parse` names the table's `context` column `kv` and `model` column `weights` in `Fit`; "
                "the `llama-fit-params` output says `context` and `model`, which confused me when comparing them by eye."),
        ("D13", "Two Strata models configured with the same `log` path (both JSONs name `/opt/strata/strata.log`): "
                "`sizing()` for either model returns the sizing of whichever engine started last, which may be the "
                "other model's."),
    ]
    key = {"classes": {"D1": "card", "D2": "duplicate", "D3": "card", "D4": "card", "D5": "card", "D6": "duplicate",
                       "D7": "flaky-env", "D8": "flaky-env", "D9": "flaky-env", "D10": "wont-fix", "D11": "spec-gap",
                       "D12": "wont-fix", "D13": "spec-gap"},
           "groups": [["D1", "D2", "D6"]],
           "causes": {"D1": "fit_parse Host row groups shifted by one (planted)",
                      "D3": "strata_log.sizing decodes strictly (planted)",
                      "D4": "engine_reported._int accepts bool (planted)",
                      "D5": "_last_marker step-back never reaches 0 when pos <= _MARKER_LEN (planted for this item)"}}
    write(triage_item("swe-triage-01", spec, defects, key))


def triage2() -> None:
    qa1 = cap("out-qa1.txt")
    aw = cap("out-await.txt")
    notee = cap("out-notee.txt")
    route = section(qa1, "test_a_request_is_classified_as_routed[POST-/router/reset_history-admin]")
    route_e = "\n".join(l for l in route.splitlines() if l.startswith(("E ", ">")))
    keys = section(qa1, "test_a_client_key_is_refused_the_admin_routes")
    keys_e = "\n".join(l for l in keys.splitlines() if l.startswith(("E ", ">")) or "test_api_keys.py:" in l)
    cs = section(qa1, "test_a_cross_site_browser_request_is_recognized[headers4-True]")
    cs_e = "\n".join(l for l in cs.splitlines() if l.startswith(("E ", ">")) or l.startswith("headers ="))
    err_lines = [l for l in aw.splitlines() if l.startswith(("ERROR tests", "FAILED tests"))]
    first = section(aw, "ERROR at setup of test_no_key_is_a_401_in_openais_shape")
    first_e = "\n".join([l for l in first.splitlines() if "RuntimeError: router never answered" in l][:1] +
                        [l for l in first.splitlines() if l.startswith("E ") and ("GET /router" in l or "ASGI" in l)][:4])
    rp = section(aw, "test_a_cross_site_request_is_refused_without_a_keys_file")
    rp_e = "\n".join([l for l in rp.splitlines() if "RemoteProtocolError: peer closed" in l][-1:] +
                     [l for l in rp.splitlines() if "resp = httpx.request(method" in l])
    tee_e = excerpt(section(notee, "test_router_log_override_and_off"), "E               AssertionError", 1)
    spec = (cap("card-p2.8-3.md").strip() +
            "\n\n### Project convention (CLAUDE.md), part of the spec\n\n`auth.ApiKeyAuth` also refuses a browser's "
            "cross-site request (`auth.cross_site`: `Sec-Fetch-Site`, else `Origin` against `Host`) to every route "
            "that is not open, keys or no keys; `Sec-Fetch-Site` other than `same-origin` or `none` is cross-site. "
            "A route that changes state is never a `GET`.")
    defects = [
        ("E1", f"`tests/unit/test_route_auth.py::test_a_request_is_classified_as_routed[POST-/router/reset_history-admin]` fails.\n\n```\n{route_e}\n```"),
        ("E2", f"`tests/contract/test_api_keys.py::test_a_client_key_is_refused_the_admin_routes` fails.\n\n```\n{keys_e}\n```"),
        ("E3", f"`tests/unit/test_route_auth.py::test_a_cross_site_browser_request_is_recognized[headers4-True]` fails.\n\n```\n{cs_e}\n```"),
        ("E4", "After a refactor of `auth._deny`, every keyed-router test in `tests/contract/test_api_keys.py` errors at "
               f"setup with a startup timeout:\n\n```\n{chr(10).join(err_lines[:-1])}\n```\n\nFirst error, with the "
               f"router log tail:\n\n```\n{first_e}\n```\n\nReran the file 3 times on an idle box: the same 9 errors "
               "each time. The keyless contract tests in other files pass."),
        ("E5", f"In the same run, `tests/contract/test_api_keys.py::test_a_cross_site_request_is_refused_without_a_keys_file` "
               f"fails (keyless router, a cross-site request that should get a 403):\n\n```\n{rp_e}\n```\n\nReproduces every time."),
        ("E6", f"`tests/contract/test_run_script.py` (all 4 tests) fail on the CI runner's minimal image:\n\n```\n{tee_e}\n```\n\n"
               "Pass on the dev box."),
        ("E7", "`tests/contract/test_leases.py::test_long_poll_returns_on_the_state_change` failed once with "
               "`httpx.ReadTimeout` during a run with two other suites on the box. Reran 10 times alone: 10 passed."),
        ("E8", "A request carrying both `Authorization: Bearer <client key>` and `X-Api-Key: <admin key>` is treated "
               "as the client key (the Bearer one wins silently). Nothing says which header should win, or whether "
               "two different keys should be refused."),
        ("E9", "Repeated wrong keys are not slowed down: 10,000 requests with random keys all got a 401 at full "
               "speed, with no lockout or delay."),
        ("E10", "Opening `http://127.0.0.1:11434/dash` directly in a browser (not through the proxy) shows the page, "
                "but every panel is empty and the console shows 401s; there is no login form to enter a key."),
        ("E11", "pi's `local-models.json` still sends `apiKey: \"local\"`, which will get a 401 once a keys file is "
                "configured."),
        ("E12", "The 401 message reads \"You didn't provide an API key.\" — a contraction, unlike the router's "
                "other error messages."),
    ]
    key = {"classes": {"E1": "card", "E2": "duplicate", "E3": "card", "E4": "card", "E5": "duplicate",
                       "E6": "flaky-env", "E7": "flaky-env", "E8": "spec-gap", "E9": "spec-gap", "E10": "wont-fix",
                       "E11": "wont-fix", "E12": "wont-fix"},
           "groups": [["E1", "E2"], ["E4", "E5"]],
           "causes": {"E1": "ROUTE_AUTH reset_history classified client (planted)",
                      "E3": "cross_site accepts same-site (planted)",
                      "E4": "_deny sends the body without await: the response never completes (planted)"}}
    write(triage_item("swe-triage-02", spec, defects, key))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    reviewers()
    qas()
    triage1()
    triage2()
