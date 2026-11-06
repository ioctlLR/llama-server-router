# Copied read-only from a private manuscript repo draft/style.py at fe08926a (restart-from-ch1) for bench/score.py.
# Do not edit: re-copy with `git -C a private manuscript repo show fe08926a:draft/style.py`. Its style-allow.txt has no entries at that revision, so running without it is identical.
#!/usr/bin/env python3
"""Style gate for the the source manuscript (canon D20).

The Prologue and Ch. 1 are the approved voice. This script measures a file against them.
It reads the file type from its name: chapter prose, a .staging.md ledger, a .handoff.md
note, an arc-NN-MM.md plan, book-facts.md or canon.md.

Usage: python3 draft/style.py draft/chapter-02.md [...]
       python3 draft/style.py --scene draft/chapter-02.md   (after each scene: the last 800 words)
Exit code 1 if any FAIL. A WARN is for the session to report, not a stop.

draft/style-allow.txt lists stacked possessives the human has approved. Only the human edits it.
"""
import os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ANCHORS = ["prologue.md", "chapter-01.md"]
ALLOW_FILE = os.path.join(HERE, "style-allow.txt")

NOT_OWNERS = {"it's", "that's", "he's", "she's", "there's", "what's", "let's", "here's", "who's", "one's"}
VOWELS = "aeiouy"

# (warn above, fail above). Plan 13.2 sets the sentence and grade limits; the owner limits sit
# just above Ch. 1 (7.4 for the chapter, 15 at its densest 800 words).
PROSE_OWNERS = (9.0, 12.0)
SCENE_OWNERS = (20.0, 30.0)
PROSE_ASL = (18.0, 20.0)
PROSE_FK = (7.0, 8.0)
PUNCH_FLOOR = 0.20
SCENE_WORDS = 800
NOTES_OWNERS = (20.0, 30.0)
LEDGER_WORDS = (3000, 4000)
HANDOFF_WORDS = (300, 400)
CANON_WORDS = (9000, 12000)
FACTS_WORDS = (3000, 3500)
ARC_WORDS = (2000, 2500)
FACTS_HEADINGS = ["## Map", "## Clock", "## Running counts", "## Open questions"]
RULING_WORDS = 60
FIRST_NEW_RULING = 20
HANDOFF_HEADINGS = ["## Where everyone is", "## Time and light", "## Injuries and objects",
                    "## Promises still open", "## Last image"]


def clean(text):
    return text.replace("’", "'")


def words_of(text):
    return re.findall(r"[\w'-]+", text)


def owners_per_1k(text):
    """Possessives with a lowercase owner ("the sale's"), per 1,000 words."""
    words = words_of(text)
    if not words:
        return 0.0
    n = sum(w.endswith("'s") and w[0].islower() and w not in NOT_OWNERS for w in words)
    return n * 1000 / len(words)


def allowed():
    if not os.path.exists(ALLOW_FILE):
        return set()
    with open(ALLOW_FILE) as f:
        return {l.strip().lower() for l in f if l.strip() and not l.startswith("#")}


def stacked(text):
    """Stacked possessives ("x's y's") with only a space between them, not approved ones."""
    ok = allowed()
    hits = []
    for m in re.finditer(r"\b[\w-]+'s\s+[\w-]+'s\b", text):
        phrase = re.sub(r"\s+", " ", m.group()).lower()
        if phrase.split()[0] not in NOT_OWNERS and phrase not in ok:
            hits.append(phrase)
    return hits


def doubled(text):
    return [m.group(1).lower() for m in re.finditer(r"\b(\w[\w'-]*)\s+\1\b", text, re.I)
            if not m.group(1).isdigit()]


def syllables(w):
    w = re.sub(r"[^a-z]", "", w.lower())
    if not w:
        return 0
    n, prev = 0, False
    for c in w:
        cur = c in VOWELS
        if cur and not prev:
            n += 1
        prev = cur
    if w.endswith("e") and n > 1:
        n -= 1
    return max(n, 1)


def measure(text):
    """Words per sentence, Flesch-Kincaid grade and the share of sentences of 10 words or fewer."""
    body = text.split("\n", 1)[-1].replace("¶", " ")
    sents = [s for s in (re.sub(r"\s+", " ", m.group()).strip()
                         for m in re.finditer(r"[^.*!?\n]+[.!?]\"?\n?", body))
             if re.search(r"[A-Za-z]", s)]
    words = re.findall(r"[A-Za-z0-9'\-]+", body)
    if not sents or not words:
        return None
    asl = len(words) / len(sents)
    fk = 0.39 * asl + 11.8 * sum(syllables(w) for w in words) / len(words) - 15.59
    punch = sum(len(s.split()) <= 10 for s in sents) / len(sents)
    return asl, fk, punch


def over(value, limits, label, found):
    if value > limits[1]:
        found.append(("FAIL", f"{label} {value:.1f} (limit {limits[1]:g})"))
    elif value > limits[0]:
        found.append(("WARN", f"{label} {value:.1f} (aim for {limits[0]:g} or less)"))


def common(text, found):
    hits = stacked(text)
    if hits:
        found.append(("FAIL", f"{len(hits)} stacked possessive(s), first: {', '.join(hits[:5])}"))
    twice = doubled(text)
    if twice:
        found.append(("WARN", f"{len(twice)} doubled word(s), first: {', '.join(twice[:5])}"))


def kind_of(path):
    name = os.path.basename(path)
    if name.endswith(".staging.md"):
        return "ledger"
    if name.endswith(".handoff.md"):
        return "handoff"
    if name == "canon.md":
        return "canon"
    if name == "book-facts.md":
        return "facts"
    if re.fullmatch(r"arc-\d+-\d+\.md", name):
        return "arc"
    return "prose"


def check_prose(text):
    found = []
    common(text, found)
    over(owners_per_1k(text), PROSE_OWNERS, "lowercase-owner possessives per 1,000 words", found)
    m = measure(text)
    if m:
        asl, fk, punch = m
        over(asl, PROSE_ASL, "words per sentence", found)
        over(fk, PROSE_FK, "Flesch-Kincaid grade", found)
        if punch < PUNCH_FLOOR:
            found.append(("WARN", f"{punch * 100:.0f}% of sentences at 10 words or fewer (floor 20%)"))
    return found


def check_scene(text):
    tail = " ".join(text.split()[-SCENE_WORDS:])
    found = []
    common(tail, found)
    over(owners_per_1k(tail), SCENE_OWNERS, f"lowercase-owner possessives in the last {SCENE_WORDS} words", found)
    m = measure("\n" + tail)
    if m:
        over(m[0], (20.0, 24.0), f"words per sentence in the last {SCENE_WORDS} words", found)
    return found


def check_notes(text, cap, label):
    found = []
    common(text, found)
    over(owners_per_1k(text), NOTES_OWNERS, "lowercase-owner possessives per 1,000 words", found)
    over(len(text.split()), cap, f"{label} words", found)
    return found


def check_handoff(text):
    found = check_notes(text, HANDOFF_WORDS, "handoff")
    for h in HANDOFF_HEADINGS:
        if h not in text:
            found.append(("FAIL", f"missing heading: {h}"))
    return found


def check_facts(text):
    found = check_notes(text, FACTS_WORDS, "book facts")
    for h in FACTS_HEADINGS:
        if h not in text:
            found.append(("FAIL", f"missing heading: {h}"))
    return found


def check_arc(text, name):
    found = check_notes(text, ARC_WORDS, "arc")
    first, last = map(int, re.findall(r"\d+", name)[:2])
    for n in range(first, last + 1):
        m = re.search(rf"^## Ch\. {n}\s*$(.*?)(?=^## |\Z)", text, re.M | re.S)
        if not m:
            found.append(("FAIL", f"missing heading: ## Ch. {n}"))
            continue
        for label in ("Enters:", "Leaves:"):
            if label not in m.group(1):
                found.append(("FAIL", f"Ch. {n} has no {label} line"))
    return found


def check_canon(text):
    found = []
    common(text, found)
    over(len(text.split()), CANON_WORDS, "canon words", found)
    for m in re.finditer(r"^\|\s*D(\d+)\s*\|(.*)$", text, re.M):
        n = len(m.group(2).split())
        if int(m.group(1)) >= FIRST_NEW_RULING and n > RULING_WORDS:
            found.append(("WARN", f"D{m.group(1)} is {n} words (aim for {RULING_WORDS} or less)"))
    return found


def check(path, scene=False):
    with open(path) as f:
        text = clean(f.read())
    kind = kind_of(path)
    if kind == "ledger":
        return check_notes(text, LEDGER_WORDS, "ledger")
    if kind == "handoff":
        return check_handoff(text)
    if kind == "canon":
        return check_canon(text)
    if kind == "facts":
        return check_facts(text)
    if kind == "arc":
        return check_arc(text, os.path.basename(path))
    return check_scene(text) if scene else check_prose(text)


def anchor_line():
    parts = []
    for name in ANCHORS:
        with open(os.path.join(HERE, name)) as f:
            text = clean(f.read())
        asl, fk, punch = measure(text)
        parts.append(f"{name}: owners {owners_per_1k(text):.1f}, words/sentence {asl:.1f}, "
                     f"grade {fk:.1f}, short {punch * 100:.0f}%")
    return " | ".join(parts)


def report(path, scene=False):
    """Print the findings for one file and return the number of FAILs."""
    found = check(path, scene)
    with open(path) as f:
        text = clean(f.read())
    print(f"  style ({'scene' if scene else kind_of(path)}): {path}")
    if kind_of(path) == "prose":
        m = measure(text)
        if m and not scene:
            print(f"     this file: owners {owners_per_1k(text):.1f}, words/sentence {m[0]:.1f}, "
                  f"grade {m[1]:.1f}, short {m[2] * 100:.0f}%")
        print(f"     approved:  {anchor_line()}")
    if not found:
        print("     clean")
    for level, note in found:
        print(f"     {level}: {note}")
    return sum(level == "FAIL" for level, _ in found)


if __name__ == "__main__":
    args = sys.argv[1:]
    scene = "--scene" in args
    files = [a for a in args if a != "--scene"]
    if not files:
        sys.exit(__doc__)
    sys.exit(1 if sum([report(f, scene) for f in files]) else 0)
