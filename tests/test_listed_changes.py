"""Listed-change pins: one JSON per change in tests/data/listed_changes/ (SPEC_1_1_7 §6, decision 22).

Every behavior change a phase lists ("an allowed change") brings one pin file here, and a pin of today's
behavior that a later change starts from may come first as a "recorded" pin. This loader is written
once; a new change adds its own JSON and never edits this file, so parallel listed changes never touch
the same file.

Pin schema 1 (`<ID>.json`):
  schema            1
  id                the file stem
  status            "recorded" (today's behavior pinned, nothing changes) | "listed" (a listed change)
  phase, wp, title  strings
  what_changes      one paragraph; for a recorded pin, what the pin records
  upgrading         listed: the exact line under "### Upgrading" of CHANGELOG.md's 1.2.0 section
                    ("## [1.2.0]", the preview's and the release's); recorded: null
  needs_approval    listed: true (every listed change needs Marcus's verbatim approval, audit §4
                    rule 3; wider than SPEC §6's list); recorded: false
  approval          null, or {"by": "...", "date": "YYYY-MM-DD", "quote": "<Marcus's reply, verbatim>",
                    "answered_at": "<ISO 8601 date and time of the reply>", "option": "<the option text
                    as sent>" and/or "source": "<file and row of the ruling>", plus optional
                    "question"}; each named field a non-empty string, and "option" or "source" present
                    (audit §4 rule 4); recorded: null
  golden            {"item_NN": ["case id", ...]}: the only golden cases regenerated for this change
                    (each a "case" of tests/data/corpus_golden/item_NN.jsonl); recorded: {}
  cases             [{"id", "kind" (constructed | suite | corpus | repo), "call" ("module:function"),
                      "text" | "text_file" (exactly one; text_file is repo-relative and never under the
                      gitignored test/ corpus: a corpus case carries the deciding lines inline),
                      "args", "kwargs", "note" (optional string), "before", "expect"}]
                    Each case calls `call(text, *args, **kwargs)`; the result, normalized through JSON
                    (a tuple becomes a list), must equal `expect`. `before` documents the value before
                    the change and is never called; a recorded pin has before == expect in every case.
  not_changed       [{"site", "why"}]: copies of the same rule the change leaves alone, and why
  parity_pins_moved the reader-parity pins (tests/data/crystal_reader_parity.json) the change moves
  evidence          free-form: the measurements behind the change

MACE_LISTED_CHANGES_PENDING=1 (test-only, never read by product code, never set in CI or at
integration) lets a work-package branch carry a listed pin before its approval quote or its CHANGELOG
line exists: the two checks then print the pin id and pass. Every branch that merges is green without it.
"""

import datetime
import importlib
import json
import os
import re

import pytest

from helpers import REPO_ROOT

LISTED_DIR = REPO_ROOT / "tests" / "data" / "listed_changes"
CHANGELOG = REPO_ROOT / "CHANGELOG.md"
GOLDEN_DIR = REPO_ROOT / "tests" / "data" / "corpus_golden"

PENDING_VAR = "MACE_LISTED_CHANGES_PENDING"
STATUSES = ("recorded", "listed")
KINDS = ("constructed", "suite", "corpus", "repo")
TOP_KEYS = {
    "schema": int, "id": str, "status": str, "phase": str, "wp": str, "title": str,
    "what_changes": str, "upgrading": (str, type(None)), "needs_approval": bool,
    "approval": (dict, type(None)), "golden": dict, "cases": list, "not_changed": list,
    "parity_pins_moved": list, "evidence": dict,
}
CASE_KEYS = {"id", "kind", "call", "text", "text_file", "args", "kwargs", "before", "expect"}
CASE_OPTIONAL = {"note"}

PINS = sorted(LISTED_DIR.glob("*.json"))
PIN_IDS = [p.stem for p in PINS]


def _load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _pending():
    return os.environ.get(PENDING_VAR) == "1"


def _iso_date(value):
    try:
        datetime.date.fromisoformat(value)
    except (TypeError, ValueError):
        return False
    return True


def _iso_timestamp(value):
    """True for an ISO 8601 date and time (a trailing Z is accepted), not a bare date."""
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}.*", value):
        return False
    try:
        datetime.datetime.fromisoformat(value[:-1] + "+00:00" if value.endswith("Z") else value)
    except ValueError:
        return False
    return True


def _filled(approval, key):
    value = approval.get(key)
    return isinstance(value, str) and bool(value.strip())


def _approval_problems(approval):
    if not isinstance(approval, dict):
        return ["approval is missing"]
    problems = []
    for key in ("by", "date", "quote", "answered_at"):
        if not _filled(approval, key):
            problems.append(f"approval.{key} is missing or empty")
    if _filled(approval, "date") and not _iso_date(approval["date"]):
        problems.append(f"approval.date {approval['date']!r} is not an ISO date")
    if _filled(approval, "answered_at") and not _iso_timestamp(approval["answered_at"]):
        problems.append(f"approval.answered_at {approval['answered_at']!r} is not an ISO 8601 "
                        "date and time")
    for key in ("option", "source", "question"):
        if key in approval and not _filled(approval, key):
            problems.append(f"approval.{key} is empty or not a string")
    if not (_filled(approval, "option") or _filled(approval, "source")):
        problems.append("approval has neither option nor source")
    return problems


def _schema_problems(path):
    try:
        pin = _load(path)
    except ValueError as exc:
        return [f"not valid JSON: {exc}"]
    if not isinstance(pin, dict):
        return ["the pin is not a JSON object"]
    problems = []
    for key, kind in TOP_KEYS.items():
        if key not in pin:
            problems.append(f"missing key {key!r}")
        elif not isinstance(pin[key], kind) or (kind is int and isinstance(pin[key], bool)):
            problems.append(f"{key!r} has type {type(pin[key]).__name__}")
    if problems:
        return problems
    if pin["schema"] != 1:
        problems.append(f"schema {pin['schema']} is not 1")
    if pin["id"] != path.stem:
        problems.append(f"id {pin['id']!r} is not the file stem {path.stem!r}")
    if pin["status"] not in STATUSES:
        problems.append(f"status {pin['status']!r} is not one of {STATUSES}")
    if pin["approval"] is not None:
        problems += _approval_problems(pin["approval"])
    for item, ids in pin["golden"].items():
        if not re.fullmatch(r"item_\d\d", item):
            problems.append(f"golden key {item!r} is not item_NN")
        if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
            problems.append(f"golden.{item} is not a list of case ids")
    for entry in pin["not_changed"]:
        if not isinstance(entry, dict) or set(entry) != {"site", "why"} \
                or not all(isinstance(v, str) for v in entry.values()):
            problems.append(f"not_changed entry {entry!r} is not {{'site', 'why'}}")
    if not pin["cases"]:
        problems.append("no cases")
    seen = set()
    for n, case in enumerate(pin["cases"]):
        problems += _case_problems(n, case, seen, pin["status"])
    if pin["status"] == "recorded":
        if pin["needs_approval"] is not False:
            problems.append("a recorded pin has needs_approval true")
        if pin["approval"] is not None:
            problems.append("a recorded pin has an approval")
        if pin["upgrading"] is not None:
            problems.append("a recorded pin has an upgrading line")
        if pin["golden"]:
            problems.append("a recorded pin lists golden ids")
    elif pin["status"] == "listed":
        if not isinstance(pin["upgrading"], str) or not pin["upgrading"].strip():
            problems.append("a listed pin has no upgrading line")
        if pin["needs_approval"] is not True:
            problems.append("a listed pin has needs_approval false")
    return problems


def _case_problems(n, case, seen, status):
    if not isinstance(case, dict):
        return [f"case {n} is not an object"]
    cid = case.get("id")
    where = f"case {cid!r}" if isinstance(cid, str) else f"case {n}"
    problems = []
    missing = CASE_KEYS - set(case)
    unknown = set(case) - CASE_KEYS - CASE_OPTIONAL
    if missing:
        problems.append(f"{where}: missing {sorted(missing)}")
    if unknown:
        problems.append(f"{where}: unknown keys {sorted(unknown)}")
    if missing:
        return problems
    if not isinstance(cid, str) or not cid:
        problems.append(f"{where}: id is not a string")
    elif cid in seen:
        problems.append(f"{where}: duplicate id")
    seen.add(cid)
    if case["kind"] not in KINDS:
        problems.append(f"{where}: kind {case['kind']!r} is not one of {KINDS}")
    if not isinstance(case["call"], str) or not re.fullmatch(r"[\w.]+:[\w.]+", case["call"]):
        problems.append(f"{where}: call {case['call']!r} is not 'module:function'")
    if not isinstance(case["args"], list):
        problems.append(f"{where}: args is not a list")
    if not isinstance(case["kwargs"], dict):
        problems.append(f"{where}: kwargs is not an object")
    if case.get("note") is not None and not isinstance(case["note"], str):
        problems.append(f"{where}: note is not a string")
    text, text_file = case["text"], case["text_file"]
    if (text is None) == (text_file is None):
        problems.append(f"{where}: exactly one of text / text_file must be set")
    elif text is not None and not isinstance(text, str):
        problems.append(f"{where}: text is not a string")
    elif text_file is not None:
        if case["kind"] == "corpus":
            problems.append(f"{where}: a corpus case carries its text inline")
        elif not isinstance(text_file, str):
            problems.append(f"{where}: text_file is not a string")
        else:
            root = REPO_ROOT.resolve()
            target = (root / text_file).resolve()
            if target == root / "test" or root / "test" in target.parents:
                problems.append(f"{where}: text_file {text_file!r} is in the test/ corpus")
            elif root not in target.parents or not target.is_file():
                problems.append(f"{where}: text_file {text_file!r} does not exist in the repo")
    if status == "recorded" and case["before"] != case["expect"]:
        problems.append(f"{where}: a recorded pin has before != expect")
    return problems


def _call(spec):
    module, _, name = spec.partition(":")
    obj = importlib.import_module(module)
    for part in name.split("."):
        obj = getattr(obj, part)
    return obj


def _case_text(case):
    if case["text"] is not None:
        return case["text"]
    return (REPO_ROOT / case["text_file"]).read_text(encoding="utf-8", errors="replace")


def _normalize(text):
    lines = []
    for line in text.splitlines():
        stripped = line.lstrip()
        lines.append(stripped[2:] if stripped.startswith("- ") else stripped)
    return " ".join(" ".join(lines).split())


def _upgrading_text(changelog):
    """The `### Upgrading` subsection of the 1.2.0 section, or (None, the missing part's name)."""
    lines = changelog.splitlines()
    start = next((i for i, ln in enumerate(lines)
                  if ln.startswith("## [1.2.0]")), None)
    if start is None:
        return None, "section '## [1.2.0]'"
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("## [")), len(lines))
    section = lines[start + 1:end]
    sub = next((i for i, ln in enumerate(section) if ln.startswith("### Upgrading")), None)
    if sub is None:
        return None, f"subsection '### Upgrading' of '{lines[start].strip()}'"
    stop = next((i for i in range(sub + 1, len(section)) if section[i].startswith("### ")),
                len(section))
    return "\n".join(section[sub + 1:stop]), None


@pytest.mark.parametrize("path", PINS, ids=PIN_IDS)
def test_pin_schema(path):
    problems = _schema_problems(path)
    assert not problems, f"{path.name}: " + "; ".join(problems)


@pytest.mark.parametrize("path", PINS, ids=PIN_IDS)
def test_pin_cases(path):
    pin = _load(path)
    failures = []
    for case in pin["cases"]:
        try:
            result = _call(case["call"])(_case_text(case), *case["args"], **case["kwargs"])
            got = json.loads(json.dumps(result))
        except (ArithmeticError, AttributeError, ImportError, LookupError, OSError, TypeError,
                ValueError) as exc:  # report every case, not only the first
            failures.append(f"{case['id']}: {type(exc).__name__}: {exc}")
            continue
        if got != case["expect"]:
            failures.append(f"{case['id']}: got {got!r}, expected {case['expect']!r}")
    assert not failures, f"{path.name}: " + "; ".join(failures)


@pytest.mark.parametrize("path", PINS, ids=PIN_IDS)
def test_golden_ids_exist(path):
    pin = _load(path)
    missing = []
    for item, ids in pin["golden"].items():
        manifest = GOLDEN_DIR / f"{item}.jsonl"
        if not manifest.is_file():
            missing.append(f"{item}: no {manifest.name}")
            continue
        known = {json.loads(ln).get("case")
                 for ln in manifest.read_text(encoding="utf-8").splitlines() if ln.strip()}
        missing += [f"{item}: {cid}" for cid in ids if cid not in known]
    assert not missing, f"{path.name}: golden ids not in the manifests: " + "; ".join(missing)


@pytest.mark.parametrize("path", PINS, ids=PIN_IDS)
def test_approval_present(path):
    pin = _load(path)
    if pin["status"] != "listed":
        pytest.skip(f"{pin['id']} is a recorded pin")
    problems = [] if pin["needs_approval"] is True else ["a listed pin has needs_approval false"]
    problems += _approval_problems(pin["approval"])
    if problems and _pending():
        print(f"pending approval: {pin['id']}")
        return
    assert not problems, f"{path.name} ({pin['id']}): " + "; ".join(problems)


@pytest.mark.parametrize("path", PINS, ids=PIN_IDS)
def test_upgrading_line_in_changelog(path):
    pin = _load(path)
    if pin["status"] != "listed":
        pytest.skip(f"{pin['id']} is a recorded pin")
    subsection, missing = _upgrading_text(CHANGELOG.read_text(encoding="utf-8"))
    if missing is None and _normalize(pin["upgrading"]) not in _normalize(subsection):
        missing = "the pin's upgrading line under '### Upgrading'"
    if missing and _pending():
        print(f"pending CHANGELOG line: {pin['id']} ({missing} not found)")
        return
    assert missing is None, f"{path.name}: not found in {CHANGELOG.name}: {missing}"


def test_directory_nonempty():
    assert LISTED_DIR.is_dir(), f"{LISTED_DIR} is missing"
    stray = sorted(p.name for p in LISTED_DIR.iterdir() if p.suffix != ".json" or not p.is_file())
    assert not stray, f"non-JSON entries in {LISTED_DIR.name}: {stray}"
    assert PINS, f"no pin in {LISTED_DIR}"
