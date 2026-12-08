"""Cases of changes new in 1.1.7: one JSON per change in tests/data/added_cases/.

A listed-change pin (tests/test_listed_changes.py) is for behavior that changes something MACE 1.1.6
shipped: it brings a line under "### Upgrading". A change whose surface 1.1.6 did not have (a new code,
command, setting or record) has nothing to upgrade from, so its pin lives here instead, in the same
schema 1, with its cases, golden ids and approval unchanged; its CHANGELOG line is under "### Added".
Its `upgrading` text stays in the file as written and is not looked for in CHANGELOG.md.

Every case runs exactly as test_listed_changes runs a listed pin's case, through that file's loader and
caller, and the schema and approval rules are that file's (imported, so the two never differ); the golden
ids must exist as there. The approval check is strict: a pin moves here with its approval.
"""

import json

import pytest

from helpers import REPO_ROOT
from test_listed_changes import (GOLDEN_DIR, LISTED_DIR, _approval_problems, _call, _case_text, _load,
                                 _schema_problems)

ADDED_DIR = REPO_ROOT / "tests" / "data" / "added_cases"

PINS = sorted(ADDED_DIR.glob("*.json"))
PIN_IDS = [p.stem for p in PINS]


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
    assert not problems, f"{path.name} ({pin['id']}): " + "; ".join(problems)


def test_directory_nonempty():
    assert ADDED_DIR.is_dir(), f"{ADDED_DIR} is missing"
    stray = sorted(p.name for p in ADDED_DIR.iterdir() if p.suffix != ".json" or not p.is_file())
    assert not stray, f"non-JSON entries in {ADDED_DIR.name}: {stray}"
    assert PINS, f"no pin in {ADDED_DIR}"


def test_a_pin_lives_in_one_directory():
    both = sorted(set(PIN_IDS) & {p.stem for p in LISTED_DIR.glob("*.json")})
    assert not both, f"pins in both {LISTED_DIR.name} and {ADDED_DIR.name}: {both}"
