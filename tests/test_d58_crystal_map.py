"""D58-T1: the CRYSTAL half of decision 58's coverage map, as a ratchet.

Decision 58 / C12 (Marcus): "Yes they should be adjustable like everything else. Ideally nothing with multiple options
should be hard coded, just set as default and there should be some way to edit it". Four checks:

(a) every SCF answer the advanced electronic questions return (d12_interactive.configure_advanced_electronic_settings)
    reaches the SCF block of both deck generators (mace convert and mace opt2d12): a dropped answer fails here;
(b) the CLI questions GUI Setup still answers with Enter (setup.KNOWN_QUESTIONS) are exactly the reviewed list
    (tests/gui/prompt_coverage.ENTER_ONLY, each with its reason and its coverage row): a new question is a row or
    an entry with a reason;
(c) every record the SCF writer emits has a plan key (d12_constants.SCF_MODIFICATION_KEYS) or a named exception;
(d) every CRYSTAL row of the coverage map is adjustable now, checked by a call, or a named exception with its owner.
Coverage row ids (P1-1, P2-2, ...) are those of the decision 58 coverage map's gap table.
"""
import inspect
import json
import re
import shutil
import sys
from pathlib import Path

import pytest

from conftest import REPO_ROOT

sys.path.insert(0, str(REPO_ROOT / "tests" / "gui"))
import prompt_coverage as PC                                          # noqa: E402

import test_cry_set1a as T                                            # noqa: E402

# (a) the answers: each scf_settings key the questions return -> the question's pattern, the answer typed, and the deck
# record with the lines that follow it (DIIS walk; BROYDEN below)
ANSWERS = {
    "maxcycle": (r"(^|\n)MAXCYCLE \[", "345", ("MAXCYCLE", ["345"])),
    "fmixing": (r"(^|\n)FMIXING \[", "45", ("FMIXING", ["45"])),
    "method": (r"SCF method:\s.*Select method \(1-2\)", "1", ("DIIS", [])),
    "ppan": (r"Enable PPAN", "n", ("PPAN", None)),
    "biposize": (r"(^|\n)BIPOSIZE \[", "12345", ("BIPOSIZE", ["12345"])),
    "exchsize": (r"(^|\n)EXCHSIZE \[", "23456", ("EXCHSIZE", ["23456"])),
    "histdiis": (r"HISTDIIS size", "30", ("HISTDIIS", ["30"])),
    "levshift": (r"LEVSHIFT ISHIFT ILOCK \[", "6 0", ("LEVSHIFT", ["6 0"])),
    "scf_direct": (r"Direct SCF \(SCFDIR\)", "n", ("NODIRECT", [])),
}
GATES = [{"match": r"Use level shifting", "answer": "y"}, {"match": r"Modify memory settings", "answer": "y"},
         {"match": r"Use HISTDIIS", "answer": "y"}]


def _rules():
    return GATES + [{"match": m, "answer": a} for m, a, _ in ANSWERS.values()]


def _checked(deck):
    lines = deck.splitlines()
    for key, (_m, _a, (record, after)) in ANSWERS.items():
        if after is None:
            assert record not in lines, key
        else:
            i = max(k for k, ln in enumerate(lines) if ln == record)    # the SCF block's (an OPT deck's OPTGEOM first)
            assert lines[i + 1:i + 1 + len(after)] == after, key


def test_a_the_questions_return_only_keys_this_map_checks(monkeypatch):
    from mace.codes.crystal.d12 import d12_interactive as I
    from mace.codes.crystal.d12 import menu_nav
    answers = {"Use level shifting": "y", "LEVSHIFT ISHIFT ILOCK": "6 0", "Modify memory": "y", "BIPOSIZE": "12345",
               "EXCHSIZE": "23456", "Use HISTDIIS": "y", "HISTDIIS size": "30", "MAXCYCLE [": "345", "FMIXING [": "45",
               "Enable PPAN": "n", "Direct SCF": "n"}

    def fake(prompt=""):
        return next((v for k, v in answers.items() if k in prompt), "")
    monkeypatch.setattr("builtins.input", fake)
    monkeypatch.setattr(menu_nav, "_REAL_INPUT", fake)
    cfg = I.configure_advanced_electronic_settings({"spin_polarized": False, "dimensionality": "CRYSTAL"},
                                                   force_configure=True)
    assert set(cfg["scf_settings"]) == set(ANSWERS), "a new SCF answer: add it to ANSWERS with its deck record"


def test_a_convert_writes_every_answer(tmp_path):
    deck, _, _ = T._convert_advanced(tmp_path, "dia", _rules())
    _checked(deck)


def test_a_opt2d12_writes_every_answer(tmp_path):
    deck, _ = T._opt2d12(tmp_path, _rules())
    _checked(deck)


@pytest.mark.parametrize("route", ["convert", "opt2d12"])
def test_a_broyden_is_written(tmp_path, route):
    rule = [{"match": r"SCF method:\s.*Select method \(1-2\)", "answer": "2"}]
    deck = T._convert_advanced(tmp_path, "dia", rule)[0] if route == "convert" else T._opt2d12(tmp_path, rule)[0]
    # BROYDEN's W0 IMIX ISTART record (manual p. 117), the writer's defaults or the parent's
    assert "BROYDEN" in deck.splitlines() and len(T._after(deck, "BROYDEN")[0].split()) == 3


def test_b_the_questions_setup_answers_with_enter_are_the_reviewed_list():
    from mace.gui import setup as S
    for mode in S.MODES:
        known, reviewed = list(S.KNOWN_QUESTIONS[mode]), PC.ENTER_ONLY[mode]
        assert sorted(set(known) - set(reviewed)) == [], f"{mode}: a question with no row and no reviewed reason"
        assert sorted(set(reviewed) - set(known)) == [], f"{mode}: a reviewed entry no longer answered with Enter"
        for pattern, (why, row) in reviewed.items():
            assert why and re.fullmatch(r"P[123]-\d+", row), pattern


# (c) the SCF block's records -> their scf_modifications key, or why a step sets them elsewhere
SCF_RECORDS = {
    "SPINLOCK": "SPINLOCK", "TOLDEE": "TOLDEE", "SMEAR": "SMEAR", "SCFDIR": "SCFDIR", "MAXCYCLE": "MAXCYCLE",
    "FMIXING": "FMIXING", "LEVSHIFT": "LEVSHIFT", "PPAN": "PPAN", "METHOD": "METHOD",
    "TOLINTEG": "exception: a step's tolerance_modifications (TOLINTEG with TOLDEE)",
    "SHRINK": "exception: a step's kpoint_modifications",
    "GUESSP": "exception: a step's guessp_restart",
    "BIPOSIZE": "exception P2-1: no plan key yet (D58-S3; the parent's value is kept, the TUI sets it)",
    "EXCHSIZE": "exception P2-1: no plan key yet (D58-S3; the parent's value is kept, the TUI sets it)",
    "HISTDIIS": "exception P2-1: no plan key yet (D58-S3; the parent's value is kept, the TUI sets it)",
    "GRADCAL": "exception: PHONOPY's displaced supercells only (not a setting)",
    "END": "structure",
}


def test_c_every_scf_record_has_a_plan_key_or_a_reason():
    from mace.codes.crystal.d12 import d12_constants as C
    from mace.codes.crystal.d12.d12_writer import write_scf_section
    src = inspect.getsource(write_scf_section)
    records = set(re.findall(r'print\("([A-Z]+)"', src)) | set(re.findall(r'"([A-Z]+)" if \w+ else "([A-Z]+)"',
                                                                         src)[0])
    records.discard("NODIRECT")                         # SCFDIR's off value
    records.add("METHOD")                               # print(scf_method): DIIS, BROYDEN, ANDERSON
    assert sorted(records - set(SCF_RECORDS)) == [], "a new SCF record: give it a plan key or a reason here"
    for record, route in SCF_RECORDS.items():
        if not route.startswith(("exception", "structure")):
            assert route in C.SCF_MODIFICATION_KEYS, record


# (d) the CRYSTAL rows of the coverage map
def _k_mesh():
    from mace.gui import setup as S
    return S.FIELD["k_mesh"].modes == ("cif2d12",)


def _ppan():
    return "ppan" in inspect.signature(__import__("mace.codes.crystal.d12.d12_writer", fromlist=["x"])
                                       .write_scf_section).parameters


def _hsesol3c_grid():
    from mace.codes.crystal.d12 import d12_constants as C
    return C.grid_warning("HSESOL3C", "LGRID") is not None and C.grid_warning("HSESOL3C", "XXLGRID") is None


def _dos_temperature():
    from mace.properties.defs import dos_analysis as D
    return callable(getattr(D, "dos_temperature_k", None))


def _gui_rows():
    from mace.gui import setup as S
    return len(S.CLI_ROWS) > 0 and all(r[0] in S.FIELD for r in S.CLI_ROWS)


def _floors():
    from mace.codes.crystal.d12 import d12_calc_elastic as E, d12_calc_phonopy as P
    return (E.scf_tolerances_for({"TOLDEE": 6}, explicit=True)["TOLDEE"] == 6
            and P.toldee_floor({"TOLDEE": 6}, explicit=True)["TOLDEE"] == 6)


def _scf_direct():
    from mace.codes.crystal.d12 import d12_constants as C
    return "SCFDIR" in C.SCF_MODIFICATION_KEYS


def _scf_answers():
    from mace.codes.crystal.d12.NewCifToD12 import scf_answers
    return scf_answers({"levshift": [5, 1], "histdiis": 30, "biposize": 1, "exchsize": 2}, 2) == {
        "levshift": (5, 1), "histdiis": 30, "biposize": 1, "exchsize": 2}


COVERAGE = {
    "P1-1": ("adjustable", _k_mesh, "the k-point mesh of a new deck: CLI question, options key, GUI row (CRY-KW1); "
                                   "its plan key on a CIF start's first step: exception, owner PX-C"),
    "P1-2": ("adjustable", _scf_answers, "convert's LEVSHIFT, HISTDIIS, BIPOSIZE/EXCHSIZE answers (D58-S1)"),
    "P1-3": ("adjustable", _ppan, "PPAN honored on both generators and the plan (D58-S2)"),
    "P1-4": ("adjustable", _hsesol3c_grid, "HSEsol-3c writes the chosen grid, warned below XLGRID"),
    "P1-6": ("adjustable", _dos_temperature, "the DOS carrier temperature (D58-P1)"),
    "P2-1": ("exception", None, "plan keys for HISTDIIS, BIPOSIZE/EXCHSIZE and the BROYDEN record (D58-S3): not in "
                                "1.1.7; PPAN has its key; owner: a later planner WP"),
    "P2-2": ("adjustable", _gui_rows, "GUI rows for the CLI-only questions (D58-UI1)"),
    "P2-3": ("adjustable", _floors, "explicit TOLDEE/MAXCYCLE below the module floors (D58-F1)"),
    "P2-6": ("exception", None, "opt2d3 settings with no CLI flag: the --config-file JSON is the CLI route (D58-D1)"),
    "P3-1": ("adjustable", _scf_direct, "direct SCF (D58-S4)"),
    "P3-2": ("adjustable", _k_mesh, "ISP of a new deck: the k-point mesh's IS ISP form (in D58-K1)"),
}


@pytest.mark.parametrize("row", sorted(COVERAGE))
def test_d_every_crystal_coverage_row_is_adjustable_or_a_named_exception(row):
    status, check, why = COVERAGE[row]
    assert why
    if status == "adjustable":
        assert check(), f"{row} is listed adjustable: {why}"
    else:
        assert status == "exception" and check is None
