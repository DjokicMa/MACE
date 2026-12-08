"""P6-D: the FREQ decks the planner writes against opt2d12's (B4), and the PPAN answer.

B4 (approved 2026-10-28, tests/data/listed_changes/B4.json): the planner's Advanced FREQ answers for a phonon
step write the deck opt2d12 writes for the same parent with the matching template answers, every other
question answered with Enter. The matrix runs both routes on the example suite's 3D (diamond), 2D (hBN)
and 1D (polyacetylene) OPT outputs: dispersion with bands, DOS or both, with the default and a custom
supercell, and high-symmetry points only. The workflow route is the engine's FREQ generation
(generate_numbered_calculation, opt2d12 run for real), as tests/test_planner_phonon_dos_matches_opt2d12.py
drives it. At the W13 base every pair was equal except high-symmetry points only, where the planner's step
wrote a Gamma-point FREQCALC (no SCELPHONO, DISPERSION or BANDS).
"""
import json

import pytest

import listed_p6d as P

MATRIX = [(dim, kind) for dim in P.DIMS for kind in P.KINDS]


@pytest.mark.parametrize("dim,kind", MATRIX, ids=[f"{d}-{k}" for d, k in MATRIX])
def test_b4_planner_freq_deck_is_opt2d12s(tmp_path, dim, kind):
    pytest.importorskip("numpy")
    name = P.suite_parent(P.DIMS[dim], tmp_path / "manual")
    manual, manual_log = P.opt2d12_deck(tmp_path / "manual", name, P.opt2d12_answers(kind, dim))
    step = P.planner_step(P.planner_answers(kind, dim))
    workflow, wf_log = P.workflow_deck(tmp_path / "wf", (tmp_path / "manual" / f"{name}.d12").read_text(),
                                       (tmp_path / "manual" / f"{name}.out").read_text(), step)
    assert manual is not None, manual_log[-1500:]
    assert workflow is not None, wf_log[-1500:]
    report = {"step": step.get("frequency_settings"), "opt2d12": P.phonon_records(manual),
              "workflow": P.phonon_records(workflow)}
    print(json.dumps(report, indent=1, ensure_ascii=False))
    assert workflow[1:] == manual[1:], report
    # The first line is the title, named after each route's parent file.
    assert workflow[0].split(" - ", 1)[1:] == manual[0].split(" - ", 1)[1:]


def test_b4_high_symmetry_deck_is_a_phonon_dispersion_deck(tmp_path):
    """The planner's "3. High-symmetry points only" is opt2d12's custom high-symmetry band structure:
    SCELPHONO 1 (no supercell), DISPERSION and BANDS through the path's points, no intensities."""
    records = P.planner_freq("3d high_symmetry")
    assert records[:4] == ["SCELPHONO", "1 0 0", "0 1 0", "0 0 1"]
    assert records[4:8] == ["FREQCALC", "NOINTENS", "DISPERSION", "BANDS"]
    assert "PDOS" not in records and "INTERPHESS" not in records


def test_b4_planner_imports_but_never_reads_the_constants_template():
    """d12_constants.FREQ_TEMPLATES["phonon_bands"] (shrink 16) is not what the planner writes: the
    planner imports the table and reads no entry of it (its bands answer is opt2d12's Enter-through)."""
    text = (P.REPO / "mace" / "workflow" / "planner.py").read_text(encoding="utf-8")
    assert "FREQ_TEMPLATES[" not in text and "FREQ_TEMPLATES.get" not in text


# ------------------------------------------------------------------ B2/B3 and B5 (recorded)
NACL = ("NaCl\nCRYSTAL\n0 0 {ifso}\n225\n{shift}5.64\n2\n11 0.0 0.0 0.0\n17 0.5 0.5 0.5\nEND\n"
        "BASISSET\nPOB-TZVP-REV2\nDFT\nPBE\nEND\nSHRINK\n8 8\nEND\n")


@pytest.mark.parametrize("shift", ["0 0 0", "6 6 6"])
def test_b2_a_shifted_deck_reads_as_its_control(shift):
    control = P.deck_geometry(NACL.format(ifso=0, shift=""))
    assert P.deck_geometry(NACL.format(ifso=2, shift=f"{shift}\n")) == control
    assert control["atoms"] == 2


@pytest.mark.parametrize("records", ["0 0 2\n227\n0 0 0", "0 0 2\n227\n6 6 6", "0 0 0\n227"])
def test_b3_opt2d12_child_keeps_the_parents_origin(records):
    assert P.opt2d12_origin(records) == {"exit": 0, "records": ["CRYSTAL", *records.split("\n")]}


def test_b5_opt2d12_refuses_a_basis_without_an_element():
    result = P.opt2d12_basis("1")
    assert (result["exit"], result["decks"]) == (1, 0)
    assert "has no basis for C (Z=6)" in result["reason"]
    assert P.opt2d12_basis("6")["decks"] == 1


# ------------------------------------------------------------------ PPAN (D58-ppan, twentieth round "PPAN a")
def test_ppan_writer_default_is_unchanged():
    """No ppan argument (every existing caller) writes PPAN where it always was: before GRADCAL/END."""
    lines = P.scf_ppan("default")
    assert lines[-2:] == ["PPAN", "END"]
    assert P.scf_ppan("on", ppan=True) == lines
    assert P.scf_ppan("gradcal", gradcal=True)[-3:] == ["PPAN", "GRADCAL", "END"]


def test_ppan_writer_off_drops_only_the_ppan_line():
    on = P.scf_ppan("on", levshift=(5, 1), gradcal=True)
    assert P.scf_ppan("off", levshift=(5, 1), gradcal=True, ppan=False) == [ln for ln in on if ln != "PPAN"]


def _deck(route, root):
    deck = P.ppan_route(route, root)
    assert deck is not None, route
    return deck


def test_ppan_opt2d12_enter_through_keeps_ppan_and_no_drops_it(tmp_path):
    pytest.importorskip("numpy")
    yes = _deck("opt2d12-enter", tmp_path / "yes")
    no = _deck("opt2d12-answer-no", tmp_path / "no")
    assert "PPAN" in yes
    assert no == [ln for ln in yes if ln != "PPAN"]


def test_ppan_opt2d12_config_and_follow_up(tmp_path):
    pytest.importorskip("numpy")
    assert "PPAN" not in _deck("opt2d12-config-ppan-false", tmp_path / "config")
    # the parent deck has PPAN; a follow-up keeps the default, yes
    assert "PPAN" in _deck("opt2d12-follow-up", tmp_path / "follow")


def test_ppan_cif2d12_answer_no_drops_it(tmp_path):
    pytest.importorskip("ase")
    yes = _deck("cif2d12-enter", tmp_path / "yes")
    no = _deck("cif2d12-answer-no", tmp_path / "no")
    assert "PPAN" in yes
    assert no == [ln for ln in yes if ln != "PPAN"]


def test_ppan_cif2d12_config_false_writes_none(tmp_path):
    pytest.importorskip("ase")
    assert "PPAN" not in _deck("cif2d12-config-ppan-false", tmp_path)
