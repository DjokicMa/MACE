"""The derivative of a frequency deck for a molecule written in its point group (round 181).

A FREQ deck of a molecule MACE writes in a point group above 1 carries ``NUMDERIV 2`` (central differences)
unless the user or a FREQ parent set the derivative. A deck written without symmetry keeps CRYSTAL's default
exactly as before: no ``NUMDERIV`` record, and the same bytes.

Sources: the comparison runs of real CRYSTAL23 (HSE06-D3 / POB-TZVP-REV2; the planning run log's table):
with central differences the run in the group is within 0.04 … 2.8 cm⁻¹ of the run without symmetry, with
CRYSTAL's one-sided default up to 14.9 cm⁻¹ away. ``NUMDERIV`` takes 1 or 2 (CRYSTAL23 manual p. 217-218).
The group-1 decks: ``tests/data/lowdim_groups/freq_base/``, written from the same files and options by the
commit before this default (8d7a7dd69).
"""
import json

import pytest

pytest.importorskip("ase", reason="CIF reading needs ase")
pytest.importorskip("spglib", reason="the converter's symmetry step needs spglib")

from helpers import REPO_ROOT  # noqa: E402
from test_lowdim_followups import follow_up  # noqa: E402
from test_molecule_point_groups import convert  # noqa: E402

BASE = REPO_ROOT / "tests" / "data" / "lowdim_groups" / "freq_base"
LINE = ("Frequencies: NUMDERIV 2 (central differences) for a molecule in its point group; set `numderiv` in "
        "the frequency settings to change it")


def block(lines):
    """The records from FREQCALC to ENDFREQ."""
    i = lines.index("FREQCALC")
    return lines[i:lines.index("ENDFREQ", i) + 1]


def group(lines):
    i = lines.index("MOLECULE")
    return int(lines[i + 1])


# --- the converter ---------------------------------------------------------------------------------------
def test_a_molecule_in_its_point_group_gets_central_differences(tmp_path):
    proc, said, deck = convert(tmp_path, "methane", calculation_type="FREQ")
    lines = deck.read_text().splitlines()
    assert proc.returncode == 0 and group(lines) == 44          # methane: T_d, CRYSTAL's 44
    assert block(lines)[:3] == ["FREQCALC", "NUMDERIV", "2"]
    assert LINE in said


@pytest.mark.parametrize("value, records", [(1, ["NUMDERIV", "1"]), (2, ["NUMDERIV", "2"]), (None, [])],
                         ids=["one-sided", "central", "no-keyword"])
@pytest.mark.parametrize("key", ["freq_settings", "frequency_settings"])
def test_the_user_s_derivative_wins(tmp_path, key, value, records):
    proc, said, deck = convert(tmp_path, "methane", calculation_type="FREQ", **{key: {"numderiv": value}})
    lines = deck.read_text().splitlines()
    assert group(lines) == 44
    assert [r for r in block(lines) if r in ("NUMDERIV", "1", "2")] == records
    assert LINE not in said


@pytest.mark.parametrize("tag, name, changes", [
    ("methane_none", "methane", {"low_dim_symmetry": "NONE"}),      # symmetry switched off
    ("nh3_near", "nh3_near", {}),                                   # nearly symmetric: group 1
    ("ch3", "ch3", {}),                                             # open shell: group 1
])
def test_a_deck_without_symmetry_is_the_deck_written_before(tmp_path, tag, name, changes):
    proc, said, deck = convert(tmp_path, name, calculation_type="FREQ", **changes)
    assert proc.returncode == 0 and LINE not in said
    assert deck.read_text() == (BASE / f"{tag}.deck").read_text()
    assert "NUMDERIV" not in deck.read_text().splitlines()


def test_other_calculation_types_say_nothing_of_the_derivative(tmp_path):
    proc, said, deck = convert(tmp_path, "methane", calculation_type="OPT")
    assert LINE not in said and "NUMDERIV" not in deck.read_text().splitlines()


# --- follow-ups --------------------------------------------------------------------------------------------
def test_a_follow_up_in_the_parent_s_point_group_gets_central_differences(tmp_path):
    proc, said, lines = follow_up(tmp_path, "ru_methane44", calc="FREQ")
    assert proc.returncode == 0 and group(lines) == 44
    assert block(lines)[:3] == ["FREQCALC", "NUMDERIV", "2"]
    assert LINE in " ".join(said.split())


def test_a_follow_up_of_a_group_1_parent_is_the_deck_written_before(tmp_path):
    proc, said, lines = follow_up(tmp_path, "ru_methane1", calc="FREQ")
    assert proc.returncode == 0 and LINE not in " ".join(said.split())
    assert lines == (BASE / "ru_methane1_freq.deck").read_text().splitlines()


@pytest.mark.parametrize("value, records", [(1, ["NUMDERIV", "1"]), (None, [])], ids=["one-sided", "no-keyword"])
def test_a_follow_up_takes_the_derivative_its_options_name(tmp_path, value, records):
    options = tmp_path / "freq.json"
    options.write_text(json.dumps({"calculation_type": "FREQ", "freq_settings": {"numderiv": value}}))
    proc, said, lines = follow_up(tmp_path, "ru_methane44", calc="FREQ", extra=("--config-file", str(options)))
    assert proc.returncode == 0 and group(lines) == 44, said[-600:]
    assert [r for r in block(lines) if r in ("NUMDERIV", "1", "2")] == records
    assert LINE not in " ".join(said.split())


# --- the questions and Setup -------------------------------------------------------------------------------
def _ask(monkeypatch, typed, parent=None):
    import io
    from mace.codes.crystal.d12 import d12_calc_freq as dcf
    monkeypatch.setattr("sys.stdin", io.StringIO(typed + "\n"))
    settings = {"mode": "GAMMA"}
    dcf._ask_numderiv(settings, parent)
    return settings


def test_enter_at_the_question_sets_nothing_and_a_typed_answer_is_the_user_s(monkeypatch, capsys):
    assert _ask(monkeypatch, "") == {"mode": "GAMMA"}                           # the deck's writer decides
    assert "Select method (0-2) [0]: " in capsys.readouterr().out
    assert _ask(monkeypatch, "0") == {"mode": "GAMMA", "numderiv": None}        # no keyword, also in a group
    assert _ask(monkeypatch, "1") == {"mode": "GAMMA", "numderiv": 1}
    assert _ask(monkeypatch, "2") == {"mode": "GAMMA", "numderiv": 2}
    # a FREQ parent's derivative is the default answer
    assert _ask(monkeypatch, "", parent=1) == {"mode": "GAMMA", "numderiv": 1}
    assert "Select method (0-2) [1]: " in capsys.readouterr().out
    assert _ask(monkeypatch, "0", parent=2) == {"mode": "GAMMA", "numderiv": None}


def _setup(tmp_path, name, answers):
    """One Setup run for a FREQ deck (mace/gui/setup.py run_setup, as POST /api/setup/run)."""
    import shutil
    from mace.gui import setup as S
    d = tmp_path / "src"
    d.mkdir(parents=True)
    shutil.copy(REPO_ROOT / "tests" / "data" / "lowdim_groups" / "molecules" / f"{name}.cif", d)
    store = {}
    get = lambda k: store.get(json.dumps(k, default=str))                     # noqa: E731
    put = lambda k, v, n: store.__setitem__(json.dumps(k, default=str), v)    # noqa: E731
    body = {"answers": answers, "patches": {}, "preview": True, "json_text": None}
    r = S.run_setup(S.Request(body), "cif2d12", "FREQ", tmp_path / "w", d / f"{name}.cif", f"{name}.cif",
                    S.source_key("cif2d12", d / f"{name}.cif"), get, put, None, schema_info=S.schema())
    return r, {f["id"]: f for f in r["form"]}


def test_setup_writes_central_differences_for_a_molecule_in_its_group_and_says_so(tmp_path):
    r, form = _setup(tmp_path / "a", "methane", {"dimensionality": "MOLECULE"})
    lines = r["deck"].splitlines()
    assert group(lines) == 44 and block(lines)[:3] == ["FREQCALC", "NUMDERIV", "2"]
    from mace.gui.setup import in_row_words         # Setup's Problems in its own words (R456-F-6)
    assert in_row_words(LINE) in [p["message"] for p in r["problems"] if p["severity"] == "info"]
    assert "numderiv" not in json.loads(r["json_text"])["frequency_settings"]
    row = form["numderiv"]
    assert not row["changed"] and "a molecule written in its point group" in row["hint"]
    assert [o["shown"] for o in row["options"]][0] == "CRYSTAL's (molecule in a group: 2)"


@pytest.mark.parametrize("answer, records", [("One displacement per atom (faster)", ["NUMDERIV", "1"]),
                                             ("No NUMDERIV keyword (use CRYSTAL default)", [])])
def test_setup_takes_the_derivative_chosen_in_its_row(tmp_path, answer, records):
    r, form = _setup(tmp_path / "a", "methane", {"dimensionality": "MOLECULE", "numderiv": answer})
    lines = r["deck"].splitlines()
    assert group(lines) == 44 and [x for x in block(lines) if x in ("NUMDERIV", "1", "2")] == records
    assert LINE not in [p["message"] for p in r["problems"]]


def test_setup_leaves_a_deck_without_symmetry_alone(tmp_path):
    r, form = _setup(tmp_path / "a", "methane", {"dimensionality": "MOLECULE", "low_dim_symmetry":
                                                   "NONE - Write every atom where the file has it (point group 1)"})
    lines = r["deck"].splitlines()
    assert group(lines) == 1 and "NUMDERIV" not in lines
    assert LINE not in [p["message"] for p in r["problems"]]


# --- workflow steps and the engine (the hand-off of a structure to a CRYSTAL deck) -------------------------
@pytest.mark.parametrize("calc_type, in_deck", [("FREQ", True), ("SP", False)])
def test_a_step_s_deck_and_notes_carry_the_derivative(tmp_path, calc_type, in_deck):
    import test_handoff_structures as h
    from mace.codes.crystal import handoff_in
    from mace.core.structure import Structure
    from mace.core.handoff import structure_for_child
    # CO2 on x: linear with a center, written in CRYSTAL's 16 with 2 unique atoms of 3 (C-O 1.16 Å)
    bare = Structure.from_cell([6, 8, 8], [[0.0, 0.0, 0.0], [1.16, 0.0, 0.0], [-1.16, 0.0, 0.0]], None,
                               pbc=(False, False, False))
    co2 = structure_for_child(bare, child_code="crystal", parent_code="qe")
    calc = h.crystal_calc(calc_type=calc_type)
    notes = handoff_in.prepare(calc, co2, tmp_path / "plain").notes
    lines = h.write_crystal(co2, tmp_path / "job", calc=calc).read_text().splitlines()
    assert group(lines) == 16
    assert (LINE in notes) is in_deck
    assert ("NUMDERIV" in lines) is in_deck
    if in_deck:
        assert block(lines)[:3] == ["FREQCALC", "NUMDERIV", "2"]


# --- the one rule ------------------------------------------------------------------------------------------
def test_the_rule():
    from mace.codes.crystal.d12.d12_calc_freq import point_group_derivative
    assert point_group_derivative({"mode": "GAMMA"}, "MOLECULE", 44) == ({"mode": "GAMMA", "numderiv": 2}, LINE)
    for settings, dim, n in (({}, "MOLECULE", 1), ({}, "MOLECULE", None), ({}, "CRYSTAL", 225), ({}, "SLAB", 44),
                             ({}, "POLYMER", 14), ({"numderiv": None}, "MOLECULE", 44),
                             ({"numderiv": 1}, "MOLECULE", 44), ({"minimal_raman": True}, "MOLECULE", 44)):
        assert point_group_derivative(settings, dim, n) == (settings, None)


# --- the estimate of a frequency job -----------------------------------------------------------------------
def test_the_resource_estimate_counts_two_displacements_per_coordinate(tmp_path):
    """CRYSTAL displaces each coordinate once by default and twice with NUMDERIV 2 (manual p. 217): the
    estimate's displacement count, 3 per atom of the asymmetric unit, doubles."""
    from mace.submission import resources_suggest as rs
    proc, said, deck = convert(tmp_path, "methane", calculation_type="FREQ")
    one = convert(tmp_path / "one", "methane", calculation_type="FREQ", freq_settings={"numderiv": 1})[2]
    central, onesided = rs.deck_size(deck, "FREQ"), rs.deck_size(one, "FREQ")
    assert (central.nirr, central.nderiv, onesided.nderiv) == (2, 2, 1)         # methane: C and one H listed
    assert rs.SizeInfo(nao=10, nirr=2).nderiv == 1
    work2, _ = rs.estimate_work("FREQ", central)
    work1, _ = rs.estimate_work("FREQ", onesided)
    assert work2 / work1 == pytest.approx((2 * 3 * 2 + 1) / (3 * 2 + 1))
