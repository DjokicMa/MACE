"""The "High-symmetry points only" phonon deck's supercell: a choice on every surface (P6-PH).

Rounds 27 and 28 (MARCUS_RULINGS.md): the high-symmetry deck may use the smallest supercell that makes the
path's points exact ("auto"), and the user may always keep 1x1x1 (Gamma only) or set any supercell, in opt2d12,
Setup, the workflow builder and plans. Until the diamond test run (P6-HPCC, job 20398058) has passed, the
default stays 1 1 1 (P6-PH fallback (c)): "auto" is offered, never chosen for the user.

The rule. CRYSTAL23 manual sec. 8.8, eq. 8.24 (p. 233): W_k = sum over the L = L1 L2 L3 cells g of the SCELPHONO
supercell of M^-1/2 H_g M^-1/2 exp(ik.g), so a point k of the BANDS path is exact only when k.T is an integer for
every translation T of the supercell. SCELPHONO's matrix is "as linear combination of the primitive cell unit
vectors" (manual p. 73), and BANDS's integer records are k = record / ISS in that primitive basis (p. 234, "ISS
NSUB"), so for a diagonal supercell L_i = the lcm of the reduced denominators of coordinate i of the path's points.
"""
import json
import re
import sys
import tempfile
from pathlib import Path

import pytest

import listed_p6d as P

REPO = Path(__file__).resolve().parent.parent
B4 = json.loads((REPO / "tests" / "data" / "listed_changes" / "B4.json").read_text())


def _b4(case_id):
    return next(c["expect"] for c in B4["cases"] if c["id"] == case_id)


def _freq():
    sys.path.insert(0, str(REPO))
    from mace.codes.crystal.d12 import d12_calc_freq as F
    return F


def _with_supercell(records, rows):
    """B4's phonon records with the SCELPHONO rows replaced by ``rows``."""
    n = records.index("FREQCALC")
    return ["SCELPHONO"] + rows + records[n:]


# B4.json "opt2d12-3d-high-symmetry" (the deck opt2d12 writes for diamond, tests/data/listed_changes/B4.json):
# BANDS 4 1 with the records X (2 0 2)/4, Gamma, L (2 2 2)/4, W (2 1 3)/4: X = (1/2, 0, 1/2), L = (1/2, 1/2, 1/2),
# W = (1/2, 1/4, 3/4). Reduced denominators per axis: a1 {2, 2, 2} -> 2, a2 {2, 2, 4} -> 4, a3 {2, 2, 4} -> 4,
# so diag(2, 4, 4): 32 cells, 64 atoms (diamond's primitive cell has 2 atoms, "ATOMS IN THE UNIT CELL: 2" in
# examples/suite/2-dense-3d/diamond/OPT/diamond_opt.out.xz). P6-HPCC's submitted run deck (job 20398058,
# briefs/W16/P6-HPCC-diamond.handoff.md) has the same rows 2 0 0 / 0 4 0 / 0 0 4.
DIAMOND_AUTO = ["2 0 0", "0 4 0", "0 0 4"]


def test_the_rule_on_the_suite_paths():
    F = _freq()
    dia = F.bands_path_points(_b4("opt2d12-3d-high-symmetry"), "CRYSTAL")
    assert F.exact_path_supercell(dia, "CRYSTAL") == [2, 0, 0, 0, 4, 0, 0, 0, 4]
    # hBN (a slab), B4 "opt2d12-2d-high-symmetry": BANDS 6 1, records (3 0)(0 0) and (0 0)(2 2), i.e. M = (1/2, 0)
    # and K = (1/3, 1/3): a1 lcm(2, 3) = 6, a2 lcm(1, 3) = 3; in the plane only (manual p. 73: a slab's 2x2)
    hbn = F.bands_path_points(_b4("opt2d12-2d-high-symmetry"), "SLAB")
    assert F.exact_path_supercell(hbn, "SLAB") == [6, 0, 0, 0, 3, 0, 0, 0, 1]
    # polyacetylene (a polymer), B4 "opt2d12-1d-high-symmetry": BANDS 2 1, record (0)(1): X = 1/2 along the chain
    poly = F.bands_path_points(_b4("opt2d12-1d-high-symmetry"), "POLYMER")
    assert F.exact_path_supercell(poly, "POLYMER") == [2, 0, 0, 0, 1, 0, 0, 0, 1]
    # the answers each surface takes
    assert F.parse_phonon_supercell("auto") == "auto" and F.parse_phonon_supercell(" AUTO ") == "auto"
    assert F.parse_phonon_supercell("1 1 1") == [1, 1, 1]
    assert F.parse_phonon_supercell("2x4x4") == [2, 4, 4]
    assert F.parse_phonon_supercell([3, 3, 3]) == [3, 3, 3]
    assert F.parse_phonon_supercell("1 0 0 0 2 0 0 0 2") == [1, 0, 0, 0, 2, 0, 0, 0, 2]
    for bad in ("", "0 1 1", "2 2", "big", "1.5 1 1"):
        with pytest.raises(ValueError):
            F.parse_phonon_supercell(bad)


def test_a_molecule_is_refused_and_auto_needs_a_path():
    F = _freq()
    hs = {"dispersion": True, "scelphono": "auto", "bands": {"shrink": 1, "npoints": 1, "path": "AUTO"}}
    today = F.phonon_dispersion_refusal("MOLECULE", dict(hs, scelphono=[1, 1, 1]))
    assert today and F.phonon_dispersion_refusal("MOLECULE", hs) == today
    why = F.phonon_dispersion_refusal("CRYSTAL", {"dispersion": True, "scelphono": "auto", "pdos": {}}, None)
    assert why and "band path" in why
    assert F.phonon_dispersion_refusal("SLAB", hs, None) is None
    assert F.phonon_dispersion_refusal("POLYMER", hs) is None


@pytest.fixture(scope="module")
def opt2d12_decks():
    """opt2d12 (mace_cli, a subprocess) on the suite's diamond OPT run with B4's high-symmetry answers and
    each supercell answer: {answer: (deck lines, log)}."""
    out = {}
    with tempfile.TemporaryDirectory(prefix="p6ph-opt2d12-") as tmp:
        for answer in ("", "auto", "2 2 2", "3 3 3"):
            root = Path(tmp) / (answer.replace(" ", "") or "enter")
            name = P.suite_parent("diamond", root)
            answers = dict(P.opt2d12_answers("high_symmetry", "3d"))
            answers["Supercell [auto"] = answer
            out[answer] = P.opt2d12_deck(root, name, answers)
    return out


def test_the_opt2d12_deck_for_each_answer(opt2d12_decks):
    b4 = _b4("opt2d12-3d-high-symmetry")
    enter, log = opt2d12_decks[""]
    assert enter is not None, log[-2000:]
    # Enter keeps today's deck, B4's, byte for byte (the default stays 1 1 1 until the diamond run)
    assert P.phonon_records(enter) == b4
    assert "Supercell [auto: the smallest that makes the path's points exact; 1 1 1: Γ only; or n1 n2 n3] [1 1 1]" in log
    auto, log = opt2d12_decks["auto"]
    assert auto is not None, log[-2000:]
    assert P.phonon_records(auto) == _with_supercell(b4, DIAMOND_AUTO)
    # the rest of the deck is Enter's: only the three SCELPHONO rows differ
    assert [l for l in auto if l not in DIAMOND_AUTO] == [l for l in enter if l not in ("1 0 0", "0 1 0", "0 0 1")]
    # the cost is shown before the deck is written: 32 cells of diamond's 2-atom primitive cell
    assert "auto → 2 4 4 (64 atoms)" in log
    two, log = opt2d12_decks["2 2 2"]
    assert two is not None, log[-2000:]
    assert P.phonon_records(two) == _with_supercell(b4, ["2 0 0", "0 2 0", "0 0 2"])


# ------------------------------------------------------------ adapters for the listed-change pin
def pin_auto_supercell(text, dimensionality="CRYSTAL"):
    """text: a FREQ deck's phonon records (BANDS block). The rule's SCELPHONO matrix for its path."""
    F = _freq()
    return F.exact_path_supercell(F.bands_path_points(text.splitlines(), dimensionality), dimensionality)


def pin_opt2d12_high_symmetry(text):
    """text: the supercell answer to opt2d12's high-symmetry question ("" is Enter). The phonon records
    opt2d12 writes for the suite's diamond with B4's high-symmetry answers."""
    with tempfile.TemporaryDirectory(prefix="p6ph-pin-") as tmp:
        root = Path(tmp)
        name = P.suite_parent("diamond", root)
        answers = dict(P.opt2d12_answers("high_symmetry", "3d"))
        answers["Supercell [auto"] = text.strip()
        deck, log = P.opt2d12_deck(root, name, answers)
        return P.phonon_records(deck) if deck else {"failed": log[-300:]}


def _planner_config(answer):
    answers = dict(P.planner_answers("high_symmetry", "3d"))
    answers["Supercell [auto"] = answer
    return P.planner_step(answers)


def _engine_records(step):
    with tempfile.TemporaryDirectory(prefix="p6ph-plan-") as tmp:
        root = Path(tmp)
        name = P.suite_parent("diamond", root / "parent")
        deck, log = P.workflow_deck(root / "wf", (root / "parent" / f"{name}.d12").read_text(),
                                    (root / "parent" / f"{name}.out").read_text(), step)
        assert deck is not None, log[-2000:]
        return P.phonon_records(deck)


def _setup_records(answer):
    """Calculation Setup (in process) in opt2d12 mode on diamond's OPT run: a FREQ with the custom template,
    phonon dispersion, band type "High-symmetry points only" and the Phonon supercell row answered."""
    from mace.gui import setup as S
    with tempfile.TemporaryDirectory(prefix="p6ph-setup-") as tmp:
        root = Path(tmp)
        name = P.suite_parent("diamond", root / "src")
        answers = {"freq_template": "Custom settings", "q:Select mode (1-2) [1]": "2",
                   "q:Use Fourier interpolation (INTERPHESS)?": "n",
                   "q:High-symmetry points only (quick check)": "2",
                   "q:Calculate phonon density of states?": "n", "phonon_supercell": answer}
        st = S.stage("opt2d12", "FREQ", root / "w", root / "src" / f"{name}.out", f"{name}.out")
        asked = S.ask(st, root / "w", S.answer_rules("opt2d12", answers), "ph")
        assert not asked["error"] and asked["json_text"], asked.get("error")
        printed = S.run_printed(st, asked["json_text"])
        assert printed["code"] == 0 and len(printed["decks"]) == 1, printed
        return P.phonon_records(printed["decks"][0]["text"].splitlines()), json.loads(asked["json_text"])


def test_the_four_surfaces_agree(opt2d12_decks):
    """Decision 58: opt2d12's prompt, the planner's step, Setup's row, the workflow builder's field and a plan
    each give the same deck for auto, 1 1 1 and 3 3 3 (differential: the opt2d12 deck is the reference)."""
    from mace.gui import workflow_build as WB
    ref = {v: P.phonon_records(opt2d12_decks[a][0]) for v, a in (("auto", "auto"), ("1 1 1", ""), ("3 3 3", "3 3 3"))}
    stored = {"auto": "auto", "1 1 1": [1, 1, 1], "3 3 3": [3, 3, 3]}
    for value in ("auto", "1 1 1", "3 3 3"):
        # the planner stores the answer, never a resolved copy
        config = _planner_config("" if value == "1 1 1" else value)
        assert config["frequency_settings"]["scelphono"] == stored[value]
        # the workflow builder's FREQ field: the spec's frequency_settings carry the same value
        fs = WB.phonon_supercell_settings({"dispersion": True, "scelphono": [2, 2, 2]}, value)
        assert fs["scelphono"] == stored[value]
    # the engine writes the planner's step (the plan JSON a workflow runs) as opt2d12 does
    assert _engine_records(_planner_config("auto")) == ref["auto"]
    plan_step = _planner_config("")
    plan_step["frequency_settings"]["scelphono"] = [3, 3, 3]
    assert _engine_records(plan_step) == ref["3 3 3"]
    # Setup's row
    records, saved = _setup_records("auto")
    assert saved["freq_settings"]["scelphono"] == "auto"
    assert records == ref["auto"]


def test_the_builder_offers_the_field_for_the_phonon_template():
    from mace.gui import workflow_build as WB
    assert WB.PHONON_SUPERCELL in WB.freq_step_fields({"freq_template": "Phonon band structure"})
    assert WB.PHONON_SUPERCELL not in WB.freq_step_fields({})
    assert WB.PHONON_SUPERCELL not in WB.freq_step_fields({"freq_template": "IR spectrum"})
    with pytest.raises(WB.BuildError):
        WB.phonon_supercell_settings({"dispersion": True}, "0 0 0")


def test_follow_ups_keep_the_parents_choice(tmp_path):
    # a plan's FREQ step keeps "auto": the engine hands opt2d12 the stored value (its --config-file)
    config = _planner_config("auto")
    assert config["frequency_settings"]["scelphono"] == "auto"
    # a parent deck's SCELPHONO is read as the explicit matrix it wrote (the deck cannot say it was "auto")
    sys.path.insert(0, str(REPO))
    from mace.codes.crystal.d12.d12_input_parser import CrystalInputParser
    name = P.suite_parent("diamond", tmp_path)
    deck = (tmp_path / f"{name}.d12").read_text().splitlines()
    # the OPTGEOM block replaced by a dispersion FREQCALC with diamond's auto supercell
    deck[deck.index("OPTGEOM"):deck.index("ENDOPT") + 1] = (["SCELPHONO"] + DIAMOND_AUTO
                                                           + ["FREQCALC", "DISPERSION", "ENDFREQ"])
    (tmp_path / "parent.d12").write_text("\n".join(deck) + "\n")
    parsed = CrystalInputParser(str(tmp_path / "parent.d12")).parse()
    assert parsed["freq_settings"]["scelphono"] == [2, 0, 0, 0, 4, 0, 0, 0, 4]


def test_the_builder_field_reaches_the_spec_and_the_projected_deck(tmp_path_factory):
    """The workflow builder (its server, end to end): a FREQ step with the phonon band structure template shows
    the Phonon supercell row, and "auto" goes into the spec's frequency_settings as "auto" (never resolved) and
    into the projected deck as the rule's matrix for that deck's own BANDS path."""
    sys.path.insert(0, str(REPO / "tests" / "gui"))
    from test_workflow_builder_api import CIF, _cifs, _preview, _task
    if not CIF.exists():
        pytest.skip("test/ data corpus not present")
    pytest.importorskip("ase")          # the workflow's first step converts the CIF (mace convert reads it with ase)
    import submit_util as SU
    F = _freq()
    srv = SU.Served(tmp_path_factory.mktemp("p6ph-wf"), MACE_SITE_CONFIG="none")
    try:
        _cifs(srv, "ph")
        answers = {"freq_template": "Phonon band structure", "phonon_supercell": "auto"}
        draft = {"inputs": {"type": "cif", "files": ["ph/A.cif", "ph/B.cif"]}, "label": "ph", "template": None,
                 "sequence": ["OPT", "FREQ"], "steps": {"FREQ_2": {"answers": answers}}, "execution": {}}
        st, form = _task(srv, "workflow/step-form", {"draft": draft, "step": "FREQ_2", "answers": answers})
        assert st == 200, form
        assert "phonon_supercell" in form["editable"]
        row = next(f for f in form["form"] if f["id"] == "phonon_supercell")
        assert row["value"] == "auto" and row["default"] == "2 2 2"
        st, prev = _preview(srv, draft)
        assert st == 200 and prev["code"] == 0, (prev.get("refused"), (prev.get("cli_log") or "")[-1500:])
        spec = json.loads(prev["spec"]["text"])
        assert spec["steps"]["FREQ_2"]["overrides"]["frequency_settings"]["scelphono"] == "auto"
        deck = next(p for p in prev["projected"] if p["step"] == "FREQ_2")["deck_text"].splitlines()
        records = P.phonon_records(deck)
        matrix = F.exact_path_supercell(F.bands_path_points(records, "CRYSTAL"), "CRYSTAL")
        assert records[1:4] == [" ".join(str(v) for v in matrix[r:r + 3]) for r in (0, 3, 6)]
    finally:
        srv.stop()
