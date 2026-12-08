"""CRYSTAL's Setup rows, sitting 2 of UXR2-SF1 (rows 1 to 11): the words, units and sections of the form's rows, the
rows the CLI does not ask or that change nothing, the default lines of a follow-up's optimization, SPOLBP before its
reference is chosen and the P1 note of a magnetic CIF. Real CLI runs through run_setup (the route setup/run takes), on
the GUI examples, the suite and, where named, the test/ corpus; no browser."""
import hashlib
import json
import lzma
import re
import shutil
import sys
from pathlib import Path

import pytest

import guiharness as H

pytest.importorskip("numpy")
sys.path.insert(0, str(H.REPO_ROOT))
sys.path.insert(0, str(H.REPO_ROOT / "tests"))
from mace.gui import setup as S  # noqa: E402

SUITE = H.REPO_ROOT / "examples" / "suite"
CORPUS = H.REPO_ROOT / "test"
DIA_OPT = CORPUS / "OPT" / "1_dia_opt_rev1"                  # an OPT parent: TOLDEG 0.0003, TOLDEX 0.0012, MAXTRADIUS 0.25
corpus = pytest.mark.skipif(not DIA_OPT.with_suffix(".out").is_file(), reason="needs the test/ corpus")
UX_CRY = H.REPO_ROOT / "tests" / "data" / "ux_cry"
MCIF = H.REPO_ROOT / "tests" / "data" / "mcif"


def _run(tmp, mode, calc, src, answers=None, patches=None, rel=None):
    """run_setup on ``src`` (a file already in the served folder ``tmp/src``, or copied there with its .d12 and .f9)."""
    d = tmp / "src"
    d.mkdir(exist_ok=True)
    src = Path(src)
    if d not in src.parents:
        for ext in (src.suffix, ".d12", ".f9"):
            if src.with_suffix(ext).is_file() and not (d / src.with_suffix(ext).name).exists():
                shutil.copy2(src.with_suffix(ext), d / src.with_suffix(ext).name)
        src = d / src.name
    if mode == "opt2d3" and not src.with_suffix(".f9").exists():
        src.with_suffix(".f9").write_text("x")
    store = {}
    req = S.Request({"answers": answers or {}, "patches": patches or {}, "flags": {}, "preview": True,
                     "host": "setup"})
    n = len(list(tmp.glob("w*")))
    return S.run_setup(req, mode, calc, tmp / f"w{n}", src, rel or src.relative_to(d).as_posix(),
                       S.source_key(mode, src), lambda k: store.get(json.dumps(k, default=str)),
                       lambda k, v, n: store.__setitem__(json.dumps(k, default=str), v), None, schema_info=S.schema())


def _rows(r):
    return {x["id"]: x for x in r["form"]}


def _fields(r):
    return {f["key"]: f for f in r["optionform"]["fields"]}


def _sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


# ------------------------------------------------------------ row 1 (U-024): "the Fermi energy" in plain text
def test_the_rows_say_the_fermi_energy_in_words():
    assert [S.FIELD[k].label for k in ("doss_window", "doss_window_lo", "doss_window_hi", "coop_window_lo",
                                       "coop_window_hi")] == [
        "Window around the Fermi energy", "Window below the Fermi energy", "Window above the Fermi energy",
        "Window below the Fermi energy", "Window above the Fermi energy"]
    for f in S.FIELDS:
        for text in (f.label, f.hint):
            assert "E_F" not in text and "<sub>" not in text, (f.id, text)
    assert S.FIELD["transport_mu_options"].hint == "around the Fermi energy, or absolute energies · CRYSTAL: MURANGE"
    # the Problems sentence names the row by its label; the CLI's own words ("around E_F") are what it reads
    offer = "This DOS needs 39552 points for a 0.001 eV step over all bands (~40 eV, including core levels)"
    for log, end in ((offer + ".\n", "a window around the Fermi energy (Window around the Fermi energy; No keeps every "
                                     "band)"),
                     (offer + ". No window around E_F can be written: no Fermi energy.\n",
                      ". No window around the Fermi energy can be written: no Fermi energy.")):
        form, problems = [{"id": "doss_resolution"}], []
        S.doss_window_note(form, log, problems)
        assert form[0]["note"].endswith(end) and problems[0]["message"] == form[0]["note"], form[0]["note"]


# ------------------------------------------------------------ row 1b: y's layer-group question has a curated row
def test_the_layer_group_question_is_a_row_of_structure(tmp_path):
    pytest.importorskip("ase")
    from test_uxr2_y_slab_group import shifted_hbn
    (tmp_path / "src").mkdir()
    cif = tmp_path / "src" / "hBN_shift.cif"
    cif.write_text(shifted_hbn(0, 1), encoding="utf-8")
    r = _run(tmp_path, "cif2d12", "OPT", cif, {"dimensionality": "SLAB"})
    key = "q:Write it in layer group 1 (every atom)? [Y/n]"
    row = _rows(r)[key]                                    # its key (the posted answer) as y left it
    assert (row["label"], row["section"], row["kind"]) == ("Layer group", "Structure", "yesno"), row
    assert "layer group 1 with every atom" in row["hint"]
    f = _fields(r)[key]
    assert (f["label"], f["section"], f["type"]) == ("Layer group", "structure", "bool") and r["post"][key] == "answers"
    assert not any(x["section"] == "Other questions" for x in r["form"]), [x["id"] for x in r["form"]]


# ------------------------------------------------------------ row 2 (U-025): CHARGE+POTENTIAL draws CHARGE's and POTENTIAL's rows
CHG_POT_KEYS = ["q:Select type (1-2) [1]:", "q:Select density (1-2) [1]:", "q:Number of grid points per direction [100]:#1",
                "q:Select type (1-3) [1]:", "q:Number of grid points per direction [100]:#2",
                "q:Bipolar expansion tolerance (5-8) [5]:"]


def test_charge_and_potential_draws_the_rows_charge_and_potential_have(tmp_path):
    si = H.EXAMPLES / "outputs" / "Si_sp.out"
    both = _run(tmp_path, "opt2d3", "CHARGE+POTENTIAL", si)
    charge = _run(tmp_path, "opt2d3", "CHARGE", si)
    potential = _run(tmp_path, "opt2d3", "POTENTIAL", si)
    rows = both["form"]
    assert [x["id"] for x in rows] == CHG_POT_KEYS                 # the keys (and so the posted answers) do not change
    assert not any(x["section"] == "Other questions" for x in rows)
    assert [x["section"] for x in rows] == ["Charge density"] * 3 + ["Potential"] * 3
    for x in rows:
        assert not re.search(r"\[|\((charge density|electrostatic potential|asked)", x["label"]), x["label"]
    assert sorted(x["label"] for x in rows if x["section"] == "Charge density") == sorted(x["label"] for x in charge["form"])
    assert sorted(x["label"] for x in rows if x["section"] == "Potential") == sorted(x["label"] for x in potential["form"])
    hints = {x["label"]: x["hint"] for x in charge["form"] + potential["form"]}
    assert all(x["hint"] == hints[x["label"]] for x in rows)
    secs = [s["id"] for s in both["optionform"]["sections"]]
    assert "charge_density" in secs and "potential" in secs and "other" not in secs
    assert _fields(both)["q:Bipolar expansion tolerance (5-8) [5]:"].get("advanced") is True
    # a builder draft or a batch record holds today's keys: they still answer the same questions
    r = _run(tmp_path, "opt2d3", "CHARGE+POTENTIAL", si, {"q:Number of grid points per direction [100]:#2": "80",
                                                        "q:Select density (1-2) [1]:": "2"})
    assert [x["id"] for x in r["form"]][:len(CHG_POT_KEYS)] == CHG_POT_KEYS
    assert re.search(r"POT3\s*\n\s*80\b", r["deck"]), r["deck"]
    assert re.search(r"ECH3\s*\n\s*100\b", r["deck"]), r["deck"]


# ------------------------------------------------------------ row 4 (U-026): an OPT parent's convergence and step
@corpus
def test_an_opt_parents_convergence_and_maximum_step_are_the_parents(tmp_path):
    r = _run(tmp_path, "opt2d12", "OPT", DIA_OPT.with_suffix(".out"))
    rows, f = _rows(r), _fields(r)
    assert (rows["opt_convergence"]["default"], rows["opt_convergence"]["value"]) == ("Standard", "Standard")
    assert f["opt_convergence"]["default"]["line"] == "Default Standard · parent deck"
    assert (rows["maxtradius"]["default"], rows["maxtradius"]["value"]) == ("0.25", "0.25")
    assert f["maxtradius"]["default"]["line"] == "Default 0.25 · parent deck"
    assert _sha(r["deck"]).startswith("b8013862bf3fc3a4")              # the deck of an untouched form, as at $BASE


@corpus
def test_a_parents_own_values_are_the_first_choice_named_by_them(tmp_path):
    (tmp_path / "src").mkdir()
    out = tmp_path / "src" / "dk.out"
    shutil.copy2(DIA_OPT.with_suffix(".out"), out)
    out.with_suffix(".d12").write_text(re.sub(r"(?m)^0\.0003$", "0.0002", DIA_OPT.with_suffix(".d12").read_text()))
    r = _run(tmp_path, "opt2d12", "OPT", out)
    row, f = _rows(r)["opt_convergence"], _fields(r)["opt_convergence"]
    keep = S.parent_options()[0]
    assert row["options"][0]["head"] == keep and row["value"] == keep == row["default"], row["options"][0]
    assert row["options"][0]["shown"] == "As the parent (TOLDEG 0.0002, TOLDEX 0.0012)"
    assert f["choices"][0] == {"value": keep, "label": "As the parent (TOLDEG 0.0002, TOLDEX 0.0012)", "num": "5",
                               "offered": True, "title": "TOLDEG=0.0002, TOLDEX=0.0012, TOLDEE=7, MAXCYCLE=800"}
    assert f["default"]["line"] == "Default As the parent (TOLDEG 0.0002, TOLDEX 0.0012) · parent deck"
    assert "TOLDEG\n0.0002\n" in r["deck"]


# ------------------------------------------------------------ row 5 (U-027): SPOLBP before its reference is chosen
def test_spolbp_asks_for_its_reference_without_an_error(tmp_path):
    d = tmp_path / "src"
    (d / "ref").mkdir(parents=True)
    si = H.EXAMPLES / "outputs" / "Si_sp.out"
    shutil.copy2(si, d / "ref" / "Si_ref.out")
    (d / "ref" / "Si_ref.f9").write_text("x")
    shutil.copy2(si, d / "ref" / "lone.out")                     # no .f9 beside it: not a reference
    r = _run(tmp_path, "opt2d3", "SPOLBP", si)
    assert r["problems"] == [{"severity": "info", "source": "Setup", "field": "spolbp_reference",
                              "message": "Choose the reference structure's output to write the deck."}]
    assert r["needs_input"] == "reference" and r["deck"] is None
    assert r["save_blocked"] == "Choose the reference structure's output to write the deck."   # no "[ERROR]" above the form
    assert r["reference_candidates"] == ["ref/Si_ref.out"]
    f = _fields(r)["spolbp_reference"]
    # what to do before the row can be filled stays in sight (A.3): the row's hint, not a tooltip
    assert f["type"] == "file" and f["note"] == _rows(r)["spolbp_reference"]["hint"] and "help" not in f
    assert "served folder with its .f9 beside it" in f["note"]


# ------------------------------------------------------------ row 6 (U-028): a UHF parent's Spin polarized row
def _hf_parent(tmp, deck):
    d = tmp / "src"
    d.mkdir(exist_ok=True)
    (d / "parent.out").write_bytes(lzma.decompress((SUITE / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.out.xz")
                                                   .read_bytes()))
    shutil.copy2(UX_CRY / deck, d / "parent.d12")
    return d / "parent.out"


@pytest.mark.parametrize("calc", ["SP", "OPT", "FREQ"])
def test_a_uhf_parents_follow_up_has_no_spin_row_where_both_answers_write_one_deck(tmp_path, calc):
    out = _hf_parent(tmp_path, "uhf.d12")
    yes, no = (_run(tmp_path, "opt2d12", calc, out, {"spin": v}) for v in (True, False))
    assert yes["deck"] and yes["deck"] == no["deck"]               # the same deck first, then the row is gone
    r = _run(tmp_path, "opt2d12", calc, out)
    assert r["deck"] == no["deck"]
    assert "spin" not in _rows(r) and "spin" not in _fields(r) and _rows(r)["functional"]["value"] == "UHF"


def test_an_rhf_parent_keeps_its_spin_row(tmp_path):
    out = _hf_parent(tmp_path, "rhf.d12")
    yes, no = (_run(tmp_path, "opt2d12", "SP", out, {"spin": v}) for v in (True, False))
    assert yes["deck"] != no["deck"]
    assert _rows(no)["spin"]["default"] == "No"


# ------------------------------------------------------------ row 7 (CB-122): the Hartree-Fock method row's label
def test_a_hartree_fock_method_row_reads_method(tmp_path):
    pytest.importorskip("ase")
    r = _run(tmp_path, "cif2d12", "OPT", H.EXAMPLES / "structures" / "MgO.cif", {"method": S.HF_METHOD_LABEL})
    assert _rows(r)["functional"]["label"] == "Method" and _fields(r)["functional"]["label"] == "Method"
    dft = _run(tmp_path, "cif2d12", "OPT", H.EXAMPLES / "structures" / "MgO.cif")
    assert _fields(dft)["functional"]["label"] == "Functional"
    assert S.FIELD["functional"].label == "Functional"
    assert next(x for x in S.schema()["fields"] if x["id"] == "functional")["label"] == "Functional"


# ------------------------------------------------------------ row 8 (U-030): the P1 note of a magnetic CIF
def test_no_symmetrized_copy_is_offered_where_the_moments_break_the_group(tmp_path):
    pytest.importorskip("ase")
    from ase.io import read, write
    assert S.p1_note(MCIF / "NiO_afm_P1.mcif") is None
    assert S.p1_note(MCIF / "NiO_afm_R-3m.mcif") is None
    p1 = tmp_path / "NaCl_p1.cif"
    write(str(p1), read(str(H.EXAMPLES / "structures" / "NaCl.cif")))        # every atom, P 1
    assert S.p1_note(p1) == "This CIF is P1; spglib finds Fm-3m (225) at 1e-3 Å. cif2d12 keeps P1 (a slower CRYSTAL run)."


# ------------------------------------------------------------ row 9 (U-016): (d), (e), (f), (g), (h)
@corpus
def test_the_piped_answers_note_is_not_setups_problem(tmp_path):
    r = _run(tmp_path, "opt2d12", "FREQ", DIA_OPT.with_suffix(".out"))
    msgs = [p["message"] for p in r["problems"]]
    assert not any(m.startswith("Answers were read from a pipe") for m in msgs), msgs
    assert "MAXTRADIUS: 0.25 -> (none)" in msgs                    # what differs from the parent stays


def test_the_wavefunction_line_says_what_write_input_does(tmp_path):
    r = _run(tmp_path, "opt2d3", "BAND", H.EXAMPLES / "outputs" / "Si_sp.out")
    msgs = [p["message"] for p in r["problems"]]
    assert "The preview did not copy Si_sp.f9 (1 B); Write Input copies it." in msgs, msgs


def test_transport_rows_carry_their_units_beside_the_box():
    units = {k: S.FIELD[k].unit for k in S.CLI_UNITS}
    assert units == {"transport_t_min": "K", "transport_t_max": "K", "transport_t_step": "K", "transport_mu_lo": "eV",
                     "transport_mu_hi": "eV", "transport_mu_step": "eV", "transport_e_min": "eV",
                     "transport_e_max": "eV", "transport_e_step": "eV", "transport_tau": "fs",
                     "transport_smear_width": "eV"}
    for k in units:
        assert not re.match(r"(K|eV|fs|τ, fs)\b", S.FIELD[k].hint) and "CRYSTAL: " in S.FIELD[k].hint, S.FIELD[k].hint
    assert {x["id"]: x["unit"] for x in S.schema()["fields"] if x["id"] in units} == units


def test_a_follow_ups_k_point_mesh_is_first_in_its_section(tmp_path):
    r = _run(tmp_path, "opt2d12", "SP", H.EXAMPLES / "outputs" / "Si_sp.out")
    kscf = [x["id"] for x in r["form"] if x["section"] == "k-points and SCF"]
    assert kscf[0] == "k_points_for_all_files", kscf
    assert [f["key"] for f in r["optionform"]["fields"] if f["section"] == "kscf"][0] == "k_points_for_all_files"


def test_the_static_k_path_hint_says_off_and_on():
    sk = S.schema()["static_kpath"]
    assert sk["hint"] == ("Off: the path comes from SeeK-path (needs the seekpath package). On: MACE's built-in path for "
                          "this lattice. Command line: --static-kpath")


# ------------------------------------------------------------ row 10 (U-016 c): the FREQ rows' labels
def test_the_frequency_rows_are_template_and_frequency_type(tmp_path):
    assert (S.FIELD["freq_template"].label, S.FIELD["freq_calc_type"].label) == ("Template", "Frequency type")
    r = _run(tmp_path, "opt2d12", "FREQ", H.EXAMPLES / "outputs" / "Si_sp.out")
    assert _rows(r)["freq_template"]["label"] == "Template" and _fields(r)["freq_template"]["label"] == "Template"


# ------------------------------------------------------------ row 11 (U-435): POTC asks no grid
def test_potc_has_no_grid_points_row(tmp_path):
    si = H.EXAMPLES / "outputs" / "Si_sp.out"
    potc = _run(tmp_path, "opt2d3", "POTENTIAL", si, {"potential_type": "POTC"})
    assert "grid_points" not in _rows(potc) and "grid_points" not in _fields(potc), [x["id"] for x in potc["form"]]
    assert "POTC" in potc["deck"]
    pot3 = _run(tmp_path, "opt2d3", "POTENTIAL", si)
    assert _rows(pot3)["grid_points"]["value"] == "100"
