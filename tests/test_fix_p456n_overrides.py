"""FIX-P456n part 1: a CRYSTAL step after a Quantum ESPRESSO or LAMMPS step takes its settings (F456-171), its settings
file (F456-176), refuses what its deck cannot take, and the check names the method the deck writes (F456-172).

Every case runs the chain a user runs (``tests/test_mixed_code_e2e.py``'s ``Chain``: a P1 CIF → ``mace workflow
--spec chain.json`` → the launch → each job replayed → its callback, which writes the CRYSTAL deck through
``handoff_in.step_settings``). The water chain is the dev-node smoke's (LAMMPS MD → QE OPT (PBE-D3) → CRYSTAL), the
3D chain diamond's (for the k-point mesh). Each case asserts the value it sets in the keyword form of the CRYSTAL23
manual (page named beside it; V2); the CRYSTAL-after-CRYSTAL route (opt2d12, the same keys) is the parity guard,
whose deck lines are the same manual forms (``test_the_crystal_after_crystal_route_is_unchanged``).
"""
import json
import subprocess
import sys

import pytest

from conftest import REPO_ROOT
from test_engine_codes import settings_of
from test_mixed_code_e2e import Chain, WATER, SMOKE, SMOKE_MD, DIMS, DIAMOND_CRYSTAL, _ase, chain_spec

FLAGS = ("--frame", "last", "--md-supercell", "use")
PBE0 = {"method_modifications": {"new_functional": "PBE0"}}
# an opt2d12 configuration file (the critic's sf_x/sf_ref; d12_config's names)
CFG_SP = {"calculation_type": "SP", "inherit_settings": True, "functional": "PBE0", "basis_set": "STO-3G",
          "basis_set_type": "INTERNAL", "dft_grid": "XXLGRID", "scf_modifications": {"MAXCYCLE": 345}}


@pytest.fixture
def pseudo(tmp_path, monkeypatch):
    _ase()                  # the CIF and the hand-off structures are read with ASE (test_mixed_code_e2e's rule)
    monkeypatch.setenv("MACE_QE_PSEUDO_ROOT", str(tmp_path / "pseudo"))
    (tmp_path / "pseudo").mkdir()
    import conftest
    if not conftest._QE_PSEUDO_ROOT:
        conftest._QE_PSEUDO_ROOT.append(tmp_path / "pseudo")


def _deck(chain, step):
    """The CRYSTAL deck of ``step`` (its kind) once the jobs before it ran: its lines."""
    for _ in range(4):
        todo = [r for r in chain.rows() if r["status"] == "submitted"]
        if not todo:
            break
        if todo[0]["code"] == "crystal" and step.startswith(todo[0]["calc_type"]):
            return [ln.strip() for ln in open(todo[0]["input_file"]).read().splitlines()]
        chain.finish(todo[0])
    raise AssertionError("no CRYSTAL %s deck: %s" % (step, chain.texts[-1][-3000:]))


def _water(tmp_path, step, entry, *flags, settings=None):
    """The water chain with a CRYSTAL ``step`` (``SP_3``, ``OPT2_3``, ``FREQ_3``) after the QE OPT: its deck."""
    if settings is not None:
        (tmp_path / "step.json").write_text(json.dumps(settings))
        entry = dict(entry, settings_file="step.json")
    c = Chain(tmp_path, WATER, md=SMOKE / SMOKE_MD)
    seq, steps = chain_spec(WATER, step.split("_")[0], {step: {"code": "crystal", **entry}})
    c.start(seq, steps, *FLAGS, *flags)
    return c, _deck(c, step.split("_")[0])


def _block(lines, keyword, n=1):
    """The ``n`` lines after ``keyword`` (a keyword with its values on the next lines, as CRYSTAL reads it)."""
    i = lines.index(keyword)
    return lines[i + 1:i + 1 + n]


def _mesh(lines):
    """The SHRINK record's mesh (manual p. 124): (the factors per axis, ISP). ``IS ISP`` with IS > 0 is the mesh
    IS IS IS; IS = 0 has the factors per axis on the next line."""
    first = [int(x) for x in _block(lines, "SHRINK")[0].split()]
    if first[0] == 0:
        return tuple(int(x) for x in _block(lines, "SHRINK", 2)[1].split()), first[1]
    return (first[0],) * 3, first[1]


def _dft(lines):
    """The DFT block's records (between DFT and its END)."""
    i = lines.index("DFT")
    return lines[i + 1:lines.index("ENDDFT", i)] if "ENDDFT" in lines[i:] else lines[i + 1:lines.index("END", i)]


def _check(tmp_path, dim, seq, steps, *flags, md=None):
    """``mace workflow --spec chain.json --json`` alone (the CIF and spec as ``Chain.start`` writes them)."""
    import test_codes_lammps_write as plb
    from test_cli_code_qe import p1_cif
    import shutil
    c = Chain(tmp_path, dim, md=md)
    (tmp_path / "in").mkdir(exist_ok=True)
    if dim.cif is not None:
        shutil.copyfile(dim.cif, tmp_path / "in" / (dim.sid + ".cif"))
    else:
        p1_cif(plb.STRUCTURES[dim.sid](), tmp_path / "in" / (dim.sid + ".cif"))
    spec = {"version": 2, "inputs": {"type": "cif", "files": ["in/%s.cif" % dim.sid]}, "sequence": seq, "steps": steps}
    (tmp_path / "chain.json").write_text(json.dumps(spec, indent=1))
    return subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "--no-banner", "workflow", "--spec",
                           "chain.json", *flags, "--json"], cwd=str(tmp_path), env=c.env, capture_output=True,
                          text=True, timeout=600)


def _refused(tmp_path, entry, *, step="SP_3", settings=None):
    if settings is not None:
        (tmp_path / "step.json").write_text(json.dumps(settings))
        entry = dict(entry, settings_file="step.json")
    seq, steps = chain_spec(WATER, step.split("_")[0], {step: {"code": "crystal", **entry}})
    proc = _check(tmp_path, WATER, seq, steps, *FLAGS, md=SMOKE / SMOKE_MD)
    assert proc.returncode == 2, (proc.stdout + proc.stderr)[-2000:]
    return json.loads(proc.stdout)["error"]


# --- each key reaches the deck (F456-171) ----------------------------------------------------------------------

def test_new_functional_with_the_parents_d3(tmp_path, pseudo):
    # manual p. 135: PBE0; the QE parent ran PBE-D3, so the step keeps D3 ("D3 as the parent's": the CRYSTAL route,
    # engine._build_numbered_calc_config); CRYSTAL23 names PBE0 with D3 "PBE0-D3" (p. 151)
    _, deck = _water(tmp_path, "SP_3", {"overrides": PBE0})
    assert "PBE0-D3" in _dft(deck)


def test_use_dispersion_false_drops_d3(tmp_path, pseudo):
    ov = {"method_modifications": {"new_functional": "PBE0", "use_dispersion": False}}
    _, deck = _water(tmp_path, "SP_3", {"overrides": ov})
    assert "PBE0" in _dft(deck) and "DFTD3" not in deck and not any(x.endswith("-D3") for x in _dft(deck))


def test_dispersion_form_writes_its_dftd3_block(tmp_path, pseudo):
    # manual pp. 151-152: DFTD3 ... VERSION 3 is D3 with zero damping (D3ZERO); the functional line has no -D3 then
    _, deck = _water(tmp_path, "SP_3", {"overrides": {**PBE0, "dispersion_form": "D3ZERO"}})
    assert "PBE0" in _dft(deck)
    assert _block(deck, "DFTD3", 2) == ["VERSION", "3"]


def test_basis_set(tmp_path, pseudo):
    _, deck = _water(tmp_path, "SP_3", {"overrides": {"basis_modifications": {"new_basis": "STO-3G"}}})
    assert _block(deck, "BASISSET") == ["STO-3G"]                      # manual p. 29: BASISSET, then its name


def test_tolerances(tmp_path, pseudo):
    ov = {"tolerance_modifications": {"custom_tolerances": {"TOLINTEG": "9 9 9 9 30", "TOLDEE": 11}}}
    _, deck = _water(tmp_path, "SP_3", {"overrides": ov})
    assert _block(deck, "TOLINTEG") == ["9 9 9 9 30"] and _block(deck, "TOLDEE") == ["11"]     # manual p. 130


def test_scf_records(tmp_path, pseudo):
    _, deck = _water(tmp_path, "SP_3", {"overrides": {"scf_modifications": {"MAXCYCLE": 345, "FMIXING": 40}}})
    assert _block(deck, "MAXCYCLE") == ["345"]                         # manual p. 119
    assert _block(deck, "FMIXING") == ["40"]                           # manual p. 110


def test_grid(tmp_path, pseudo):
    _, deck = _water(tmp_path, "SP_3", {"overrides": {"grid_modifications": {"new_grid": "XXLGRID"}}})
    assert "XXLGRID" in _dft(deck) and "XLGRID" not in _dft(deck)     # manual p. 145


def test_gcp_on_a_basis_it_has_parameters_for(tmp_path, pseudo):
    # manual p. 156: GCPAUTO; CRYSTAL23 parametrizes hybrids on POB-TZVP (p. 155's table, d12_constants.GCP_BASES)
    ov = {**PBE0, "basis_modifications": {"new_basis": "POB-TZVP"}, "gcp": "GCPAUTO"}
    _, deck = _water(tmp_path, "SP_3", {"overrides": ov})
    assert "GCPAUTO" in deck and _block(deck, "BASISSET") == ["POB-TZVP"]


def test_kpoint_mesh_on_the_3d_chain(tmp_path, pseudo):
    # manual p. 124: the mesh 12 12 12 (Gilat ISP 24 = 2 × 12, MACE's rule for a set mesh), in either SHRINK form
    c = Chain(tmp_path, DIMS["3D"])
    seq, steps = chain_spec(DIMS["3D"], "SP", {"SP_3": {"code": "crystal", "overrides": {
        "kpoint_modifications": {"new_k_points": 12}}}})
    c.start(seq, steps, *FLAGS)
    deck = _deck(c, "SP")
    assert _mesh(deck) == ((12, 12, 12), 24)


def test_lammps_parent(tmp_path, pseudo):
    ov = {**PBE0, "basis_modifications": {"new_basis": "STO-3G"}, "scf_modifications": {"MAXCYCLE": 345},
          "grid_modifications": {"new_grid": "XXLGRID"},
          "tolerance_modifications": {"custom_tolerances": {"TOLINTEG": "9 9 9 9 30", "TOLDEE": 11}}}
    c = Chain(tmp_path, WATER, md=SMOKE / SMOKE_MD)
    c.start(["MD", "SP"], {"MD_1": {"code": "lammps", "options": dict(WATER.md_options)},
                           "SP_2": {"code": "crystal", "overrides": ov}}, *FLAGS)
    deck = _deck(c, "SP")
    assert "PBE0" in " ".join(_dft(deck)) and "XXLGRID" in _dft(deck)
    assert _block(deck, "BASISSET") == ["STO-3G"] and _block(deck, "MAXCYCLE") == ["345"]
    assert _block(deck, "TOLINTEG") == ["9 9 9 9 30"] and _block(deck, "TOLDEE") == ["11"]


def test_opt_settings(tmp_path, pseudo):
    ov = {"optimization_type": "ATOMONLY",
          "optimization_settings": {"TOLDEG": 1.5e-5, "TOLDEX": 6e-5, "TOLDEE": 8, "MAXCYCLE": 1000}}
    _, deck = _water(tmp_path, "OPT2_3", {"overrides": ov})
    opt = deck[deck.index("OPTGEOM"):deck.index("END", deck.index("OPTGEOM"))]
    assert "ATOMONLY" in opt and "FULLOPTG" not in opt                 # manual p. 191
    assert _block(opt, "TOLDEG") == ["0.000015"] and _block(opt, "TOLDEX") == ["0.00006"]     # p. 193
    assert _block(opt, "TOLDEE") == ["8"] and _block(opt, "MAXCYCLE") == ["1000"]


def test_freq_settings(tmp_path, pseudo):
    ov = {"frequency_settings": {"numderiv": 1, "intensities": True}}
    _, deck = _water(tmp_path, "FREQ_3", {"overrides": ov}, "--freq-geometry", "direct")
    assert _block(deck, "NUMDERIV") == ["1"] and "INTENS" in deck     # manual pp. 218, 220


# --- the settings file (F456-176) -------------------------------------------------------------------------------

def test_settings_file_sp(tmp_path, pseudo):
    # the file's functional is used as written (opt2d12's config route): PBE0 without D3
    _, deck = _water(tmp_path, "SP_3", {}, settings=CFG_SP)
    assert "PBE0" in _dft(deck) and "XXLGRID" in _dft(deck) and "DFTD3" not in deck
    assert _block(deck, "BASISSET") == ["STO-3G"] and _block(deck, "MAXCYCLE") == ["345"]


def test_settings_file_opt(tmp_path, pseudo):
    cfg = {"calculation_type": "OPT", "optimization_type": "ATOMONLY",
           "optimization_settings": {"TOLDEG": 1.5e-5, "MAXCYCLE": 1000}}
    _, deck = _water(tmp_path, "OPT2_3", {}, settings=cfg)
    opt = deck[deck.index("OPTGEOM"):deck.index("END", deck.index("OPTGEOM"))]
    assert "ATOMONLY" in opt and _block(opt, "TOLDEG") == ["0.000015"] and _block(opt, "MAXCYCLE") == ["1000"]


def test_settings_file_freq(tmp_path, pseudo):
    cfg = {"calculation_type": "FREQ", "freq_settings": {"numderiv": 1, "intensities": True}}
    _, deck = _water(tmp_path, "FREQ_3", {}, "--freq-geometry", "direct", settings=cfg)
    assert _block(deck, "NUMDERIV") == ["1"] and "INTENS" in deck


# --- refused at validation, never ignored (decision 2) ---------------------------------------------------------

def test_soc_guess_is_refused(tmp_path):
    err = _refused(tmp_path, {"overrides": {"soc": True, "soc_guess": "guesspso"}})
    from mace import codes
    from mace.codes.crystal.handoff_in import SOC_GUESS_FOREIGN
    assert err == "steps.SP_3.overrides.soc_guess: " + SOC_GUESS_FOREIGN.format(parent=codes.entry("qe").label)


def test_a_d3_form_without_d3_is_refused(tmp_path):
    ov = {"method_modifications": {"new_functional": "PBE0", "use_dispersion": False}, "dispersion_form": "D3ZERO"}
    err = _refused(tmp_path, {"overrides": ov})
    from mace.codes.crystal.handoff_in import DISPERSION_FORM_OFF
    assert err == "steps.SP_3.overrides.dispersion_form: " + DISPERSION_FORM_OFF.format(form="D3ZERO")


def test_gcp_the_deck_cannot_take_is_refused_by_the_check(tmp_path):
    # the deck writer's own sentence (d12_constants.gcp_refusal), at the check instead of the callback
    _ase()                  # the check reads the input structure to know the deck's options
    from mace.codes.crystal.d12.d12_constants import gcp_refusal
    why = gcp_refusal({"method_type": "DFT", "functional": "PBE0", "basis_set": "STO-3G"})
    ov = {**PBE0, "basis_modifications": {"new_basis": "STO-3G"}, "gcp": "GCPAUTO"}
    err = _refused(tmp_path, {"overrides": ov})
    assert why and err == "steps.SP_3.overrides.gcp: " + why


def test_a_settings_file_of_another_kind_is_refused(tmp_path):
    err = _refused(tmp_path, {}, settings=dict(CFG_SP, calculation_type="OPT"))
    from mace.codes.crystal.handoff_in import FILE_KIND
    assert err == "steps.SP_3.settings_file.calculation_type: " + FILE_KIND.format(a="an OPT", kind="SP")


def test_a_settings_file_key_the_deck_does_not_read_is_refused(tmp_path):
    err = _refused(tmp_path, {}, settings=dict(CFG_SP, no_such_key=7))
    from mace.codes.crystal.handoff_in import UNKNOWN_FILE_KEY
    assert err == "steps.SP_3.settings_file.no_such_key: " + UNKNOWN_FILE_KEY


# --- the check names what the deck writes (F456-172) ------------------------------------------------------------

def test_the_check_and_the_deck_agree(tmp_path, pseudo):
    c, deck = _water(tmp_path, "SP_3", {"overrides": {**PBE0, "dispersion_form": "D3ZERO"}})
    method = c.check["steps"]["SP_3"]["handoff"]["intent"]["method"]
    assert (method["name"], method["dispersion"]) == ("PBE0", "D3ZERO")
    assert "PBE0" in _dft(deck) and _block(deck, "DFTD3", 2) == ["VERSION", "3"]


def test_the_check_names_the_settings_files_method(tmp_path, pseudo):
    c, deck = _water(tmp_path, "SP_3", {}, settings=CFG_SP)
    method = c.check["steps"]["SP_3"]["handoff"]["intent"]["method"]
    assert (method["name"], method["dispersion"]) == ("PBE0", None)
    assert "PBE0" in _dft(deck) and "DFTD3" not in deck


# --- guards (green at the base) ---------------------------------------------------------------------------------

def test_no_settings_keeps_the_cross_code_default(tmp_path, pseudo):
    # the ladder's match for the QE parent's PBE-D3 and CRYSTAL's preset (handoff_in's module docstring)
    _, deck = _water(tmp_path, "SP_3", {})
    assert "PBE-D3" in _dft(deck) and "XLGRID" in _dft(deck) and _block(deck, "BASISSET") == ["POB-TZVP-REV2"]
    assert _block(deck, "TOLINTEG") == ["7 7 7 7 14"] and _block(deck, "MAXCYCLE") == ["800"]


@pytest.mark.parametrize("entry", [
    {"overrides": {"method_modifications": {"new_functional": "PBE0"}, "basis_modifications": {"new_basis": "STO-3G"},
                   "tolerance_modifications": {"custom_tolerances": {"TOLINTEG": "9 9 9 9 30", "TOLDEE": 11}},
                   "scf_modifications": {"MAXCYCLE": 345}, "grid_modifications": {"new_grid": "XXLGRID"},
                   "dispersion_form": "D3ZERO", "kpoint_modifications": {"new_k_points": 12}}},
    {"settings_file": CFG_SP},
], ids=["r3_six", "sf_ref"])
def test_the_crystal_after_crystal_route_is_unchanged(tmp_path, entry):
    # CIF → CRYSTAL OPT → CRYSTAL SP (opt2d12 from the suite's diamond OPT output): every key reaches the deck in
    # the manual's form (pp. 29, 119, 130, 135, 145, 151-152, 124), at the base and after
    if "settings_file" in entry:
        (tmp_path / "sp.json").write_text(json.dumps(entry["settings_file"]))
        entry = {"settings_file": "sp.json"}
    c = Chain(tmp_path, DIMS["3D"], crystal=DIAMOND_CRYSTAL)
    c.start(["OPT", "SP"], {"SP_2": entry})
    c.finish([r for r in c.rows() if r["status"] == "submitted"][0])
    (sp,) = [r for r in c.rows() if r["calc_type"] == "SP"]
    deck = [ln.strip() for ln in open(sp["input_file"]).read().splitlines()]
    assert "PBE0" in _dft(deck) and "XXLGRID" in _dft(deck)
    assert _block(deck, "BASISSET") == ["STO-3G"] and _block(deck, "MAXCYCLE") == ["345"]
    if "overrides" in entry:
        assert _block(deck, "DFTD3", 2) == ["VERSION", "3"] and _mesh(deck) == ((12, 12, 12), 24)
        assert _block(deck, "TOLINTEG") == ["9 9 9 9 30"] and _block(deck, "TOLDEE") == ["11"]


# --- the OPT put before a FREQ that reoptimizes (decision 4, F456-174) -----------------------------------------

def _decks(chain, upto="FREQ"):
    """Every CRYSTAL deck the chain writes up to the first ``upto`` deck: {calc type of the row: its lines}."""
    out = {}
    for _ in range(6):
        todo = [r for r in chain.rows() if r["status"] == "submitted"]
        if not todo:
            break
        row = todo[0]
        if row["code"] == "crystal":
            kind = settings_of(row).get("workflow_calc_type") or row["calc_type"]
            out[kind] = [ln.strip() for ln in open(row["input_file"]).read().splitlines()]
            if row["calc_type"].startswith(upto):
                return out
        chain.finish(row)
    raise AssertionError("no %s deck: %s" % (upto, chain.texts[-1][-3000:]))


def _reoptimized(tmp_path, entry, dim=None, settings=None, upto="FREQ"):
    dim = dim or DIMS["3D"]
    if settings is not None:
        (tmp_path / "freq.json").write_text(json.dumps(settings))
        entry = dict(entry, settings_file="freq.json")
    c = Chain(tmp_path, dim, crystal=DIAMOND_CRYSTAL) if dim is DIMS["3D"] else Chain(tmp_path, dim, md=SMOKE / SMOKE_MD)
    seq, steps = chain_spec(dim, "FREQ", {"FREQ_3": {"code": "crystal", **entry}})
    c.start(seq, steps, *FLAGS, "--freq-geometry", "reoptimize")
    return c, _decks(c, upto)


def _opt_deck(decks):
    (opt,) = [v for k, v in decks.items() if k.startswith("OPT")]
    return opt


def test_the_inserted_opt_runs_the_freqs_method(tmp_path, pseudo):
    # the writer's freq_reopt: the QE parent ran HSE06 with D3(BJ); the FREQ asks PBE0 (manual p. 135), so its OPT
    # does too, D3 carried as on the FREQ (p. 151), and the FREQ keeps its own FREQCALC settings (pp. 218, 220)
    ov = {**PBE0, "frequency_settings": {"numderiv": 1, "intensities": True}}
    c, decks = _reoptimized(tmp_path, {"overrides": ov})
    assert "PBE0-D3" in _dft(_opt_deck(decks)) and "PBE0-D3" in _dft(decks["FREQ"])
    assert _block(decks["FREQ"], "NUMDERIV") == ["1"] and "INTENS" in decks["FREQ"]
    assert "FREQCALC" not in _opt_deck(decks)
    steps = c.check["steps"]
    (opt_key,) = [k for k, v in steps.items() if v.get("inserted_for")]
    assert steps[opt_key]["inserted_for"] == "FREQ_4" and steps[opt_key]["settings_origin"] == "spec (FREQ_4's settings)"
    assert steps[opt_key]["handoff"]["intent"]["method"]["name"] == "PBE0"


def test_the_inserted_opt_takes_the_freqs_settings_file(tmp_path, pseudo):
    cfg = {"calculation_type": "FREQ", "functional": "PBE0", "freq_settings": {"numderiv": 1, "intensities": True}}
    c, decks = _reoptimized(tmp_path, {}, settings=cfg)
    opt = _opt_deck(decks)
    assert "PBE0" in _dft(opt) and "DFTD3" not in opt and "FREQCALC" not in opt     # the file's PBE0, as written
    assert "PBE0" in _dft(decks["FREQ"]) and _block(decks["FREQ"], "NUMDERIV") == ["1"]


def test_the_symmetry_key_of_a_reoptimized_freq_reaches_its_opt(tmp_path, pseudo):
    # k1's key on the deck written from the QE structure: under reoptimize that deck is the OPT (CRT-FIX-P456n M1);
    # its geometry is the one the same key gives the FREQ deck under direct
    ov = {"overrides": {"low_dim_symmetry": "NONE"}}
    (tmp_path / "r").mkdir()
    (tmp_path / "d").mkdir()
    _, decks = _reoptimized(tmp_path / "r", ov, dim=WATER, upto="OPT")      # its deck; no water OPT is replayed
    c = Chain(tmp_path / "d", WATER, md=SMOKE / SMOKE_MD)
    seq, steps = chain_spec(WATER, "FREQ", {"FREQ_3": {"code": "crystal", **ov}})
    c.start(seq, steps, *FLAGS, "--freq-geometry", "direct")
    direct = _deck(c, "FREQ")

    def geometry(lines):
        return lines[1:lines.index(next(x for x in lines if x in ("OPTGEOM", "FREQCALC", "END")))]
    assert geometry(_opt_deck(decks)) == geometry(direct)
    (tmp_path / "a").mkdir()
    _, auto = _reoptimized(tmp_path / "a", {}, dim=WATER, upto="OPT")       # the converter's AUTO: not that geometry
    assert geometry(_opt_deck(auto)) != geometry(direct)


def test_a_bad_value_names_the_freq_the_user_wrote(tmp_path):
    from mace.codes.crystal.handoff_in import symmetry_refusal
    seq, steps = chain_spec(WATER, "FREQ", {"FREQ_3": {"code": "crystal", "overrides": {"low_dim_symmetry": "BAD"}}})
    proc = _check(tmp_path, WATER, seq, steps, *FLAGS, "--freq-geometry", "reoptimize", md=SMOKE / SMOKE_MD)
    assert proc.returncode == 2, (proc.stdout + proc.stderr)[-2000:]
    assert json.loads(proc.stdout)["error"] == symmetry_refusal({"low_dim_symmetry": "BAD"}, "steps.FREQ_3.overrides")


def test_the_spec_copy_round_trips_after_the_insert(tmp_path):
    # X-m8 (test_workflow_spec_codes' round trip): the copy names the inserted OPT with the FREQ's settings, and
    # validating the copy gives the same steps
    from mace.workflow.spec import load_spec, spec_dir
    ov = {**PBE0, "low_dim_symmetry": "NONE", "frequency_settings": {"numderiv": 1}}
    seq, steps = chain_spec(WATER, "FREQ", {"FREQ_3": {"code": "crystal", "overrides": ov,
                                                       "handoff": {"freq_geometry": "reoptimize"}}})
    steps["OPT_2"]["handoff"] = {"frame": "last", "md_supercell": "use"}
    c = Chain(tmp_path, WATER, md=SMOKE / SMOKE_MD)
    proc = _check(tmp_path, WATER, seq, steps, md=SMOKE / SMOKE_MD)
    assert proc.returncode == 0, (proc.stdout + proc.stderr)[-2000:]
    doc = json.loads(c.mace("workflow", "--spec", "chain.json", "--write-plan", "--json", cwd=tmp_path).stdout)
    copy = json.loads((spec_dir(tmp_path, doc["workflow_id"]) / "spec.json").read_text())
    (opt_key,) = [k for k in copy["steps"] if k.startswith("OPT") and k != "OPT_2"]
    assert copy["steps"][opt_key]["overrides"] == {**PBE0, "low_dim_symmetry": "NONE"}
    assert copy["steps"]["FREQ_4"]["overrides"] == {**PBE0, "frequency_settings": {"numderiv": 1}}
    (tmp_path / "copy.json").write_text(json.dumps(copy))
    first, again = load_spec(tmp_path / "chain.json"), load_spec(tmp_path / "copy.json")
    assert again["steps"] == first["steps"] and again["sequence"] == first["sequence"]


# --- gCP on a CRYSTAL step after a CRYSTAL step, at the check (decision 6, F456-175) ------------------------------

def _crystal_chain(tmp_path, steps):
    """``mace workflow --spec`` alone of CIF → CRYSTAL OPT → CRYSTAL SP (the water CIF): (rc, its JSON)."""
    _ase()                  # the check reads the CIF with ASE
    proc = _check(tmp_path, WATER, ["OPT", "SP"], steps)
    assert proc.returncode in (0, 2), (proc.stdout + proc.stderr)[-2000:]
    return proc.returncode, json.loads(proc.stdout)


@pytest.mark.parametrize("steps, basis", [
    ({"SP_2": {"overrides": {**PBE0, "basis_modifications": {"new_basis": "STO-3G"}, "gcp": "GCPAUTO"}}}, "STO-3G"),
    ({"SP_2": {"overrides": {**PBE0, "gcp": "GCPAUTO"}}}, "POB-TZVP-REV2"),
], ids=["named_in_the_step", "the_cif_starts"])
def test_gcp_after_a_crystal_step_is_refused_by_the_check(tmp_path, steps, basis):
    # the deck writer's sentence (opt2d12 refuses the deck with d12_constants.gcp_refusal: the reference's ref_seven
    # callback), now at the check: CRYSTAL23 has gCP parameters for hybrids on the basis sets of manual p. 155 only;
    # STO-3G is named by the step, POB-TZVP-REV2 is the CIF start's basis set (MACE's conversion default)
    from mace.codes.crystal.d12.d12_constants import gcp_refusal
    why = gcp_refusal({"method_type": "DFT", "functional": "PBE0", "basis_set": basis})
    rc, doc = _crystal_chain(tmp_path, steps)
    assert why and rc == 2 and doc["error"] == "steps.SP_2.overrides.gcp: " + why


def test_gcp_on_a_basis_with_parameters_after_a_crystal_step_is_accepted(tmp_path):
    # guard, green at the base: PBE0 on POB-TZVP (manual p. 155 lists it for hybrids), the CIF start's basis set
    rc, doc = _crystal_chain(tmp_path, {"OPT_1": {"overrides": {"basis_set": "POB-TZVP"}},
                                        "SP_2": {"overrides": {**PBE0, "gcp": "GCPAUTO"}}})
    assert rc == 0, doc


# --- the interactive planner's route (brief section 2, CRT-FIX-P456n M4) ------------------------------------------

#: mace workflow --interactive's answers, in the order it asks (the piped transcript of the probe at d3054dea9):
#: CIF input in this folder; template 9 (custom) OPT, OPT (OPT2), SP; the default CIF conversion; the one
#: resources question; OPT2_2's code 2 (QE), its settings changed ("n"): seven defaults, the wavefunction cutoff
#: custom (4) at 90 Ry (F04_diamond_relax.pwi:16, the replayed run's), fourteen defaults; OPT2_2's edge question (asked
#: after its step); SP_3's code 1 (CRYSTAL) at level 2 (Advanced) with functional 5 (PBE0); Enter for every other
#: question ("Execute workflow now?" and "Proceed?" too: yes)
PLANNER_ADVANCED_PBE0 = ["", "", "9", "OPT", "OPT", "SP", "done", "", "",
                         "2", "n"] + [""] * 7 + ["4", "90"] + [""] * 14 + ["", "", "2", "5"]


def test_the_planners_advanced_level_reaches_the_deck(tmp_path, pseudo):
    # the planner writes SP_3's method_modifications {new_functional: PBE0, use_dispersion: true}: the deck after the
    # QE OPT2 runs PBE0 with D3 (manual pp. 135, 151: "PBE0-D3"), not the ladder's match for the QE parent's method
    import test_codes_lammps_write as plb
    from test_cli_code_qe import p1_cif
    from test_engine_codes import _db_rows
    dim = DIMS["3D"]
    c = Chain(tmp_path, dim, crystal=DIAMOND_CRYSTAL)
    p1_cif(plb.STRUCTURES[dim.sid](), tmp_path / (dim.sid + ".cif"))
    c.mace("workflow", "--interactive", cwd=tmp_path, stdin="\n".join(PLANNER_ADVANCED_PBE0) + "\n" * 40)
    plan_file = max((tmp_path / "workflow_configs").glob("workflow_plan_*.json"), key=lambda f: f.stat().st_mtime)
    plan = json.loads(plan_file.read_text())
    assert plan["step_configurations"]["SP_3"]["method_modifications"]["new_functional"] == "PBE0"
    c.wid, c.plan_file = plan["workflow_id"], plan_file
    (c.db,) = [d for d in tmp_path.rglob("materials.db") if _db_rows(d)]
    c.inherited = {"MACE_WORKFLOW_ID": c.wid}
    deck = _deck(c, "SP")
    assert "PBE0-D3" in _dft(deck), _dft(deck)
