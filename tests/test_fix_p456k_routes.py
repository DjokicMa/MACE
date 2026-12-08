"""FIX-P456k k1: the converter's symmetry options on the cross-code routes (R456-A-4), a slab already on its layer
group's elements (R456-E-10), the cross-code deck's title (R456-E-2) and the run among forwarded values (R456-B-11 =
R456-E-11).

Every route case runs ``mace_cli`` (``mace next``, ``mace workflow --spec``); the inputs are the example suite's own
QE and LAMMPS runs (``examples/suite/qe``, ``examples/suite/lammps``), the three-code smoke's QE run
(``tests/data/mixed/smoke-water``) and the suite's KNbO3 SCFs (``tests/data/cry_prop``). The numbers asserted are
read from those files or from the CRYSTAL23 manual (Appendices A.2-A.4), named at each case.
"""
import json
import lzma
import shutil
import sys
from pathlib import Path

import pytest

from helpers import REPO_ROOT, mace_env, run_mace

SUITE = REPO_ROOT / "examples" / "suite"
SMOKE = REPO_ROOT / "tests" / "data" / "mixed" / "smoke-water"
WATER_QE = "water_dft_qe_opt_PBE-D3_pdnc04"
KEYS = ("low_dim_symmetry", "point_group", "rod_group", "layer_group", "symmetry_tolerance", "freq_rod_group")


def _ase():
    pytest.importorskip("ase", reason="the hand-off CIF and the converter need ASE")
    pytest.importorskip("spglib", reason="the hand-off's symmetry needs spglib")


def _env(tmp_path):
    env = mace_env(tmp_path, USER="tester", MACE_FOLDER_SETTINGS="none", MACE_SITE_CONFIG=str(tmp_path / "site.toml"))
    env.pop("PYTHONPATH", None)
    (tmp_path / "pseudo").mkdir(exist_ok=True)
    env.setdefault("MACE_QE_PSEUDO_ROOT", str(tmp_path / "pseudo"))
    return env


def _folder(src: Path, dst: Path) -> Path:
    """A copy of a run folder with its .xz files unpacked."""
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.is_file():
            if f.suffix == ".xz":
                (dst / f.stem).write_bytes(lzma.decompress(f.read_bytes()))
            else:
                shutil.copyfile(f, dst / f.name)
    return dst


def _water(tmp_path) -> Path:
    d = tmp_path / "water"
    d.mkdir()
    for f in SMOKE.glob(WATER_QE + ".*"):
        shutil.copyfile(f, d / f.name)
    return d / (WATER_QE + ".pwo")


def _suite_qe(tmp_path, rel, stem) -> Path:
    return _folder(SUITE / "qe" / rel, tmp_path / rel.replace("/", "_")) / (stem + ".pwo")


def _next(tmp_path, *args, out="o"):
    r = run_mace("next", "--code", "crystal", "--calc-type", "SP", "--batch", "--output-dir", str(tmp_path / out),
                 *[str(a) for a in args], cwd=tmp_path, env=_env(tmp_path), timeout=600)
    return r, sorted((tmp_path / out).glob("*.d12"))


def _block(deck: Path):
    """The deck's dimensionality keyword, group and atom count lines (lines 2-4 of a MOLECULE deck; a SLAB or
    POLYMER deck has its cell line between group and count)."""
    lines = deck.read_text().splitlines()
    return lines[1:5] if lines[1] != "MOLECULE" else lines[1:4]


# ================================================================================================================
# R456-A-4: mace next --code crystal after QE and LAMMPS, one case per key
# ================================================================================================================

def test_mace_next_low_dim_symmetry_none_writes_every_atom(tmp_path):
    """The smoke's QE water: by default point group 8 (m(z), manual Appendix A.4; R456-E-7's run), with
    --low-dim-symmetry none every atom in point group 1 at the run's own positions (the committed run deck's
    geometry, tests/data/mixed/smoke-water/water_sp.d12 lines 2-7)."""
    _ase()
    pwo = _water(tmp_path)
    r, (deck,) = _next(tmp_path, pwo)
    assert r.returncode == 0, r.stderr
    assert _block(deck) == ["MOLECULE", "8", "3"]
    r, (deck,) = _next(tmp_path, "--low-dim-symmetry", "none", pwo, out="o2")
    assert r.returncode == 0, r.stderr
    assert deck.read_text().splitlines()[1:7] == (SMOKE / "water_sp.d12").read_text().splitlines()[1:7]


def test_mace_next_point_group_flag_and_options_file(tmp_path):
    """--point-group 1 and an options file {"point_group": 1} give the same deck in point group 1; the flag wins over
    the file (the file says 8, the flag 1)."""
    _ase()
    pwo = _water(tmp_path)
    r, (flag,) = _next(tmp_path, "--point-group", "1", pwo, out="a")
    assert r.returncode == 0, r.stderr
    (tmp_path / "pg1.json").write_text(json.dumps({"point_group": 1}))
    r, (filed,) = _next(tmp_path, "--options-file", tmp_path / "pg1.json", pwo, out="b")
    assert r.returncode == 0, r.stderr
    (tmp_path / "pg8.json").write_text(json.dumps({"point_group": 8}))
    r, (both,) = _next(tmp_path, "--options-file", tmp_path / "pg8.json", "--point-group", "1", pwo, out="c")
    assert r.returncode == 0, r.stderr
    assert _block(flag) == ["MOLECULE", "1", "3"]
    assert flag.read_text() == filed.read_text() == both.read_text()


def test_mace_next_rod_group_and_tolerance_on_the_qe_chain(tmp_path):
    """The suite's QE polyacetylene OPT: a POLYMER deck stays in rod group 1 by default (the converter's POLYMER
    default, none); --low-dim-symmetry auto finds rod group 14 with 2 of the 4 atoms; --rod-group 1 beside it writes
    group 1 again; --symmetry-tolerance 1e-9 Å keeps only rod group 8 (4 atoms): manual Appendix A.3."""
    _ase()
    pwo = _suite_qe(tmp_path, "4-polymer-1d/polyacetylene/OPT-atoms-only", "polyacetylene_dft_qe_opt_HSE06-D3_pdnc04")
    cases = (((), "1", "4"), (("--low-dim-symmetry", "auto"), "14", "2"),
             (("--low-dim-symmetry", "auto", "--rod-group", "1"), "1", "4"),
             (("--low-dim-symmetry", "auto", "--symmetry-tolerance", "1e-9"), "8", "4"))
    for i, (flags, group, n) in enumerate(cases):
        r, (deck,) = _next(tmp_path, *flags, pwo, out="o%d" % i)
        assert r.returncode == 0, (flags, r.stderr)
        lines = _block(deck)
        assert (lines[0], lines[1], lines[3]) == ("POLYMER", group, n), flags


def test_mace_next_layer_group_on_the_qe_slab(tmp_path):
    """The suite's QE hBN SP: layer group 78 by default (R456-E-10), --layer-group 1 every atom without symmetry."""
    _ase()
    pwo = _suite_qe(tmp_path, "3-slab-2d/hBN/SP", "hBN_dft_qe_sp_HSE06-D3_pdnc04")
    r, (deck,) = _next(tmp_path, "--layer-group", "1", pwo)
    assert r.returncode == 0, r.stderr
    lines = _block(deck)
    assert (lines[0], lines[1], lines[3]) == ("SLAB", "1", "2")


def test_mace_next_after_lammps_takes_the_flags(tmp_path):
    """The suite's LAMMPS EC OPT (a molecule written in point group 1 at the default: no exact symmetry): a named
    point group it does not have is the converter's refusal, so the flag reached the converter; none writes group 1."""
    _ase()
    log = _folder(SUITE / "lammps" / "5-molecule-0d" / "EC" / "OPT", tmp_path / "ec") / "EC_ff_lmp_opt_UFF4MOF.log"
    r, (deck,) = _next(tmp_path, "--low-dim-symmetry", "none", log)
    assert r.returncode == 0, r.stderr
    assert _block(deck)[:2] == ["MOLECULE", "1"]
    r, decks = _next(tmp_path, "--point-group", "47", log, out="o2")
    assert r.returncode == 2 and not decks
    assert "point group 47" in r.stderr.lower() or "point_group" in r.stderr, r.stderr


def test_mace_next_refuses_a_bad_value_and_another_key(tmp_path):
    _ase()
    pwo = _water(tmp_path)
    # FIX-P456n decision 5: this route reads every converter key from the file now (basis_set among them:
    # test_fix_p456n_next), so the refused key is one no converter reads (class N2-OPTIONS-FILE-KEYS)
    from mace.codes.crystal.handoff_in import UNKNOWN_FILE_KEY
    (tmp_path / "bad.json").write_text(json.dumps({"no_such_key": 7}))
    r, decks = _next(tmp_path, "--options-file", tmp_path / "bad.json", pwo)
    assert r.returncode == 2 and not decks
    assert "--options-file bad.json: no_such_key: " + UNKNOWN_FILE_KEY in r.stderr
    (tmp_path / "bad2.json").write_text(json.dumps({"low_dim_symmetry": "maybe"}))
    r, decks = _next(tmp_path, "--options-file", tmp_path / "bad2.json", pwo, out="o2")
    assert r.returncode == 2 and not decks
    assert "mace next.low_dim_symmetry: 'MAYBE' is not AUTO or NONE" in r.stderr
    r, decks = _next(tmp_path, "--layer-group", "81", pwo, out="o3")
    assert r.returncode == 2 and "mace next.layer_group: 81 is not a group number (1-80)" in r.stderr


def test_the_flags_are_refused_on_every_other_route(tmp_path):
    """A QE input after QE and mace opt2d3's follow-up of a CRYSTAL run: one sentence that says where they apply."""
    _ase()
    pwo = _water(tmp_path)
    r = run_mace("next", "--code", "qe", "--calc-type", "SP", "--batch", "--layer-group", "1", "--output-dir",
                 tmp_path / "q", pwo, cwd=tmp_path, env=_env(tmp_path))
    assert r.returncode == 2
    assert ("--layer-group: the symmetry of a CRYSTAL deck written from another code's run (mace next --code crystal "
            "after a Quantum ESPRESSO or LAMMPS run), not of a QE input") in r.stderr
    run = _knbo3(tmp_path)
    r = run_mace("next", run, "--calc-type", "BAND", "--batch", "--low-dim-symmetry", "none", cwd=tmp_path,
                 env=_env(tmp_path))
    assert r.returncode == 2 and "not of mace opt2d3's follow-up of a CRYSTAL run" in r.stderr


def test_mace_next_help_names_the_five(tmp_path):
    r = run_mace("next", "--help", cwd=tmp_path, env=_env(tmp_path))
    assert r.returncode == 0
    for flag in ("--low-dim-symmetry", "--point-group", "--rod-group", "--layer-group", "--symmetry-tolerance",
                 "--options-file FILE"):
        assert flag in r.stdout, flag
    assert "a flag wins over the file" in " ".join(r.stdout.split())


# ------------------------------------------------------------- --options-file still reaches the writers as before

def _captured(monkeypatch, argv):
    """The argv ``mace next`` hands its writer (mace opt2d12 / opt2d3: their ``sys.argv``; mace convert --code:
    ``convert_main``'s), run in this process with the writers stopped at their first line."""
    from mace.codes import cli, next as nx
    from mace.codes.crystal.d12 import CRYSTALOptToD12
    from mace.codes.crystal.d3 import CRYSTALOptToD3
    got = []

    def script():
        got.append(list(sys.argv[1:]))
        return 0
    monkeypatch.setattr(CRYSTALOptToD12, "main", script)
    monkeypatch.setattr(CRYSTALOptToD3, "main", script)
    monkeypatch.setattr(cli, "convert_main", lambda a: got.append(list(a)) or 0)
    assert nx.main(argv) == 0
    (one,) = got
    return one


def test_options_file_still_reaches_each_forwarded_writer(tmp_path, monkeypatch):
    """--options-file and its value reach mace opt2d12, mace opt2d3 and mace convert --code qe|lammps in their place,
    unread by mace next (the same argv at the base 5de65bf91: this case is green there)."""
    _ase()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MACE_FOLDER_SETTINGS", "none")
    run = _knbo3(tmp_path)
    for kind in ("SP", "BAND"):
        argv = _captured(monkeypatch, [str(run), "--calc-type", kind, "--batch", "--options-file", "f.json"])
        i = argv.index("--options-file")
        assert argv[i:i + 2] == ["--options-file", "f.json"], argv
    pwo = _water(tmp_path)
    log = _folder(SUITE / "lammps" / "5-molecule-0d" / "EC" / "OPT", tmp_path / "ec") / "EC_ff_lmp_opt_UFF4MOF.log"
    for code, parent in (("qe", pwo), ("lammps", log)):
        argv = _captured(monkeypatch, ["--code", code, "--calc-type", "SP", "--batch", "--options-file", "f.json",
                                       str(parent)])
        i = argv.index("--options-file")
        assert argv[i:i + 2] == ["--options-file", "f.json"] and argv[-1] == str(parent), argv


# ================================================================================================================
# R456-A-4: a workflow spec's CRYSTAL step after another code
# ================================================================================================================

def _spec(tmp_path, steps, sequence=("OPT", "SP")):
    (tmp_path / "in").mkdir(exist_ok=True)
    shutil.copyfile(SMOKE / "water.cif", tmp_path / "in" / "water.cif")
    spec = {"version": 2, "inputs": {"type": "cif", "files": ["in/water.cif"]}, "sequence": list(sequence),
            "steps": steps}
    (tmp_path / "chain.json").write_text(json.dumps(spec, indent=1))
    return run_mace("workflow", "--spec", "chain.json", "--json", cwd=tmp_path, env=_env(tmp_path), timeout=600)


@pytest.mark.parametrize("parent", ["qe", "lammps"])
@pytest.mark.parametrize("key,value", [("low_dim_symmetry", "NONE"), ("point_group", 1), ("rod_group", 1),
                                       ("layer_group", 78), ("symmetry_tolerance", 1e-4)])
def test_a_crystal_step_after_another_code_takes_each_key(tmp_path, parent, key, value):
    _ase()
    r = _spec(tmp_path, {"OPT_1": {"code": parent}, "SP_2": {"code": "crystal", "overrides": {key: value}}})
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    doc = json.loads(r.stdout)
    assert doc["steps"]["SP_2"]["settings"][key] == value


@pytest.mark.parametrize("parent", ["qe", "lammps"])
def test_another_codes_step_refuses_them_saying_where_they_apply(tmp_path, parent):
    _ase()
    r = _spec(tmp_path, {"OPT_1": {"code": parent, "options": {"low_dim_symmetry": "NONE", "layer_group": 1}}})
    assert r.returncode == 2
    assert json.loads(r.stdout)["error"] == (
        "steps.OPT_1.options: low_dim_symmetry, layer_group: a CRYSTAL deck's setting; set it in the overrides of "
        "a CRYSTAL step after another code's step, or of a CIF start's first CRYSTAL step")


def test_a_crystal_step_after_crystal_refuses_them_as_before(tmp_path):
    """Guard (green at the base): a CRYSTAL SP after a CRYSTAL OPT reads the follow-up keys only."""
    _ase()
    r = _spec(tmp_path, {"SP_2": {"overrides": {"low_dim_symmetry": "NONE"}}})
    assert r.returncode == 2
    assert json.loads(r.stdout)["error"].startswith(
        "steps.SP_2.overrides: low_dim_symmetry are not read for an SP step (it reads: method_modifications")


def test_a_bad_value_after_another_code_is_refused(tmp_path):
    _ase()
    r = _spec(tmp_path, {"OPT_1": {"code": "qe"}, "SP_2": {"code": "crystal",
                                                           "overrides": {"point_group": 48}}})
    assert r.returncode == 2
    assert json.loads(r.stdout)["error"] == "steps.SP_2.overrides.point_group: 48 is not a group number (1-47)"


def test_specs_without_the_keys_validate_as_before():
    """Every stored spec of the repository validates to the same result with the parent's code passed to each step
    (this change) and without it (the base): the new keyword changes nothing where no symmetry key is set."""
    from mace.workflow import spec as sp
    files = [REPO_ROOT / "examples" / "workflows" / "mixed_lammps_qe_crystal.json",
             REPO_ROOT / "tests" / "data" / "added_cases" / "PX-spec-v2.json",
             REPO_ROOT / "tests" / "data" / "mixed" / "gui_spec_v2.json"]
    files += sorted((REPO_ROOT / "tests" / "data" / "workflow_116" / "specs").glob("*.json"))
    checked = 0
    for f in files:
        raw = json.loads(f.read_text())
        if not isinstance(raw, dict) or "sequence" not in raw:
            continue
        assert not any(k in json.dumps(raw) for k in KEYS), f
        try:
            now = sp.validate_spec(json.loads(f.read_text()), f.parent)
        except sp.SpecError as e:
            now = ("refused", str(e))
        orig = sp._validate_step

        def without(*args, parent_code=None, **kwargs):
            return orig(*args, **kwargs)
        sp._validate_step = without
        try:
            try:
                before = sp.validate_spec(json.loads(f.read_text()), f.parent)
            except sp.SpecError as e:
                before = ("refused", str(e))
        finally:
            sp._validate_step = orig
        assert now == before, f
        checked += 1
    assert checked >= 5


# ================================================================================================================
# R456-E-10: the suite's QE hBN slab
# ================================================================================================================

@pytest.mark.parametrize("rel,stem", [("3-slab-2d/hBN/OPT-atoms-only", "hBN_dft_qe_opt_HSE06-D3_pdnc04"),
                                      ("3-slab-2d/hBN/SP", "hBN_dft_qe_sp_HSE06-D3_pdnc04")])
def test_the_suite_s_qe_hbn_gets_its_layer_group_deck(tmp_path, rel, stem):
    """The hand-off CIF is P-6m2 (187) with B and N on z = 0: layer group 78 (manual Appendix A.2), named by the
    hand-off; the geometry block is the form of the suite's CRYSTAL deck (examples/suite/3-slab-2d/hBN/OPT/
    hBN_opt.d12: SLAB / 78 / 2.504 / 2), with the QE final cell's a (the .final.cif's _cell_length_a)."""
    _ase()
    pwo = _suite_qe(tmp_path, rel, stem)
    r, (deck,) = _next(tmp_path, pwo)
    assert r.returncode == 0, r.stderr
    lines = deck.read_text().splitlines()
    final = (pwo.parent / (stem + ".final.cif")).read_text()
    a = float(next(ln.split()[1] for ln in final.splitlines() if ln.startswith("_cell_length_a")))
    assert lines[1:3] == ["SLAB", "78"] and abs(float(lines[3]) - a) < 1e-5 and lines[4] == "2"
    atoms = [ln.split() for ln in lines[5:7]]
    assert [z for z, *_ in atoms] == ["5", "7"] and [float(x[3]) for x in atoms] == [0.0, 0.0]


def test_a_slab_without_a_single_layer_group_names_what_to_set(tmp_path):
    """A rectangular slab with mirrors x and y and its 2-fold axis along the normal is Pmm2 (25), whose number names
    several layer groups (manual Appendix A.2): the refusal names the flag and the plan key, never options['...']."""
    _ase()
    from mace.codes.crystal import handoff_in
    from mace.core.calculation import CalculationSpec
    from mace.core.handoff import structure_for_child
    from mace.core.refusal import RefusedError
    from mace.core.structure import Structure
    import mace.methods
    slab = structure_for_child(Structure.from_cell([6, 7], [[0.0, 0.0, 0.0], [0.0, 0.0, 1.2]],
                                                   [[3.0, 0.0, 0.0], [0.0, 4.0, 0.0], None],
                                                   pbc=(True, True, False)), child_code="crystal", parent_code="qe")
    calc = CalculationSpec(method=mace.methods.descriptor("HSE06-D3"), calc_type="SP", code="crystal", settings={})
    with pytest.raises(RefusedError) as err:
        handoff_in.prepare(calc, slab, tmp_path / "x.handoff")
    (r,) = err.value.refusals
    assert r.reason.startswith("the CRYSTAL deck: space group Pmm2 (25) maps to no single layer group (manual "
                               "Appendix A.2): its number names layer groups ")
    assert "mace next: --layer-group N; a workflow's CRYSTAL step: steps.<step>.overrides.layer_group" in r.reason
    assert "options[" not in r.reason


# ================================================================================================================
# R456-E-2: the title; the hand-off folder of an older run
# ================================================================================================================

def test_the_cross_code_deck_is_titled_by_its_material(tmp_path):
    """The suite's QE diamond OPT: line 1 starts with the deck's name (diamond_sp), as a deck from a CIF starts with
    the CIF's name; the hand-off CIF is diamond_sp.cif."""
    _ase()
    pwo = _suite_qe(tmp_path, "2-dense-3d/diamond/OPT-atoms-only", "diamond_dft_qe_opt_HSE06-D3_pdnc04")
    r, (deck,) = _next(tmp_path, pwo)
    assert r.returncode == 0, r.stderr
    assert deck.name == "diamond_sp.d12"
    assert deck.read_text().splitlines()[0] == "diamond_sp_CRYSTAL_SP_symm_HSE06-D3_POB-TZVP-REV2"
    assert sorted(p.name for p in (deck.parent / "diamond_sp.handoff").iterdir()) == \
        ["cif2d12.log", "cif2d12_options.json", "diamond_sp.cif", "handoff.json"]


def test_an_older_hand_off_folder_is_read_and_replaced(tmp_path):
    """The committed smoke run's folder (water_sp.handoff/, with structure.cif) is still read by deck_lineage; a new
    deck written over a folder that holds an old structure.cif leaves only <job>.cif; the notes of the workflow's
    second prepare call (engine, name=job) are those of the call without a name."""
    _ase()
    from mace.codes import next as nx
    from mace.codes.crystal import handoff_in
    run = tmp_path / "run"
    shutil.copytree(SMOKE, run)
    columns, settings = nx.deck_lineage(run / "water_sp.d12")
    stored = json.loads((SMOKE / "water_sp.handoff" / "handoff.json").read_text())
    assert "geometry_source_calc_id" not in columns
    assert settings["parent"]["calc_id"] == stored["geometry_source_calc_id"] == \
        "water_OPT_20261116_045651625_relax"
    assert settings["handoff"] == stored["handoff"]
    pwo = _water(tmp_path)
    (run / "water_sp.d12").unlink()
    r = run_mace("next", "--code", "crystal", "--calc-type", "SP", "--batch", "--output-dir", run, pwo, cwd=tmp_path,
                 env=_env(tmp_path))
    assert r.returncode == 0, r.stderr
    cifs = sorted(p.name for p in (run / "water_sp.handoff").glob("*.cif"))
    assert cifs == ["water_sp.cif"]
    from mace.codes import cli
    from mace.core.selection import PartialSelection
    found = cli.follow_up_values(pwo, "crystal", PartialSelection(code="crystal", calc_type="SP"))
    child = found.handoff["child"]
    a = handoff_in.prepare(child, found.structure, tmp_path / "p1")
    b = handoff_in.prepare(child, found.structure, tmp_path / "p2", name="water_sp")
    assert a.notes == b.notes and a.options == b.options


# ================================================================================================================
# R456-B-11 = R456-E-11: the run among forwarded values
# ================================================================================================================

def _knbo3(tmp_path) -> Path:
    d = tmp_path / "knbo3"
    d.mkdir(exist_ok=True)
    src = REPO_ROOT / "tests" / "data" / "cry_prop"
    for n in ("l0", "l1"):
        (d / ("KNbO3_%s_sp.out" % n)).write_bytes(lzma.decompress((src / ("KNbO3_%s_sp.out.xz" % n)).read_bytes()))
        shutil.copyfile(src / ("KNbO3_%s_sp.d12" % n), d / ("KNbO3_%s_sp.d12" % n))
        (d / ("KNbO3_%s_sp.f9" % n)).write_text("stand-in wavefunction\n")
    return d / "KNbO3_l1_sp.out"


def test_the_run_first_order_hands_the_run_not_the_reference(tmp_path):
    """mace next RUN --calc-type SPOLBP --batch --reference REF hands RUN (KNbO3_l1_sp.out) to mace opt2d3, as the
    run-last order does; the three SPOLBP decks are written beside the run."""
    run = _knbo3(tmp_path)
    ref = run.parent / "KNbO3_l0_sp.out"
    for order in ([run, "--calc-type", "SPOLBP", "--batch", "--reference", ref],
                  ["--calc-type", "SPOLBP", "--batch", "--reference", ref, run]):
        for d3 in run.parent.glob("*.d3"):
            d3.unlink()
        r = run_mace("next", *order, cwd=tmp_path, env=_env(tmp_path))
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        assert "Handing KNbO3_l1_sp.out to mace opt2d3" in r.stdout
        assert sorted(p.name for p in run.parent.glob("*.d3")) == ["KNbO3_l1_spolbp.d3", "KNbO3_l1_spolbp_pol.d3",
                                                                    "KNbO3_l1_spolbp_ref.d3"]
