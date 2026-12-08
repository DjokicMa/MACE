"""X-ray structure factors (XFAC) as opt2d3's ninth calculation type, and the powder pattern drawn from them.

CRYSTAL23 manual, XFAC (pp. 357-358): ``ISS PC`` (ISS > 0: ISS records ``H K L``; ISS < 0: the non-equivalent
reflections with indices below |ISS| are generated; PC 1: the conventional cell's Miller indices, 0: the
primitive cell's); PATO (p. 348) before it for the superposition of atomic densities; XRDSPEC (p. 360,
``NRIF LAMBD B``) for CRYSTAL's own XRD table. The runs in tests/data/cry_prop/ are CRYSTAL23 runs on HPCC
(dev-amd24, 2026-11-18) of such decks from the example suite's SP wavefunctions (MANIFEST.json). Measured
there: the record table's block end "A2END" is refused ("KEYWORD NOT ALLOWED", diamond_xfac_a2end.out, the
line after "H K L INDICES REFER TO THE CONVENTIONAL LATTICE"), and END closes the block; a molecule gives
F(000) alone; on a spin-polarized parent XRDSPEC's intensities are all 0.00.
"""
import itertools
import json
import lzma
import math
import shutil
import sqlite3
import subprocess
import sys

import numpy as np
import pytest

from conftest import REPO_ROOT

MACE_CLI = REPO_ROOT / "mace_cli"
SUITE = REPO_ROOT / "examples" / "suite"
DATA = REPO_ROOT / "tests" / "data" / "cry_prop"
PARENTS = {"diamond": "2-dense-3d/diamond", "hBN": "3-slab-2d/hBN", "polyacetylene": "4-polymer-1d/polyacetylene",
           "EC": "5-molecule-0d/EC"}
CU_KA1 = 1.540598            # Angstrom, Cu K-alpha1 (Hoelzer et al. 1997)
A_DIAMOND = 3.54481          # Angstrom: diamond_sp.out "LATTICE PARAMETERS ... CONVENTIONAL CELL" (3.54481)


def _parent(tmp_path, mat="diamond"):
    src = SUITE / PARENTS[mat] / "SP"
    out = tmp_path / f"{mat}_sp.out"
    out.write_bytes(lzma.decompress((src / f"{mat}_sp.out.xz").read_bytes()))
    shutil.copyfile(src / f"{mat}_sp.d12", tmp_path / f"{mat}_sp.d12")
    (tmp_path / f"{mat}_sp.f9").write_bytes(b"x")
    return out


def _opt2d3(cwd, mat="diamond", *extra, stdin=None):
    args = [sys.executable, str(MACE_CLI), "--no-banner", "opt2d3", "-i", f"{mat}_sp.out", "-t", "XFAC", *extra]
    if stdin is None and "--config-file" not in extra:
        args.append("--non-interactive")
    return subprocess.run(args, cwd=cwd, input=stdin, capture_output=True, text=True, timeout=170)


def _config(path, **conf):
    path.write_text(json.dumps({"version": "1.0", "type": "d3_configuration", "calculation_type": "XFAC",
                                "configuration": {"calculation_type": "XFAC", **conf}}))
    return path.name


@pytest.fixture
def ase_symbols():
    """The pattern's structure names its atoms through ASE (mace.analysis.structure), as every pxrd case does."""
    pytest.importorskip("ase")


def _run(tmp_path, name):
    """A CRYSTAL23 run of tests/data/cry_prop (its .out unpacked)."""
    src = DATA / f"{name}.out"
    out = tmp_path / f"{name}.out"
    if src.exists():
        shutil.copyfile(src, out)
    else:
        out.write_bytes(lzma.decompress((DATA / f"{name}.out.xz").read_bytes()))
    shutil.copyfile(DATA / f"{name}.d3", tmp_path / f"{name}.d3")
    return out


# ------------------------------------------------------------------ 6. the deck
def test_the_default_deck_is_the_one_crystal_ran(tmp_path):
    _parent(tmp_path)
    r = _opt2d3(tmp_path)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    # XFAC / ISS PC / END (closes the block) / END: ISS -4 (indices 0-3) holds every reflection up to 2θ 90° at
    # Cu Kα1: d_min = λ / (2 sin 45°) = 1.0894 Å, |h| <= a / d_min = 3.25 (a 3.54481 Å)
    deck = (tmp_path / "diamond_xfac.d3").read_text()
    assert deck.split("\n") == ["XFAC", "-4 1", "END", "END"]
    assert deck.rstrip("\n") == (DATA / "diamond_xfac.d3").read_text().rstrip("\n")


def test_the_manuals_a2end_is_refused_by_crystal_and_end_closes_the_block():
    a2end = (DATA / "diamond_xfac_a2end.out").read_text()
    lines = a2end.splitlines()
    i = next(k for k, ln in enumerate(lines) if "INDICES REFER TO THE CONVENTIONAL LATTICE" in ln)
    assert "KEYWORD NOT ALLOWED" in "\n".join(lines[i:i + 3]) and "STATIC STRUCTURE FACTORS" not in a2end[a2end.index(
        "INDICES REFER"):]
    assert (DATA / "diamond_xfac_a2end.d3").read_text().split("\n")[2] == "A2END"
    assert "NUMBER OF FACTORS COMPUTED :   20" in (DATA / "diamond_xfac.out").read_text()


@pytest.mark.parametrize("conf, deck", [
    ({"reflections": [[1, 1, 1], [2, 2, 0], [2, 2, 2]]}, ["XFAC", "3 1", "1 1 1", "2 2 0", "2 2 2", "END", "END"]),
    ({"cell": "primitive"}, ["XFAC", "-3 0", "END", "END"]),           # PRIMITIVE CELL a 2.50656: floor(2.30) + 1
    # Mo Kα1 0.709319 Å: d_min 0.5016 Å, floor(3.54481 / 0.5016) + 1 = 8
    ({"wavelength": "MoKa"}, ["XFAC", "-8 1", "END", "END"]),
    ({"density": "pato"}, ["PATO", "0 0", "XFAC", "-4 1", "END", "END"]),
    ({"xrdspec": True, "b_iso": 0.8}, ["XFAC", "-4 1", "END", "XRDSPEC", "4 1.540598 0.8", "END", "END"]),
])
def test_each_setting_changes_its_records_only(tmp_path, conf, deck):
    _parent(tmp_path)
    r = _opt2d3(tmp_path, "diamond", "--config-file", _config(tmp_path / "x.json", **conf), "--non-interactive")
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    name = "diamond_xfac_pato.d3" if conf.get("density") == "pato" else "diamond_xfac.d3"      # F456-188
    assert (tmp_path / name).read_text().split("\n") == deck


def test_the_list_deck_is_the_one_crystal_ran(tmp_path):
    _parent(tmp_path)
    assert _opt2d3(tmp_path, "diamond", stdin="2\n1 1 1, 2 2 0, 2 2 2\n\n\n\n\n\n").returncode == 0
    assert (tmp_path / "diamond_xfac.d3").read_text() == (DATA / "diamond_xfac_list.d3").read_text().rstrip("\n")


def test_a_bad_setting_is_refused_with_its_reason(tmp_path):
    _parent(tmp_path)
    r = _opt2d3(tmp_path, "diamond", "--config-file", _config(tmp_path / "x.json", reflections=[[1, 1]]),
                "--non-interactive")
    assert not (tmp_path / "diamond_xfac.d3").exists()
    assert "XFAC reflections must be auto or a list of [h, k, l]" in r.stdout + r.stderr


# ------------------------------------------------------------------ 7. limits
def test_a_molecule_is_refused_with_the_manuals_page(tmp_path):
    _parent(tmp_path, "EC")
    r = _opt2d3(tmp_path, "EC")
    assert r.returncode != 0 and not (tmp_path / "EC_xfac.d3").exists()
    assert "(CRYSTAL23 manual, XFAC, p. 357)" in r.stdout + r.stderr
    # what CRYSTAL does with one: F(000) alone (tests/data/cry_prop/EC_xfac.out)
    from mace.codes.crystal.properties.xfac import read_xfac
    got = read_xfac(DATA / "EC_xfac.out")
    assert [r_["hkl"] for r_ in got["factors"]] == [[0, 0, 0]]


@pytest.mark.parametrize("mat, a", [("hBN", 2.49486), ("polyacetylene", 2.45932)])
def test_a_slab_and_a_polymer_write_their_deck(tmp_path, mat, a):
    """2D and 1D: the generated set over the periodic axes (their "CONVENTIONAL CELL" A, B; A): |ISS| =
    floor(a / d_min) + 1, d_min = λ / (2 sin 45°) at Cu Kα1. CRYSTAL computes their (h k 0) and (h 0 0) factors
    (tests/data/cry_prop/<mat>_xfac.out, run with ISS -4)."""
    _parent(tmp_path, mat)
    r = _opt2d3(tmp_path, mat)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    iss = math.floor(a / (CU_KA1 / (2 * math.sin(math.radians(45))))) + 1
    assert (tmp_path / f"{mat}_xfac.d3").read_text().split("\n") == ["XFAC", f"-{iss} 1", "END", "END"]


def test_a_two_component_parent_is_refused(tmp_path, monkeypatch, capsys):
    from mace.codes.crystal.d3 import CRYSTALOptToD3 as G
    out = _parent(tmp_path)
    gen = G.D3Generator(str(out), "XFAC", str(tmp_path))
    monkeypatch.setattr(gen, "parent_is_two_component", lambda: True)
    assert gen.generate_d3({"calculation_type": "XFAC"}) is None
    err = capsys.readouterr()
    assert "XFAC is not among the properties CRYSTAL23 supports from a 2c-SCF (manual sec. 6.4, p. 183" \
        in err.out + err.err


# ------------------------------------------------------------------ 8. detection and classification
@pytest.mark.parametrize("name", ["diamond_xfac", "diamond_xfac_list", "diamond_xfac_primitive", "diamond_xfac_pato",
                                  "diamond_xfac_xrdspec", "hBN_xfac", "polyacetylene_xfac"])
def test_decks_and_outputs_classify_as_xfac(tmp_path, name):
    from mace.utils.calc_detection import calc_type_from_filename, d3_calc_type, deck_records
    from mace.completion_checker import categorize_output_file, determine_completed_subtype
    out = _run(tmp_path, name)
    assert d3_calc_type(deck_records((tmp_path / f"{name}.d3").read_text(), is_d3=True)) == "XFAC"
    (tmp_path / f"{name}.d3").unlink()
    assert determine_completed_subtype(out, out.read_text(errors="replace").splitlines(True)) == "XFAC"
    assert categorize_output_file(str(out))[0] == "completexfac"
    assert calc_type_from_filename("x_xfac.out") == "XFAC"


# ------------------------------------------------------------------ 9. the reader
@pytest.mark.parametrize("name, electrons", [
    ("diamond_xfac", 2 * 6), ("hBN_xfac", 5 + 7), ("polyacetylene_xfac", 2 * 6 + 2 * 1), ("EC_xfac", 3 * 6 + 4 + 3 * 8),
    ("diamond_xfac_pato", 2 * 6)])
def test_f000_is_the_cells_electron_count(name, electrons):
    """F(000) = the electrons of the cell: every basis here is all-electron (the outputs' "N. OF ELECTRONS PER
    CELL" agrees), the sum of the atomic numbers."""
    from mace.codes.crystal.properties.xfac import read_xfac
    got = read_xfac(DATA / f"{name}.out")
    assert got["f000"] == pytest.approx(electrons, abs=1e-3)


def test_the_reflections_are_unique_up_to_symmetry():
    """No two generated reflections of diamond are equivalent under m-3m (permutations and signs of h k l)."""
    from mace.codes.crystal.properties.xfac import read_xfac
    rows = read_xfac(DATA / "diamond_xfac.out")["factors"]
    fams = [tuple(sorted(map(abs, r["hkl"]))) for r in rows]
    assert len(fams) == len(set(fams)) == 20
    assert {tuple(r["hkl"]) for r in rows} >= {(1, 1, 1), (2, 2, 0), (2, 2, 2), (3, 1, 1)}


# ------------------------------------------------------------------ 10. the pattern from computed factors
def _bragg(hkl, a=A_DIAMOND, lam=CU_KA1):
    d = a / math.sqrt(sum(x * x for x in hkl))
    return math.degrees(2 * math.asin(lam / (2 * d))), d


def _m3m_multiplicity(hkl):
    """The powder multiplicity of {h k l} in a cubic m-3m crystal: the distinct permutations and sign changes."""
    return len({p for perm in itertools.permutations(hkl) for p in itertools.product(*[(x, -x) for x in perm])})


def test_diamonds_pattern_from_computed_factors(tmp_path, ase_symbols):
    from mace.analysis import pxrd
    from mace.codes.crystal.properties.xfac import structure_and_factors
    _parent(tmp_path)                   # the SCF beside the run: its geometry (the header prints 3 decimals)
    st, fac = structure_and_factors(_run(tmp_path, "diamond_xfac"))
    rng = (5.0, 120.0)
    computed = pxrd.reflections(st, "CuKa1", rng, factors=fac, min_rel=0.0)
    atomic = pxrd.reflections(st, "CuKa1", rng, min_rel=0.0)
    by = {tuple(sorted(map(abs, p["hkl"]))): p for p in computed}
    for hkl in ((1, 1, 1), (0, 2, 2), (1, 1, 3), (2, 2, 2)):
        tt, d = _bragg(hkl)
        p = by[hkl]
        assert p["two_theta"] == pytest.approx(tt, abs=0.01) and p["d"] == pytest.approx(d, abs=1e-4)
        assert p["multiplicity"] == _m3m_multiplicity(hkl)
    # (2 2 2): the atomic form-factor model's sum cancels exactly (diamond's two atoms at ±(1/8 1/8 1/8)); the
    # bonding density gives it a small factor, CRYSTAL's |F(222)| / |F(111)| = 0.2279 / 4.660 (diamond_xfac.out)
    assert (2, 2, 2) not in {tuple(sorted(map(abs, p["hkl"]))) for p in atomic if p["F2"] > 1e-10}
    assert 0 < by[(2, 2, 2)]["F2"] ** 0.5 < 0.05 * by[(1, 1, 1)]["F2"] ** 0.5
    assert by[(1, 1, 1)]["F2"] == pytest.approx(4.660 ** 2, rel=1e-3)


def test_a_reflection_the_run_did_not_compute_is_refused():
    from mace.analysis import pxrd
    from mace.codes.crystal.properties.xfac import structure_and_factors
    st, fac = structure_and_factors(DATA / "diamond_xfac_list.out")       # 111, 220, 222 only
    with pytest.raises(ValueError, match="hold .* of the .* reflections"):
        pxrd.reflections(st, "CuKa1", (5.0, 120.0), factors=fac)


# ------------------------------------------------------------------ 11. mace analyze pxrd, the GUI route
def _pxrd(cwd, *args):
    r = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "analyze", "pxrd", *args, "--json"], cwd=cwd,
                       capture_output=True, text=True, timeout=170)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    return json.loads(r.stdout)


def test_mace_analyze_pxrd_takes_the_computed_factors_of_an_xfac_run(tmp_path, ase_symbols):
    from mace.analysis import pxrd
    from mace.codes.crystal.properties.xfac import structure_and_factors
    out = _run(tmp_path, "diamond_xfac")
    got = _pxrd(tmp_path, out.name)
    st, fac = structure_and_factors(out)
    assert got.get("factors") == "computed"
    assert got["intensity"] == pytest.approx(pxrd.simulate(st, factors=fac)["intensity"], abs=1e-9)
    # --factors atomic: today's pattern of the same structure
    atomic = _pxrd(tmp_path, out.name, "--factors", "atomic")
    assert "factors" not in atomic
    want = json.loads(json.dumps(pxrd.simulate(st)))
    assert atomic["peaks"] == want["peaks"] and atomic["intensity"] == want["intensity"]
    assert atomic["intensity"] != got["intensity"]


def test_the_gui_route_returns_the_clis_arrays(tmp_path, ase_symbols):
    from mace.analysis import pxrd
    from mace.codes.crystal.properties.xfac import structure_and_factors
    from mace.gui.analysis_routes import run_tool
    out = _run(tmp_path, "diamond_xfac")
    st, fac = structure_and_factors(out)
    gui = run_tool("pxrd", st, {"factors": "both", "_factors": fac})
    cli = _pxrd(tmp_path, out.name)
    assert gui["intensity"] == pytest.approx(cli["intensity"], abs=1e-9) and gui["factors"] == "computed"
    assert gui["atomic"]["intensity"] == pytest.approx(pxrd.simulate(st)["intensity"], abs=1e-12)
    assert "atomic" not in run_tool("pxrd", st, {"factors": "computed", "_factors": fac})


# ------------------------------------------------------------------ 12. stored, and CRYSTAL's own table
def _extracted(tmp_path, name):
    run = tmp_path / "runs"
    run.mkdir(exist_ok=True)
    out = _run(run, name)
    db = tmp_path / "materials.db"
    r = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "analyze", "--extract-properties", str(run),
                        "--db-path", str(db)], cwd=tmp_path, capture_output=True, text=True, timeout=170)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return out, db


def test_extraction_stores_the_rows_and_the_factors_and_the_pattern_reads_them_back(tmp_path, ase_symbols):
    from mace.analysis import pxrd
    from mace.codes.crystal.properties.xfac import read_xfac, structure_and_factors
    from mace.database import arrays
    out, db = _extracted(tmp_path, "diamond_xfac")
    with sqlite3.connect(db) as conn:
        rows = {k: (v, t) for k, v, t in conn.execute(
            "SELECT property_name, property_value, property_value_text FROM properties")}
        names = sorted(r[0] for r in conn.execute("SELECT property_name FROM property_arrays WHERE bound = 'xfac'"))
    assert names == ["xfac_factors", "xfac_spin_factors"] and "xfac" in arrays.CLASSES
    assert rows["xfac_num_reflections"][0] == 20 and rows["xfac_f000"][0] == pytest.approx(12.0)
    assert rows["xfac_strongest_hkl"][1] == "1 1 1"
    assert rows["xfac_strongest_two_theta"][0] == pytest.approx(_bragg((1, 1, 1))[0], abs=0.01)
    before = read_xfac(out)
    st, fac = structure_and_factors(out)
    pattern = pxrd.simulate(st, factors=fac)
    out.unlink()
    stored = arrays.stored_xfac(out, str(db))
    assert stored.pop("geometry") == {"cell": st.cell.tolist(), "atoms": before["atoms"]} and stored == before
    st2, fac2 = structure_and_factors(out, db=str(db))
    assert pxrd.simulate(st2, factors=fac2) == pattern


def test_crystals_xrd_table_against_the_cell_and_its_own_factors():
    """XRDSPEC (p. 360) on a closed-shell parent: 2θ and d are Bragg's law on the cell (computed here); INT is
    |F|² times the multiplicity CRYSTAL prints (its own factors' table), which is not the powder multiplicity
    (111: 2, not 8). On the spin-polarized parent every intensity is 0.00 (it draws from the spin density's
    factors): MACE's pattern comes from the stored charge-density factors instead."""
    from mace.codes.crystal.properties.xfac import read_xfac
    closed = read_xfac(text=lzma.decompress((DATA / "diamond_closed_xfac_xrdspec.out.xz").read_bytes()).decode())
    x = closed["xrdspec"]
    assert x["wavelength"] == pytest.approx(1.5406)
    text = lzma.decompress((DATA / "diamond_closed_xfac_xrdspec.out.xz").read_bytes()).decode()
    own = read_xfac(text=text[text.index("TTTTTTTTTTTTTTTTTTTTTTTTTTTTTT XFAC"):])["factors"]   # XRDSPEC's set
    factor = {tuple(r["hkl"]): r for r in own}
    for row in x["rows"]:
        tt, d = _bragg(row["hkl"], lam=1.5406)
        assert row["two_theta"] == pytest.approx(tt, abs=0.01) and row["d"] == pytest.approx(d, abs=1e-3)
        f = factor[tuple(row["hkl"])]
        assert row["int"] == pytest.approx(f["F"] ** 2 * f["multiplicity"], abs=0.006 + 1e-3 * row["int"])
    assert factor[(1, 1, 1)]["multiplicity"] == 2 != _m3m_multiplicity((1, 1, 1))
    spin = read_xfac(text=lzma.decompress((DATA / "diamond_xfac_xrdspec.out.xz").read_bytes()).decode())["xrdspec"]
    assert spin["rows"] and all(r["int"] == 0.0 for r in spin["rows"])


# ------------------------------------------------------------------ run names (XFAC and SPOLBP's three decks)
@pytest.mark.parametrize("name, material", [
    ("diamond_xfac.out", "diamond"), ("diamond_spolbp_ref.out", "diamond"), ("diamond_spolbp_pol.out", "diamond"),
    ("diamond_spolbp.out", "diamond"),
    # a material whose own name ends in "xfac" (no underscore before it) keeps it
    ("Mxfac_opt.out", "Mxfac"),
])
def test_a_run_is_filed_under_its_material(name, material):
    from mace.database.materials import create_material_id_from_file
    assert create_material_id_from_file(name) == material


@pytest.mark.parametrize("deck, ok", [("diamond_xfac", True), ("diamond_spolbp_ref", True), ("diamond_spolbp_pol", True),
                                      ("diamond_spolbp", True), ("diamond_xfacs", False), ("diamond_spolbp_x", False)])
def test_mace_run_hands_the_scf_wavefunction_to_the_deck(deck, ok):
    """mace run X_sp.d12 X_xfac.d3 (and the SPOLBP decks): the deck is the SCF's follow-up, so it takes its .f9."""
    from mace.submission import local_run
    assert local_run.parent_matches("diamond_sp", deck) is ok


# ------------------------------------------------------------------ the routes: GUI Setup, MCP, a workflow plan
XFAC_ROWS = ("xfac_reflections", "xfac_list", "xfac_wavelength", "xfac_cell", "xfac_b", "xfac_density", "xfac_xrdspec")


def _gui_setup(tmp_path, out, answers=None, tag=""):
    import pickle
    from mace.gui import setup as S
    cache = {}
    return S.run_setup(S.Request({"answers": answers or {}, "patches": {}, "preview": True}), "opt2d3", "XFAC",
                       tmp_path / f"w_{tag}", out, out.name, ("t", "XFAC", tag),
                       lambda k: cache.get(pickle.dumps(k)), lambda k, v, n: cache.__setitem__(pickle.dumps(k), v))


def _cli_deck(tmp_path, *extra, tag="cli"):
    d = tmp_path / tag
    d.mkdir()
    _parent(d)
    r = _opt2d3(d, "diamond", *extra)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    return (d / "diamond_xfac.d3").read_text()


def test_gui_setup_writes_the_cli_deck_and_each_row_answers_its_question(tmp_path):
    from mace.codes.crystal.d3.d3_interactive import XRDSPEC_NOTE
    src = tmp_path / "src"
    src.mkdir()
    out = _parent(src)
    r = _gui_setup(tmp_path, out)
    assert r["deck_name"] == "diamond_xfac.d3" and r["deck"] == _cli_deck(tmp_path)
    rows = {f["id"]: f for f in r["form"]}
    assert set(XFAC_ROWS) - {"xfac_list"} <= set(rows) and not any(f["changed"] for f in r["form"])
    assert all(rows[i]["section"] == "XFAC" for i in rows if i in XFAC_ROWS)
    assert XRDSPEC_NOTE in rows["xfac_xrdspec"]["hint"]           # said where the choice is offered
    r2 = _gui_setup(tmp_path, out, {"xfac_wavelength": "MoKa", "xfac_xrdspec": "Yes"}, "mo")
    cfg = tmp_path / _config(tmp_path / "mo.json", wavelength="MoKa", xrdspec=True)
    assert r2["deck"] == _cli_deck(tmp_path, "--config-file", str(cfg), "--non-interactive", tag="mo")
    assert r2["deck"].split("\n")[:2] == ["XFAC", "-8 1"] and "XRDSPEC" in r2["deck"]
    assert {f["id"] for f in r2["form"] if f["changed"]} == {"xfac_wavelength", "xfac_xrdspec"}


def test_mcp_setup_d3_returns_the_cli_deck(tmp_path):
    from test_mcp_server import Client
    root = tmp_path / "root"
    root.mkdir()
    _parent(root)
    c = Client(root, "--transport", "builtin")
    c.initialize()
    try:
        cfg = json.loads((REPO_ROOT / "mace/codes/crystal/d3/example_configs/xfac_default.json").read_text())
        got = c.call("setup_d3_preview", {"output_file": "diamond_sp.out", "calc_type": "XFAC", "config": cfg})
        assert not got["isError"], got["content"][0]["text"]
        doc = got["structuredContent"]
        assert doc["calc_type"] == "XFAC" and doc["decks"][0]["name"] == "diamond_xfac.d3"
        assert doc["decks"][0]["text"] == _cli_deck(tmp_path)
    finally:
        assert c.close() == 0


def test_a_workflow_plan_takes_xfac_and_the_engine_writes_the_cli_deck(tmp_path):
    from mace.codes.crystal.d3 import d3_config
    from mace.workflow.spec import validate_spec
    decks = tmp_path / "decks"
    decks.mkdir()
    shutil.copyfile(SUITE / PARENTS["diamond"] / "SP" / "diamond_sp.d12", decks / "diamond.d12")
    raw = {"version": 1, "inputs": {"type": "d12", "files": ["decks/diamond.d12"]}, "sequence": ["SP", "XFAC"]}
    assert validate_spec(raw, tmp_path)["sequence"] == ["SP", "XFAC"]
    (tmp_path / "spec.json").write_text(json.dumps(raw))
    r = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "workflow", "--spec", "spec.json", "--write-plan",
                        "--json"], cwd=tmp_path, capture_output=True, text=True, timeout=170)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    plan = json.loads(sorted(tmp_path.rglob("workflow_plan*.json"))[-1].read_text())
    step = plan["step_configurations"]["XFAC_2"]
    assert step["d3_config"] == d3_config.get_default_d3_config("XFAC")
    cfg = tmp_path / "engine.json"
    cfg.write_text(json.dumps({"version": "1.0", "type": "d3_configuration", "calculation_type": "XFAC",
                               "configuration": step["d3_config"]}))
    d = tmp_path / "eng"
    d.mkdir()
    _parent(d)
    r = _opt2d3(d, "diamond", "--config-file", str(cfg), "--non-interactive")
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert (d / "diamond_xfac.d3").read_text() == _cli_deck(tmp_path, tag="cli2")


# ------------------------------------------------------------------ the docs say what the code does
def test_the_docs_name_each_setting_its_default_and_the_deck():
    from mace.codes.crystal.d3.d3_config import XFAC_DEFAULTS
    from mace.codes.crystal.d3.d3_interactive import XRDSPEC_NOTE
    cli = (REPO_ROOT / "docs" / "cli.md").read_text()
    sec = cli[cli.index("#### X-ray structure factors (XFAC)"):cli.index("#### The 2D potential map (POTM)")]
    for key in XFAC_DEFAULTS:
        if key != "calculation_type":
            assert f"(`{key}`)" in sec, key
    assert "```\nXFAC\n-4 1\nEND\nEND\n```" in sec          # the deck of test 1
    assert XRDSPEC_NOTE in sec and "KEYWORD NOT ALLOWED" in sec and "p. 357" in sec
    pot = cli[cli.index("#### The 2D potential map (POTM)"):]
    assert "ITOL 5" in pot and "p. 353" in pot
    gui = " ".join((REPO_ROOT / "docs" / "gui.md").read_text().split())
    assert "9 XFAC" in gui and XRDSPEC_NOTE.replace("its ", "") in gui
    assert "(1 1 1) counts 8 times" in " ".join((REPO_ROOT / "docs" / "analysis.md").read_text().split())
