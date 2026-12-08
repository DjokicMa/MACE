"""The difference density: CHARGE's Density 2, the SCF density minus the superposition of atomic densities.

CRYSTAL23 manual, PATO (p. 348): ``IBN NPR`` (0 0: the crystal's basis set, no print) before the
property block; a second deck, because one deck's ``ECH3 / PATO / ECH3`` leaves one DENS_CUBE.DAT,
byte-identical to the PATO run's (measured on HPCC; tests/data/cry_prop/MANIFEST.json holds the two
runs CRYSTAL23 made of the decks below, diamond, ECH3 with 100 points, the cubes thinned by 4).
The question is asked at a terminal or with --density-question, so piped 1.1.6 answers keep their order.
"""
import lzma
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import REPO_ROOT

MACE_CLI = REPO_ROOT / "mace_cli"
SUITE = REPO_ROOT / "examples" / "suite"
DATA = REPO_ROOT / "tests" / "data" / "cry_prop"


def _diamond(tmp_path):
    src = SUITE / "2-dense-3d" / "diamond" / "SP"
    out = tmp_path / "diamond_sp.out"
    out.write_bytes(lzma.decompress((src / "diamond_sp.out.xz").read_bytes()))
    shutil.copyfile(src / "diamond_sp.d12", tmp_path / "diamond_sp.d12")
    (tmp_path / "diamond_sp.f9").write_bytes(b"x")
    return out


def _opt2d3(cwd, calc, stdin, *extra):
    return subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "opt2d3", "-i", "diamond_sp.out", "-t", calc,
                           *extra], cwd=cwd, input=stdin, capture_output=True, text=True, timeout=170)


# ------------------------------------------------------------------ 10. the decks
def test_piped_answers_without_the_switch_write_todays_deck(tmp_path):
    _diamond(tmp_path)
    r = _opt2d3(tmp_path, "CHARGE", "1\n100\n1\n3\n")              # 1.1.6's ECH3 answers, unchanged
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert "Select density" not in r.stdout
    deck = (tmp_path / "diamond_charge.d3").read_text()
    # the deck CRYSTAL23 ran for the SCF density (tests/data/cry_prop/diamond_charge.d3)
    assert deck.rstrip("\n") == (DATA / "diamond_charge.d3").read_text().rstrip("\n")
    assert not (tmp_path / "diamond_charge_pato.d3").exists()


def test_density_total_is_todays_deck_and_difference_adds_the_pato_deck(tmp_path):
    _diamond(tmp_path)
    r = _opt2d3(tmp_path, "CHARGE", "1\n1\n100\n1\n3\n", "--density-question")
    assert r.returncode == 0 and "Select density (1-2) [1]:" in r.stdout
    total = (tmp_path / "diamond_charge.d3").read_text()
    assert not (tmp_path / "diamond_charge_pato.d3").exists()
    (tmp_path / "diamond_charge.d3").unlink()
    r = _opt2d3(tmp_path, "CHARGE", "1\n2\n100\n1\n3\n", "--density-question")
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert (tmp_path / "diamond_charge.d3").read_text() == total
    pato = (tmp_path / "diamond_charge_pato.d3").read_text()
    # the deck CRYSTAL23 ran for the superposition (tests/data/cry_prop/diamond_charge_pato.d3): PATO, IBN 0 NPR 0
    # (manual p. 348), then the same ECH3 block
    assert pato.rstrip("\n") == (DATA / "diamond_charge_pato.d3").read_text().rstrip("\n")
    assert pato == "PATO\n0 0\n" + total
    assert (tmp_path / "diamond_charge_pato.f9").exists()


def test_the_settings_file_key_writes_the_pato_deck(tmp_path):
    import json
    _diamond(tmp_path)
    (tmp_path / "c.json").write_text(json.dumps({"version": "1.0", "type": "d3_configuration",
                                                 "calculation_type": "CHARGE", "configuration": {
                                                     "calculation_type": "CHARGE", "type": "ECH3", "n_points": 100,
                                                     "scale": 3, "use_range": False, "density": "pato"}}))
    r = _opt2d3(tmp_path, "CHARGE", "", "--config-file", "c.json")
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert (tmp_path / "diamond_charge_pato.d3").read_text() == "PATO\n0 0\n" + (tmp_path / "diamond_charge.d3").read_text()


# ------------------------------------------------------------------ 11. the pair and its difference
def _cubes(tmp_path):
    for n in ("diamond_charge", "diamond_charge_pato"):
        (tmp_path / f"{n}_DENS.CUBE").write_bytes(lzma.decompress((DATA / f"{n}_DENS.CUBE.xz").read_bytes()))
    return tmp_path / "diamond_charge_DENS.CUBE", tmp_path / "diamond_charge_pato_DENS.CUBE"


def test_the_pair_is_found_from_either_cube(tmp_path):
    from mace.gui.related import pato_pair
    scf, pato = _cubes(tmp_path)
    assert pato_pair(scf) == (scf, pato) and pato_pair(pato) == (scf, pato)
    pato.unlink()
    assert pato_pair(scf) is None


def _values(path):
    """The cube's values in file order, read here (header: 2 comment lines, atoms + origin, 3 axis lines)."""
    import numpy as np
    lines = path.read_text().split("\n")
    nat = abs(int(lines[2].split()[0]))
    n = [int(lines[3 + k].split()[0]) for k in range(3)]
    return np.array(" ".join(lines[6 + nat:]).split(), float).reshape(n), n


def test_the_difference_and_the_electrons_it_moves(tmp_path):
    import numpy as np
    from mace.properties.defs.charge_potential import difference_density
    from mace.properties import volumetric as V
    scf, pato = _cubes(tmp_path)
    a, n = _values(scf)
    b, _ = _values(pato)
    d = a - b                                             # numpy's a - b on the aligned grids
    g = V.load(scf)
    got = difference_density(scf, pato)
    assert got["deformation_density_min"] == pytest.approx(d.min(), abs=1e-12)
    assert got["deformation_density_max"] == pytest.approx(d.max(), abs=1e-12)
    assert got["deformation_electrons_moved"] == pytest.approx(0.5 * np.abs(d).sum() * g.dv, rel=1e-12)
    # both densities hold diamond's 12 electrons: the integral of the difference is zero within the grid's own
    # integration error, |integral of the SCF density - 12| on this grid (thinned by 4: about 0.1 e)
    grid_error = abs(a.sum() * g.dv - 12)
    assert abs(got["deformation_density_integral"]) <= grid_error


def test_the_runs_are_the_scf_density_and_the_superposition():
    assert "DENSITY MATRIX AS SUPERPOSITION OF ATOMIC DENSITIES" in (DATA / "diamond_charge_pato.out").read_text(
        errors="replace")
    assert "SUPERPOSITION" not in (DATA / "diamond_charge.out").read_text(errors="replace")


# ------------------------------------------------------------------ 12. CHARGE+POTENTIAL and a 2c parent
def test_charge_plus_potential_asks_density_in_its_charge_block(tmp_path):
    _diamond(tmp_path)
    r = _opt2d3(tmp_path, "CHARGE+POTENTIAL", "1\n2\n100\n1\n3\n1\n100\n5\n1\n3\n", "--density-question")
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    out = r.stdout
    assert out.index("Select density (1-2) [1]:") < out.index("Electrostatic Potential Settings")
    both = (tmp_path / "diamond_charge+potential.d3").read_text()
    pato = (tmp_path / "diamond_charge_pato.d3").read_text()
    charge_block = both[:both.index("POT3")]
    assert pato == "PATO\n0 0\n" + charge_block + "END"


def test_a_two_component_parent_is_refused_the_difference(tmp_path, capsys, monkeypatch):
    from mace.codes.crystal.d3 import CRYSTALOptToD3 as d3gen
    monkeypatch.setattr(d3gen.D3Generator, "_copy_wavefunction", lambda self: True)
    out = tmp_path / "Au_sp.out"
    out.write_text(" Au_sp\n CRYSTAL CALCULATION\n N. OF ATOMS PER CELL        1\n NUMBER OF AO               36\n"
                   " POSSIBLY CONDUCTING STATE - EFERMI(AU) -7.0721845E-02 (RES. CHARGE  3.51E-11;IT. 10)\n"
                   " - NUMBER OF FULLY OCCUPIED/TOTAL SPINORS -    12 /     70\n"
                   " TOTAL X-COMP MAGNETIZATION    0.00000001\n")
    gen = d3gen.D3Generator(str(out), "CHARGE", output_dir=str(tmp_path / "d3"))
    got = gen.generate_d3({"calculation_type": "CHARGE", "type": "ECH3", "n_points": 100, "scale": 3,
                           "use_range": False, "density": "pato"})
    assert got is None
    err = capsys.readouterr().err
    assert "PATO is not among" in err and "p. 183" in err
    assert not list((tmp_path / "d3").glob("*.d3")) if (tmp_path / "d3").exists() else True


# ------------------------------------------------------------------ D-8: the pair where differences are shown
def _runs(tmp_path):
    """The two CRYSTAL23 runs of tests/data/cry_prop with their cubes: (SCF density's .out, PATO's .out)."""
    _cubes(tmp_path)
    for n in ("diamond_charge", "diamond_charge_pato"):
        for ext in (".out", ".d3"):
            shutil.copyfile(DATA / f"{n}{ext}", tmp_path / f"{n}{ext}")
    return tmp_path / "diamond_charge.out", tmp_path / "diamond_charge_pato.out"


PAIR_KEYS = {"deformation_density_min", "deformation_density_max", "deformation_electrons_moved",
             "deformation_density_integral"}


def test_the_pato_run_says_what_its_density_is_and_holds_the_pairs_difference(tmp_path):
    """Both runs are CHARGE+POTENTIAL runs (an ECH3 grid; PATO only replaces the density matrix, manual p. 348).
    The PATO run's rows say so and hold the pair's difference, the numbers of difference_density (one code path
    with the Volume document and mace plotting); the SCF density's run holds neither."""
    from mace.codes.crystal.properties.extractor import CrystalPropertyExtractor
    from mace.properties.defs.charge_potential import difference_density
    scf, pato = _runs(tmp_path)
    ex = CrystalPropertyExtractor(db_path=str(tmp_path / "materials.db"))
    a, b = ex.extract_all_properties(scf), ex.extract_all_properties(pato)
    assert a["calculation_type"] == b["calculation_type"] == "CHARGE+POTENTIAL"
    assert b["chargepot_density_matrix"] == "atomic_superposition"
    assert b["charge_potential"]["density_matrix"] == "atomic_superposition"
    assert "chargepot_density_matrix" not in a and "density_matrix" not in a["charge_potential"]
    want = difference_density(tmp_path / "diamond_charge_DENS.CUBE", tmp_path / "diamond_charge_pato_DENS.CUBE")
    assert set(want) == PAIR_KEYS
    assert {k: b[k] for k in PAIR_KEYS} == want
    assert not PAIR_KEYS & set(a)
    assert a["extraction_provenance"]["derived"]["difference_density"] == {
        "version": "1", "status": "skipped", "reason": "the run has no chargepot_density_matrix"}
    assert b["extraction_provenance"]["derived"]["difference_density"]["inputs"] == [
        "diamond_charge_pato.out", "diamond_charge_pato_DENS.CUBE", "diamond_charge_DENS.CUBE"]


def test_a_pato_run_without_the_scf_cube_stores_no_difference(tmp_path):
    from mace.codes.crystal.properties.extractor import CrystalPropertyExtractor
    _, pato = _runs(tmp_path)
    (tmp_path / "diamond_charge_DENS.CUBE").unlink()
    b = CrystalPropertyExtractor(db_path=str(tmp_path / "materials.db")).extract_all_properties(pato)
    assert b["chargepot_density_matrix"] == "atomic_superposition" and not PAIR_KEYS & set(b)
    assert b["extraction_provenance"]["derived"]["difference_density"]["reason"] == "no SCF_DENS file beside the run"


def test_the_stored_rows_reach_the_database_with_their_labels(tmp_path):
    import sqlite3
    from mace.properties import registry
    _runs(tmp_path)
    r = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "analyze", "--extract-properties", ".",
                        "--db-path", "materials.db"], cwd=tmp_path, capture_output=True, text=True, timeout=170)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    with sqlite3.connect(tmp_path / "materials.db") as conn:
        got = {(Path(o).name, k): v for o, k, v in conn.execute(
            "SELECT c.output_file, p.property_name, p.property_value FROM properties p JOIN calculations c "
            "USING (calc_id) WHERE p.property_name LIKE 'deformation%' OR p.property_name = 'chargepot_density_matrix'")}
        mats = {m for (m,) in conn.execute("SELECT material_id FROM calculations")}
    assert {o for o, _ in got} == {"diamond_charge_pato.out"} and mats == {"diamond"}
    assert {k for _, k in got} == PAIR_KEYS | {"chargepot_density_matrix"}
    assert got[("diamond_charge_pato.out", "deformation_electrons_moved")] > 0
    prop = registry.get("difference_density")
    assert [o.label for o in prop.outputs] == ["Δρ min", "Δρ max", "Electrons moved", "∫Δρ dV"]
    assert {o.unit for o in prop.outputs} == {"e/Bohr³", "electrons"}


def test_either_cube_names_the_pair_in_its_metadata(tmp_path):
    """The Volume document's Difference… starts from the pair: volume/load's metadata names the two files."""
    from mace.gui import volume
    scf, pato = _cubes(tmp_path)
    shutil.copyfile(scf, tmp_path / "other_DENS.CUBE")
    want = {"scf": "diamond_charge_DENS.CUBE", "pato": "diamond_charge_pato_DENS.CUBE"}
    assert volume.load_job(path=str(scf))["meta"]["pair"] == {**want, "role": "scf"}
    assert volume.load_job(path=str(pato))["meta"]["pair"] == {**want, "role": "pato"}
    assert "pair" not in volume.load_job(path=str(tmp_path / "other_DENS.CUBE"))["meta"]
    both = volume.combine_job(paths=[str(scf), str(pato)], coefficients=[1, -1])["meta"]
    assert "pair" not in both and both["type"] == "density_difference"


def test_a_pair_is_named_only_while_both_cubes_are_files(tmp_path):
    """Difference… can only take files: with one cube of the pair gone, the other's metadata names no pair (and
    is otherwise what it was), from either side."""
    from mace.gui import volume
    scf, pato = _cubes(tmp_path)
    kept = pato.read_bytes()
    with_pair = volume.load_job(path=str(scf))["meta"]
    assert with_pair.pop("pair")["role"] == "scf"
    pato.unlink()
    assert volume.load_job(path=str(scf))["meta"] == with_pair
    pato.write_bytes(kept)
    assert volume.load_job(path=str(scf))["meta"]["pair"]["pato"] == pato.name
    scf.unlink()
    assert "pair" not in volume.load_job(path=str(pato))["meta"]


def test_mace_plotting_cube_draws_the_pairs_difference_too(tmp_path):
    """--cube draws only the cubes given, never a difference by itself; --diff A B draws A − B (l rows 6, 7)."""
    pytest.importorskip("plotly")           # the cube engine's figures
    pytest.importorskip("kaleido")          # its PNG files
    _cubes(tmp_path)

    def run(*args):
        r = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "plotting", *args, "--format", "png",
                            "--view", "slice", "-o", "figs"], cwd=tmp_path, capture_output=True, text=True, timeout=170)
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        made = sorted(p.name for p in (tmp_path / "figs").iterdir())
        shutil.rmtree(tmp_path / "figs")
        return r.stdout, made

    out, made = run("--cube")
    assert "ifference" not in out and len(made) >= 2 and not [n for n in made if "_minus_" in n], made
    out, made = run("--diff", "diamond_charge_DENS.CUBE", "diamond_charge_pato_DENS.CUBE")
    assert "diamond_charge_DENS.CUBE − diamond_charge_pato_DENS.CUBE: difference" in out, out[-2000:]
    minus = [n for n in made if "_minus_" in n]
    assert minus and all(n.startswith("diamond_charge_DENS_minus_diamond_charge_pato_DENS") for n in minus), made
