"""A Quantum ESPRESSO gap below 0.1 meV is stored as 0, with a note; no density for a cell with vacuum (U-391, EXT2-10).

The suite's graphene SP stored "Band gap 3.29e-08 eV", a numerical zero (the Dirac point, smeared occupations). It is
stored as 0 and band_gap_note says "below 0.1 meV: stored as 0"; a real gap is unchanged and has no note. The density
of a 2D, 1D or 0D run (by the run's periodicity) is not stored; a 3D run keeps it. Independent source: the XML's
eigenvalues and occupations, read here.
"""
import lzma
import re
import shutil
import sqlite3

import pytest

from test_value_parity_routes import REPO_ROOT, cli

SUITE = REPO_ROOT / "examples" / "suite" / "qe"
NOTE = "below 0.1 meV: stored as 0"
RUNS = ("3-slab-2d/graphene/SP", "3-slab-2d/hBN/SP", "4-polymer-1d/polyacetylene/SP", "5-molecule-0d/EC/SP",
        "2-dense-3d/NiO/SP", "2-dense-3d/diamond/SP")
HARTREE_EV = 27.211386245988


@pytest.fixture(scope="module")
def stored(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("qe")
    for rel in RUNS:
        dst = tmp / "s" / rel
        dst.mkdir(parents=True)
        for p in sorted((SUITE / rel).iterdir()):
            if p.name.endswith(".xz"):
                (dst / p.name[:-3]).write_bytes(lzma.decompress(p.read_bytes()))
            elif p.is_file():
                shutil.copyfile(p, dst / p.name)
    cli(tmp, "analyze", "--extract-properties", tmp / "s", "--db-path", tmp / "m.db")
    with sqlite3.connect(str(tmp / "m.db")) as conn:
        rows = conn.execute("SELECT c.output_file, p.property_name, p.property_value, p.property_value_text "
                            "FROM properties p JOIN calculations c ON c.calc_id = p.calc_id").fetchall()
    got = {}
    for f, n, v, t in rows:
        rel = next(r for r in RUNS if ("/" + r + "/") in f.replace("\\", "/"))
        got.setdefault(rel, {})[n] = v if v is not None else t
    return tmp, got


def _xml_gap_ev(folder):
    """The gap from the XML's highest occupied (> 0.5) and lowest empty level, read here."""
    xml = next(folder.glob("*.xml")).read_text()
    occ, emp = [], []
    for e, o in re.findall(r"<eigenvalues[^>]*>([^<]*)</eigenvalues>\s*<occupations[^>]*>([^<]*)</occupations>", xml):
        for x, w in zip(map(float, e.split()), map(float, o.split())):
            (occ if w > 0.5 else emp).append(x)
    return (min(emp) - max(occ)) * HARTREE_EV


def test_a_numerical_zero_gap_is_stored_as_zero(stored):
    tmp, got = stored
    g = got["3-slab-2d/graphene/SP"]
    assert 0 < _xml_gap_ev(tmp / "s" / "3-slab-2d/graphene/SP") < 1e-4
    assert (g["band_gap"], g["band_gap_note"]) == (0.0, NOTE)


def test_a_real_gap_is_unchanged(stored):
    tmp, got = stored
    h = got["3-slab-2d/hBN/SP"]
    assert h["band_gap"] == pytest.approx(_xml_gap_ev(tmp / "s" / "3-slab-2d/hBN/SP"), rel=1e-9)
    assert not any(k.endswith("band_gap_note") for k in h)


def test_no_density_for_a_cell_with_vacuum(stored):
    _, got = stored
    for rel in ("3-slab-2d/hBN/SP", "4-polymer-1d/polyacetylene/SP", "5-molecule-0d/EC/SP"):
        assert "density" not in got[rel] and "initial_density" not in got[rel], rel
    assert got["2-dense-3d/NiO/SP"]["density"] == pytest.approx(6.841909702726823, rel=1e-12)


def test_the_note_keys_are_registered():
    from mace.properties import display
    from mace.utils import property_keys
    for name in ("band_gap_note", "alpha_band_gap_note", "beta_band_gap_note"):
        k = property_keys.key(name)
        assert (k.unit, k.type) == ("category", "text"), name
        assert display.describe(name)["label"] != name


def _histories(path):
    from mace.codes.qe import extract
    return {name: rows for name, rows, _ in extract.histories(path, ("opt_history", "scf"))}


def _printed(path):
    text = path.read_text()
    return (len(re.findall(r"^!{1,2}\s*total energy\s*=", text, re.M)),
            len(re.findall(r"^\s*iteration #\s*\d+", text, re.M)))


@pytest.mark.parametrize("rel", ["2-dense-3d/diamond/SP", "5-molecule-0d/EC/SP"])
def test_a_hybrid_single_point_has_no_relaxation_history(stored, rel):
    tmp, _ = stored
    pwo = next((tmp / "s" / rel).glob("*.pwo"))
    bangs, iters = _printed(pwo)
    assert bangs > 1                                        # one "!"/"!!" line per outer EXX iteration
    h = _histories(pwo)
    assert "qe_opt_history" not in h
    assert len(h["qe_scf_history"]) == iters                # every iteration of every outer loop, as before


@pytest.mark.parametrize("pwo", [SUITE / "2-dense-3d/diamond/OPT-atoms-only/diamond_dft_qe_opt_HSE06-D3_pdnc04.pwo.xz",
                                 REPO_ROOT / "tests/data/qe/F04_diamond_relax/F04_diamond_relax.pwo",
                                 REPO_ROOT / "tests/data/qe/F05_diamond_vcrelax/F05_diamond_vcrelax.pwo"],
                         ids=["suite_diamond_relax", "F04_relax", "F05_vcrelax"])
def test_a_relaxation_keeps_its_history(tmp_path, pwo):
    if pwo.name.endswith(".xz"):
        p = tmp_path / pwo.name[:-3]
        p.write_bytes(lzma.decompress(pwo.read_bytes()))
        pwo = p
    bangs, iters = _printed(pwo)
    h = _histories(pwo)
    assert len(h["qe_opt_history"]) == bangs > 1 and len(h["qe_scf_history"]) == iters
