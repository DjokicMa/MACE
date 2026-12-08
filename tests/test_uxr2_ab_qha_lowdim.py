"""A slab's or chain's equation-of-state fit and its 298.15 K values are stored under their own names (U-384, EXT-07).

CRYSTAL prints a slab's QHA fit as an area and a modulus per length ("S (Ang^2)", "Bt (GPa x Ang)"; the suite's hBN:
"BIRCH-MURNAGHAN 1947 5.3906 -79.41042191 1899.97 4.22") and a chain's as a length and a modulus per area
("L (Ang)", "B (GPa x Ang^2)"; polyacetylene 2.4593, 8508.49). 1.1.6 stored them as volume_ang3 and
bulk_modulus_gpa. The fit is now stored as area_ang2 / bulk_modulus_gpa_ang (2D) and length_ang /
bulk_modulus_gpa_ang2 (1D); a 3D fit keeps its keys. The 298.15 K values of the printed table are stored for 2D and 1D
under their own keys (a 3D key is never written for them). Independent source: the output's own lines, read here.
"""
import json
import lzma
import os
import re
import sqlite3
import subprocess
import sys

import pytest

from test_value_parity_routes import CLI, REPO_ROOT, cli

SUITE = REPO_ROOT / "examples" / "suite"
HBN = "3-slab-2d/hBN/QHA/hBN_qha"
PA = "4-polymer-1d/polyacetylene/QHA/polyacetylene_qha"
DIA = "2-dense-3d/diamond/QHA/diamond_qha"
NEW_2D = ("qha_area_298k_ang2", "qha_bulk_modulus_298k_gpa_ang", "qha_area_expansion_298k_per_k")
NEW_1D = ("qha_length_298k_ang", "qha_bulk_modulus_298k_gpa_ang2", "qha_length_expansion_298k_per_k")
OLD_3D = ("qha_volume_298k_ang3", "qha_bulk_modulus_298k_gpa", "qha_thermal_expansion_298k_per_k")


def _out(rel):
    return lzma.decompress((SUITE / (rel + ".out.xz")).read_bytes()).decode()


def _printed_fit(text):
    """(size, modulus) of the printed Birch-Murnaghan row, read here."""
    m = re.search(r"^ BIRCH-MURNAGHAN 1947\s+(\S+)\s+\S+\s+(\S+)\s+\S+\s*$", text, re.M)
    return float(m.group(1)), float(m.group(2))


def _printed_298k(text):
    """(size, Bt, alpha) at 298.15 K, linear between the two printed rows around it, read here."""
    head = text.index("THERMAL PROPERTIES FROM HELMHOLTZ FREE ENERGY")
    rows = [[float(x) for x in r.split()[:4]]
            for r in re.findall(r"^\s+(\d+\.\d+\s+\d+\.\d+\s+\d+\.\d+\s+-?\d\.\d+E[-+]\d\d)\s", text[head:], re.M)]
    i = next(k for k in range(1, len(rows)) if rows[k - 1][0] <= 298.15 <= rows[k][0])
    w = (298.15 - rows[i - 1][0]) / (rows[i][0] - rows[i - 1][0])
    return tuple(rows[i - 1][c] + (rows[i][c] - rows[i - 1][c]) * w for c in (1, 2, 3))


def _extract(tmp_path, *rels):
    for rel in rels:
        d = tmp_path / "s" / os.path.dirname(rel)
        d.mkdir(parents=True, exist_ok=True)
        (d / (os.path.basename(rel) + ".out")).write_text(_out(rel))
    cli(tmp_path, "analyze", "--extract-properties", tmp_path / "s", "--db-path", tmp_path / "m.db")
    with sqlite3.connect(str(tmp_path / "m.db")) as conn:
        rows = conn.execute("SELECT c.output_file, p.property_name, p.property_value, p.property_value_text "
                            "FROM properties p JOIN calculations c ON c.calc_id = p.calc_id").fetchall()
    got = {}
    for f, n, v, t in rows:
        got.setdefault(os.path.basename(f), {})[n] = v if v is not None else t
    return got


def test_the_printed_lines():
    assert _printed_fit(_out(HBN)) == (5.3906, 1899.97)
    assert _printed_fit(_out(PA)) == (2.4593, 8508.49)
    assert _printed_298k(_out(HBN)) == pytest.approx((5.4189, 1871.4199375, 0.0), abs=1e-9)


@pytest.fixture(scope="module")
def stored(tmp_path_factory):
    got = _extract(tmp_path_factory.mktemp("qha"), HBN, PA, DIA)
    return got["hBN_qha.out"], got["polyacetylene_qha.out"], got["diamond_qha.out"]


def test_the_stored_fits(stored):
    hbn, pa, dia = stored
    for p, size, mod, printed in ((hbn, "area_ang2", "bulk_modulus_gpa_ang", _printed_fit(_out(HBN))),
                                  (pa, "length_ang", "bulk_modulus_gpa_ang2", _printed_fit(_out(PA)))):
        fits = json.loads(p["eos_fits"])
        assert set(fits) == {"murnaghan", "birch_murnaghan", "poirier_tarantola", "vinet"}
        for f in fits.values():
            assert set(f) == {size, "energy_au", mod, "bulk_modulus_prime"}
        assert (fits["birch_murnaghan"][size], fits["birch_murnaghan"][mod]) == printed
    bm = json.loads(dia["eos_fits"])["birch_murnaghan"]
    assert (bm["volume_ang3"], bm["bulk_modulus_gpa"]) == _printed_fit(_out(DIA))


def test_the_298k_values_of_a_slab_and_a_chain(stored):
    hbn, pa, dia = stored
    for p, rel, new, other in ((hbn, HBN, NEW_2D, NEW_1D), (pa, PA, NEW_1D, NEW_2D)):
        assert [p.get(k) for k in new] == pytest.approx(list(_printed_298k(_out(rel))), rel=1e-12, abs=1e-18)
        assert not any(k in p for k in OLD_3D + other)
    assert all(k in dia for k in OLD_3D) and not any(k in dia for k in NEW_2D + NEW_1D)


@pytest.mark.parametrize("rel", [HBN, PA])
def test_every_eos_view_draws_for_a_slab_and_a_chain(rel):
    from mace.elastic import analysis, views
    data = analysis.analyze(_out(rel))
    size = "area_ang2" if rel == HBN else "length_ang"
    assert all(size in f for f in data["eos"]["fits"].values())
    for view in ("eos", "pv", "bp", "vp"):
        fig = views.eos_figure(data, view)
        assert fig["series"] and all(len(s["y"]) for s in fig["series"])
    vp = views.eos_figure(data, "vp")
    p0 = next(s for s in vp["series"] if s["key"] == "birch_murnaghan")
    k = min(range(len(p0["x"])), key=lambda i: abs(p0["x"][i]))
    assert p0["y"][k] == pytest.approx(1.0, abs=2e-3)          # V/V0 = 1 where P = 0


def test_analyze_elastic_prints_the_slab_fit(tmp_path):
    f = tmp_path / "hBN_qha.out"
    f.write_text(_out(HBN))
    r = subprocess.run([sys.executable, str(CLI), "--no-banner", "analyze", "elastic", str(f)], cwd=tmp_path,
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    assert re.search(r"^Equation of state\s+S0 \(A\^2\)\s+E0 \(Ha\)\s+B0 \(GPa x A\)", r.stdout, re.M)
    assert re.search(r"^  birch_murnaghan\s+5\.3906\s+-79\.41042191\s+1899\.97\s+4\.22$", r.stdout, re.M)
