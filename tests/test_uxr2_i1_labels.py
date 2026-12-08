"""Labels, groups and notes of a few rows (U-441, U-460, U-457's description; INBOX F3-18, cross-notes).

"Metallic (BAND.DAT)" for ``band_dat_metallic``; a LAMMPS run's largest final force in the group Forces (an MD run
is no optimization); "Stress σ" says its sign as a note, checked against what the outputs print (Quantum ESPRESSO's
"total   stress ... P=" block, LAMMPS's press); the alpha-channel gap's description names no code; a Calculation
page links its parent only when the parent is in the database. On the example suite's database.
"""
import json
import lzma
import re
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

from test_uxr2_i1_util import suite, suite_db, cli, st_of, calc_by_type, rows  # noqa: F401

REPO = Path(__file__).resolve().parents[1]
SIGN = "positive = compressive, as the code prints it"


def _route(root, db, cid):
    from mace.gui import properties_routes
    top = Path(root).resolve()
    st = SimpleNamespace(root=top, rel=lambda p: Path(p).resolve().relative_to(top).as_posix(),
                         resolve=lambda p: (top / p).resolve())
    return {r["name"]: r for r in properties_routes.run_view(st, None, hint=st.rel(db), calc_id=cid)["rows"]}


def _run(db, code, calc_type, like="%"):
    got = rows(db, "SELECT calc_id FROM calculations WHERE code = ? AND calc_type = ? AND calc_id LIKE ? "
                   "ORDER BY calc_id", (code, calc_type, like))
    return got[0]["calc_id"] if got else None


def test_band_dat_metallic_has_a_label(suite):
    root, db = suite
    from mace.properties import display
    assert display.describe("band_dat_metallic")["label"] == "Metallic (BAND.DAT)"
    assert display.describe("band_dat_size")["label"] == "BAND.DAT size"
    band = calc_by_type(db, "diamond", "BAND")
    got = _route(root, db, band)
    if "band_dat_metallic" in got:
        assert got["band_dat_metallic"]["label_plain"] == "Metallic (BAND.DAT)"
        text = cli(root, "database", "--action", "properties", "--calc-id", band, "--db-path", db).stdout
        assert "Metallic (BAND.DAT)" in text and "Band dat metallic" not in text, text


def test_the_largest_force_of_an_md_run_is_a_force(suite):
    root, db = suite
    md = _run(db, "lammps", "MD")
    assert md, "the suite holds a LAMMPS MD run"
    got = _route(root, db, md)
    assert got["ff_max_force_ev_per_a"]["group"] == "Forces", got["ff_max_force_ev_per_a"]["group"]
    assert not [r for r in got.values() if r["group"] == "Optimization"], \
        [r["name"] for r in got.values() if r["group"] == "Optimization"]


def test_the_stress_says_its_sign(suite):
    root, db = suite
    qe = _run(db, "qe", "OPT", "diamond%")
    out = rows(db, "SELECT output_file FROM calculations WHERE calc_id = ?", (qe,))[0]["output_file"]
    p = Path(out) if Path(out).is_absolute() else Path(db).parent / out
    text = lzma.open(p, "rt").read() if p.suffix == ".xz" else (p.read_text() if p.is_file() else
                                                                 lzma.open(str(p) + ".xz", "rt").read())
    block = text[text.rindex("total   stress"):].splitlines()
    printed_p = float(re.search(r"P=\s*(-?[\d.]+)", block[0]).group(1))          # kbar, positive = compressed
    diag_kbar = [float(block[k].split()[3 + k - 1]) for k in (1, 2, 3)]
    got = _route(root, db, qe)
    stress = got["qe_final_stress_gpa"]
    assert stress.get("note") == SIGN, stress.get("note")
    stored = stress["value"]
    for k in range(3):
        assert stored[k][k] * 10 == pytest.approx(diag_kbar[k], abs=0.02)          # GPa -> kbar, the same sign
    assert sum(diag_kbar) / 3 == pytest.approx(printed_p, abs=0.02)
    lmp = _run(db, "lammps", "OPT")
    got = _route(root, db, lmp)
    if "ff_stress_gpa" in got:
        assert got["ff_stress_gpa"].get("note") == SIGN
        s = got["ff_stress_gpa"]["value"]
        assert sum(s[k][k] for k in range(3)) / 3 == pytest.approx(got["ff_pressure_gpa"]["value"], rel=1e-6)


def test_no_code_in_the_alpha_gap_description():
    from mace.utils import property_keys
    assert "CRYSTAL" not in property_keys.key("alpha_band_gap").description


def test_a_parent_is_linked_only_when_it_is_in_the_database(suite):
    root, db = suite
    from mace.gui import db_routes
    band = calc_by_type(db, "diamond", "BAND")
    doc = db_routes.calc_doc(st_of(root), db, band)
    assert doc["parent"] and rows(db, "SELECT 1 FROM calculations WHERE calc_id = ?", (doc["parent"]["calc_id"],))
    with sqlite3.connect(str(db)) as conn:
        conn.execute("UPDATE calculations SET prerequisite_calc_id = 'gone_SP_20200101_000000000', "
                     "geometry_source_calc_id = NULL WHERE calc_id = ?", (band,))
    doc = db_routes.calc_doc(st_of(root), db, band)
    assert doc["parent"] is None, doc["parent"]
