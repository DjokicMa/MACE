"""The band gap of a material with no band-structure run (U-085, round 247 item 1; S-49).

Its single point's gap, else its optimization's, is its Key result, marked (SCF mesh): on the Material page, in
``mace database --action calculations --summary`` and, through the same family (``rows.KEY_RESULTS``,
``select.view_cell``), in the export and the filters. A path gap (BAND, then DOSS) still comes first. A molecule keeps
its HOMO–LUMO gap: an ORBITALS run's, else its single point's or optimization's ``band_gap``. Every value is the one
the example suite's outputs print.
"""
import csv
import json
import sqlite3

import pytest

from test_uxr2_i1_util import (suite, suite_db, cli, st_of, calc_by_type, rows, output_of, printed_gap,  # noqa: F401
                               drop_runs)


def _keys(db, mid):
    from mace.properties import rows as R
    with sqlite3.connect(str(db)) as conn:
        return R.key_results(conn, mid)["rows"]


def test_a_key_stands_in_its_first_family():
    from mace.properties import rows as R
    assert R.view_columns()["band_gap"] == ("gap", True)
    fam = {f: (ks, ts) for f, ks, ts, _d in R.KEY_RESULTS}
    assert fam["gap"][1] == ("BAND", "DOSS", "SP", "OPT")
    assert "band_gap" in fam["homo_lumo_gap"][0] and fam["homo_lumo_gap"][1] == ("ORBITALS", "SP", "OPT")


def test_a_crystal_with_a_single_point_only_shows_its_gap(suite):
    root, db = suite
    sp = calc_by_type(db, "KNbO3_l0", "SP")
    want = printed_gap(output_of(db, sp))
    got = [r for r in _keys(db, "KNbO3_l0") if r["family"] == "gap"]
    assert [(r["calc_id"], r["value"], r["label_plain"], r["note"]) for r in got] == \
        [(sp, pytest.approx(want, abs=1e-9), "Band gap", "SCF mesh")], got
    text = cli(root, "database", "--action", "calculations", "--material-id", "KNbO3_l0", "--summary",
               "--db-path", db).stdout
    line = next(x for x in text.splitlines() if x.lstrip().startswith("Band gap"))
    assert f"{want:g} eV (SCF mesh)" in line and sp in line, text
    from mace.gui import db_routes
    doc = db_routes.material_doc(st_of(root), db, "KNbO3_l0")         # the Material page's Key results
    got = [r for r in doc["key_results"]["rows"] if r["family"] == "gap"]
    assert got and got[0]["note"] == "SCF mesh" and got[0]["calc_id"] == sp, got


def test_a_band_run_still_gives_the_gap(suite):
    root, db = suite
    band = calc_by_type(db, "diamond", "BAND")
    got = [r for r in _keys(db, "diamond") if r["family"] == "gap" and r["primary"]]
    assert [(r["calc_id"], r["key"], r["note"]) for r in got] == [(band, "band_fundamental_gap_ev", None)], got


def test_the_single_point_before_the_optimization(suite):
    """polyacetylene without its BAND and DOSS runs: the gap is the SP's (the export and the filter too), not the
    OPT's the stored key's own walk still gives."""
    root, db = suite
    drop_runs(db, "polyacetylene", ("BAND", "DOSS"))
    sp, opt = calc_by_type(db, "polyacetylene", "SP"), calc_by_type(db, "polyacetylene", "OPT")
    sp_gap, opt_gap = printed_gap(output_of(db, sp)), printed_gap(output_of(db, opt))
    assert sp_gap != opt_gap, (sp_gap, opt_gap)
    got = [r for r in _keys(db, "polyacetylene") if r["family"] == "gap" and r["primary"]]
    assert [(r["calc_id"], r["value"], r["note"]) for r in got] == [(sp, pytest.approx(sp_gap), "SCF mesh")], got
    from mace.properties import select
    with sqlite3.connect(str(db)) as conn:
        view = {r["material_id"]: r for r in select.rows_for(conn, ["band_gap"], ["polyacetylene"])}
        key = select.material_values(conn, ["band_gap"], ["polyacetylene"])["polyacetylene"]["band_gap"]
    assert view["polyacetylene"]["calc_id"] == sp and view["polyacetylene"]["property_value"] == pytest.approx(sp_gap)
    assert key["calc_id"] == opt and key["value"] == pytest.approx(opt_gap)      # the stored key's own rule
    out = root / "gap.csv"
    cli(root, "database", "--action", "export", "--format", "csv", "--include-property", "band_gap", "--output", out,
        "--db-path", db)
    cells = {r["material_id"]: r["band_gap"] for r in csv.DictReader(open(out, encoding="utf-8"))}
    assert float(cells["polyacetylene"]) == pytest.approx(sp_gap), cells
    lo, hi = sorted((sp_gap, opt_gap))
    cli(root, "database", "--action", "export", "--format", "csv", "--include-property", "band_gap", "--filter",
        f"band_gap < {(lo + hi) / 2}", "--output", out, "--db-path", db)
    kept = {r["material_id"] for r in csv.DictReader(open(out, encoding="utf-8"))}
    assert ("polyacetylene" in kept) == (sp_gap < opt_gap), kept


def test_a_molecule_keeps_its_homo_lumo_gap(suite):
    root, db = suite
    orb = calc_by_type(db, "EC", "ORBITALS")
    got = [r for r in _keys(db, "EC") if r["family"] == "homo_lumo_gap" and r["primary"]]
    assert [(r["calc_id"], r["key"]) for r in got] == [(orb, "orbitals_gap_ev")], got
    assert not [r for r in _keys(db, "EC") if r["family"] == "gap"]
    sp = calc_by_type(db, "EC_disp", "SP")
    got = [r for r in _keys(db, "EC_disp") if r["family"] == "homo_lumo_gap"]
    assert [(r["calc_id"], r["value"], r["label_plain"], r["note"]) for r in got] == \
        [(sp, pytest.approx(printed_gap(output_of(db, sp))), "HOMO–LUMO gap", None)], got
    doc = json.loads(cli(root, "database", "--action", "calculations", "--material-id", "EC_disp", "--summary",
                         "--json", "--db-path", db).stdout)
    assert [(r["family"], r["label_plain"]) for r in doc["rows"] if "gap" in r["family"]] == \
        [("homo_lumo_gap", "HOMO–LUMO gap")], doc["rows"]
