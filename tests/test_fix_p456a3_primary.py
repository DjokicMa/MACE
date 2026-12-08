"""A material's primary method among methods of one level (F456-09, DBV-SPEC §4.2 step 2): the method record's rung
(``method_json.rung``: hybrid before meta-GGA, GGA, LDA; a record without one lowest), then the number of finished
runs of the method, then the newest finished OPT, then the newest run. The user's own choice of the primary method
arrives with DBV-1a (1.2.0); this is the default order.

Independent sources (V2):
- the method records as the registry gives them (``mace.methods.descriptor(name).to_dict()``, the stored form of
  ``method_json``): PBE0, HSE06 and B3LYP are rung "hybrid", PBE is "GGA";
- the example suite built into a materials.db through mace_cli (``test_bld_screen.suite_db``): diamond's CRYSTAL
  B3LYP-D3BJ runs (``examples/suite/crystal/2-dense-3d/diamond``) and its Quantum ESPRESSO HSE06-D3BJ SP and
  atoms-only OPT (``examples/suite/qe/2-dense-3d/diamond``), counted here from the database's own rows;
- hand cases staged through ``MaterialDatabase`` (the calls a completion makes), read through
  ``mace database --action calculations --summary`` (mace_cli) and the Database explorer's routes.
"""
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from test_bld_screen import suite_db  # noqa: F401  (the module fixture of the example suite)
import test_screen_rows as T

REPO_ROOT = Path(__file__).resolve().parents[1]
CLI = REPO_ROOT / "mace_cli"
MID = "handmat"


def cli(root, *args):
    e = {k: v for k, v in os.environ.items()
         if k not in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME", "PYTHONPATH", "MACE_DOS_TEMPERATURE_K")}
    e.update(MACE_SITE_CONFIG=str(Path(root) / "site.toml"), MACE_FOLDER_SETTINGS="none", MPLBACKEND="Agg")
    p = subprocess.run([sys.executable, str(CLI), "--no-banner", *map(str, args)], cwd=str(root), env=e,
                       capture_output=True, text=True, timeout=900)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    return p.stdout


def _mdb(db):
    from mace.database.materials import MaterialDatabase
    return MaterialDatabase(str(db), ase_db_path=str(Path(db).parent / "structures.db"))


def record(name, rung=True):
    """``name``'s method record as stored (``method_json``); ``rung=False``: the same record without its rung."""
    from mace import methods
    d = methods.descriptor(name).to_dict()
    if not rung:
        d.pop("rung", None)
    return d


def stage(db, runs):
    """Material ``MID`` with ``runs`` [(calc type, method name, end time, rung kept)], each finished, with its
    method record and a total energy stored (so Key results show it); returns the calc ids in order."""
    mdb = _mdb(db)
    mdb.create_material(MID, "C2", 227, dimensionality="CRYSTAL", source_type="test")
    ids = []
    for i, (calc_type, name, when, rung) in enumerate(runs):
        cid = mdb.create_calculation(MID, calc_type)
        mdb.update_calculation_status(cid, "completed")
        mdb.store_material_property(MID, "total_energy_ev", -2073.0 - i, "Energy", calc_id=cid, property_unit="eV")
        with sqlite3.connect(str(db)) as conn:
            conn.execute("UPDATE calculations SET code = 'crystal', method_json = ?, completed_at = ? WHERE "
                         "calc_id = ?", (json.dumps(record(name, rung)), when, cid))
        ids.append(cid)
    return ids


def primary(db):
    from mace.properties import rows as R
    with sqlite3.connect(str(db)) as conn:
        return R.primary_method(R.calculations(conn, MID)), R.key_results(conn, MID)


def test_the_records_hold_the_rungs_this_file_reads():
    assert {n: record(n).get("rung") for n in ("PBE0", "HSE06", "B3LYP", "PBE")} == {
        "PBE0": "hybrid", "HSE06": "hybrid", "B3LYP": "hybrid", "PBE": "GGA"}


def test_more_finished_runs_win_over_a_later_opt_of_the_same_rung(tmp_path):
    """Two hybrids: PBE0 with three finished runs (OPT, SP, BAND), HSE06 with one OPT that ended last."""
    db = tmp_path / "materials.db"
    ids = stage(db, [("OPT", "PBE0", "2026-01-01T10:00:00", True), ("SP", "PBE0", "2026-01-02T10:00:00", True),
                     ("BAND", "PBE0", "2026-01-03T10:00:00", True), ("OPT", "HSE06", "2026-02-01T10:00:00", True)])
    method, keys = primary(db)
    assert method == "PBE0", method
    assert keys["method"] == "PBE0"
    energy = {(r["family"], r["primary"]): r for r in keys["rows"] if r["family"] == "energy"}
    assert energy[("energy", True)]["calc_id"] == ids[0] and energy[("energy", False)]["calc_id"] == ids[3]
    text = cli(tmp_path, "database", "--action", "calculations", "--material-id", MID, "--summary", "--db-path", db)
    assert "Key results (PBE0)" in text and "Other method: HSE06" in text, text


def test_a_hybrid_with_one_run_wins_over_a_gga_with_three(tmp_path):
    """HSE06 (hybrid) with one OPT before PBE (GGA) with an OPT, an SP and a BAND, the PBE OPT ending last."""
    db = tmp_path / "materials.db"
    stage(db, [("OPT", "HSE06", "2026-01-01T10:00:00", True), ("SP", "PBE", "2026-01-02T10:00:00", True),
               ("BAND", "PBE", "2026-01-03T10:00:00", True), ("OPT", "PBE", "2026-01-04T10:00:00", True)])
    method, keys = primary(db)
    assert method == "HSE06" and keys["method"] == "HSE06", method
    text = cli(tmp_path, "database", "--action", "calculations", "--material-id", MID, "--summary", "--db-path", db)
    assert "Key results (HSE06)" in text and "Other method: PBE" in text, text


def test_a_record_without_a_rung_is_below_every_rung(tmp_path):
    """PBE0 stored without its rung (three runs) and PBE (GGA, one OPT that ended first): PBE leads."""
    db = tmp_path / "materials.db"
    stage(db, [("OPT", "PBE", "2026-01-01T10:00:00", True), ("OPT", "PBE0", "2026-01-02T10:00:00", False),
               ("SP", "PBE0", "2026-01-03T10:00:00", False), ("BAND", "PBE0", "2026-01-04T10:00:00", False)])
    assert primary(db)[0] == "PBE"


def test_equal_rung_and_runs_take_the_newest_opt_then_the_newest_run(tmp_path):
    db = tmp_path / "materials.db"
    stage(db, [("OPT", "PBE0", "2026-01-01T10:00:00", True), ("SP", "HSE06", "2026-01-02T10:00:00", True),
               ("SP", "PBE0", "2026-01-03T10:00:00", True), ("OPT", "HSE06", "2026-01-04T10:00:00", True)])
    assert primary(db)[0] == "HSE06"                 # the newest OPT
    db2 = tmp_path / "two" / "materials.db"
    db2.parent.mkdir()
    stage(db2, [("SP", "HSE06", "2026-01-01T10:00:00", True), ("SP", "PBE0", "2026-01-02T10:00:00", True)])
    assert primary(db2)[0] == "PBE0"                 # no OPT: the newest run


@pytest.fixture
def suite(suite_db, tmp_path):  # noqa: F811
    root = tmp_path / "s"
    T.copy_folder(suite_db.parent, root)
    return root, root / "materials.db"


def test_diamond_of_the_example_database_leads_with_the_method_of_more_runs(suite):
    """Diamond: CRYSTAL B3LYP-D3BJ and QE HSE06-D3BJ, both hybrid; the QE OPT ended last, B3LYP-D3BJ has more
    finished runs: the headline, the Band gap column and the Material page name B3LYP-D3BJ."""
    from types import SimpleNamespace
    from mace.properties import rows as R
    from mace.gui import db_routes
    from mace.mcp_server.tools import results
    root, db = suite
    with sqlite3.connect(str(db)) as conn:
        calcs = R.calculations(conn, "diamond")
        mj = {cid: json.loads(m) for cid, m in conn.execute(
            "SELECT calc_id, method_json FROM calculations WHERE material_id = 'diamond' AND status = 'completed' "
            "AND method_json IS NOT NULL")}
    done = [c for c in calcs if c["status"] == "completed" and c["calc_id"] in mj]
    rung = {c["method"]: mj[c["calc_id"]].get("rung") for c in done}
    count = {m: sum(1 for c in done if c["method"] == m) for m in rung}
    assert rung["B3LYP-D3BJ"] == rung["HSE06-D3BJ"] == "hybrid", rung
    assert count["B3LYP-D3BJ"] > count["HSE06-D3BJ"] >= 1, count
    opts = [c for c in done if c["calc_type"] == "OPT" and rung[c["method"]] == "hybrid"]
    assert opts[-1]["method"] == "HSE06-D3BJ"         # the newest hybrid OPT is QE's: the old rule's pick
    assert R.primary_method(calcs) == "B3LYP-D3BJ"
    with sqlite3.connect(str(db)) as conn:
        keys = R.key_results(conn, "diamond")
        band = conn.execute("SELECT c.calc_id, p.property_value FROM properties p JOIN calculations c ON "
                            "c.calc_id = p.calc_id WHERE c.material_id = 'diamond' AND c.calc_type = 'BAND' AND "
                            "p.property_name = 'band_fundamental_gap_ev'").fetchall()
    assert keys["method"] == "B3LYP-D3BJ"
    gap = [r for r in keys["rows"] if r["family"] == "gap" and r["primary"]]
    assert band and gap and (gap[0]["calc_id"], gap[0]["value"]) in [tuple(b) for b in band], (gap, band)
    # the Materials table's Band gap column, through MCP's db_search (the table's own page function)
    ctx = SimpleNamespace(root=root, path=lambda p, kind=None: root / p, show=lambda p: str(Path(p).relative_to(root)))
    found = results.db_search(ctx, {"db": "materials.db", "query": "diamond", "limit": 500})
    row = next(r for r in found["rows"] if r["material_id"] == "diamond")
    assert row["band_gap"] and row["band_gap"]["calc_id"] == gap[0]["calc_id"], row["band_gap"]
    # the Material page's header and the table's summary (the GUI routes)
    st = SimpleNamespace(root=root.resolve(), rel=lambda p: Path(p).resolve().relative_to(root.resolve()).as_posix())
    assert db_routes.material_doc(st, db, "diamond")["material"]["primary_method"] == "B3LYP-D3BJ"
    assert db_routes.summary_doc(st, db, "diamond")["material"]["primary_method"] == "B3LYP-D3BJ"
    text = cli(root, "database", "--action", "calculations", "--material-id", "diamond", "--summary", "--db-path", db)
    assert "Key results (B3LYP-D3BJ)" in text and "Other method: HSE06-D3BJ" in text, text
