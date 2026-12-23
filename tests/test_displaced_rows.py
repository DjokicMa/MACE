"""The single points of displaced supercells are not the material's (``mace.core.displaced_rows``).

The database is built by the real command from the example phonopy run of diamond: ``diamond_ph_opt.out`` ("OPT END ...
-7.621718773781E+01", "ALPHA BAND GAP: 6.0012", 2 atoms) and its displaced 16-atom cell (E(AU) -6.0955284843714E+02,
top of the valence bands -7.7131308E-02). The rows of the magnetic groups are written by the test.
"""
import json
import shutil
import sqlite3
from pathlib import Path

import pytest

from test_displaced_workflow import DISP, SRC, _mace, _ok, _output
from test_select_rule import Db, mkdb


class _St:
    def __init__(self, root):
        self.root = Path(root).resolve()

    def resolve(self, rel):
        return (self.root / rel).resolve()

    def rel(self, p):
        return Path(p).resolve().relative_to(self.root).as_posix()


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """{"both", "set"}: a folder with the optimization and the set, and one with the set alone, each built (one
    material: the set's records name its optimized cell)."""
    import os
    tmp = tmp_path_factory.mktemp("displaced")
    env = {k: v for k, v in os.environ.items() if k not in ("MACE_HOME", "PYTHONPATH", "MACE_WORKFLOW_ID")}
    env.update(HOME=str(tmp), MACE_SITE_CONFIG="none", MACE_FOLDER_SETTINGS="none")
    out = {}
    for name, stems in (("both", ("diamond_ph_opt", DISP)), ("set", (DISP,))):
        root = out[name] = tmp / name
        (root / "PHONOPY").mkdir(parents=True)
        for f in ("phonopy_disp.yaml", "mace_phonopy.json"):
            shutil.copy(SRC / f, root / "PHONOPY")
        for s in stems:
            for f in SRC.glob(s + ".*"):
                if f.suffix != ".xz":
                    shutil.copy(f, root / "PHONOPY")
            (root / "PHONOPY" / f"{s}.out").write_bytes(_output(s))
        _ok(_mace(root, env, "analyze", "--extract-properties", "PHONOPY", "--db-path", "materials.db", "--register"))
        with sqlite3.connect(str(root / "materials.db")) as conn:
            assert conn.execute("SELECT COUNT(DISTINCT material_id), COUNT(*) FROM calculations").fetchone() == (1, len(stems))
    return out


def _of(root):
    conn = sqlite3.connect(str(root / "materials.db"))
    mid = conn.execute("SELECT material_id FROM materials").fetchone()[0]
    return conn, mid, {t: c for c, t in conn.execute("SELECT calc_id, calc_type FROM calculations")}


def test_key_results_and_the_primary_method_are_the_optimizations(built):
    from mace.properties import rows, select
    conn, mid, ids = _of(built["both"])
    got = {r["family"]: r for r in rows.key_results(conn, mid)["rows"]}
    assert {r["calc_id"] for r in got.values()} == {ids["OPT"]} and got["gap"]["value"] == 6.0012, got
    vals = select.material_values(conn, ["total_energy_plus_d3_au"], [mid])[mid]
    assert vals["total_energy_plus_d3_au"]["value"] == pytest.approx(-76.21718773781)
    assert len(rows.calculations(conn, mid)) == 2                               # both runs are still listed
    conn.execute("UPDATE calculations SET method_json = ? WHERE calc_type = 'OPT'",
                 (json.dumps({"name": "PBE", "method_class": "dft", "rung": "gga"}),))
    assert rows.primary_method(rows.calculations(conn, mid)) == "PBE"          # not the set's hybrid
    conn.close()
    conn, mid, _ids = _of(built["set"])
    assert rows.key_results(conn, mid)["rows"] == [] and rows.primary_method(rows.calculations(conn, mid)) is None
    conn.close()


def test_the_material_page_opens_and_continues_from_its_own_run(built):
    from mace.gui import db_routes
    for name, want in (("both", "PHONOPY/diamond_ph_opt.out"), ("set", None)):
        conn, mid, ids = _of(built[name])
        conn.close()
        doc = db_routes.material_doc(_St(built[name]), built[name] / "materials.db", mid)
        assert (doc["structure"], doc["next_from"]) == (want, want), name
        assert {c["calc_id"] for c in doc["calculations"]} == set(ids.values())


def test_no_reference_energy_is_a_displaced_cells(built):
    from mace.properties import reference
    conn, mid, ids = _of(built["both"])
    for kw in ({}, {"limit": 1}, {"material_id": mid}):                       # nor does one take a place
        assert [p.calc_id for p in reference.candidates(conn, **kw)] == [ids["OPT"]], kw
    conn.close()


def test_a_displaced_cell_is_no_magnetic_ordering(tmp_path):
    from mace.properties import rows
    def state(e, n):
        return {"total_energy_ev": e, "total_energy_au": e / 27.211386, "atoms_in_unit_cell": n, "formula_units": n,
                "magnetic_state_reached": "FM", "magnetic_site_moments": json.dumps([{"moment": 2.0}] * n)}
    for stem, groups in (("x_sp2", 1), (DISP, 0)):              # a second run of its own cell is compared
        (tmp_path / stem).mkdir()
        db = Db(mkdb(tmp_path / stem))
        db.material("m")
        for i, (cid, s, v) in enumerate((("a", "x_sp", state(-100.0, 2)), ("b", stem, state(-800.0, 16))), 1):
            db.run("m", cid, "SP", v, done=f"2026-02-0{i}T00:00:00")
            db.conn.execute("UPDATE calculations SET output_file = ? WHERE calc_id = ?", (f"/w/{s}.out", cid))
        db.close()
        with sqlite3.connect(str(db.path)) as conn:
            assert len(rows.orderings(conn, "m")["groups"]) == groups, stem


def test_the_names_the_rule_takes():
    from mace.core.displaced_rows import is_displaced, is_sample
    from mace.phonopy_bridge.writer import job_names
    for n in (1, 12, 1000):
        assert all(is_displaced({"calc_type": "SP", "output_file": f"/w/{j}.out"}) for j in job_names("mat_opt_ph222", n))
    row = {"calc_type": "SP", "output_file": f"/w/{DISP}.out"}
    assert not is_displaced({**row, "calc_type": "OPT"})
    for name in ("hBN_disp.out", "diamond_disp_sp.out", "mat_disp-1.out", "mat_disp-001_sp.out", "_disp-001.out", None):
        assert not is_displaced({"calc_type": "SP", "output_file": name}), name     # "disp": a run with dispersion
    assert is_sample(row) and is_sample({**row, "settings_json": '{"workflow_id": "w"}'})
    assert not is_sample({**row, "settings_json": '{"workflow_id": "w", "workflow_step": 1}'})
