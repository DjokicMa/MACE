"""``merge-materials`` files a SPOLBP chain's reference run under its reference structure (FIX2-P456a RF456-R1-3;
ledger CRT-P1-decisions row (b): "``merge_materials`` takes a ``_ref`` file's target from c's reference placement").

The database is v1.1.6's of cl3 (``test_fix_p456d_naming.V116``: the suite's 2-dense-3d/diamond SP, COOP, XFAC and
SPOLBP folders, written as v1.1.6 wrote them, then re-extracted by this MACE): ``diamond_disp_spolbp_ref`` is a material
of its own. A fresh folder build files ``diamond_disp_spolbp_ref.out`` under ``diamond_ref``
(``populate_completed_jobs.spolbp_reference_material``, R456-B-9: the SP output in its folder whose final geometry is the
geometry the run prints, ``diamond_ref_sp.out``); ``merge-materials`` now files it there too, through ``mace_cli``, and
a second run changes nothing.
"""
import json
import sqlite3
from pathlib import Path

from test_fix_p456d_naming import _v116_db, cli


def _materials_of(db):
    with sqlite3.connect(str(db)) as conn:
        calcs = {Path(o).name: m for o, m in conn.execute("SELECT output_file, material_id FROM calculations")}
        mats = {m for (m,) in conn.execute("SELECT material_id FROM materials")}
        props = {m for (m,) in conn.execute("SELECT DISTINCT p.material_id FROM properties p JOIN calculations k "
                                            "USING (calc_id) WHERE k.output_file LIKE '%diamond_disp_spolbp_ref.out'")}
    return calcs, mats, props


def test_the_reference_run_merges_into_its_reference_structure(tmp_path):
    db = _v116_db(tmp_path)
    doc = json.loads(cli(tmp_path, "database", "--action", "merge-materials", "--dry-run", "--json", "--db-path",
                         str(db)).stdout)
    assert {m["from"]: m["to"] for m in doc["merges"]}.get("diamond_disp_spolbp_ref") == "diamond_ref", doc
    assert doc["skipped"] == [], doc
    p = cli(tmp_path, "database", "--action", "merge-materials", "--db-path", str(db))
    assert "5 materials merged" in p.stdout, p.stdout
    calcs, mats, props = _materials_of(db)
    assert calcs["diamond_disp_spolbp_ref.out"] == calcs["diamond_ref_sp.out"] == "diamond_ref", calcs
    assert calcs["diamond_disp_spolbp_pol.out"] == calcs["diamond_disp_spolbp.out"] == "diamond_disp", calcs
    assert "diamond_disp_spolbp_ref" not in mats and props == {"diamond_ref"}, (mats, props)
    # the old id stays an alias of the material it went to
    with sqlite3.connect(str(db)) as conn:
        assert conn.execute("SELECT material_id FROM material_aliases WHERE alias = 'diamond_disp_spolbp_ref'"
                            ).fetchone() == ("diamond_ref",)
    again = json.loads(cli(tmp_path, "database", "--action", "merge-materials", "--dry-run", "--json", "--db-path",
                           str(db)).stdout)
    assert again["merges"] == [] and again["skipped"] == [], again
    assert _materials_of(db) == (calcs, mats, props)


def test_a_reference_run_without_its_reference_sp_beside_it_stays_named(tmp_path):
    """The reference SP's output gone from the folder: no placement can be read, so the run stays its own material
    with the line naming the way to place it (as before)."""
    db = _v116_db(tmp_path)
    (tmp_path / "f" / "SPOLBP" / "diamond_ref_sp.out").unlink()
    doc = json.loads(cli(tmp_path, "database", "--action", "merge-materials", "--dry-run", "--json", "--db-path",
                         str(db)).stdout)
    assert [(s["from"], s["to"]) for s in doc["skipped"]] == [("diamond_disp_spolbp_ref", "diamond_disp")], doc
    assert "build the folder again" in doc["skipped"][0]["reason"], doc
