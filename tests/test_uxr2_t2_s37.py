"""S-37 (U-268, U-269): `mace database --action export` leads with the material id, formula and dimensionality,
then the properties by category, the material's other columns after them and one metadata column
(``metadata_json``) last; JSON records in the same key order. The writer (``ExportFormatter``) does it, so the
GUI's Database export follows (``tests/gui/test_db_export_parity.py``). Through mace_cli on a copy of the example
suite's database; the rows are counted by sqlite.
"""
import csv
import json
import sqlite3

from test_bld_screen import suite_db  # noqa: F401  (the module fixture of the example suite)
from test_uxr2_t2_rows import db, db_cli, rows  # noqa: F401


def _rank():
    from mace.properties import inventory
    from mace.utils.property_keys import CATEGORIES
    return {r["name"]: (CATEGORIES.index(r["category"]) if r["category"] in CATEGORIES else len(CATEGORIES))
            for r in inventory.everything()}


def test_the_csv_columns_lead_with_the_material_and_end_with_its_metadata(db):
    p = db_cli(db, "--action", "export", "--format", "csv", "--output", "m.csv")
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    with open(db.parent / "m.csv", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        body = list(reader)
    assert len(body) == rows(db, "SELECT COUNT(*) FROM materials")[0][0]
    assert header[:3] == ["material_id", "formula", "dimensionality"], header[:10]
    assert header[-1] == "metadata_json" and "metadata" not in header, header[-10:]
    rank = _rank()
    props = [h for h in header if h in rank and h not in ("material_id", "formula", "dimensionality")]
    assert props and header[3:3 + len(props)] == props, header[:40]
    order = [(rank[h], h) for h in props]
    assert order == sorted(order), [h for (r, h), (r2, h2) in zip(order, sorted(order)) if h != h2][:5]
    # every material's stored band gap is in its row (a property column, the Database view's value)
    ids = {r[header.index("material_id")]: r for r in body}
    for (mid,) in rows(db, "SELECT DISTINCT material_id FROM properties WHERE property_name = 'band_gap'"):
        assert ids[mid][header.index("band_gap")] != "", mid


def test_json_records_keep_the_same_order(db):
    p = db_cli(db, "--action", "export", "--format", "json", "--output", "m.json")
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    q = db_cli(db, "--action", "export", "--format", "csv", "--output", "m.csv")
    assert q.returncode == 0
    with open(db.parent / "m.csv", newline="") as fh:
        header = next(csv.reader(fh))
    doc = json.loads((db.parent / "m.json").read_text())
    assert set(doc["metadata"]) >= {"export_date", "record_count", "mace_version"}     # the export's own
    assert len(doc["data"]) == rows(db, "SELECT COUNT(*) FROM materials")[0][0]
    for rec in doc["data"]:
        assert "metadata" not in rec
        assert list(rec) == [h for h in header if h in rec], list(rec)[:10]


def test_the_metadata_column_holds_the_material_s_metadata(db):
    p = db_cli(db, "--action", "export", "--format", "csv", "--output", "m.csv")
    assert p.returncode == 0
    with open(db.parent / "m.csv", newline="") as fh:
        got = {r["material_id"]: r["metadata_json"] for r in csv.DictReader(fh)}
    with sqlite3.connect(str(db)) as conn:
        for mid, meta in conn.execute("SELECT material_id, metadata_json FROM materials"):
            assert (got[mid] or None) == (meta or None) or json.loads(got[mid]) == json.loads(meta), mid
