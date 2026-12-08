"""Calls of the VAL-ROUTE listed-change pin (tests/data/listed_changes/VAL-ROUTE.json): each takes the case's text,
a JSON database spec {"materials": [[id, dimensionality]], "runs": [[material, calc_id, type, subtype, code,
method name, end date, {key: value}]]} written row by row into a fresh materials.db (rows in the order given)."""
import json
import os
import sqlite3
import tempfile
from pathlib import Path


def _db(text: str, d: Path) -> Path:
    from mace.database.materials import MaterialDatabase
    spec = json.loads(text)
    path = d / "materials.db"
    MaterialDatabase(str(path), ase_db_path=str(d / "structures.db"))
    conn = sqlite3.connect(str(path))
    for mid, dim in spec["materials"]:
        conn.execute("INSERT INTO materials (material_id, formula, dimensionality, created_at, updated_at) "
                     "VALUES (?, 'C2', ?, '2026-01-01', '2026-01-01')", (mid, dim))
    for mid, cid, ctype, sub, code, method, done, values in spec["runs"]:
        conn.execute("INSERT INTO calculations (calc_id, material_id, calc_type, calc_subtype, status, created_at, "
                     "completed_at, code, method_json) VALUES (?, ?, ?, ?, 'completed', '2026-01-01', ?, ?, ?)",
                     (cid, mid, ctype, sub, done, code, json.dumps({"name": method, "method_class": "dft"})))
        for name, v in values.items():
            conn.execute("INSERT INTO properties (material_id, calc_id, property_category, property_name, "
                         "property_value, extracted_at) VALUES (?, ?, 'x', ?, ?, '2026-01-01')", (mid, cid, name, v))
    conn.commit()
    conn.close()
    return path


def exported(text: str, material_id: str, names=None) -> dict:
    """The materials export's cells of ``material_id`` (db_export_values.add_property_values, both exports)."""
    from mace.utils import db_export_values
    with tempfile.TemporaryDirectory(dir=os.environ.get("MACE_TEST_TMP")) as d:
        conn = sqlite3.connect(str(_db(text, Path(d))))
        rec = [{"material_id": material_id}]
        db_export_values.add_property_values(conn, rec, names)
        conn.close()
    return {k: v for k, v in rec[0].items() if k != "material_id"}


def filtered(text: str, expr: str) -> list:
    """The materials a property filter lists (the GUI's filter_ids, the CLI's own filter functions)."""
    from mace.gui import db as gui_db
    with tempfile.TemporaryDirectory(dir=os.environ.get("MACE_TEST_TMP")) as d:
        conn = sqlite3.connect(str(_db(text, Path(d))))
        conn.row_factory = sqlite3.Row
        got = sorted(gui_db.filter_ids(conn, [expr]))
        conn.close()
    return got


def key_result(text: str, material_id: str, family: str, method: str) -> list:
    """[value, calc_id] of a Key result of ``method`` (rows.key_results: the Material page, calculations --summary)."""
    from mace.properties import rows
    with tempfile.TemporaryDirectory(dir=os.environ.get("MACE_TEST_TMP")) as d:
        conn = sqlite3.connect(str(_db(text, Path(d))))
        got = next(r for r in rows.key_results(conn, material_id)["rows"]
                   if r["family"] == family and r["method"] == method)
        conn.close()
    return [got["value"], got["calc_id"]]
