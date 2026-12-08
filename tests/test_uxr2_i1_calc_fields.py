"""The Material and Calculation pages' words for a failure class, the derived values and the lineage (U-096, U-078;
G2-28b, G2-28c).

Beside every ``error_type`` the payload carries ``error_text``, the one sentence of ``mace.recovery.failure_text``;
the Calculation page also carries ``derived_count`` and ``derived_names`` (the stored derived properties, named for a
tooltip) and ``lineage_note`` ("inferred (from file names and times)") once. On the example suite's database.
"""
import json
import sqlite3

from test_uxr2_i1_util import suite, suite_db, st_of, calc_by_type, rows  # noqa: F401


def test_a_failure_class_in_words(suite):
    root, db = suite
    from mace.gui import db_routes
    from mace.recovery import failure_text
    cid = calc_by_type(db, "diamond", "SP")
    with sqlite3.connect(str(db)) as conn:
        conn.execute("UPDATE calculations SET status = 'failed', error_type = 'memory_error' WHERE calc_id = ?",
                     (cid,))
    st = st_of(root)
    want = failure_text.sentence("memory_error")
    assert want and want != "memory_error"
    assert db_routes.calc_doc(st, db, cid)["calc"]["error_text"] == want
    calcs = {c["calc_id"]: c for c in db_routes.material_doc(st, db, "diamond")["calculations"]}
    assert calcs[cid]["error_text"] == want
    done = next(c for c in calcs.values() if c["status"] == "completed")
    assert done["error_text"] is None


def test_derived_values_and_the_lineage_once(suite):
    root, db = suite
    from mace.gui import db_routes
    from mace.properties import display
    cid = calc_by_type(db, "diamond", "SP")
    doc = db_routes.calc_doc(st_of(root), db, cid)
    (prov,) = rows(db, "SELECT property_value_text FROM properties WHERE calc_id = ? AND property_name = "
                       "'extraction_provenance'", (cid,))
    stored = sorted(k for k, v in (json.loads(prov["property_value_text"]).get("derived") or {}).items()
                    if v.get("status") == "stored")
    assert stored and doc["derived_count"] == len(stored)
    assert doc["derived_names"] == [display.label_of_name(n) for n in stored]
    assert not [n for n in doc["derived_names"] if "_" in n], doc["derived_names"]
    if doc["lineage"] == "inferred":
        assert doc["lineage_note"] == "inferred (from file names and times)"
    else:
        assert doc["lineage_note"] is None
    lineages = {db_routes.calc_doc(st_of(root), db, c["calc_id"])["lineage_note"]
                for c in rows(db, "SELECT calc_id FROM calculations WHERE material_id = 'diamond'")}
    assert "inferred (from file names and times)" in lineages, lineages
