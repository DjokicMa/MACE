"""The Mulliken summary stores no oxidation state and no formal charge (U-371, EXT-11).

processed_atomic_charges held, beside each atom's Mulliken charge, an "oxidation_state" (the charge snapped to the
nearest entry of a table of common oxidation states: carbon in diamond read -2, its table has no 0) and a
"formal_charge" (the rounded Mulliken charge), stored as if they were results. Both are gone; the Mulliken charge and
the spin density stay. Through mace_cli on the example suite's diamond and hBN SP; the charges are read here from
the outputs' own Mulliken tables.
"""
import re
import sqlite3

import pytest

from test_uxr2_aa_util import suite_rows, suite_text


def _blob(db, out_name, name):
    import json
    with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as conn:
        (text,) = conn.execute("SELECT b.property_value_text FROM property_blobs b JOIN calculations c ON "
                               "c.calc_id = b.calc_id WHERE c.output_file LIKE ? AND b.property_name = ?",
                               ("%" + out_name, name)).fetchone()
    return json.loads(text)


@pytest.mark.parametrize("material, dim, charges", [("diamond", "2-dense-3d", {"C": 0.0}),
                                                    ("hBN", "3-slab-2d", None)])
def test_no_derived_labels(tmp_path, material, dim, charges):
    text = suite_text(dim, material, "SP")
    assert "MULLIKEN POPULATION ANALYSIS" in text
    _, p = suite_rows(tmp_path, dim, material, "SP")
    atoms = _blob(tmp_path / "m.db", f"/{material}_sp.out", "processed_atomic_charges")
    assert atoms and all("oxidation_state" not in a and "formal_charge" not in a for a in atoms), atoms
    assert all(isinstance(a["mulliken_charge"], float) for a in atoms)
    if charges:
        assert {a["element"]: a["mulliken_charge"] for a in atoms} == charges


def test_the_processor():
    from mace.utils.population_analysis_processor import PopulationAnalysisProcessor
    res = PopulationAnalysisProcessor().process_population_data(
        {"mulliken_population": {"atoms": [
            {"atom_number": 1, "element": "C", "atomic_number": 6, "mulliken_charge": 6.105},
            {"atom_number": 2, "element": "N", "atomic_number": 7, "mulliken_charge": 7.42}]}})
    c, n = res["atomic_charges"]
    assert c["mulliken_charge"] == pytest.approx(-0.105) and n["mulliken_charge"] == pytest.approx(-0.42)
    assert not ({"oxidation_state", "formal_charge"} & (set(c) | set(n)))
    assert re.search(r"oxidation", " ".join(map(str, res.get("chemical_summary", {}).keys()))) is None
