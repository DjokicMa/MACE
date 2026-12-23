"""Compare puts the numbers of one row in one unit.

Two runs can store one key in different units: a database of MACE 1.0.0 to 1.1.5 beside a run of today. The stored unit
strings are those the releases wrote (``_get_property_unit`` in mace/utils/property_extractor.py at the tags):
``fermi_energy`` "eV" at v1.0.0, though the number is CRYSTAL's own in Hartree; ``electronic_energy_kj_mol`` and
``scf_maxcycle`` "dimensionless" at v1.1.5. Factors: 1 GPa = 10 kbar; 1 Hartree = 27.211386245988 eV and
1 eV = 96.48533212 kJ/mol (CODATA 2018).
"""
import json
import sqlite3

import pytest

from test_select_rule import Db, mkdb
from test_uxr2_i1_util import cli

EV = 27.211386245988


def build(tmp_path, **runs):
    """One material, one method, a run for each keyword: {key: (number, stored unit)}."""
    db = Db(mkdb(tmp_path))
    db.material("m")
    for cid, values in runs.items():
        db.run("m", cid, "SP", {k: v for k, (v, _u) in values.items()})
        for k, (_v, unit) in values.items():
            db.conn.execute("UPDATE properties SET property_unit = ? WHERE calc_id = ? AND property_name = ?", (unit, cid, k))
    db.conn.execute("UPDATE calculations SET method_fingerprint = 'one method'")
    db.close()
    return db.path


def compared(path, *ids):
    from mace.properties import rows
    with sqlite3.connect(str(path)) as conn:
        doc = rows.compare(conn, ids)
    return {r["name"]: r for r in doc["rows"]}, rows.compare_lines(doc)


def test_a_number_in_another_unit_is_converted_to_the_rows(tmp_path):
    path = build(tmp_path, a={"bulk_modulus_hill_gpa": (100.0, "GPa"), "primitive_a": (2.5, "Å")},
                 b={"bulk_modulus_hill_gpa": (1000.0, "kbar"), "primitive_a": (0.25, "nm")})
    for ids, want in ((("a", "b"), (["100", "100"], "GPa", ["2.5", "2.5"], "Å")),
                      (("b", "a"), (["1000", "1000"], "kbar", ["0.25", "0.25"], "nm"))):
        got, _lines = compared(path, *ids)
        k, a = got["bulk_modulus_hill_gpa"], got["primitive_a"]
        assert (k["values"], k["unit_text"], a["values"], a["unit_text"]) == want
        assert "mixed_units" not in k and "mixed_units" not in a


@pytest.mark.parametrize("ids", [("old", "new"), ("new", "old")])
def test_the_fermi_energy_of_mace_100_beside_todays(tmp_path, ids):
    """Both numbers are in Hartree: -0.0994 of a 2025 database says eV. A run of Quantum ESPRESSO stores Hartree too
    (``mace/codes/qe/read.py`` converts pw.x's eV)."""
    path = build(tmp_path, old={"fermi_energy": (-0.0994, "eV")}, new={"fermi_energy_au": (0.25, "Hartree")})
    got, _lines = compared(path, *ids)
    r = got["fermi_energy_au"]
    want = {"old": -0.0994, "new": 0.25}
    assert [float(v) for v in r["values"]] == [want[i] for i in ids] and r["unit_text"] == "Ha", r


def test_an_energy_stored_in_ev_beside_hartree(tmp_path):
    path = build(tmp_path, a={"fermi_energy_au": (-0.25, "Hartree")}, b={"fermi_energy_au": (-0.25 * EV, "eV")})
    r = compared(path, "a", "b")[0]["fermi_energy_au"]
    assert r["values"][0] == r["values"][1] and float(r["values"][0]) == -0.25 and r["unit_text"] == "Ha", r


@pytest.mark.parametrize("ids", [("old", "new"), ("new", "old")])
def test_a_unit_without_a_conversion_stands_beside_its_own_number(tmp_path, ids):
    path = build(tmp_path, old={"electronic_energy_kj_mol": (-199000.5, "dimensionless")},
                 new={"electronic_energy_kj_mol": (-200000.5, "kJ/mol")})
    got, lines = compared(path, *ids)
    r = got["electronic_energy_kj_mol"]
    old, new = (r["values"][ids.index(i)] for i in ("old", "new"))
    assert r["mixed_units"] is True and r["unit_text"] == "", r
    assert float(old) == pytest.approx(-199000.5, rel=1e-5), old
    number, unit = new.split(" ")
    assert float(number) == pytest.approx(-200000.5, rel=1e-5) and unit == "kJ/mol", new
    line = next(x for x in lines if new in x)               # the terminal does not cut a number or its unit
    assert old in line and "…" not in line, line
    # the JSON of the command line is the same row
    doc = json.loads(cli(tmp_path, "database", "--action", "compare", "--calcs", ",".join(ids), "--json",
                         "--db-path", path).stdout)
    assert next(x for x in doc["rows"] if x["name"] == r["name"]) == r


def test_an_old_energy_without_its_unit_is_still_an_energy(tmp_path):
    """Runs of two methods: their energies are not shown, whichever run comes first."""
    path = build(tmp_path, old={"electronic_energy_kj_mol": (-199000.5, "dimensionless")},
                 new={"electronic_energy_kj_mol": (-200000.5, "kJ/mol")})
    with sqlite3.connect(str(path)) as conn:
        conn.execute("UPDATE calculations SET method_fingerprint = 'another' WHERE calc_id = 'new'")
    for ids in (("old", "new"), ("new", "old")):
        assert "electronic_energy_kj_mol" not in compared(path, *ids)[0], ids


def test_a_count_is_the_same_number_with_and_without_its_word(tmp_path):
    path = build(tmp_path, old={"scf_maxcycle": (50, "dimensionless")}, new={"scf_maxcycle": (100, "cycles")})
    for ids, want in ((("old", "new"), ["50", "100"]), (("new", "old"), ["100", "50"])):
        r = compared(path, *ids)[0]["scf_maxcycle"]
        assert r["values"] == want and "mixed_units" not in r, r


def test_between_two_stored_units():
    from mace.properties import units
    f = units.between
    assert f(1.0, ("total_energy_au", "Hartree"), ("total_energy_ev", "eV")) == pytest.approx(EV, rel=1e-9)
    assert f(1.0, ("total_energy_ev", "eV"), ("electronic_energy_kj_mol", "kJ/mol")) == pytest.approx(96.48533212, rel=1e-8)
    assert f(2.0, ("energy_per_atom_ev", "eV"), ("energy_per_atom_ev", "eV/atom")) == 2.0    # per atom by its key
    assert f(1.0, ("energy_per_atom_ev", "eV"), ("total_energy_ev", "eV")) is None            # per atom beside per cell
    assert f(1.0, ("density", "g/cm³"), ("density", "Å")) is None
    assert f(1.0, ("sheet", "N/m"), ("sheet", "GPa")) is None                                 # a 2D modulus
    assert f(1.0, ("x", "furlong"), ("x", "eV")) is None
