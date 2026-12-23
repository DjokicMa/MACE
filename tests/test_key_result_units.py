"""A Key result's number, its text and its unit agree, for every key.

``value`` of a Fermi energy was the stored Hartree number beside ``display`` and ``unit_text`` in eV, in ``mace database
--action calculations --summary --json`` and the GUI's material routes. Independent sources: the numbers each test
writes itself, and 1 Hartree = 27.211386245988 eV (CODATA 2018).
"""
import importlib.util
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from test_select_rule import Db, mkdb

ROOT = Path(__file__).resolve().parent.parent
EV = 27.211386245988
DIMS = {3: "CRYSTAL", 2: "SLAB", 1: "POLYMER", 0: "MOLECULE"}


def cases():
    from mace.properties import rows
    return [(f, k, types[0], dims[0]) for f, keys, types, dims in rows.KEY_RESULTS for k in keys]


def every_key(tmp_path):
    """One material for each key of each Key result, with one run that stores it in its registered unit."""
    from mace.properties import display
    db, stored = Db(mkdb(tmp_path)), {}
    for i, (family, key, ctype, dim) in enumerate(cases()):
        mid, value = f"m{i}", -0.25 - i / 8
        db.material(mid, DIMS[dim])
        db.run(mid, f"r{i}", ctype, {key: value})
        unit = display.describe(key)["unit"]
        db.conn.execute("UPDATE properties SET property_unit = ? WHERE calc_id = ?", (unit, f"r{i}"))
        stored[mid] = (family, key, value, unit)
    db.close()
    return db.path, stored


def test_value_display_and_unit_agree_for_every_key(tmp_path):
    from mace.properties import display, rows
    path, stored = every_key(tmp_path)
    converted = set()
    with sqlite3.connect(str(path)) as conn:
        for mid, (family, key, number, unit) in stored.items():
            r = next(r for r in rows.key_results(conn, mid)["rows"] if r["family"] == family)
            assert r["key"] == key
            assert float(r["display"]) == pytest.approx(r["value"], rel=1e-3), r
            if r["unit_text"] == display.unit_text(unit):
                assert r["value"] == number, r
            else:                               # the only change of unit a Key result makes
                assert (unit, r["unit_text"]) == ("Hartree", "eV"), r
                assert r["value"] == pytest.approx(number * EV, rel=1e-12), r
                converted.add(key)
    assert converted == {"fermi_energy_au"}


def cli(tmp_path, *args):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "MACE_HOME")}
    p = subprocess.run([sys.executable, str(ROOT / "mace_cli"), "database", *map(str, args)], cwd=str(tmp_path),
                       env=env, capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stdout + p.stderr
    return p.stdout


def two_fermi_energies(tmp_path):
    db = Db(mkdb(tmp_path))
    for mid, number in (("a", -0.25), ("b", -0.125)):
        db.material(mid)
        db.run(mid, f"{mid}-sp", "SP", {"fermi_energy_au": number, "density": 2.5 + number})
    db.conn.execute("UPDATE properties SET property_unit = CASE property_name WHEN 'density' THEN 'g/cm³' "
                    "ELSE 'Hartree' END")
    db.close()
    return db.path


def test_the_json_summary_gives_the_fermi_energy_in_ev(tmp_path):
    db = two_fermi_energies(tmp_path)
    doc = json.loads(cli(tmp_path, "--action", "calculations", "--summary", "--json", "--material-id", "a",
                         "--db-path", db))
    r = next(r for r in doc["rows"] if r["family"] == "fermi")
    assert (r["value"], r["unit_text"], r["display"]) == (pytest.approx(-6.802846561497), "eV", "-6.80285")
    # the stored number is under its own name, with its own unit
    doc = json.loads(cli(tmp_path, "--action", "properties", "--calc-id", "a-sp", "--json", "--db-path", db))
    r = next(r for r in doc["rows"] if r["name"] == "fermi_energy_au")
    assert (r["value"], r["unit"]) == (-0.25, "Hartree")


@pytest.mark.parametrize("name", ["fermi", "fermi_energy_au"])
def test_a_distribution_names_its_unit(tmp_path, name):
    args = ("--action", "distribution", "--properties", f"{name},density", "--db-path", two_fermi_energies(tmp_path))
    lines = {ln.split()[0]: ln.split() for ln in cli(tmp_path, *args).splitlines() if ln.split()}
    assert lines["Property"][-1] == "Unit"
    assert lines[name][1:4] == ["2", "-0.2500", "-0.1250"] and lines[name][-1] == "Ha"
    assert lines["density"][-1] == "g/cm³"
    text = cli(tmp_path, *args, "--output-format", "json")
    doc = json.loads(text[text.index("{"):])            # without rich the banner stands before the document
    assert {k: d["unit"] for k, d in doc["distributions"].items()} == {name: "Ha", "density": "g/cm³"}


@pytest.mark.parametrize("name", ["fermi_energy", "fermi_energy_band", "fermi_energy_dos"])
def test_a_fermi_energy_of_mace_100_is_in_hartree(tmp_path, name):
    """MACE 1.0.0 stored the Hartree number with the unit "eV"; a run of a later MACE beside it says Hartree."""
    from mace.gui import db as gui_db
    db = Db(two_fermi_energies(tmp_path))
    db.conn.execute("UPDATE properties SET property_name = ?, property_unit = 'eV' "
                    "WHERE property_name = 'fermi_energy_au' AND material_id = 'a'", (name,))
    db.close()
    for args in ((), ("--properties", "fermi"), ("--properties", "fermi_energy_au")):
        out = cli(tmp_path, "--action", "distribution", *args, "--db-path", db.path)
        fermi = [w for w in map(str.split, out.splitlines()) if w and w[0] in ("fermi", "fermi_energy_au")]
        assert fermi and all(w[1:4] == ["2", "-0.2500", "-0.1250"] and w[6:] == ["Ha"] for w in fermi), out
    doc = json.loads(cli(tmp_path, "--action", "properties", "--calc-id", "a-sp", "--json", "--db-path", db.path))
    r = next(r for r in doc["rows"] if r["name"] == "fermi_energy_au")
    assert (r["value"], r["unit"], r["unit_text"]) == (-0.25, "Hartree", "Ha")
    r = next(r for r in gui_db.material(Path(db.path), "a")["properties"] if r["property_name"] == "fermi_energy_au")
    assert (r["property_value"], r["property_unit"]) == (-0.25, "Hartree")


def test_the_dos_script_reads_a_stored_fermi_energy_as_hartree(tmp_path):
    """A 2025 database stores a DOSS run's Fermi energy in Hartree (-0.0994, with "eV" as its unit text)."""
    pytest.importorskip("matplotlib").use("Agg")
    path = ROOT / "code" / "NewPlotting_Scripts" / "AutoDOS" / "autoDOS.py"
    spec = importlib.util.spec_from_file_location("autodos_script", str(path))
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    db = Db(mkdb(tmp_path))
    db.material("m")
    db.run("m", "d", "DOSS", {"fermi_energy": -0.0994, "energy_points": "[-1.0, 0.0, 1.0]", "total_dos": "[1, 2, 3]"})
    db.conn.execute("UPDATE calculations SET input_settings_json = '{}'")
    db.close()
    assert script.get_dos_data(str(db.path), "m")[4] == pytest.approx(-0.0994 * EV, rel=1e-5)
