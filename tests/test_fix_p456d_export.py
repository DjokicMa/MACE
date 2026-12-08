"""The export's ``method`` column and a value stored on the material itself (FIX-P456d, D1-FALLBACK and
D2-METHOD-COLUMN): ``--include-property`` keeps the ``method`` column with the property
columns it keeps (CSV and JSON; the GUI's export keeps every column); a value stored on the material (no calculation)
is a material's value only when no run of the material stores the key, and its ``method`` cell names the material's
own record, not the method.

Independent sources (V2): the example suite's database built through ``mace_cli`` (``test_bld_screen.suite_db``):
diamond's primary method is HSE06-D3BJ (the Database view's heading, ``rows.key_results``), its one run that stores
``bulk_modulus_hill_gpa`` is the B3LYP-D3BJ ELASTIC run (``2-dense-3d/diamond/ELASTIC``); the planted rows are this
test's own (the values 999.0 and 7.0 occur nowhere in the suite).
"""
import csv
import json
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from test_bld_screen import suite_db  # noqa: F401  (the module fixture of the example suite)

REPO_ROOT = Path(__file__).resolve().parents[1]
CLI = REPO_ROOT / "mace_cli"


@pytest.fixture()
def db(suite_db, tmp_path):  # noqa: F811
    d = tmp_path / "suite"
    d.mkdir()
    shutil.copyfile(suite_db, d / "materials.db")
    from mace.database.materials import MaterialDatabase
    m = MaterialDatabase(str(d / "materials.db"), ase_db_path=str(tmp_path / "structures.db"))
    m.store_material_property("diamond", "bulk_modulus_hill_gpa", 999.0, "mechanical", property_unit="GPa")
    m.store_material_property("diamond", "fix_p456d_planted", 7.0, "General")
    return d / "materials.db"


def export(db, fmt, *names):
    out = Path(db).parent / f"x.{fmt}"
    e = {k: v for k, v in os.environ.items() if k not in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME", "PYTHONPATH")}
    e.update(HOME=str(Path(db).parent), MACE_FOLDER_SETTINGS="none")
    args = [a for n in names for a in ("--include-property", n)]
    p = subprocess.run([sys.executable, str(CLI), "--no-banner", "database", "--db-path", str(db), "--action", "export",
                        "--format", fmt, "--output", str(out), *args], capture_output=True, text=True, env=e,
                       timeout=600, cwd=str(Path(db).parent))
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    if fmt == "csv":
        with open(out, newline="", encoding="utf-8") as fh:
            return {r["material_id"]: r for r in csv.DictReader(fh)}
    doc = json.loads(out.read_text(encoding="utf-8"))
    rows = doc["data"] if isinstance(doc, dict) else doc
    return {r["material_id"]: r for r in rows}


def _primary(db, mid):
    from mace.properties import rows
    with sqlite3.connect(str(db)) as conn:
        return rows.key_results(conn, mid)["method"]


def test_include_property_keeps_the_method_column(db):
    # diamond's primary method by the rule (DBV-SPEC section 4.2 step 2: rung, then finished runs, then the newest
    # OPT): B3LYP-D3BJ and HSE06-D3BJ are both hybrids, and the suite holds 18 finished B3LYP-D3BJ runs of diamond
    # against 2 HSE06-D3BJ runs
    want = _primary(db, "diamond")
    assert want == "B3LYP-D3BJ"
    for fmt in ("csv", "json"):
        got = export(db, fmt, "band_gap")
        assert got["diamond"].get("method") == want, (fmt, got["diamond"])


def test_the_gui_export_has_the_method_column(db):
    from mace.gui import db as gui_db
    rows = list(csv.DictReader(gui_db.export(db, "csv").decode("utf-8").splitlines()))
    assert {r["material_id"]: r["method"] for r in rows}["diamond"].startswith(_primary(db, "diamond"))


def test_a_key_a_run_stores_never_takes_the_materials_row(db):
    """diamond's bulk modulus is stored by its B3LYP-D3BJ ELASTIC run and (planted) on the material: the rule gives
    the ELASTIC run's own value under the primary method B3LYP-D3BJ (K_H 465.22 GPa, the Voigt-Reuss-Hill line of
    examples/suite/2-dense-3d/diamond/ELASTIC/diamond_elastic.out), and the material's 999.0 is never shown."""
    from mace.properties import select
    with sqlite3.connect(str(db)) as conn:
        assert {r[0] for r in conn.execute("SELECT c.calc_type FROM properties p JOIN calculations c USING (calc_id) "
                                           "WHERE p.material_id = 'diamond' AND p.property_name = "
                                           "'bulk_modulus_hill_gpa'")} == {"ELASTIC"}
        cell = select.material_values(conn, ["bulk_modulus_hill_gpa"], ["diamond"])["diamond"]
    got = cell["bulk_modulus_hill_gpa"]
    assert got["cell"] == "own" and got["calc_type"] == "ELASTIC", got
    assert round(float(got["value"]), 2) == 465.22, got
    for fmt in ("csv", "json"):
        got = export(db, fmt, "bulk_modulus_hill_gpa")["diamond"]
        assert round(float(got["bulk_modulus_hill_gpa"]), 2) == 465.22, (fmt, got)


def test_a_value_on_the_material_names_its_source(db):
    for fmt in ("csv", "json"):
        got = export(db, fmt, "fix_p456d_planted")["diamond"]
        assert float(got["fix_p456d_planted"]) == 7.0, (fmt, got)
        assert got["method"] == "fix_p456d_planted: the material's own record", (fmt, got)
