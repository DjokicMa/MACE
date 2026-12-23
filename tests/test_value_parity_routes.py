"""One value per material and name on every route (FIX-P456d WO-1, DBV-SPEC §12.1): the Database view's Key results,
the export (CLI and GUI), the property filter (CLI and GUI) and ``compare --materials`` give the same number (the MCP
tool ``db_search`` has no property expression: its ``property`` is the "stored at all" filter).

Independent sources (V2): the view is ``mace.properties.rows.key_results`` on the example suite's database built through
``mace_cli`` (``test_bld_screen.suite_db``), the cell the Material page, the Materials view's Band gap column and
``calculations --summary`` show; every expected number of a route is read from it in the test, on the same database
(never a constant of an earlier tip: CRT-FIX-P456-bcde M3). A stored key of a Key result (``band_gap``,
``direct_band_gap``, ...) is the view's cell where it shows one (F456-213, RF456-R1-7; every such column on every route:
``test_fix2_p456a_view_columns``). The stored key's own value is read off the rule by hand (DBV-SPEC §4.2: the primary
method's newest finished OPT is the first type that stores ``band_gap``), naming the run by its output file: hBN's
primary method is HSESOL3C (the view's heading "Key results (HSESOL3C)"; ruling 3a: the higher rung, then more finished
runs), whose OPT is ``3-slab-2d/hBN/OPT/hBN_opt.out`` (``band_gap`` 6.1238 eV, the last SCF's; the view's Band gap is
the BAND run's 5.98544 eV).
"""
import json
import os
import sqlite3
import statistics
import subprocess
import sys
from pathlib import Path

import pytest

from test_bld_screen import suite_db  # noqa: F401  (the module fixture of the example suite)

REPO_ROOT = Path(__file__).resolve().parents[1]
CLI = REPO_ROOT / "mace_cli"
HBN_OPT = "hBN_opt.out"
HBN_SP = "hBN_sp.out"


def cli(root, *args):
    e = {k: v for k, v in os.environ.items()
         if k not in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME", "PYTHONPATH")}
    e.update(MACE_SITE_CONFIG=str(Path(root) / "site.toml"), MACE_FOLDER_SETTINGS="none", MPLBACKEND="Agg")
    p = subprocess.run([sys.executable, str(CLI), "--no-banner", *map(str, args)], cwd=str(root), env=e,
                       capture_output=True, text=True, timeout=900)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    return p


def families():
    from mace.properties import rows
    return [f for f, *_ in rows.KEY_RESULTS]


def cell_value(conn, r):
    """A Key result's number as the exports and the filters read it: as stored (a Fermi energy in Hartree, which the
    Key results give in eV)."""
    if r["key"] != "fermi_energy_au":
        return r["value"]
    return conn.execute("SELECT property_value FROM properties WHERE calc_id = ? AND property_name = ?",
                        (r["calc_id"], r["key"])).fetchone()[0]


@pytest.fixture(scope="module")
def suite(suite_db):  # noqa: F811
    return suite_db.parent, suite_db


@pytest.fixture(scope="module")
def view(suite):
    """{material_id: {family: value}}: the primary method's Key results, as the Database view shows them."""
    from mace.properties import rows
    _root, db = suite
    out = {}
    with sqlite3.connect(str(db)) as conn:
        for (mid,) in conn.execute("SELECT material_id FROM materials ORDER BY material_id"):
            out[mid] = {r["family"]: cell_value(conn, r) for r in rows.key_results(conn, mid)["rows"] if r["primary"]}
    assert sum(len(v) for v in out.values()) > 50
    return out


def _export(root, db, tmp_path, *args):
    out = tmp_path / "x.json"
    cli(root, "database", "--action", "export", "--format", "json", "--output", out, "--db-path", db, *args)
    return {r["material_id"]: r for r in json.loads(out.read_text())["data"]}


def test_the_export_writes_the_views_cells(suite, view, tmp_path):
    root, db = suite
    fams = families()
    got = _export(root, db, tmp_path, *[a for f in fams for a in ("--include-property", f)])
    diff = [(mid, f, view[mid].get(f), got[mid].get(f)) for mid in view for f in fams
            if view[mid].get(f) != got[mid].get(f)]
    assert diff == [], f"{len(diff)} cells differ from the view: {diff[:6]}"


def test_the_gui_export_and_the_cli_export_write_one_cell_each(suite, view, tmp_path):
    from mace.gui import db as gui_db
    root, db = suite
    cli_cells = _export(root, db, tmp_path)
    gui_cells = {r["material_id"]: r for r in json.loads(gui_db.export(db, "json"))["data"]}
    assert set(cli_cells) == set(gui_cells)
    with sqlite3.connect(str(db)) as conn:
        record = {r[1] for r in conn.execute("PRAGMA table_info(materials)")} | {"metadata"}
    for mid, r in cli_cells.items():
        cells = {k: v for k, v in r.items() if k not in record}
        assert len(cells) > 20 and cells == {k: v for k, v in gui_cells[mid].items() if k not in record}, mid
    # the column band_gap is the Band gap the view shows (its family "gap": the BAND run's fundamental gap), not the
    # stored key band_gap of an OPT or SP run (F456-213, ruling 14a: the export follows the view)
    gapped = [mid for mid in view if "gap" in view[mid]]
    assert "hBN" in gapped and "diamond" in gapped
    for mid in gapped:
        assert cli_cells[mid]["band_gap"] == gui_cells[mid]["band_gap"] == view[mid]["gap"], mid
    with sqlite3.connect(str(db)) as conn:
        stored = {v for (v,) in conn.execute("SELECT property_value FROM properties WHERE material_id = 'hBN' AND "
                                             "property_name = 'band_gap'")}
    assert view["hBN"]["gap"] not in stored         # the view's gap is not any run's stored key band_gap
    assert cli_cells["hBN"]["method"] == gui_cells["hBN"]["method"]


def _listed(text, ids):
    return {ln.split()[0] for ln in text.splitlines() if ln.split() and ln.split()[0] in ids}


def test_the_filters_read_the_views_cells(suite, view):
    from mace.gui import db as gui_db
    root, db = suite
    checked = 0
    for f in families():
        vals = {mid: v[f] for mid, v in view.items() if isinstance(v.get(f), (int, float))}
        if len(set(vals.values())) < 2:
            continue
        t = statistics.median(sorted(set(vals.values())))
        want = {mid for mid, v in vals.items() if v < t}
        with sqlite3.connect(str(db)) as conn:
            conn.row_factory = sqlite3.Row
            assert gui_db.filter_ids(conn, [f"{f} < {t!r}"]) == want, f
        if f in ("gap", "energy", "zpe", "density"):           # through mace_cli as well
            text = cli(root, "database", "--action", "query", "--filter", f"{f} < {t!r}", "--db-path", db).stdout
            assert _listed(text, set(view)) == want, (f, text[-2000:])
        checked += 1
    assert checked >= 8



def test_the_filters_band_gap_is_the_exports(suite, view, tmp_path):
    """``band_gap`` in a filter is the value the export writes in its ``band_gap`` column (F456-213): the view's
    Band gap (family ``gap``) where the view shows one, else the stored key (the ruling of 2026-11-21: the
    filter follows the view as the export does; VAL-ROUTE's sentence says "exported and filtered"). hBN tells the two
    apart: its view shows the BAND run's 5.98544 eV, its OPT run's last SCF stored 6.1238 eV, so ``band_gap < 6.05``
    lists it only by the view's value."""
    from mace.gui import db as gui_db
    root, db = suite
    exported = {mid: r.get("band_gap") for mid, r in _export(root, db, tmp_path, "--include-property", "band_gap").items()}
    want_of = {mid: (view[mid]["gap"] if isinstance(view[mid].get("gap"), (int, float)) else exported.get(mid))
               for mid in view}
    vals = {mid: v for mid, v in want_of.items() if isinstance(v, (int, float))}
    assert vals["hBN"] == view["hBN"]["gap"] and vals["hBN"] < 6.05, vals.get("hBN")
    for t in sorted({6.05, statistics.median(sorted(set(vals.values())))}):
        want = {mid for mid, v in vals.items() if v < t}
        with sqlite3.connect(str(db)) as conn:
            conn.row_factory = sqlite3.Row
            assert gui_db.filter_ids(conn, [f"band_gap < {t!r}"]) == want, t
        for expr in (f"band_gap < {t!r}", f"band_gap < {t!r} AND formula IS NOT NULL"):     # basic and advanced
            text = cli(root, "database", "--action", "query", "--filter", expr, "--db-path", db).stdout
            assert _listed(text, set(view)) == want, (expr, text[-2000:])

def test_compare_reads_the_views_cells(suite, view):
    root, db = suite
    fams = families()
    doc = json.loads(cli(root, "database", "--action", "compare", "--materials", ",".join(sorted(view)),
                         "--properties", ",".join(fams), "--output-format", "json", "--db-path", db).stdout)
    diff = []
    for mid in view:
        props = doc["materials"][mid]["properties"]
        for f in fams:
            got = props.get(f, {}).get("value")
            if got != view[mid].get(f):
                diff.append((mid, f, view[mid].get(f), got))
    assert diff == [], f"{len(diff)} cells differ from the view: {diff[:6]}"


def test_the_mixed_database_routes_read_the_views_cells(suite, tmp_path):
    """The mixed database of the golden (``tests/test_select_golden.py``: the suite and a newer LAMMPS OPT of diamond):
    the GUI's export and filter and ``compare --materials`` (in process) give the view's cell of every Key result."""
    import shutil
    import test_fix_p3d_rows as P
    from mace.database.analysis.comparison import MaterialComparison
    from mace.database.materials import MaterialDatabase
    from mace.gui import db as gui_db
    from mace.properties import rows
    root = tmp_path / "mixed"
    shutil.copytree(suite[0], root)
    db = root / "materials.db"
    P.stage_lammps(db, "diamond", after=P.later(P.newest(db, "diamond")))
    fams = families()
    with sqlite3.connect(str(db)) as conn:
        ids = [r[0] for r in conn.execute("SELECT material_id FROM materials ORDER BY material_id")]
        view = {mid: {r["family"]: cell_value(conn, r) for r in rows.key_results(conn, mid)["rows"] if r["primary"]}
                for mid in ids}
    from mace.utils import db_export_values
    with sqlite3.connect(str(db)) as conn:
        cells = db_export_values.property_values(conn, ids, fams)
        conn.row_factory = sqlite3.Row
        for f in ("gap", "energy", "density", "a"):
            vals = {m: v[f] for m, v in view.items() if isinstance(v.get(f), (int, float))}
            t = statistics.median(sorted(set(vals.values())))
            assert gui_db.filter_ids(conn, [f"{f} < {t!r}"]) == {m for m, v in vals.items() if v < t}, f
    doc = MaterialComparison(MaterialDatabase(str(db), ase_db_path=str(root / "structures.db"))).compare_materials(
        ids, fams)
    diff = [(m, f) for m in ids for f in fams
            if not (view[m].get(f) == cells.get(m, {}).get(f) == doc["materials"][m]["properties"].get(f, {}).get("value"))]
    assert diff == [], diff[:6]
