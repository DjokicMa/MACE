"""The Database explorer in a browser (Marcus, 2026-11-06, round 57: "do it in 1.1.7"; DB_UX_AUDIT §3), on the example
suite's database built as a user gets it (`mace examples copy` + `mace examples hydrate`), with replayed QE and LAMMPS
runs in the suite folder:

9. Materials → Material page → Calculation page → Back; Enter, Backspace and Alt+arrows; the views' a11y labels;
10. the lineage tree's nodes are the material's calculations (read here with SQL); an inferred edge is dashed with
    "inferred from matching geometry"; the Timeline's order is the runs' own dates;
11. a material with 40 calculations shows the newest per type and method, and "Show All 40";
12. a calculation whose output was deleted still shows all its rows, and its band structure "from the database"; a
    TRANSPORT and a FREQ run whose files are gone draw their transport curves and list their modes from it;
13. no sideways scroll in the Inspector; the Properties table's Unit column inside the pane (DB-14);
14. Compare of two SPs of two methods shows their values and refuses their energies ("not comparable (different
    method)"); its values are `mace database --action compare --calcs A,B --json`'s.

Firefox, and Chromium with MACE_GUI_BROWSER=chromium (CHROMIUM-LANE).
"""
import json
import math
import os
import shutil
import sqlite3
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import pytest

import guiharness as H
import p4util as U
import dbgen

pytestmark = pytest.mark.gui
TESTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TESTS))


def _cli(cwd, *args):
    e = {k: v for k, v in os.environ.items() if k not in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME", "PYTHONPATH")}
    e.update(MACE_SITE_CONFIG=str(cwd / "site.toml"), MACE_FOLDER_SETTINGS="none", XDG_DATA_HOME=str(cwd / "xdg-data"))
    p = subprocess.run([sys.executable, str(H.REPO_ROOT / "mace_cli"), "--no-banner", *args], capture_output=True,
                       text=True, env=e, cwd=str(cwd), timeout=1200)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    return p


def rows(db: Path, sql: str, args=()) -> list:
    with sqlite3.connect(str(db)) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute(sql, args)]


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    import test_db_record as T
    tmp = tmp_path_factory.mktemp("db_explorer")
    root = tmp / "root"
    root.mkdir()
    _cli(root, "examples", "copy", "suite")
    T._code_folder(root / "suite")                     # the replayed QE and LAMMPS runs, in the suite folder
    _cli(root, "examples", "hydrate", "suite")
    dbgen.make(root / "many.db", 1, calcs_per=40, props_per=4)
    a = U.start_app(tmp, width=1280, height=800, root=root)
    try:
        yield a
    finally:
        U.stop_app(a)


DB = "suite/materials.db"


def _open(drv, path=DB):
    U.reset(drv, 1280, 800)
    U.open_doc(drv, path, wait_atoms=False)
    H.wait(drv, "return document.querySelectorAll('#tab-db .dbv-tr[data-id]').length > 0", 60)


def _view(drv):
    return drv.execute_script("const v = document.querySelector('#tab-db .dbx-view:not([hidden])'); return v && v.dataset.view")


def _material(drv, mid):
    _open(drv)
    drv.execute_script(f"document.querySelector('#tab-db .dbv-tr[data-id=\"{mid}\"]').dispatchEvent(new MouseEvent('dblclick', {{bubbles: true}}))")
    H.wait(drv, f"const t = document.querySelector('#tab-db .dbm-title'); return t && t.textContent === '{mid}' && !!document.querySelector('#tab-db .dbm-view')", 30)


# --- 9 ---------------------------------------------------------------------------------------------------------------

def test_materials_material_calculation_and_back(app):
    from selenium.webdriver.common.keys import Keys
    drv, root = app[0], app[2]
    _open(drv)
    # Enter on the focused row opens its Material page (Space selects it)
    drv.execute_script("document.querySelector('#tab-db .dbv-tr[data-id=diamond]').click()")
    H.wait(drv, "return document.activeElement && document.activeElement.dataset.id === 'diamond'", 10)
    U.keys(drv, Keys.ENTER)
    H.wait(drv, "const t = document.querySelector('#tab-db .dbm-title'); return t && t.textContent === 'diamond'", 30)
    assert _view(drv) == "material"
    assert drv.execute_script("return document.querySelector('#tab-db .dbx-crumbs').getAttribute('aria-label')")
    assert drv.execute_script("return document.querySelector('#tab-db .dbm-tree').getAttribute('role')") == "tree"
    # a node: the Calculation page
    drv.execute_script("[...document.querySelectorAll('#tab-db .dbm-node')].find((n) => n.textContent.includes('BAND')).click()")
    H.wait(drv, "const t = document.querySelector('#tab-db .dbc .dbm-title'); return t && /BAND/.test(t.textContent)", 30)
    assert _view(drv) == "calc"
    assert drv.execute_script("return [...document.querySelectorAll('#tab-db .dbc-tabs [role=tab]')].map((t) => t.textContent)") == \
        ["Results", "Plots", "Settings", "Provenance", "Files"]
    crumbs = drv.execute_script("return document.querySelector('#tab-db .dbx-crumbs').textContent")
    assert "materials.db" in crumbs and "diamond" in crumbs and "BAND" in crumbs, crumbs
    # Alt+Left: back to the Material page; Alt+Right: forward again; Backspace: back
    drv.execute_script("document.querySelector('#tab-db .dbc-tabs [role=tab]').focus()")
    U.keys(drv, Keys.ALT, Keys.ARROW_LEFT)
    H.wait(drv, "return document.querySelector('#tab-db .dbx-view[data-view=material]:not([hidden])')", 10)
    drv.execute_script("document.querySelector('#tab-db .dbm-node').focus()")
    U.keys(drv, Keys.ALT, Keys.ARROW_RIGHT)
    H.wait(drv, "return document.querySelector('#tab-db .dbx-view[data-view=calc]:not([hidden])')", 10)
    drv.execute_script("document.querySelector('#tab-db .dbc-tabs [role=tab]').focus()")
    U.keys(drv, Keys.BACKSPACE)
    H.wait(drv, "return document.querySelector('#tab-db .dbx-view[data-view=material]:not([hidden])')", 10)
    U.keys(drv, Keys.BACKSPACE)
    H.wait(drv, "return document.querySelector('#tab-db .dbx-view[data-view=table]:not([hidden])')", 10)
    U.no_errors(drv)


# --- 10 --------------------------------------------------------------------------------------------------------------

def test_lineage_nodes_and_timeline(app):
    drv, root = app[0], app[2]
    db = root / DB
    _material(drv, "diamond")
    drv.execute_script("document.querySelector('#tab-db [data-act=show]').value = 'all'; "
                       "document.querySelector('#tab-db [data-act=show]').dispatchEvent(new Event('change', {bubbles: true}))")
    H.wait(drv, "return document.querySelector('#tab-db [data-act=show]').value === 'all'", 10)
    shown = drv.execute_script("return [...document.querySelectorAll('#tab-db .dbm-tree .dbm-node')].map((n) => n.dataset.calc)")
    want = [r["calc_id"] for r in rows(db, "SELECT calc_id FROM calculations WHERE material_id = 'diamond'")]
    by_code = {r["code"]: r["n"] for r in rows(db, "SELECT code, count(*) AS n FROM calculations WHERE material_id = 'diamond' "
                                                  "GROUP BY code")}
    # diamond's CRYSTAL archetype runs and its QE (SP, OPT) and LAMMPS (SP, OPT, MD) example cells
    assert sorted(shown) == sorted(want) and by_code == {"crystal": 18, "qe": 2, "lammps": 3} and len(want) == 23
    inferred = rows(db, "SELECT calc_id FROM calculations WHERE material_id = 'diamond' AND flags_json LIKE '%inferred%'")
    assert inferred
    edges = drv.execute_script("""return [...document.querySelectorAll('#tab-db .dbm-edge.inferred')].map((e) =>
        [getComputedStyle(e).borderTopStyle, e.title, e.parentElement.querySelector('.dbm-node').dataset.calc])""")
    assert {e[2] for e in edges} == {r["calc_id"] for r in inferred}
    assert all(s == "dashed" and t == "inferred from matching geometry" for s, t, _ in edges), edges
    drv.execute_script("document.querySelector('#tab-db [data-mode=timeline]').click()")
    H.wait(drv, "return document.querySelectorAll('#tab-db .dbm-order li').length > 0", 10)
    order = drv.execute_script("return [...document.querySelectorAll('#tab-db .dbm-order li')].map((l) => l.dataset.calcOrder)")
    dated = rows(db, "SELECT calc_id, ifnull(started_at, completed_at) AS t FROM calculations WHERE material_id = 'diamond' "
                     "AND ifnull(started_at, completed_at) IS NOT NULL")
    by_t = [r["calc_id"] for r in sorted(dated, key=lambda r: (r["t"], order.index(r["calc_id"])))]
    assert order == by_t
    drv.execute_script("document.querySelector('#tab-db [data-mode=lineage]').click()")
    U.no_errors(drv)


# --- 11 --------------------------------------------------------------------------------------------------------------

def test_forty_calculations_fold(app):
    drv, root = app[0], app[2]
    db = root / "many.db"
    (m,) = rows(db, "SELECT material_id FROM materials")
    types = {r["calc_type"] for r in rows(db, "SELECT calc_type FROM calculations")}
    assert len(rows(db, "SELECT calc_id FROM calculations")) == 40
    _open(drv, "many.db")
    drv.execute_script(f"document.querySelector('#tab-db .dbv-tr[data-id=\"{m['material_id']}\"]').dispatchEvent(new MouseEvent('dblclick', {{bubbles: true}}))")
    H.wait(drv, "return document.querySelectorAll('#tab-db .dbm-view [data-calc]').length > 0", 30)
    shown = drv.execute_script("return new Set([...document.querySelectorAll('#tab-db .dbm-view tr[data-calc], #tab-db .dbm-view .dbm-node')].map((x) => x.dataset.calc)).size")
    # one per type and method, the newest finished run leading; a newer run that did not finish is a row of its own
    # (UXR2-h2 row 1)
    from mace.gui import db as gdb
    from mace.properties import rows as R
    groups = {}
    for c in gdb.read(db, lambda conn: R.calculations(conn, m["material_id"])):
        groups.setdefault((c["type_label"], c["method"], c["code"]), []).append(c["status"])
    want = sum(1 + len(st) - 1 - max((i for i, s in enumerate(st) if s == "completed"), default=len(st) - 1)
               for st in groups.values())
    assert shown == want and len(groups) >= len(types), (shown, want, groups)
    assert drv.execute_script("return document.querySelector('#tab-db [data-act=showall]').textContent") == "Show All 40"
    drv.execute_script("document.querySelector('#tab-db [data-act=showall]').click()")
    H.wait(drv, "return new Set([...document.querySelectorAll('#tab-db .dbm-view tr[data-calc], #tab-db .dbm-view .dbm-node')].map((x) => x.dataset.calc)).size === 40", 10)


# --- 12 --------------------------------------------------------------------------------------------------------------

def test_a_run_whose_output_is_gone(app, tmp_path):
    drv, root = app[0], app[2]
    db = root / DB
    (c,) = rows(db, "SELECT calc_id, output_file FROM calculations WHERE output_file LIKE '%diamond_band.out'")
    stored = rows(db, "SELECT property_name FROM properties WHERE calc_id = ? UNION ALL SELECT property_name FROM "
                      "property_blobs WHERE calc_id = ?", (c["calc_id"], c["calc_id"]))
    folder = (root / "suite" / c["output_file"]).parent
    kept = tmp_path / "kept"
    shutil.copytree(folder, kept)
    for f in list(folder.iterdir()):
        if f.is_file():
            f.unlink()
    try:
        _material(drv, "diamond")
        drv.execute_script(f"document.querySelector('#tab-db .dbm-view [data-calc=\"{c['calc_id']}\"]').click()")
        H.wait(drv, "return document.querySelectorAll('#tab-db .dbc .prp-table tr[data-name]').length > 0", 30)
        names = drv.execute_script("return [...document.querySelectorAll('#tab-db .dbc .prp-table tr[data-name]')].map((t) => t.dataset.name)")
        # every stored name is a row, but the twins merged into another row (the same quantity in another unit)
        st, _, doc = U.req(app[1], f"api/properties/run?db={DB}&calc={c['calc_id']}")
        twins = {r["name"] for r in doc["rows"] if r.get("merged_into")}
        from mace.utils import property_keys
        want = {r["property_name"] for r in property_keys.normalize_rows(
            [dict(r, calc_id=c["calc_id"], material_id="diamond") for r in stored])} - twins
        assert set(names) == want and len(want) > 30, sorted(set(names) ^ want)
        assert "the output is not in this folder" in \
            drv.execute_script("return document.querySelector('#tab-db .dbc-count').textContent")
        drv.execute_script("document.querySelector('#tab-db [data-tab=Plots]').click()")
        H.wait(drv, "const s = document.querySelector('#tab-db .dbc-plot[data-kind=band]'); return s && s.dataset.source", 60)
        assert drv.execute_script("return document.querySelector('#tab-db .dbc-plot[data-kind=band]').dataset.source") == "database"
        assert drv.execute_script("return document.querySelector('#tab-db .dbc-plot[data-kind=band] .dbc-src').textContent") == "from the database"
    finally:
        for f in kept.iterdir():
            shutil.copyfile(f, folder / f.name)


def test_transport_and_modes_drawn_from_the_database(app, tmp_path):
    """A TRANSPORT and a FREQ run whose folders are emptied: the Plots tab draws the transport curves and lists the
    normal modes "from the database" (the stored arrays: as many modes as the stored mode table)."""
    drv, root = app[0], app[2]
    db = root / DB
    for name, kind in (("diamond_transport.out", "transport"), ("diamond_freq.out", "modes")):
        (c,) = rows(db, "SELECT calc_id, output_file FROM calculations WHERE output_file LIKE ?", ("%" + name,))
        folder = (root / "suite" / c["output_file"]).parent
        kept = tmp_path / name
        shutil.copytree(folder, kept)
        for f in list(folder.iterdir()):
            if f.is_file():
                f.unlink()
        try:
            _calc_page(drv, c["calc_id"])
            drv.execute_script("document.querySelector('#tab-db [data-tab=Plots]').click()")
            sel = f"#tab-db .dbc-plot[data-kind={kind}]"
            H.wait(drv, f"const s = document.querySelector('{sel}'); return s && s.dataset.traces", 60)
            assert drv.execute_script(f"return document.querySelector('{sel}').dataset.source") == "database"
            assert drv.execute_script(f"return document.querySelector('{sel} .dbc-src').textContent") == "from the database"
            if kind == "transport":
                assert int(drv.execute_script(f"return document.querySelector('{sel}').dataset.traces")) >= 1
                assert drv.execute_script(f"return document.querySelectorAll('{sel} .dbc-fig .scatterlayer .trace').length") >= 1
            else:
                from mace.database import arrays as A
                with sqlite3.connect(str(db)) as conn:
                    n = len(A.load(conn, c["calc_id"], "modes_table").values)
                assert n == 6          # diamond: 2 atoms, 3 modes each
                assert drv.execute_script(f"return document.querySelectorAll('{sel} .dbc-modes tbody tr').length") == n
        finally:
            for f in kept.iterdir():
                if f.is_file():
                    shutil.copyfile(f, folder / f.name)


def test_layout_details(app):
    """What the captures showed and the explorer now does: a DOS plot's legend lies inside its figure; a file's kind
    reads in words; the Band gap header fits its column at 1920 x 1080; a Key result value keeps one line in the Material
    page's Table at 1280 x 800; the timeline spreads diamond's runs (its OPT finished 2026-01-10, every other run
    2026-10-22 to 2026-10-23: examples/suite/2-dense-3d/diamond/*/ outputs) across the lane, the months between them
    a short break labeled "9 months"."""
    drv, root = app[0], app[2]
    db = root / DB
    # the Band gap header at 1920 x 1080: its label is not cut
    U.reset(drv, 1920, 1080)
    U.open_doc(drv, DB, wait_atoms=False)
    H.wait(drv, "return document.querySelectorAll('#tab-db .dbv-tr[data-id]').length > 0", 60)
    cut = drv.execute_script("""const th = [...document.querySelectorAll('#tab-db .dbv-th')].find((t) => t.textContent.trim() === 'Band gap (eV)');
        const l = th.querySelector('.dbv-lab'); return [l.scrollWidth, l.clientWidth]""")
    assert cut[0] <= cut[1], cut
    # the timeline and the Table at 1280 x 800
    _material(drv, "diamond")
    drv.execute_script("document.querySelector('#tab-db [data-mode=timeline]').click()")
    H.wait(drv, "return document.querySelectorAll('#tab-db .dbm-bar').length > 0", 10)
    xs, gaps = drv.execute_script("""const out = []; for (const b of document.querySelectorAll('#tab-db .dbm-bar')) {
          const lane = b.parentElement.getBoundingClientRect(), r = b.getBoundingClientRect();
          out.push((r.left - lane.left) / lane.width); }
        return [out.sort((a, b) => a - b), [...document.querySelectorAll('#tab-db .dbm-gap-l')].map((g) => g.textContent)]""")
    # CRYSTAL 16, QE 2, LAMMPS 3 bars; across the lane. The timeline draws the newest run per type and method
    # (material.js), and diamond's three CHARGE+POTENTIAL / B3LYP-D3BJ runs are one group: 18 CRYSTAL runs, 16 bars
    assert len(xs) == 16 + 2 + 3 and xs[-1] - xs[0] > 0.6, xs
    assert max(b - a for a, b in zip(xs, xs[1:])) < 0.5, xs        # no jump wider than half the lane
    # the CRYSTAL runs, then the QE cells, dated by their outputs (SP 2026-11-16, OPT's SLURM job 2026-11-18); the
    # LAMMPS cells are dated by their files' time at the build (a LAMMPS log has no date), so a build more than a day
    # after the OPT job adds one more break, its length as the timeline draws it (material.js timeAxis: stretches
    # split past a day idle, each padded by an hour)
    day = 24 * 3600
    (opt_end,) = [r["completed_at"] for r in rows(db, "SELECT completed_at FROM calculations WHERE material_id = 'diamond' "
                                                    "AND code = 'qe' AND calc_type = 'OPT'")]
    lmp = min(r["started_at"] for r in rows(db, "SELECT started_at FROM calculations WHERE material_id = 'diamond' "
                                                "AND code = 'lammps'"))
    idle = (datetime.fromisoformat(lmp) - datetime.fromisoformat(opt_end)).total_seconds()
    tail = [f"{math.floor((idle - 2 * 3600) / day + 0.5)} days"] if idle > day else []
    assert gaps == ["9 months", "23 days", "2 days"] + tail, (gaps, opt_end, lmp)
    drv.execute_script("document.querySelector('#tab-db [data-mode=table]').click()")
    H.wait(drv, "return document.querySelectorAll('#tab-db .dbm-table td.c-key .nw').length > 0", 10)
    lines = drv.execute_script("return [...document.querySelectorAll('#tab-db .dbm-table td.c-key .nw')].map((s) => [s.textContent, s.getClientRects().length])")
    assert lines and all(n == 1 for _, n in lines), lines
    assert drv.execute_script("const m = document.querySelector('#tab-db .dbx-view[data-view=material]'); return m.scrollWidth <= m.clientWidth")
    drv.execute_script("document.querySelector('#tab-db [data-mode=lineage]').click()")
    # a DOSS run: its kinds in words and its legend inside the figure
    (c,) = rows(db, "SELECT calc_id FROM calculations WHERE output_file LIKE '%diamond_doss.out'")
    _calc_page(drv, c["calc_id"])
    drv.execute_script("document.querySelector('#tab-db [data-tab=Files]').click()")
    kinds = drv.execute_script("return [...document.querySelectorAll('#tab-db .dbc-files tbody tr td:nth-child(2)')].map((t) => t.textContent)")
    assert kinds and set(kinds) <= {"input", "output", "data"} and "output" in kinds, kinds
    drv.execute_script("document.querySelector('#tab-db [data-tab=Plots]').click()")
    sel = "#tab-db .dbc-plot[data-kind=dos]"
    H.wait(drv, f"const s = document.querySelector('{sel}'); return s && s.dataset.traces && s.querySelector('.legend')", 60)
    # the plot document's builder places a DOS's legend: inside the frame where it covers no curve, else beside it;
    # either way inside the figure
    legend, fig = drv.execute_script(f"""const f = document.querySelector('{sel} .dbc-fig');
        const l = f.querySelector('.legend').getBoundingClientRect(), p = f.getBoundingClientRect();
        return [[l.left, l.top, l.right, l.bottom], [p.left, p.top, p.right, p.bottom]]""")
    assert fig[0] - 1 <= legend[0] and fig[1] - 1 <= legend[1] and legend[2] <= fig[2] + 1 and legend[3] <= fig[3] + 1, \
        (legend, fig)
    U.no_errors(drv)


# --- 13 --------------------------------------------------------------------------------------------------------------

def _calc_page(drv, calc_id):
    """The Calculation page of ``calc_id``, from the Calculations view (double-click its row)."""
    # the list is drawn again when the view opens: empty it first, so the row double-clicked is the new one
    drv.execute_script("const b = document.querySelector('#tab-db .dbl-table tbody'); if (b) b.innerHTML = ''; "
                       "document.querySelector('#tab-db [data-seg=calcs]').click()")
    H.wait(drv, f"return !!document.querySelector('#tab-db .dbl-table tr[data-calc=\"{calc_id}\"]')", 30)
    drv.execute_script(f"document.querySelector('#tab-db .dbl-table tr[data-calc=\"{calc_id}\"]').dispatchEvent(new MouseEvent('dblclick', {{bubbles: true}}))")
    H.wait(drv, "return !!document.querySelector('#tab-db .dbx-view[data-view=calc]:not([hidden]) .dbc-tabs')", 30)
    drv.execute_script("document.querySelector('#tab-db [data-tab=Results]').click()")      # the page keeps the last tab
    try:
        H.wait(drv, "return document.querySelector('#tab-db .dbx-view[data-view=calc]:not([hidden])') && "
                    "document.querySelectorAll('#tab-db .dbc .prp-table tr[data-name], #tab-db .dbc .dbc-body p.muted').length > 0", 30)
    except AssertionError:
        raise AssertionError((calc_id, drv.execute_script(
            "return [document.querySelector('#tab-db .dbx-view:not([hidden])').dataset.view, "
            "document.querySelector('#tab-db .dbc').innerText.slice(0, 300), "
            "[...document.querySelectorAll('#toasts .msg')].map((m) => m.textContent)]"))) from None


def test_no_sideways_scroll_and_the_unit_column_in_the_pane(app):
    drv, root = app[0], app[2]
    db = root / DB
    _open(drv)
    drv.execute_script("document.querySelector('#tab-db .dbv-tr[data-id=diamond]').click()")
    H.wait(drv, "return !!document.querySelector('#inspector .dbd-keys')", 30)
    sw, cw = drv.execute_script("const i = document.querySelector('#inspector'); return [i.scrollWidth, i.clientWidth]")
    assert sw <= cw + 1, (sw, cw)
    # every run's Results (the Properties tab's table): the Unit column's left edge inside the pane
    bad = []
    for c in rows(db, "SELECT calc_id FROM calculations ORDER BY calc_id"):
        _calc_page(drv, c["calc_id"])
        got = drv.execute_script("""const t = document.querySelector('#tab-db .dbc .prp-table'); if (!t) return null;
            const pane = document.querySelector('#tab-db .dbx-view[data-view=calc]').getBoundingClientRect();
            const u = t.querySelector('thead th:nth-child(3)').getBoundingClientRect(); return [u.left, pane.right]""")
        if got and got[0] >= got[1]:
            bad.append((c["calc_id"], got))
    assert not bad, bad
    # the bottom Properties tab of a BAND and a TRANSPORT run (the audit's DB-14 captures): Unit inside the pane
    drv.execute_script("document.querySelector('.shell').style.setProperty('--h-bottom', '360px')")
    for run in ("suite/2-dense-3d/diamond/BAND/diamond_band.out", "suite/2-dense-3d/diamond/TRANSPORT/diamond_transport.out"):
        U.open_doc(drv, run, wait_atoms=False)
        drv.execute_script("document.querySelector('.bottom-tab[data-bottom=properties]').click()")
        H.wait(drv, "return document.querySelectorAll('.bottom-pane.properties .prp-table tr[data-name]').length > 0", 60)
        left, right = drv.execute_script("""const p = document.querySelector('.bottom-pane.properties').getBoundingClientRect();
            const u = document.querySelector('.bottom-pane.properties .prp-table thead th:nth-child(3)').getBoundingClientRect();
            return [u.left, p.right]""")
        assert left < right, (run, left, right)
    U.no_errors(drv)


# --- 14 --------------------------------------------------------------------------------------------------------------

def test_compare_refuses_energies_across_methods(app):
    from selenium.common.exceptions import StaleElementReferenceException
    from selenium.webdriver.common.action_chains import ActionChains
    from selenium.webdriver.common.keys import Keys
    drv, root = app[0], app[2]
    db = root / DB
    sps, n = (rows(db, f"SELECT calc_id, method_fingerprint, code FROM calculations WHERE calc_type = 'SP' AND code {op} AND material_id IN ('diamond', 'hBN')") for op in ("= 'crystal'", "!= 'crystal'"))
    assert len(sps) == 2 and sorted(r["code"] for r in n) == ["lammps"] * 2 + ["qe"] * 2 and sps[0]["method_fingerprint"] != sps[1]["method_fingerprint"]
    _open(drv)
    drv.execute_script("document.querySelector('#tab-db [data-seg=calcs]').click()")
    for c in sps:
        H.wait(drv, f"return !!document.querySelector('#tab-db .dbl-table tr[data-calc=\"{c['calc_id']}\"]')", 30)
        for attempt in range(5):            # the list may be drawn again once its page finishes loading
            try:
                row = drv.find_element("css selector", f"#tab-db .dbl-table tr[data-calc=\"{c['calc_id']}\"]")
                drv.execute_script("arguments[0].scrollIntoView({block: 'center'})", row)
                ActionChains(drv).key_down(Keys.CONTROL).click(row).key_up(Keys.CONTROL).perform()
                break
            except StaleElementReferenceException:    # drawn again: wait for the new row, then try it
                H.wait(drv, f"return !!document.querySelector('#tab-db .dbl-table tr[data-calc=\"{c['calc_id']}\"]')", 30)
    H.wait(drv, "return !document.querySelector('#tab-db .dbl-cmp').disabled", 10)
    drv.execute_script("document.querySelector('#tab-db .dbl-cmp').click()")
    H.wait(drv, "return document.querySelectorAll('#tab-db .dbcmp-table tr[data-name]').length > 0", 30)
    refused = drv.execute_script("""return [...document.querySelectorAll('#tab-db .dbcmp-table td')].filter((t) =>
        t.textContent === 'not comparable (different method)').length""")
    assert refused == 0     # UXR2-i1 row 3: no energy row is compared across methods; the CLI's note says so
    ids = drv.execute_script("return [...document.querySelectorAll('#tab-db .dbcmp-table thead [data-calc]')].map((b) => b.dataset.calc)")
    p = subprocess.run([sys.executable, str(H.REPO_ROOT / "mace_cli"), "--no-banner", "database", "--action", "compare",
                        "--calcs", ",".join(ids), "--json", "--db-path", str(db)], capture_output=True, text=True,
                       cwd=str(root), timeout=600,
                       env={k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "COLORTERM", "TERM")})
    cli = json.loads(p.stdout)
    assert cli["energy_note"], cli
    gui = drv.execute_script("""return [...document.querySelectorAll('#tab-db .dbcmp-table tr[data-name]')].map((tr) =>
        [tr.dataset.name, [...tr.querySelectorAll('td')].map((t) => t.textContent)])""")
    want = [[r["name"], ["not comparable (different method)" if r["energy"] and not cli["energies_comparable"]
                         else (v if v not in (None, "") else "—") for v in r["values"]]] for r in cli["rows"]]
    assert gui == want
    U.no_errors(drv)
