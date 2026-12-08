"""The Database explorer's Material page in a browser (UXR2-h, sitting 2), on the example suite's database built as
a user gets it (``mace examples copy`` + ``mace examples hydrate``, with the replayed QE and LAMMPS runs), at 1280 x
800; Firefox, and Chromium with MACE_GUI_BROWSER=chromium.

row 1   "newest per type and method" never folds a finished run under a newer failed one; the Table view says "× N";
row 14  a failed run's node says "Failed: out of memory" (the payload's error_text);
row 5   Key results: no method on the primary method's rows, a, b and c in one row from one run, one line each at
        1280, every other method's rows under one closed "Other methods (N)" that Enter opens;
row 7   a check box before each node and in each table row: keyboard only, two runs to Compare; a seventh refused;
        the arrival from a Calculation page checks its run and says what is next;
row 10  the Timeline's bars: their list number, the status color, 14 px at least, no two overlapping in a lane;
row 2   the Inspector follows the view (a calculation shown there goes when the view changes);
row 16  an academic model's run: the chip on that run alone, the method filter lists the method once, License ›
        Academic lists its material alone;
row 17  a LAMMPS minimization's node reads "Geometry optimization (OPT)", its Table cell "OPT".
"""
import re
import sys
from pathlib import Path

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
TESTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TESTS))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_uxr2_h1_api import _cli, with_failed_run  # noqa: E402
from test_uxr2_h1_explorer_e2e import _open  # noqa: E402
from test_uxr2_h2_api import with_academic_run  # noqa: E402

STATIC = H.REPO_ROOT / "mace" / "gui" / "static"
DB = "suite/materials.db"
FAIL = "fail/materials.db"
ACAD = "acad/materials.db"
FAILED_ID = "diamond_SP_failed_uxr2h"
ACAD_ID = "diamond_SP_academic_uxr2h"


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    import test_db_record as T
    tmp = tmp_path_factory.mktemp("uxr2_h2")
    root = tmp / "root"
    root.mkdir()
    _cli(root, "examples", "copy", "suite")
    T._code_folder(root / "suite")
    _cli(root, "examples", "hydrate", "suite")
    with_failed_run(root / DB, root / FAIL)
    with_academic_run(root / DB, root / ACAD)
    a = U.start_app(tmp, width=1280, height=800, root=root)
    try:
        yield a
    finally:
        U.stop_app(a)


def _material(drv, mid="diamond", mode=None):
    drv.execute_script("window.__mace.dbView.openMaterial(arguments[0])", mid)
    H.wait(drv, "const t = document.querySelector('#tab-db .dbm-title'); return t && t.textContent === arguments[0] && "
                "document.querySelectorAll('#tab-db .dbm-view [data-calc]').length > 0", 30, mid)
    if mode:
        drv.execute_script("document.querySelector(`#tab-db [data-mode=${arguments[0]}]`).click()", mode)
        H.wait(drv, "return document.querySelector(`#tab-db [data-mode=${arguments[0]}]`).getAttribute('aria-selected') === 'true'",
               10, mode)


def _calcs(root, db, mid="diamond"):
    from mace.gui import db as gdb
    from mace.properties import rows as R
    return gdb.read(root / db, lambda conn: R.calculations(conn, mid))


# --- rows 1, 14 ------------------------------------------------------------------------------------------------------

def test_a_newer_failed_run_never_hides_the_finished_one(app):
    drv, root = app[0], app[2]
    _open(drv, FAIL)
    _material(drv)
    calcs = _calcs(root, FAIL)
    failed = next(c for c in calcs if c["calc_id"] == FAILED_ID)
    done = [c for c in calcs if c["calc_type"] == "SP" and c["code"] == "crystal" and c["method"] == failed["method"]
            and c["status"] == "completed"]
    assert done, calcs
    shown = drv.execute_script("return [...document.querySelectorAll('#tab-db .dbm-view .dbm-node')].map((n) => n.dataset.calc)")
    U.shot(drv, "uxr2_h2_lineage_failed_newer")
    assert FAILED_ID in shown and done[-1]["calc_id"] in shown, shown
    assert drv.execute_script("return document.querySelector('#tab-db [data-act=show]').value") == "newest"
    words = drv.execute_script(f"return document.querySelector('#tab-db .dbm-node[data-calc={FAILED_ID}] .bad').textContent")
    assert words == "Failed: out of memory", words
    if len(done) > 1:            # the older finished runs fold under the newest one, said "× N"
        lead = drv.execute_script(f"return document.querySelector('#tab-db .dbm-node[data-calc=\"{done[-1]['calc_id']}\"] b').textContent")
        assert f"× {len(done)}" in lead, lead
    _material(drv, mode="table")
    rows = drv.execute_script("return [...document.querySelectorAll('#tab-db .dbm-table tbody tr')].map((r) => [r.dataset.calc, "
                              "r.children[1].innerText.trim()])")
    got = dict(rows)
    assert FAILED_ID in got and done[-1]["calc_id"] in got, rows
    if len(done) > 1:
        assert got[done[-1]["calc_id"]] == f"SP × {len(done)}", got
    _material(drv, mode="lineage")
    U.no_errors(drv)


# --- row 5 -----------------------------------------------------------------------------------------------------------

def test_key_results_lead_with_the_primary_method(app):
    from selenium.webdriver.common.keys import Keys
    from mace.gui import db as gdb
    from mace.properties import rows as R
    drv, root = app[0], app[2]
    _open(drv)
    _material(drv)
    keys = gdb.read(root / DB, lambda conn: R.key_results(conn, "diamond"))
    others = {r["method"] for r in keys["rows"] if not r["primary"]}
    got = drv.execute_script("""const own = [...document.querySelectorAll('#tab-db .dbm-card table.dbm-keys:not(.dbm-keys-other) tr')];
      const d = document.querySelector('#tab-db .dbm-other');
      return {own: own.map((tr) => [tr.dataset.family, tr.querySelector('th').innerText.trim(), tr.querySelector('.dbm-src').innerText.trim(),
          (() => { const g = document.createRange(); g.selectNodeContents(tr.querySelector('.dbm-src'));
            return new Set([...g.getClientRects()].map((x) => Math.round(x.top))).size; })(), Math.round(tr.getBoundingClientRect().height)]),
        open: d && d.open, summary: d && d.querySelector('summary').textContent,
        other: [...document.querySelectorAll('#tab-db .dbm-keys-other tr')].length}""")
    U.shot(drv, "uxr2_h2_key_results")
    primary = keys["method"]
    assert got["own"] and all(not primary or primary not in r[2] for r in got["own"]), got
    assert all(re.fullmatch(r"\d{4}-\d{2}-\d{2}", r[2]) for r in got["own"]), got
    abc = [r for r in got["own"] if r[0] == "a,b,c"]
    one_run = {r["family"]: r["calc_id"] for r in keys["rows"] if r["primary"] and r["family"] in "abc"}
    if len(set(one_run.values())) == 1 and len(one_run) == 3:
        assert abc and abc[0][1] == "a, b, c (primitive)", got
    # the date and method never wrap a row to two lines at 1280
    assert all(r[3] == 1 for r in got["own"]), got
    assert got["open"] is False and got["summary"] == f"Other methods ({len(others)})", got
    assert got["other"] >= len(others)
    drv.execute_script("document.querySelector('#tab-db .dbm-other summary').focus()")
    U.keys(drv, Keys.ENTER)
    H.wait(drv, "return document.querySelector('#tab-db .dbm-other').open", 5)
    shown = drv.execute_script("return [...document.querySelectorAll('#tab-db .dbm-keys-other tr')].filter((r) => r.offsetParent !== null).length")
    assert shown == got["other"]
    U.no_errors(drv)


# --- row 7 -----------------------------------------------------------------------------------------------------------

def _active(drv):
    return drv.execute_script("const a = document.activeElement; return a ? [a.className, a.dataset.pick || a.dataset.calc || '', "
                              "a.textContent.trim()] : null")


def test_two_runs_to_compare_by_keyboard_alone(app):
    from selenium.webdriver.common.keys import Keys
    drv = app[0]
    _open(drv)
    _material(drv, mode="lineage")
    shape = drv.execute_script("""const li = document.querySelector('#tab-db .dbm-tree li');
      const box = li.querySelector(':scope > .dbm-pick'), node = li.querySelector(':scope > .dbm-node');
      return {box: !!box, before: !!box && !!node && box.compareDocumentPosition(node) === Node.DOCUMENT_POSITION_FOLLOWING,
        inside: !!li.querySelector('.dbm-node .dbm-pick, .dbm-node input'), pressed: node.getAttribute('aria-pressed'),
        role: li.getAttribute('role')}""")
    assert shape == {"box": True, "before": True, "inside": False, "pressed": None, "role": "treeitem"}, shape
    drv.execute_script("document.querySelector('#tab-db .dbm-title').focus()")
    for _i in range(80):
        U.keys(drv, Keys.TAB)
        if "dbm-pick" in _active(drv)[0]:
            break
    first = _active(drv)
    assert "dbm-pick" in first[0], first
    U.keys(drv, Keys.SPACE)
    U.keys(drv, Keys.TAB)
    second = _active(drv)
    assert "dbm-pick" in second[0] and second[1] != first[1], second
    U.keys(drv, Keys.SPACE)
    assert drv.execute_script("return window.__mace.dbView && document.querySelectorAll('#tab-db .dbm-pick:checked').length") == 2
    for _i in range(120):
        U.keys(drv, Keys.SHIFT, Keys.TAB)
        if "dbm-cmp" in _active(drv)[0]:
            break
    cmp = _active(drv)
    assert "dbm-cmp" in cmp[0] and cmp[2] == "Compare (2)", cmp
    U.keys(drv, Keys.ENTER)
    H.wait(drv, "return document.querySelectorAll('#tab-db .dbcmp-table thead [data-calc]').length === 2", 30)
    ids = drv.execute_script("return [...document.querySelectorAll('#tab-db .dbcmp-table thead [data-calc]')].map((b) => b.dataset.calc)")
    assert sorted(ids) == sorted([first[1], second[1]]), ids
    U.no_errors(drv)


def test_a_seventh_run_is_refused_and_ctrl_click_still_selects(app):
    drv = app[0]
    _open(drv)
    _material(drv, mode="table")
    drv.execute_script("document.querySelector('#tab-db [data-act=show]').value = 'all'; "
                       "document.querySelector('#tab-db [data-act=show]').dispatchEvent(new Event('change', {bubbles: true}))")
    H.wait(drv, "return document.querySelectorAll('#tab-db .dbm-table .dbm-pick').length > 7", 10)
    got = drv.execute_script("""const boxes = [...document.querySelectorAll('#tab-db .dbm-table .dbm-pick')];
      for (const b of boxes.filter((x) => x.checked)) b.click();          // what an earlier case checked
      for (const b of boxes.slice(0, 7)) b.click();
      return {checked: boxes.filter((b) => b.checked).length, seventh: boxes[6].checked,
        note: document.querySelector('#tab-db .dbm-note').textContent, cmp: document.querySelector('#tab-db .dbm-cmp').textContent.trim(),
        view: window.__mace.dbView.view().view}""")
    assert got == {"checked": 6, "seventh": False, "note": "Compare takes up to 6 runs.", "cmp": "Compare (6)",
                   "view": "material"}, got
    # Ctrl-click a node keeps selecting (and unselecting) as before
    _material(drv, mode="lineage")
    drv.execute_script("""const n = document.querySelector('#tab-db .dbm-node');
      n.dispatchEvent(new MouseEvent('click', {bubbles: true, ctrlKey: true}))""")
    sel = drv.execute_script("const n = document.querySelector('#tab-db .dbm-node'); return [n.classList.contains('sel'), "
                             "n.parentElement.querySelector(':scope > .dbm-pick').checked, window.__mace.dbView.view().view]")
    assert sel[2] == "material" and sel[0] == sel[1], sel
    U.no_errors(drv)


def test_the_calculation_page_s_compare_arrives_with_its_run_checked(app):
    drv, root = app[0], app[2]
    _open(drv)
    calc = next(c for c in _calcs(root, DB) if c["calc_type"] == "BAND")["calc_id"]
    drv.execute_script("window.__mace.dbView.compareWith(arguments[0], 'diamond')", calc)
    H.wait(drv, "const t = document.querySelector('#tab-db .dbm-title'); return t && t.textContent === 'diamond' && "
                "document.querySelectorAll('#tab-db .dbm-pick').length > 0", 30)
    got = drv.execute_script("return {checked: [...document.querySelectorAll('#tab-db .dbm-pick:checked')].map((b) => b.dataset.pick), "
                             "note: document.querySelector('#tab-db .dbm-note').textContent, "
                             "disabled: document.querySelector('#tab-db .dbm-cmp').disabled}")
    assert got == {"checked": [calc], "note": "Check one to five more runs, then Compare.", "disabled": True}, got
    U.no_errors(drv)


# --- row 10 ----------------------------------------------------------------------------------------------------------

def test_the_timeline_bars_are_numbered_colored_and_never_overlap(app):
    drv = app[0]
    for path in (DB, FAIL):
        _open(drv, path)
        _material(drv, mode="timeline")
        drv.execute_script("document.querySelector('#tab-db [data-act=show]').value = 'all'; "
                           "document.querySelector('#tab-db [data-act=show]').dispatchEvent(new Event('change', {bubbles: true}))")
        H.wait(drv, "return document.querySelectorAll('#tab-db .dbm-bar').length > 0", 10)
        got = drv.execute_script("""const order = [...document.querySelectorAll('#tab-db .dbm-order li')].map((l) => l.dataset.calcOrder);
          const tok = (v) => { const p = document.createElement('span'); p.style.color = `var(${v})`; document.body.appendChild(p);
            const c = getComputedStyle(p).color; p.remove(); return c; };
          const lanes = [...document.querySelectorAll('#tab-db .dbm-lane-b')].map((l) => [...l.querySelectorAll('.dbm-bar')].map((b) => {
            const r = b.getBoundingClientRect(), n = b.querySelector('.dbm-bar-n'), nr = n.getBoundingClientRect();
            return {id: b.dataset.calc, n: n.textContent, l: r.left, r: r.right, t: r.top, b: r.bottom, w: r.width,
              color: getComputedStyle(b).borderTopColor, status: [...b.classList].find((c) => c !== 'dbm-bar' && c !== 'n-out'),
              fits: nr.left >= r.left - 0.5 && nr.right <= r.right + 0.5, out: b.classList.contains('n-out')};
          }));
          return {order, lanes, ok: tok('--success'), bad: tok('--danger')}""")
        U.shot(drv, f"uxr2_h2_timeline_{path.split('/')[0]}")
        bars = [b for lane in got["lanes"] for b in lane]
        assert sorted(b["id"] for b in bars) == sorted(got["order"]), got
        for b in bars:
            assert b["n"] == str(got["order"].index(b["id"]) + 1), b
            assert b["w"] >= 13.5, b
            assert b["fits"] or b["out"], b              # inside when it fits, else beside
            if b["status"] == "completed":
                assert b["color"] == got["ok"], b
            if b["status"] == "failed":
                assert b["color"] == got["bad"], b
        for lane in got["lanes"]:
            for i, p in enumerate(lane):
                for q in lane[i + 1:]:
                    apart = p["r"] <= q["l"] + 0.5 or q["r"] <= p["l"] + 0.5 or p["b"] <= q["t"] + 0.5 or q["b"] <= p["t"] + 0.5
                    assert apart, (p, q)
        if path == FAIL:
            assert any(b["status"] == "failed" for b in bars)
    U.no_errors(drv)


# --- row 2 -----------------------------------------------------------------------------------------------------------

def test_the_inspector_follows_the_view(app):
    drv = app[0]
    _open(drv)
    drv.execute_script("document.querySelector('#tab-db [data-seg=calcs]').click()")
    H.wait(drv, "return document.querySelectorAll('#tab-db .dbl-table tr[data-calc]').length > 0", 60)
    drv.execute_script("document.querySelector('#tab-db .dbl-table tr[data-calc]').click()")
    H.wait(drv, "return !!document.querySelector('#inspector [data-from=calcs] .dbd-title')", 20)
    title = drv.execute_script("return document.querySelector('#inspector [data-from=calcs] .dbd-title').textContent")
    assert re.fullmatch(r".+ \([A-Z+_]+\)", title), title          # the type's long name (row 17)
    drv.execute_script("document.querySelector('#tab-db [data-seg=table]').click()")
    H.wait(drv, "return !document.querySelector('#inspector [data-from=calcs]')", 10)
    U.no_errors(drv)


# --- row 16 ----------------------------------------------------------------------------------------------------------

def test_an_academic_run_carries_its_chip_alone(app):
    drv, root = app[0], app[2]
    _open(drv, ACAD)
    calcs = _calcs(root, ACAD)
    a = next(c for c in calcs if c["calc_id"] == ACAD_ID)
    opts = drv.execute_script("return [...document.querySelectorAll('#tab-db .dbv-method option')].map((o) => [o.value, o.textContent])")
    assert [o for o in opts if o[0] == a["method_name"]] == [[a["method_name"], a["method_name"]]], opts
    assert not [o for o in opts if "academic" in o[1]], opts
    drv.execute_script("document.querySelector('#tab-db .dbv-more').click(); const s = document.querySelector('#tab-db .dbv-license'); "
                       "s.value = 'academic'; s.dispatchEvent(new Event('change', {bubbles: true}))")
    H.wait(drv, "return [...document.querySelectorAll('#tab-db .dbv-tr[data-id]')].map((r) => r.dataset.id).join() === 'diamond'", 30)
    U.shot(drv, "uxr2_h2_license_academic")
    _material(drv, mode="lineage")
    drv.execute_script("document.querySelector('#tab-db [data-act=show]').value = 'all'; "
                       "document.querySelector('#tab-db [data-act=show]').dispatchEvent(new Event('change', {bubbles: true}))")
    H.wait(drv, "return document.querySelectorAll('#tab-db .dbm-node').length > 20", 10)
    chips = drv.execute_script("""return [...document.querySelectorAll('#tab-db .dbm-view .db-acad')].map((c) =>
        [c.closest('[data-calc]').dataset.calc, c.textContent, c.title])""")
    assert chips == [[ACAD_ID, "Academic", "Academic-license model; acknowledged 2026-11-03."]], chips
    node = drv.execute_script(f"return document.querySelector('#tab-db .dbm-node[data-calc={ACAD_ID}] .chip').textContent")
    assert node == a["method_name"], node
    drv.execute_script("document.querySelector('#tab-db [data-seg=calcs]').click()")
    H.wait(drv, f"return !!document.querySelector('#tab-db .dbl-table tr[data-calc={ACAD_ID}]')", 60)
    rows = drv.execute_script("return [...document.querySelectorAll('#tab-db .dbl-table .db-acad')].map((c) => c.closest('tr').dataset.calc)")
    assert rows == [ACAD_ID], rows
    U.no_errors(drv)


# --- row 17 ----------------------------------------------------------------------------------------------------------

def test_a_lammps_minimization_reads_by_its_long_name(app):
    drv, root = app[0], app[2]
    _open(drv)
    lmp = next(c for c in _calcs(root, DB) if c["code"] == "lammps" and c["calc_type"] == "OPT")["calc_id"]
    _material(drv, mode="lineage")
    drv.execute_script("document.querySelector('#tab-db [data-act=show]').value = 'all'; "
                       "document.querySelector('#tab-db [data-act=show]').dispatchEvent(new Event('change', {bubbles: true}))")
    H.wait(drv, f"return !!document.querySelector('#tab-db .dbm-node[data-calc=\"{lmp}\"]')", 10)
    node = drv.execute_script(f"return document.querySelector('#tab-db .dbm-node[data-calc=\"{lmp}\"] b').textContent")
    assert node.startswith("Geometry optimization (OPT)"), node
    _material(drv, mode="table")
    cell = drv.execute_script(f"return document.querySelector('#tab-db .dbm-table tr[data-calc=\"{lmp}\"] .link-btn[data-calc]').textContent")
    assert cell == "OPT", cell
    _material(drv, mode="lineage")
    U.no_errors(drv)


# --- the theme rule: colors only through tokens ----------------------------------------------------------------------

def test_no_color_literal_in_what_this_sitting_added():
    """Colors only from css/tokens.css: the rules of db.css's block for the Material page, and the Material page's
    JavaScript."""
    css = (STATIC / "css" / "db.css").read_text(encoding="utf-8")
    block = css[css.index("/* the Material page (UXR2-h sitting 2)"):]
    lit = re.compile(r"#[0-9a-fA-F]{3,8}\b|rgba?\(|hsla?\(")
    assert not lit.search(block)
    assert not lit.search((STATIC / "js" / "docs" / "db" / "material.js").read_text(encoding="utf-8"))
