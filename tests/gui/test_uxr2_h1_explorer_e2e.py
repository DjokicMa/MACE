"""The Database explorer's Materials list and Calculations view in a browser (UXR2-h, sitting 1), on the example
suite's database built as a user gets it (``mace examples copy`` + ``mace examples hydrate``, with the replayed QE and
LAMMPS runs), at 1280 x 800 with the Inspector open; Firefox, and Chromium with MACE_GUI_BROWSER=chromium.

row 4   the top area: one top row (breadcrumb, Refresh, Update from Folder…; no Open Example Database), the counts on
        one line with the per-type counts behind "By Type", four filters in one row with "More Filters" for the rest
        (a filter in use stays in view): the first table row within 220 px of the page's top, 12 rows or more shown;
row 15  the columns a narrow window hides are named in words, in the table's order, plain text and no Tab stop;
row 6   the Calculations view: the Finished date on one line, no sideways scroll, its hidden columns named the same way;
row 3   a property filter it cannot read says why under its box and filters nothing;
row 12  Space selects a row, Enter opens its Material page with the focus on the page's heading;
row 11  the example database's words;
row 9   a code named once in the Inspector and on the Material page;
row 8   the source in words;
row 13  a molecule's gap in the list, "(SCF mesh)" on a gap no band path gives;
row 16  the Inspector's heading in the Calculations view, and a failed run's line there.
"""
import re
import sqlite3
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

STATIC = H.REPO_ROOT / "mace" / "gui" / "static"
DB = "suite/materials.db"
FAIL = "fail/materials.db"
#: the Materials table's default columns, in its order (table.js ALL_COLS)
DEFAULT_COLS = ["Material", "Formula", "Dimensionality", "Symmetry", "Codes", "Runs", "Band gap (eV)", "Finished"]


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    import test_db_record as T
    tmp = tmp_path_factory.mktemp("uxr2_h1")
    root = tmp / "root"
    root.mkdir()
    _cli(root, "examples", "copy", "suite")
    T._code_folder(root / "suite")
    _cli(root, "examples", "hydrate", "suite")
    with_failed_run(root / DB, root / FAIL)
    a = U.start_app(tmp, width=1280, height=800, root=root)
    try:
        yield a
    finally:
        U.stop_app(a)


def _open(drv, path=DB, w=1280, h=800):
    U.reset(drv, w, h)
    U.open_doc(drv, path, wait_atoms=False)
    H.wait(drv, "return window.__mace.activeDoc() && window.__mace.activeDoc().path === arguments[0]", 30, path)
    H.wait(drv, "return document.querySelectorAll('#tab-db .dbv-tr[data-id]').length > 0 && "
                "!!document.querySelector('#tab-db .dbv-kpi .dbv-sum')", 60)


def _sql(db, q, args=()):
    with sqlite3.connect(str(db)) as c:
        return c.execute(q, args).fetchall()


def _visible(drv, sel):
    return drv.execute_script("return [...document.querySelectorAll(arguments[0])].filter((e) => e.offsetParent !== null)"
                              ".map((e) => e.getAttribute('aria-label') || e.textContent.trim())", sel)


# --- row 4 -----------------------------------------------------------------------------------------------------------

def test_the_top_area_leaves_room_for_twelve_rows_at_1280(app):
    drv, root = app[0], app[2]
    _open(drv)
    got = drv.execute_script("""const sc = document.querySelector('#tab-db .dbv-scroll').getBoundingClientRect();
      const rows = [...document.querySelectorAll('#tab-db .dbv-tr[data-id]')];
      return {first: rows[0].getBoundingClientRect().top - document.documentElement.getBoundingClientRect().top,
        shown: rows.filter((r) => { const b = r.getBoundingClientRect(); return b.top >= sc.top - 1 && b.bottom <= sc.bottom + 1; }).length,
        top: document.querySelector('#tab-db .dbx-top').innerText, sum: document.querySelector('#tab-db .dbv-sum').textContent,
        kpi_h: document.querySelector('#tab-db .dbv-kpi').getBoundingClientRect().height,
        example: [...document.querySelectorAll('#tab-db button')].filter((b) => b.offsetParent !== null && /Open Example Database/.test(b.textContent)).length}""")
    U.shot(drv, "uxr2_h1_top_1280")
    assert got["first"] <= 220 and got["shown"] >= 12, got
    assert "Refresh" in got["top"] and "Update from Folder…" in got["top"] and got["example"] == 0, got
    n_mat = _sql(root / DB, "SELECT count(*) FROM materials")[0][0]
    status = dict(_sql(root / DB, "SELECT status, count(*) FROM calculations GROUP BY status"))
    n_calc = sum(status.values())
    assert set(status) == {"completed"}
    assert re.fullmatch(rf"{n_mat} materials · {n_calc} calculations \(all completed\) · [\d,]+ values · [\d,]+ arrays",
                        got["sum"]), got["sum"]
    assert got["kpi_h"] < 40, got                  # one line
    # the per-type counts behind "By Type"
    drv.execute_script("document.querySelector('#tab-db .dbv-bytype').click()")
    types = drv.execute_script("return [...document.querySelectorAll('#tab-db .dbv-types .dbv-type-n')].filter((e) => "
                               "e.offsetParent !== null).map((e) => e.textContent.trim())")
    want = sorted(f"{t} {n}" for t, n in _sql(root / DB, "SELECT calc_type, count(*) FROM calculations GROUP BY 1"))
    assert sorted(types) == want, types
    drv.execute_script("document.querySelector('#tab-db .dbv-bytype').click()")
    # four filters in one row, "More Filters" for the rest
    shown = _visible(drv, "#tab-db .dbv-filters > *")
    assert shown == ["Filter by material or formula", "Dimensionality", "Has a calculation of code",
                     "Has a calculation with status", "More Filters ▾"], shown
    rows = drv.execute_script("return new Set([...document.querySelectorAll('#tab-db .dbv-filters > *')].filter((e) => "
                              "e.offsetParent !== null).map((e) => Math.round(e.getBoundingClientRect().top))).size")
    assert rows == 1
    drv.execute_script("document.querySelector('#tab-db .dbv-more').click()")
    assert "Has a calculation of type" in _visible(drv, "#tab-db .dbv-filters > *")
    drv.execute_script("const s = document.querySelector('#tab-db .dbv-type'); s.value = 'BAND'; "
                       "s.dispatchEvent(new Event('change', {bubbles: true}))")
    H.wait(drv, "return !document.querySelector('#tab-db .dbv-shown').hidden", 20)
    drv.execute_script("document.querySelector('#tab-db .dbv-more').click()")
    shown = _visible(drv, "#tab-db .dbv-filters > *")
    assert "Has a calculation of type" in shown and "Has a calculation of method" not in shown, shown
    U.no_errors(drv)


# --- row 15 ----------------------------------------------------------------------------------------------------------

def test_the_hidden_columns_are_named_in_the_table_s_order(app):
    from selenium.webdriver.common.keys import Keys
    drv = app[0]
    _open(drv)
    got = drv.execute_script("""const a = document.querySelector('#tab-db .dbv-away');
      return {cols: [...document.querySelectorAll('#tab-db .dbv-head .dbv-th')].map((h) => h.innerText.trim()).filter(Boolean),
        text: a.hidden ? null : a.innerText.trim(), tab: a.tabIndex, role: a.getAttribute('role'),
        line: a.parentElement.classList.contains('dbv-kpi')}""")
    hidden = [c for c in DEFAULT_COLS if c not in got["cols"]]
    assert hidden, got
    n = len(hidden)
    assert got["text"] == f"{n} column{'s' if n > 1 else ''} hidden at this width: {', '.join(hidden)}", got
    assert got["tab"] == -1 and got["role"] is None and got["line"], got
    # Tab from the filter row reaches the table
    drv.execute_script("document.querySelector('#tab-db .dbv-more').focus()")
    U.keys(drv, Keys.TAB)
    assert drv.execute_script("return document.querySelector('#tab-db .dbv-table').contains(document.activeElement)")
    _open(drv, w=1920, h=1080)
    assert drv.execute_script("return document.querySelector('#tab-db .dbv-away').hidden") is True
    U.no_errors(drv)


# --- row 6 -----------------------------------------------------------------------------------------------------------

def test_the_calculations_view_at_1280(app):
    drv = app[0]
    _open(drv)
    drv.execute_script("document.querySelector('#tab-db [data-seg=calcs]').click()")
    H.wait(drv, "return document.querySelectorAll('#tab-db .dbl-table tr[data-calc]').length > 0", 60)
    got = drv.execute_script("""const v = document.querySelector('#tab-db .dbx-view[data-view=calcs]');
      const ths = [...document.querySelectorAll('#tab-db .dbl-table thead th')];
      const fin = ths.findIndex((t) => t.textContent.trim() === 'Finished');
      const cells = [...document.querySelectorAll('#tab-db .dbl-table tbody tr')].map((r) => r.children[fin]).filter((c) => c.textContent.trim());
      const lh = (e) => { const r = document.createRange(); r.selectNodeContents(e); return r.getClientRects().length; };
      const a = document.querySelector('#tab-db .dbl-away');
      return {two: cells.filter((c) => lh(c) > 1).length, n: cells.length, sideways: v.scrollWidth - v.clientWidth,
        hidden: ths.filter((t) => getComputedStyle(t).display === 'none').map((t) => t.textContent.trim()),
        away: a && !a.hidden ? a.textContent : null}""")
    U.shot(drv, "uxr2_h1_calcs_1280")
    assert got["n"] and got["two"] == 0 and got["sideways"] <= 0, got
    if got["hidden"]:
        n = len(got["hidden"])
        assert got["away"] == f"{n} column{'s' if n > 1 else ''} hidden at this width: {', '.join(got['hidden'])}", got
    else:
        assert got["away"] is None, got
    U.no_errors(drv)


# --- row 3 -----------------------------------------------------------------------------------------------------------

def _expr(drv, text):
    drv.execute_script("if (!document.querySelector('#tab-db .dbv-expr')) { document.querySelector('#tab-db .dbv-more').click(); "
                       "document.querySelector('#tab-db .dbv-addexpr').click(); } "
                       "const i = document.querySelector('#tab-db .dbv-expr input'); i.value = arguments[0]; "
                       "i.dispatchEvent(new Event('change', {bubbles: true}))", text)


def test_a_filter_it_cannot_read_says_why_under_its_box(app):
    drv, root = app[0], app[2]
    _open(drv)
    n = _sql(root / DB, "SELECT count(*) FROM materials")[0][0]
    _expr(drv, "gap >> x")
    H.wait(drv, "const e = document.querySelector('#tab-db .dbv-expr-err'); return e && e.offsetParent !== null", 20)
    got = drv.execute_script("const e = document.querySelector('#tab-db .dbv-expr-err'), i = document.querySelector('#tab-db .dbv-expr input'); "
                             "return [e.textContent, i.getAttribute('aria-invalid'), i.getAttribute('aria-describedby') === e.id, "
                             "[...document.querySelectorAll('#toasts > *')].map((t) => t.textContent)]")
    U.shot(drv, "uxr2_h1_filter_bad")
    assert got[0] == ('Could not read "gap >> x". A filter is a property name, a comparison (<, <=, =, !=, >=, >) and '
                      'a value, for example gap > 3.') and got[1] == "true" and got[2], got
    assert not [t for t in got[3] if "gap" in t], got
    # it filters nothing
    H.wait(drv, "return document.querySelectorAll('#tab-db .dbv-tr[data-id]').length === arguments[0]", 20, n)
    _expr(drv, "gapp > 1")
    H.wait(drv, "const e = document.querySelector('#tab-db .dbv-expr-err'); return e && /gapp/.test(e.textContent)", 20)
    assert drv.execute_script("return document.querySelector('#tab-db .dbv-expr-err').textContent") == \
        'No stored property is called "gapp".'
    _expr(drv, "gap > 3")
    H.wait(drv, "return !document.querySelector('#tab-db .dbv-expr-err')", 20)
    # a filter it reads filters
    H.wait(drv, "return document.querySelectorAll('#tab-db .dbv-tr[data-id]').length < arguments[0]", 20, n)
    U.no_errors(drv)


# --- row 12 ----------------------------------------------------------------------------------------------------------

def test_space_selects_and_enter_opens_with_the_focus_on_the_heading(app):
    from selenium.webdriver.common.keys import Keys
    drv = app[0]
    _open(drv)
    drv.execute_script("document.querySelector('#tab-db .dbv-table').focus()")
    H.wait(drv, "return document.activeElement.classList.contains('dbv-tr')", 10)
    first = drv.execute_script("return document.activeElement.dataset.id")
    U.keys(drv, Keys.SPACE)
    H.wait(drv, "const t = document.querySelector('#inspector .dbd'); return t && t.textContent.includes(arguments[0])", 20, first)
    assert drv.execute_script("return document.querySelector('#tab-db .dbx-view[data-view=table]').hidden") is False
    U.keys(drv, Keys.ENTER)
    H.wait(drv, "const t = document.querySelector('#tab-db .dbm-title'); return t && t.textContent === arguments[0] && "
                "document.activeElement === t", 30, first)
    U.no_errors(drv)


# --- row 11 ----------------------------------------------------------------------------------------------------------

def test_the_example_database_says_it_takes_a_few_minutes(app):
    drv = app[0]
    _open(drv)
    msgs = drv.execute_async_script("""const done = arguments[0]; const msgs = [];
      import(new URL('docs/db.js', document.querySelector('script[src*="/js/shell.js"]').src).href).then((m) => m.openExampleDatabase({
        api: async (p, o) => { if (!o) return {available: true, state: 'missing', reason: 'not built yet'};
          throw Object.assign(new Error('stop'), {status: 500}); },
        toast: (t) => msgs.push(t)}).then(() => done(msgs), (e) => done(msgs.concat(['ERR ' + e]))),
        (e) => done(['IMPORT ' + e]));""")
    assert msgs[0] == "Building the example database (not built yet): this takes a few minutes.", msgs


# --- rows 9, 8 -------------------------------------------------------------------------------------------------------

def _inspect(drv, mid):
    drv.execute_script("document.querySelector(`#tab-db .dbv-tr[data-id=\"${arguments[0]}\"]`).click()", mid)
    H.wait(drv, "const t = document.querySelector('#inspector .dbd .badges'); return t && t.children.length > 2 && "
                "document.querySelector('#inspector .dbd-acts')", 30)
    return drv.execute_script("return [...document.querySelectorAll('#inspector .dbd .badges .badge')].map((b) => b.textContent)")


def test_a_code_is_named_once(app):
    drv = app[0]
    _open(drv, FAIL)
    badges = _inspect(drv, "diamond")
    assert "CRYSTAL23 v1.0.1" in badges and "CRYSTAL23" not in badges, badges
    drv.execute_script("document.querySelector('#tab-db .dbv-tr[data-id=diamond]').dispatchEvent(new MouseEvent('dblclick', {bubbles: true}))")
    H.wait(drv, "const t = document.querySelector('#tab-db .dbm-title'); return t && t.textContent === 'diamond'", 30)
    head = drv.execute_script("return [...document.querySelectorAll('#tab-db .dbm-head .badge')].map((b) => b.textContent)")
    U.shot(drv, "uxr2_h1_codes_once")
    assert "CRYSTAL23 v1.0.1" in head and "CRYSTAL23" not in head and len(set(head)) == len(head), head
    U.no_errors(drv)


def test_the_source_badge_reads_as_words(app):
    drv = app[0]
    _open(drv)
    badges = _inspect(drv, "EC")
    assert "Input deck" in badges and "d12" not in badges, badges


# --- row 13 ----------------------------------------------------------------------------------------------------------

def test_the_list_shows_a_molecule_s_gap_and_the_scf_mesh(app):
    from mace.gui import db as gdb
    drv, root = app[0], app[2]
    _open(drv, w=1920, h=1080)
    page = {r["material_id"]: r for r in gdb.page(root / DB, limit=200)["rows"]}
    cells = drv.execute_script("""const o = {}; for (const id of ['EC', 'NiO_afm_R-3m']) {
      const r = document.querySelector(`#tab-db .dbv-tr[data-id="${id}"]`); const i = [...document.querySelectorAll('#tab-db .dbv-head .dbv-th')]
        .findIndex((h) => h.innerText.trim() === 'Band gap (eV)'); o[id] = [r.children[i].innerText.trim(), r.children[i].title]; } return o;""")
    assert cells["EC"][0] == page["EC"]["band_gap"]["display"] and cells["EC"][1].startswith("HOMO–LUMO gap of "), cells
    assert cells["NiO_afm_R-3m"][0] == f"{page['NiO_afm_R-3m']['band_gap']['display']} (SCF mesh)", cells
    U.no_errors(drv)


# --- row 16 ----------------------------------------------------------------------------------------------------------

def test_the_calculations_view_says_a_failure_in_words_under_its_heading(app):
    drv = app[0]
    _open(drv, FAIL)
    drv.execute_script("document.querySelector('#tab-db [data-seg=calcs]').click()")
    H.wait(drv, "return !!document.querySelector('#tab-db .dbl-table tr[data-calc=diamond_SP_failed_uxr2h]')", 60)
    status = drv.execute_script("return document.querySelector('#tab-db tr[data-calc=diamond_SP_failed_uxr2h] .c-status').textContent")
    assert status.strip().lower() == "failed · out of memory", status
    head = drv.execute_script("const h = document.querySelector('#inspector .insp-section[data-key=\"material\"] .insp-head > span'); "
                              "return h && h.textContent")
    assert head == "Selected calculation", head
    drv.execute_script("document.querySelector('#tab-db [data-seg=table]').click()")
    H.wait(drv, "const h = document.querySelector('#inspector .insp-section[data-key=\"material\"] .insp-head > span'); "
                "return h && h.textContent === 'Selected material'", 20)
    U.no_errors(drv)


# --- the theme rule: colors only through tokens ----------------------------------------------------------------------

def test_no_color_literal_in_what_this_sitting_added():
    """Colors only from css/tokens.css: the rules of db.css's block for the top area and the Calculations view, and
    the JavaScript files of the Materials list and the explorer."""
    css = (STATIC / "css" / "db.css").read_text(encoding="utf-8")
    block = css[css.index("/* the Materials view's top area"):]
    lit = re.compile(r"#[0-9a-fA-F]{3,8}\b|rgba?\(|hsla?\(")
    assert not lit.search(block)
    for p in ("js/docs/db.js", "js/docs/db/table.js"):
        assert not lit.search((STATIC / p).read_text(encoding="utf-8")), p
