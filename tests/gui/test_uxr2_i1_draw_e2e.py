"""What UXR2-i1's payloads look like on the Database pages before i2 redraws them (second sitting's captures), in a
browser on the example suite's database built as a user gets it:

- a slab's XFAC run (hBN): the Plots tab says why it shows no powder pattern and lists the stored structure factors
  (rows 8, U-106: ``plot_doc(kind="xfac")`` answers ``{table, powder: false, note}``), never a script error;
- a slab's TRANSPORT run (hBN): the note "per the nominal thickness CRYSTAL assumes for a slab" (row 14, U-376) does
  not widen the Results table: the Unit, Database key and Source columns stay in the page at UI scale 100 %, the Unit
  column at 125 % (where the other two leave it at $BASE too);
- Compare of three codes' runs at UI scale 125 %: a number keeps one line.

Firefox, and Chromium with MACE_GUI_BROWSER=chromium.
"""
import re
import sqlite3

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
STATIC = H.REPO_ROOT / "mace" / "gui" / "static"


def _rows(db, sql):
    with sqlite3.connect(str(db)) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute(sql)]


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    import test_db_explorer_e2e as E
    import test_db_record as T
    tmp = tmp_path_factory.mktemp("i1_draw")
    root = tmp / "root"
    root.mkdir()
    E._cli(root, "examples", "copy", "suite")
    T._code_folder(root / "suite")
    E._cli(root, "examples", "hydrate", "suite")
    a = U.start_app(tmp, width=1280, height=800, root=root)
    try:
        yield a, E, root / E.DB
    finally:
        drv = a[0]
        drv.execute_script("window.__mace.settings.set('uiScale', 100)")
        U.stop_app(a)


def _calc(E, drv, db, sql):
    (c,) = _rows(db, sql)
    E._open(drv)
    E._calc_page(drv, c["calc_id"])
    return c["calc_id"]


def test_a_slabs_xfac_says_why_and_lists_its_factors(app):
    (a, E, db) = app
    drv = a[0]
    cid = _calc(E, drv, db, "SELECT calc_id FROM calculations WHERE material_id = 'hBN' AND calc_type = 'XFAC'")
    drv.execute_script("document.querySelector('#tab-db [data-tab=Plots]').click()")
    sel = "#tab-db .dbc-plot[data-hook=xfac] .dbc-fig"
    H.wait(drv, f"const s = document.querySelector('{sel}'); return s && s.children.length > 0", 60)
    text = drv.execute_script(f"return document.querySelector('{sel}').innerText")
    assert "A powder pattern needs a 3D crystal; these are the stored structure factors." in text, text
    assert not re.search(r"undefined|can't access|is not iterable|TypeError", text), text
    st, _, doc = U.req(a[1], "api/db/x/plot?" + "&".join(f"{k}={v}" for k, v in (("path", E.DB), ("calc", cid), ("kind", "xfac"))))
    assert st == 200 and doc["powder"] is False, (st, doc)
    rows = drv.execute_script(f"return [...document.querySelectorAll('{sel} table tbody tr')].map((r) => [...r.cells].map((c) => c.textContent))")
    assert len(rows) == len(doc["table"]) and rows[0][:3] == [str(x) for x in doc["table"][0][:3]], (rows[:2], doc["table"][:2])
    U.no_errors(drv)


@pytest.mark.parametrize("scale", [100, 125])
def test_the_transport_note_keeps_the_results_columns_in_view(app, scale):
    (a, E, db) = app
    drv = a[0]
    try:
        _calc(E, drv, db, "SELECT calc_id FROM calculations WHERE material_id = 'hBN' AND calc_type = 'TRANSPORT'")
        drv.execute_script("window.__mace.settings.set('uiScale', arguments[0])", scale)
        H.wait(drv, "return !!document.querySelector('#tab-db .dbc .prp-table tr[data-name=transport_power_factor_max_avg] .prp-note')", 30)
        got = drv.execute_script("""const v = document.querySelector('#tab-db .dbx-view[data-view=calc]').getBoundingClientRect();
            const t = document.querySelector('#tab-db .dbc .prp-table');
            const th = [...t.querySelectorAll('thead th')].map((h) => [h.textContent, Math.round(h.getBoundingClientRect().right)]);
            const n = t.querySelector('tr[data-name=transport_power_factor_max_avg] .prp-note');
            return {right: Math.round(v.right), th, note: n.textContent}""")
        assert got["note"] == "(per the nominal thickness CRYSTAL assumes for a slab)", got
        # at 125 % the Database key and Source columns already left the page at $BASE (no note): the note must not
        # take the Unit column with them
        want = ("Unit", "Database key", "Source") if scale == 100 else ("Unit",)
        out = [h for h, r in got["th"] if h in want and r > got["right"] + 1]
        assert not out, got
    finally:
        drv.execute_script("window.__mace.settings.set('uiScale', 100)")


def test_compare_keeps_each_number_on_one_line_at_125(app):
    from selenium.webdriver.common.action_chains import ActionChains
    from selenium.webdriver.common.keys import Keys
    from selenium.common.exceptions import StaleElementReferenceException
    (a, E, db) = app
    drv = a[0]
    ids = [_rows(db, sql)[0]["calc_id"] for sql in (
        "SELECT calc_id FROM calculations WHERE material_id = 'diamond' AND calc_type = 'SP' AND ifnull(code, 'crystal') = 'crystal' ORDER BY completed_at DESC",
        "SELECT calc_id FROM calculations WHERE material_id = 'diamond' AND calc_type = 'SP' AND code = 'qe'",
        "SELECT calc_id FROM calculations WHERE material_id = 'diamond' AND code = 'lammps' ORDER BY calc_id")]
    try:
        E._open(drv)
        drv.execute_script("document.querySelector('#tab-db [data-seg=calcs]').click()")
        for c in ids:
            for _ in range(5):          # the list may be drawn again once its page finishes loading
                H.wait(drv, f"return !!document.querySelector('#tab-db .dbl-table tr[data-calc=\"{c}\"]')", 30)
                try:
                    row = drv.find_element("css selector", f"#tab-db .dbl-table tr[data-calc=\"{c}\"]")
                    drv.execute_script("arguments[0].scrollIntoView({block: 'center'})", row)
                    ActionChains(drv).key_down(Keys.CONTROL).click(row).key_up(Keys.CONTROL).perform()
                    break
                except StaleElementReferenceException:
                    continue
        H.wait(drv, "return !document.querySelector('#tab-db .dbl-cmp').disabled", 10)
        drv.execute_script("document.querySelector('#tab-db .dbl-cmp').click()")
        H.wait(drv, "return document.querySelectorAll('#tab-db .dbcmp-table tr[data-name]').length > 0", 60)
        drv.execute_script("window.__mace.settings.set('uiScale', 125)")
        H.wait(drv, "return window.__mace.settings.get('uiScale') === 125", 10)
        broken = drv.execute_script("""const out = [];
            for (const td of document.querySelectorAll('#tab-db .dbcmp-table td.num')) {
              const t = td.textContent.trim(); if (!/^[-−]?[0-9.]+(e[-+]?[0-9]+)?$/.test(t)) continue;
              const r = document.createRange(); r.selectNodeContents(td);
              const tops = new Set([...r.getClientRects()].map((x) => Math.round(x.top)));
              if (tops.size > 1) out.push(t); }
            return out""")
        assert not broken, broken[:10]
        # and the labels keep their words: no row label narrower than a short word, no text value cut into letters
        narrow = drv.execute_script("""return [...document.querySelectorAll('#tab-db .dbcmp-table tbody tr[data-name] > th')]
            .filter((th) => th.getBoundingClientRect().width < 80).map((th) => th.textContent.trim()).slice(0, 5)""")
        assert not narrow, narrow
    finally:
        drv.execute_script("window.__mace.settings.set('uiScale', 100)")


def test_no_color_literal_in_the_lines_added():
    """Colors only from css/tokens.css: the lines this package added to the page's CSS and JavaScript."""
    css = [x for p in ("css/prop_table.css", "css/db.css") for x in (STATIC / p).read_text().splitlines()
           if ".prp-note" in x or ".dbcmp-table td.num" in x]
    js = (STATIC / "js" / "docs" / "db" / "calc.js").read_text()
    branch = js[js.index("d.powder === false"):js.index("d.powder === false") + 900].split("const top")[0]
    assert css and branch
    for text in css + [branch]:
        assert not re.search(r"#[0-9a-fA-F]{3,8}\b|rgba?\(|hsla?\(", text), text
