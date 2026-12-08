"""The Calculation page's Results and the Properties tab, in Firefox and Chromium, through the real `mace gui` child
process: both draw the rows in the order they come (each group's heading once, the order of `mace database --action
properties`); the page says a run's one source once in its count line and draws no Source column then, and shows the
database keys under the labels by a Keys switch (off by default), neither broken inside a word at 1280 x 800; the
Properties tab offers no Series view where the Thermo view draws every series the run stores; the page's Results has
the Properties tab's tool bar (Filter, Copy, CSV, JSON, Add Reference…, Extract Again) as the same component.

Independent sources (V2): the example suite built through mace_cli; the order and the group headings are those
`mace database --action properties` prints (the terminal's own reading of the same rows); the series a run stores are
read from its rows here.
"""
import os
import re
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import test_screen_rows as T  # noqa: E402

PANE = ".bottom-pane.properties"
BAR = ["Copy", "CSV", "JSON", "Add Reference…", "Extract Again"]


def _env(cwd):
    e = {k: v for k, v in os.environ.items() if k not in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME", "PYTHONPATH")}
    e.update(MACE_SITE_CONFIG=str(cwd / "site.toml"), MACE_FOLDER_SETTINGS="none", MPLBACKEND="Agg")
    return e


def _cli(cwd, *args):
    p = subprocess.run([sys.executable, str(H.REPO_ROOT / "mace_cli"), "--no-banner", *map(str, args)],
                       capture_output=True, text=True, env=_env(cwd), cwd=str(cwd), timeout=1200)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    return p.stdout


def _one(db, sql, *args):
    with sqlite3.connect(str(db)) as conn:
        got = conn.execute(sql, args).fetchone()
    assert got, (sql, args)
    return got[0]


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    """suite (the example suite: its outputs are recorded at their paths there, which the Properties tab reads), A (a
    copy of its database), S (a copy one of whose diamond SP rows another code stored), G (A's database alone, its
    diamond SP run recorded with an output that is not there) and X (a copy the Extract Again case writes, so A keeps
    the times of its rows for every browser)."""
    tmp = tmp_path_factory.mktemp("db_results_gui")
    root = tmp / "root"
    root.mkdir()
    _cli(root, "examples", "copy", "suite")
    _cli(root, "analyze", "--extract-properties", "suite", "--db-path", "suite/materials.db", "--register",
         "--skip-unchanged")
    a, s, g = root / "A", root / "S", root / "G"
    T.copy_folder(root / "suite", a)
    T.copy_folder(a, s)
    T.copy_folder(a, root / "X")
    g.mkdir()
    shutil.copyfile(a / "materials.db", g / "materials.db")
    adb = a / "materials.db"
    by_out = lambda name: _one(adb, "SELECT calc_id FROM calculations WHERE output_file LIKE ? ORDER BY calc_id",  # noqa: E731
                               "%/" + name)
    ids = {"sp": by_out("diamond_sp.out"),
           "md": _one(adb, "SELECT calc_id FROM calculations WHERE code = 'lammps' AND calc_type = 'MD' ORDER BY calc_id")}
    with sqlite3.connect(str(s / "materials.db")) as conn:
        cur = conn.execute("UPDATE properties SET extractor_script = 'mace_gui' WHERE property_id = (SELECT min(property_id) "
                           "FROM properties WHERE calc_id = ?)", (ids["sp"],))
        assert cur.rowcount == 1
    with sqlite3.connect(str(g / "materials.db")) as conn:
        conn.execute("UPDATE calculations SET output_file = ? WHERE calc_id = ?", (str(g / "diamond_sp.out"), ids["sp"]))
    outs = {k: Path(_one(adb, "SELECT output_file FROM calculations WHERE calc_id = ?", ids[k])) for k in ids}
    rel = lambda p: str((p if p.is_absolute() else root / "suite" / p).resolve().relative_to(root.resolve()))  # noqa: E731
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_TEST_HOOKS="1")
    yield {"base": base, "root": root, "ids": ids, "sdb": root / "suite" / "materials.db", "sp_out": rel(outs["sp"]),
           "md_out": rel(outs["md"])}
    proc.terminate()
    proc.wait(timeout=15)


def _chromium_or_skip():
    driver = os.environ.get("MACE_GUI_CHROMEDRIVER") or shutil.which("chromedriver")
    binary = os.environ.get("MACE_GUI_CHROME") or next((shutil.which(n) for n in H.CHROME_NAMES if shutil.which(n)),
                                                      None)
    if not (driver and binary):
        pytest.skip("[needs Chromium] no chromedriver or no Chromium-family browser found "
                    "(set MACE_GUI_CHROMEDRIVER and MACE_GUI_CHROME)")
    return H.chromium()


@pytest.fixture(scope="module", params=["firefox", "chromium"])
def browser(request, served):
    drv = H.firefox() if request.param == "firefox" else _chromium_or_skip()
    try:
        H.load(drv, served["base"])
        yield drv
    finally:
        drv.quit()


@pytest.fixture
def page(browser):
    U.reset(browser)
    browser.execute_script("window.__mace.settings.set('theme', 'light')")
    return browser


def _db(drv, db):
    """``db`` open in the Database view (its rows listed); already the open document: left as it is."""
    if drv.execute_script("const d = window.__mace.activeDoc(); return !!d && d.path === arguments[0]", db):
        return
    drv.execute_script("document.querySelectorAll('#tab-db .dbv-tr[data-id]').forEach((r) => r.remove())")
    U.open_doc(drv, db, wait_atoms=False)
    H.wait(drv, "return window.__mace.activeDoc() && window.__mace.activeDoc().path === arguments[0]", 30, db)
    H.wait(drv, "return document.querySelectorAll('#tab-db .dbv-tr[data-id]').length > 0", 60)


def _calc(drv, db, cid):
    """The Calculation page of ``cid`` in ``db`` on Results, its values drawn."""
    _db(drv, db)
    drv.execute_script("window.__mace.dbView.openCalc(arguments[0])", cid)
    H.wait(drv, "const v = document.querySelector('#tab-db .dbx-view[data-view=calc]:not([hidden])'); "
                "return v && !!v.querySelector('.dbc-tabs') && !v.querySelector('.dbc .insp-hint .spinner')", 30)
    drv.execute_script("document.querySelector('#tab-db .dbc-tabs [data-tab=Results]').click()")
    H.wait(drv, "return /values/.test((document.querySelector('#tab-db .dbc-count') || {}).textContent || '') && "
                "document.querySelectorAll('#tab-db .dbc .prp-table tr[data-name]').length > 0", 60)


def _properties(drv, rel, what):
    """``rel`` opened as text (the Properties tab's entry point for an output) and the tab shown, until ``what``."""
    drv.execute_script("document.querySelector('.shell').style.setProperty('--h-bottom', '420px')")
    drv.execute_async_script("const done = arguments[1]; window.__mace.openAsText(arguments[0]).then(() => done(1), () => done(0))", rel)
    drv.execute_script("document.querySelector('.bottom-tab[data-bottom=properties]').click()")
    H.wait(drv, f"return document.querySelector('{PANE}').classList.contains('active')", 10)
    try:
        H.wait(drv, what, 60)
    except AssertionError:
        raise AssertionError(f"{rel}: " + str(drv.execute_script(f"const p = document.querySelector('{PANE}'); "
                                                                 "return [window.__mace.activeDoc() && window.__mace.activeDoc().path, p.innerText.slice(0, 400)]")))


TABLE = """const t = document.querySelector(arguments[0] + ' .prp-table');
    return {heads: [...t.querySelectorAll('.prp-gh th')].map((h) => h.textContent),
      names: [...t.querySelectorAll('tr[data-name]')].map((r) => r.dataset.name),
      cols: [...t.querySelectorAll('thead th')].map((h) => h.textContent)}"""


def _cli_heads(served, cid, groups):
    text = _cli(served["root"], "database", "--action", "properties", "--calc-id", cid, "--db-path", "A/materials.db")
    return [x for x in text.splitlines() if x and not x.startswith(" ") and x in set(groups)]


# --- U-086: one order, each heading once -----------------------------------------------------------------------------

def test_the_page_and_the_tab_draw_the_rows_in_the_cli_s_order(page, served):
    drv, cid = page, served["ids"]["sp"]
    st, _, doc = U.req(served["base"], f"api/properties/run?db=A/materials.db&calc={cid}")
    want = [r["name"] for r in sorted(doc["rows"], key=lambda r: r["order"]) if not r.get("merged_into")]
    groups = list(dict.fromkeys(r["group"] for r in doc["rows"] if not r.get("merged_into")))
    cli = _cli_heads(served, cid, groups)
    _calc(drv, "A/materials.db", cid)
    got = drv.execute_script(TABLE, "#tab-db .dbc")
    assert len(got["heads"]) == len(set(got["heads"])), got["heads"]
    assert got["heads"] == cli and got["names"] == want, (got, cli)
    _properties(drv, served["sp_out"], f"return document.querySelectorAll('{PANE} .prp-table tr[data-name]').length > 0")
    tab = drv.execute_script(TABLE, PANE)
    assert len(tab["heads"]) == len(set(tab["heads"])), tab["heads"]
    assert tab["heads"] == cli and tab["names"] == want, (tab, cli)
    U.no_errors(drv)


# --- U-092: one source once, the keys behind a switch, no word broken at 1280 x 800 ---------------------------------

BROKEN = """const out = [], word = new RegExp(arguments[1] || '\\\\S+', 'g');
    for (const el of document.querySelectorAll(arguments[0])) {
      const w = document.createTreeWalker(el, NodeFilter.SHOW_TEXT);
      for (let n = w.nextNode(); n; n = w.nextNode()) {
        for (const m of n.textContent.matchAll(word)) {
          const r = document.createRange(); r.setStart(n, m.index); r.setEnd(n, m.index + m[0].length);
          const lines = new Set([...r.getClientRects()].filter((x) => x.width > 0).map((x) => Math.round(x.top)));
          if (lines.size > 1) out.push(m[0]);
        }
      }
    }
    return out"""
FIT = """const v = document.querySelector('#tab-db .dbx-view[data-view=calc]'), b = v.getBoundingClientRect();
    const u = document.querySelector('#tab-db .dbc .prp-table thead th:nth-child(3)').getBoundingClientRect();
    return {sw: v.scrollWidth, cw: v.clientWidth, unit: u.right, right: b.right}"""


def test_results_say_one_source_once_and_show_keys_by_a_switch(page, served):
    drv, cid = page, served["ids"]["sp"]
    U.reset(drv, 1280, 800)
    _calc(drv, "A/materials.db", cid)
    count = drv.execute_script("return document.querySelector('#tab-db .dbc-count').textContent")
    assert re.match(r"^\d+ values from diamond_sp\.out( · |$)", count), count
    got = drv.execute_script(TABLE, "#tab-db .dbc")
    assert got["cols"] == ["Property", "Value", "Unit"], got["cols"]
    assert not drv.find_elements("css selector", "#tab-db .dbc .prp-src, #tab-db .dbc .prp-keyline")
    keys = drv.find_element("css selector", "#tab-db .dbc-tools input[data-keys]")
    assert not keys.is_selected() and drv.execute_script("return arguments[0].closest('label').textContent.trim()", keys) == "Keys"
    fit = drv.execute_script(FIT)
    assert fit["sw"] <= fit["cw"] + 1 and fit["unit"] <= fit["right"], fit
    U.shot(drv, "results_keys_off_1280")
    keys.click()
    H.wait(drv, "return document.querySelectorAll('#tab-db .dbc .prp-keyline').length > 0", 10)
    lines = drv.execute_script("return [...document.querySelectorAll('#tab-db .dbc .prp-table tr[data-name]')]"
                               ".map((r) => [r.dataset.name, (r.querySelector('.prp-label .prp-keyline code') || {}).textContent])")
    assert lines and all(n == k for n, k in lines), lines
    assert drv.execute_script("return document.activeElement === document.querySelector('#tab-db .dbc-tools input[data-keys]')")
    # a key's words are its parts between underscores (a label's between spaces and slashes): a line may end after
    # one, never inside one
    assert drv.execute_script(BROKEN, "#tab-db .dbc .prp-table td.prp-label", "[^\\s_/]+[_/]?") == []
    fit = drv.execute_script(FIT)
    assert fit["sw"] <= fit["cw"] + 1 and fit["unit"] <= fit["right"], fit
    U.shot(drv, "results_keys_on_1280")
    # a run whose rows come from several sources (one row stored by another code): the Source column, broken between
    # words only
    _calc(drv, "S/materials.db", cid)
    got = drv.execute_script(TABLE, "#tab-db .dbc")
    assert got["cols"] == ["Property", "Value", "Unit", "Source"], got["cols"]
    assert " from " not in drv.execute_script("return document.querySelector('#tab-db .dbc-count').textContent")
    assert drv.execute_script(BROKEN, "#tab-db .dbc .prp-table td.prp-src") == []
    assert drv.execute_script(BROKEN, "#tab-db .dbc .prp-table td.prp-label", "[^\\s_/]+[_/]?") == []
    fit = drv.execute_script(FIT)
    assert fit["sw"] <= fit["cw"] + 1, fit
    U.shot(drv, "results_sources_keys_on_1280")
    U.no_errors(drv)


# --- U-100: no Series view where the Thermo view draws every series ---------------------------------------------------

def test_series_is_not_offered_where_the_thermo_view_draws_every_series(page, served):
    drv = page
    chips = f"return [...document.querySelectorAll('{PANE} [data-pview]')].map((b) => b.dataset.pview)"
    _properties(drv, served["md_out"], f"return document.querySelectorAll('{PANE} [data-pview]').length > 0 && "
                                       f"!!document.querySelector('{PANE} .prp-where')")
    assert drv.execute_script(chips) == ["properties", "thermo"], drv.execute_script(chips)
    # the same run storing one more series (written here, the database's change announced): Series is offered, its
    # heads the labels (no stored key), the force list and the type map not among them
    with sqlite3.connect(str(served["sdb"])) as conn:
        cur = conn.execute(
            "INSERT INTO property_blobs (material_id, calc_id, property_category, property_name, property_value_text, "
            "property_unit, extracted_at, extractor_script) SELECT material_id, calc_id, property_category, "
            "'md_custom_series', '[1.0, 2.0, 3.0]', 'JSON', extracted_at, extractor_script FROM ("
            "SELECT material_id, calc_id, property_category, extracted_at, extractor_script FROM properties "
            "WHERE calc_id = ? AND property_name = 'md_thermo_series' UNION ALL "
            "SELECT material_id, calc_id, property_category, extracted_at, extractor_script FROM property_blobs "
            "WHERE calc_id = ? AND property_name = 'md_thermo_series') LIMIT 1", (served["ids"]["md"],) * 2)
        assert cur.rowcount == 1
    try:
        drv.execute_script("document.dispatchEvent(new CustomEvent('mace-db-changed', {detail: {}}))")
        H.wait(drv, f"return !!document.querySelector('{PANE} [data-pview=series]')", 30)
        assert drv.execute_script(chips) == ["properties", "series", "thermo"], drv.execute_script(chips)
        drv.execute_script(f"document.querySelector('{PANE} [data-pview=series]').click()")
        H.wait(drv, f"return document.querySelectorAll('{PANE} .prp-ser-h').length === 2", 30)
        heads = drv.execute_script(f"return [...document.querySelectorAll('{PANE} .prp-ser-h')].map((h) => [h.textContent.trim(), !!h.querySelector('code')])")
        assert ["Thermo series (per frame)", False] in heads and not any(c for _t, c in heads), heads
        U.no_errors(drv)
    finally:
        with sqlite3.connect(str(served["sdb"])) as conn:
            conn.execute("DELETE FROM property_blobs WHERE calc_id = ? AND property_name = 'md_custom_series'",
                         (served["ids"]["md"],))
        drv.execute_script("document.dispatchEvent(new CustomEvent('mace-db-changed', {detail: {}}))")


# --- U-102: the Properties tab's tool bar on the page, the same component --------------------------------------------

ACTS = "return [...document.querySelectorAll(arguments[0] + ' [data-a]')].map((b) => [b.textContent, b.disabled, b.title])"
LABELS = "return [...document.querySelectorAll(arguments[0] + ' [data-a]')].map((b) => [b.textContent, b.disabled])"
HOOK = """window.__blobs = []; if (!window.__blobUrl) { window.__blobUrl = URL.createObjectURL;
    URL.createObjectURL = (b) => { window.__blobs.push(b); return window.__blobUrl(b); }; }"""
LAST = "const done = arguments[0]; window.__blobs[window.__blobs.length - 1].text().then(done)"


def _filter(drv, where, text):
    """``text`` typed into the filter of ``where`` (focused, as a user types)."""
    drv.execute_script("const f = document.querySelector(arguments[0] + ' .prp-filter'); f.focus(); f.value = arguments[1]; "
                       "f.dispatchEvent(new Event('input'))", where, text)


def test_results_have_the_properties_tab_s_tool_bar(page, served):
    drv, cid = page, served["ids"]["sp"]
    drv.execute_script(HOOK)
    _properties(drv, served["sp_out"], f"return document.querySelectorAll('{PANE} .prp-table tr[data-name]').length > 0")
    tab = drv.execute_script(LABELS, f"{PANE} .prp-bar")
    assert [t for t, _d in tab][:3] == BAR[:3] and tab[-1] == ["Extract Again", False], tab
    every = len(drv.execute_script(TABLE, PANE)["names"])
    _filter(drv, PANE, "symmetry")
    H.wait(drv, f"const n = document.querySelectorAll('{PANE} .prp-table tr[data-name]').length; return n > 0 && n < arguments[0]", 10, every)
    tab_names = drv.execute_script(TABLE, PANE)["names"]
    drv.execute_script(f"document.querySelector('{PANE} [data-a=copy]').click()")
    H.wait(drv, "return !!window.__maceLastCopy", 10)
    tab_copy = drv.execute_script("const t = window.__maceLastCopy; window.__maceLastCopy = null; return t")
    drv.execute_script(f"document.querySelector('{PANE} [data-a=csv]').click()")
    tab_csv = drv.execute_async_script(LAST)
    _filter(drv, PANE, "")

    _calc(drv, "A/materials.db", cid)
    assert drv.execute_script(LABELS, "#tab-db .dbc-tools") == tab
    assert drv.find_elements("css selector", "#tab-db .dbc-tools .prp-filter")
    _filter(drv, "#tab-db .dbc-tools", "symmetry")
    H.wait(drv, "const n = document.querySelectorAll('#tab-db .dbc .prp-table tr[data-name]').length; return n > 0 && n < arguments[0]", 10, every)
    assert drv.execute_script(TABLE, "#tab-db .dbc")["names"] == tab_names
    assert drv.execute_script("return document.activeElement === document.querySelector('#tab-db .dbc-tools .prp-filter')")
    drv.execute_script("document.querySelector('#tab-db .dbc-tools [data-a=copy]').click()")
    H.wait(drv, "return !!window.__maceLastCopy", 10)
    assert drv.execute_script("return window.__maceLastCopy") == tab_copy
    drv.execute_script("document.querySelector('#tab-db .dbc-tools [data-a=csv]').click()")
    assert drv.execute_async_script(LAST) == tab_csv
    drv.execute_script("document.querySelector('#tab-db .dbc-tools [data-a=json]').click()")
    doc = drv.execute_async_script(LAST)
    assert '"calc_id": "%s"' % cid in doc and '"properties": [' in doc, doc[:400]
    U.shot(drv, "results_tool_bar")
    U.no_errors(drv)


def test_a_run_whose_output_is_gone_grays_extract_and_add_reference(page, served):
    drv, cid = page, served["ids"]["sp"]
    _calc(drv, "G/materials.db", cid)
    acts = {t: (d, w) for t, d, w in drv.execute_script(ACTS, "#tab-db .dbc-tools")}
    assert acts["Extract Again"] == (True, "The output file is not in this folder."), acts
    assert all(acts[t][0] is False for t in BAR[:3]), acts
    if "Add Reference…" in acts:
        assert acts["Add Reference…"] == (True, "The output file is not in this folder."), acts
    U.no_errors(drv)


def test_extract_again_from_the_page(page, served):
    drv, cid = page, served["ids"]["sp"]
    _calc(drv, "X/materials.db", cid)
    n = drv.execute_script("return document.querySelectorAll('#tab-db .dbc .prp-table tr[data-name]').length")
    drv.execute_script("document.querySelector('#tab-db .dbc-tools [data-a=extract]').click()")
    H.wait(drv, "return [...document.querySelectorAll('#toasts .msg')].some((m) => m.textContent.includes("
                "'Extracted diamond_sp.out into materials.db'))", 300)
    H.wait(drv, "return !document.querySelector('#tab-db .dbc-busy') && "
                "document.querySelectorAll('#tab-db .dbc .prp-table tr[data-name]').length === arguments[0]", 60, n)
    assert drv.execute_script("return document.querySelector('#tab-db .dbc-body').getAttribute('aria-label')") == "Results"
    U.no_errors(drv)
