"""The Database explorer in Firefox and Chromium (FIX-P3d), through the real `mace gui` child process: a mixed-code
material's primary method, cell labels and lineage nodes; the academic tag of a pre-screen's model; the ``gap``
property filter (GUI = CLI); the CRYSTAL17 label; the columns a folder file names; a drawn plot through a theme
switch; a pre-screen row and its Calculation page; a run's node and CPU model on the Provenance tab; the by-id
Results of a failed run and of a CRYSTAL child.

Independent sources (V2) as in ``tests/test_fix_p3d_rows.py`` (its staging helpers): the example suite built through
mace_cli, the recorded HPCC LAMMPS run of diamond, the CRYSTAL17 outputs, pre-screen rows as
``mace.builder.screen.on_finish`` writes them; every value the GUI shows here is compared with the CLI's or with
the stored row.
"""
import json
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
pytest.importorskip("ase")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import test_screen_rows as T  # noqa: E402
import test_fix_p3d_rows as F  # noqa: E402


def _cli(cwd, *args):
    e = {k: v for k, v in os.environ.items() if k not in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME", "PYTHONPATH")}
    e.update(MACE_SITE_CONFIG=str(cwd / "site.toml"), MACE_FOLDER_SETTINGS="none", MPLBACKEND="Agg")
    p = subprocess.run([sys.executable, str(H.REPO_ROOT / "mace_cli"), "--no-banner", *map(str, args)],
                       capture_output=True, text=True, env=e, cwd=str(cwd), timeout=1200)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    return p.stdout


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    """The served folder: the suite (its runs' files); A (the suite's database); B (A and pre-screen rows, the
    first one with the academic license pair); M (A, a later LAMMPS OPT of diamond, the node and CPU model on
    diamond's SP); E (A, diamond's SP failed with its error, its BAND a sampled-frame child); c17 (CRYSTAL17);
    L (A and the academic license pair on diamond's BAND row: a tagged row with a band structure, so Compare's plot
    legend shows the tag)."""
    tmp = tmp_path_factory.mktemp("fix_p3d_gui")
    root = tmp / "root"
    root.mkdir()
    _cli(root, "examples", "copy", "suite")
    _cli(root, "analyze", "--extract-properties", "suite", "--db-path", "suite/materials.db", "--register",
         "--skip-unchanged")
    a, b, m, e, lic = root / "A", root / "B", root / "M", root / "E", root / "L"
    T.make_oracle(root / "suite", a)
    for d in (b, m, e, lic):
        T.copy_folder(a, d)
    made = T.add_screens(b)
    F.tag_screen(b / "materials.db", made[0][0])
    F.tag_screen(lic / "materials.db", F.calc_by_type(lic / "materials.db", "diamond", "BAND"))
    lmp = F.stage_lammps(m / "materials.db", dest=m / "lammps-opt", after=F.later(F.newest(m / "materials.db",
                                                                                            "diamond")))
    sp = F.calc_by_type(m / "materials.db", "diamond", "SP")
    F.stage_node(m / "materials.db", sp)
    failed, band = F.calc_by_type(e / "materials.db", "diamond", "SP"), F.calc_by_type(e / "materials.db", "diamond",
                                                                                       "BAND")
    with sqlite3.connect(str(e / "materials.db")) as conn:
        conn.execute("UPDATE calculations SET status = 'failed', error_type = 'SCF_FAILED', error_message = ? "
                     "WHERE calc_id = ?", ("SCF did not converge in 100 cycles", failed))
        conn.execute("UPDATE calculations SET flags_json = ? WHERE calc_id = ?", (json.dumps(F.FRAME), band))
    c17 = F.crystal17_db(root)
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_TEST_HOOKS="1")
    yield {"base": base, "root": root, "a": a, "b": b, "m": m, "e": e, "made": made, "lmp": lmp, "sp": sp,
           "failed": failed, "band": band, "c17": c17, "lic": lic}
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


def _open(drv, rel):
    drv.execute_script("document.querySelectorAll('#tab-db .dbv-tr[data-id]').forEach((r) => r.remove())")
    U.open_doc(drv, rel, wait_atoms=False)
    H.wait(drv, "return window.__mace.activeDoc() && window.__mace.activeDoc().path === arguments[0]", 30, rel)
    H.wait(drv, "return document.querySelectorAll('#tab-db .dbv-tr[data-id]').length > 0", 60)


def _material(drv, mid):
    drv.execute_script("window.__mace.dbView.openMaterial(arguments[0])", mid)
    H.wait(drv, "const t = document.querySelector('#tab-db .dbm-title'); return t && t.textContent === arguments[0] "
                "&& !!document.querySelector('#tab-db .dbm-view')", 30, mid)


def _calc(drv, cid, tab=None):
    drv.execute_script("window.__mace.dbView.openCalc(arguments[0])", cid)
    H.wait(drv, "const v = document.querySelector('#tab-db .dbx-view[data-view=calc]:not([hidden])'); "
                "return v && !!v.querySelector('.dbc-tabs') && !v.querySelector('.dbc .insp-hint .spinner')", 30)
    if tab:
        drv.execute_script("document.querySelector(`#tab-db .dbc-tabs [data-tab=\"${arguments[0]}\"]`).click()", tab)
        H.wait(drv, "return document.querySelector('#tab-db .dbc-body').getAttribute('aria-label') === arguments[0]",
               10, tab)


def _text(drv, sel):
    return drv.execute_script("const e = document.querySelector(arguments[0]); return e ? e.innerText : null", sel)


def _cells(drv):
    """{material: {column label: [cell text, cell title]}} of the Materials table's rows."""
    return drv.execute_script("""const heads = [...document.querySelectorAll('#tab-db .dbv-head .dbv-th')].map((h) => h.innerText.trim());
      const out = {};
      document.querySelectorAll('#tab-db .dbv-tr[data-id]').forEach((r) => {
        out[r.dataset.id] = {}; [...r.children].forEach((td, i) => { out[r.dataset.id][heads[i]] = [td.innerText.trim(), td.title]; }); });
      return out""")


# --- F3-22, F3-13: a mixed-code material ------------------------------------------------------------------------

def test_a_mixed_code_material_keeps_its_dft_primary_method(page, served):
    drv = page
    _open(drv, "M/materials.db")
    _material(drv, "diamond")
    U.shot(drv, "fix_p3d_material_mixed_diamond")
    head = drv.execute_script("return document.querySelector('#tab-db .dbm-card h3').textContent")
    assert "primary method B3LYP-D3BJ" in head, head
    keys = drv.execute_script("""return [...document.querySelectorAll('#tab-db .dbm-keys tr')].map((tr) =>
        [tr.querySelector('th').textContent.trim(), tr.classList.contains('other'), tr.querySelector('[data-calc]').dataset.calc])""")
    # a, b and c of one run share one row (UXR2-h2 row 5); the other methods' rows are under "Other methods"
    assert ["a, b, c (primitive)", False] in [k[:2] for k in keys], keys
    lmp_a = [k for k in keys if k[2] == served["lmp"] and re.fullmatch(r"a(, b(, c)?)? \(cell as run\)", k[0])]
    assert lmp_a and all(k[1] for k in lmp_a), [k for k in keys if k[2] == served["lmp"]]
    assert not [k for k in keys if k[2] == served["lmp"] and not k[1]], keys
    badges = drv.execute_script("return [...new Set([...document.querySelectorAll('#tab-db .dbm-view .dbm-node .badge')]"
                                ".map((b) => b.textContent.trim()))].sort()")
    # the suite's diamond has a QE cell too (c842f104b, merged after this test was written): its lineage shows all
    # three codes (F456-203; the header and key rows above are this test's own)
    assert badges == ["CRYSTAL23", "LAMMPS", "Quantum ESPRESSO"], badges
    _calc(drv, served["lmp"])
    H.wait(drv, "return document.querySelectorAll('#tab-db .dbc-body tr').length > 5", 30)
    body = _text(drv, "#tab-db .dbc-body")
    assert "a (cell as run)" in body and "(primitive" not in body, body[:2000]
    U.no_errors(drv)


# --- F3-31: the academic tag ----------------------------------------------------------------------------------------

def test_the_academic_tag_in_the_explorer(page, served):
    drv = page
    cid, mid = served["made"][0][0], served["made"][0][1]
    want = f"{T.MODEL} {F.TAG}"
    _open(drv, "B/materials.db")
    drv.execute_script("document.querySelector('#tab-db [data-seg=calcs]').click()")
    H.wait(drv, "return !!document.querySelector(`#tab-db .dbl-table tr[data-calc=\"${arguments[0]}\"]`)", 30, cid)
    cells = drv.execute_script("return [...document.querySelector(`#tab-db .dbl-table tr[data-calc=\"${arguments[0]}\"]`)"
                               ".children].map((td) => td.innerText.trim())", cid)
    # the lists name the model with its "Academic" chip (UXR2-h2 row 16); the Calculation page keeps the tag
    chip = f"{T.MODEL} Academic"
    assert cells[3] == chip, cells
    U.shot(drv, "fix_p3d_calcs_view_tagged")
    _material(drv, mid)
    node = drv.execute_script("const n = document.querySelector(`#tab-db .dbm-view [data-calc=\"${arguments[0]}\"]`); "
                              "return n && n.innerText", cid)
    assert node and chip in " ".join(node.split()), node
    _calc(drv, cid)
    assert chip in _text(drv, "#tab-db .dbc .dbc-line") and F.TAG not in _text(drv, "#tab-db .dbc .dbc-line"), \
        _text(drv, "#tab-db .dbc .dbc-line")
    U.no_errors(drv)


def _compare(drv, ids):
    """Compare ``ids`` on its Values tab (the view keeps the tab it showed last)."""
    drv.execute_script("window.__mace.dbView.compare(arguments[0])", ids)
    H.wait(drv, "const t = document.querySelector('#tab-db .dbcmp [data-tab=Values]'); "
                "if (t && t.getAttribute('aria-selected') !== 'true') t.click(); "
                "return [...document.querySelectorAll('#tab-db .dbcmp-table thead [data-calc]')].map((b) => "
                "b.dataset.calc).join() === arguments[0]", 30, ",".join(ids))


def _compare_heads(drv):
    """Compare's column heads: [calc id, the method line under it]."""
    return drv.execute_script("return [...document.querySelectorAll('#tab-db .dbcmp-table thead th[scope=col]')]"
                              ".slice(1).map((th) => [th.querySelector('[data-calc]').dataset.calc, "
                              "th.querySelector('.muted').innerText.trim()])")


def test_compare_shows_the_academic_tag(page, served):
    """The column head (Values) and the plot legend (Plots) of Compare name an academic model with its row's tag
    (the stored ``license_tag``), the untagged run of the same model without it; the methods are the CLI's
    ``--action calculations --json`` ones."""
    drv = page
    cid, mid = served["made"][0][0], served["made"][0][1]
    other = next(c for c, m, _s, _f in served["made"][1:] if m == mid)
    want = f"{T.MODEL} {F.TAG}"
    _open(drv, "B/materials.db")
    _compare(drv, [cid, other])
    assert _compare_heads(drv) == [[cid, f"{T.MODEL} Academic"], [other, T.MODEL]], _compare_heads(drv)
    U.shot(drv, "fix_p3r_compare_tagged_values")
    ldb = served["lic"] / "materials.db"
    band, hbn = F.calc_by_type(ldb, "diamond", "BAND"), F.calc_by_type(ldb, "hBN", "BAND")
    doc = json.loads(_cli(served["root"], "database", "--action", "calculations", "--material-id", "diamond",
                          "--json", "--db-path", "L/materials.db"))
    method = next(c["method"] for c in doc["calculations"] if c["calc_id"] == band)
    assert method.endswith(" " + F.TAG), method
    _open(drv, "L/materials.db")
    _compare(drv, [band, hbn])
    assert _compare_heads(drv)[0] == [band, method[:-len(F.TAG)].rstrip() + " Academic"]
    drv.execute_script("document.querySelector('#tab-db .dbcmp [data-tab=Plots]').click()")
    try:
        H.wait(drv, "const f = document.querySelector('#tab-db .dbcmp-fig'); return f && Number(f.dataset.traces || 0) > 0",
               60)
    except AssertionError:                  # what the Plots tab shows instead (a message, an empty figure) and why
        raise AssertionError("Compare drew no plot: " + str(drv.execute_script(
            "const f = document.querySelector('#tab-db .dbcmp-fig'); return f ? [f.isConnected, f.dataset.traces, "
            "f.innerText.slice(0, 300), document.querySelector('#tab-db .dbcmp-body').getAttribute('aria-label'), "
            "!!window.Plotly] : 'no figure'")) + f"; errors: {H.errors(drv)}")
    legend = drv.execute_script("return [...document.querySelectorAll('#tab-db .dbcmp-fig .legendtext')]"
                                ".map((t) => t.textContent)")
    U.shot(drv, "fix_p3r_compare_tagged_plots")
    assert [x for x in legend if x.startswith("diamond · BAND · ") and x.endswith(f" / {method}")], legend
    assert [x for x in legend if x.startswith("hBN · BAND · ") and F.TAG not in x], legend
    U.no_errors(drv)


def test_the_method_filter_option_carries_the_tag(page, served):
    """The method filter lists the tagged model's name with its tag; the option's value stays the stored name, and
    choosing it shows the materials the fixture gave a row of that method (``add_screens``)."""
    drv = page
    _open(drv, "B/materials.db")
    H.wait(drv, "return document.querySelectorAll('#tab-db .dbv-method option').length > 1", 30)
    opts = drv.execute_script("return [...document.querySelectorAll('#tab-db .dbv-method option')].map((o) => "
                              "[o.value, o.textContent])")
    # the method by its name, once (UXR2-h2 row 16: the License filter tells the tagged runs apart)
    assert [T.MODEL, T.MODEL] in opts and not [o for o in opts if F.TAG in o[1]], opts
    mids = sorted({m for _c, m, _s, _f in served["made"]})
    drv.execute_script("const s = document.querySelector('#tab-db .dbv-method'); s.value = arguments[0]; "
                       "s.dispatchEvent(new Event('change', {bubbles: true}))", T.MODEL)
    H.wait(drv, "return [...document.querySelectorAll('#tab-db .dbv-tr[data-id]')].map((r) => r.dataset.id).sort()"
                ".join() === arguments[0]", 30, ",".join(mids))
    U.shot(drv, "fix_p3r_method_filter_tagged")
    drv.execute_script("const s = document.querySelector('#tab-db .dbv-method'); s.value = ''; "
                       "s.dispatchEvent(new Event('change', {bubbles: true}))")
    U.no_errors(drv)


# --- F3-19: the default columns at 1280 px and the hidden ones -------------------------------------------------------

def _columns(drv):
    """The header's drawn columns, the count line's mark of the hidden ones (text, accessible name, focusable, its
    width) and the sideways scroll (px)."""
    return drv.execute_script("""const away = document.querySelector('#tab-db .dbv-away');
      const sc = document.querySelector('#tab-db .dbv-scroll');
      return {cols: [...document.querySelectorAll('#tab-db .dbv-head .dbv-th')].map((h) => h.innerText.trim()).filter(Boolean),
        mark: away && !away.hidden ? {text: away.innerText.trim(), name: away.getAttribute('aria-label'),
          tab: away.tabIndex, w: away.getBoundingClientRect().width} : null,
        filler: document.querySelector('#tab-db .dbv-head .dbv-th[role=presentation]').title || '',
        sideways: sc.scrollWidth - sc.clientWidth}""")


DEFAULT_COLS = ["Material", "Formula", "Dimensionality", "Symmetry", "Codes", "Runs", "Band gap (eV)", "Finished"]
#: Settings › Database columns' keys of DEFAULT_COLS (table.js ALL_COLS)
DEFAULT_KEYS = ["material_id", "formula", "dimensionality", "space_group", "codes", "n_completed", "band_gap",
                "finished_at"]
# At 1280x800 (explorer and inspector open) the table has 622 px (Firefox) and 619 px (Chromium) of room, measured in
# both browsers on A and B at this change. What each default column needs there (the wider of its header and its
# widest drawn cell plus 1 px, or its floor): Material 106, Formula 88 (floor), Dimensionality 104, Symmetry 124
# (floor), Runs 115, Band gap 96; with the 17 px the table keeps for a scrollbar these six need 650 px, so after
# Finished and Codes, Dimensionality gives way too (the drop order), and Symmetry stays (the five need 546 px).
# UXR2-h row 13: the Band gap cell carries its mesh note ("(SCF mesh)"), so Symmetry gives way too at 1280
AT_1280 = ["Material", "Formula", "Runs", "Band gap (eV)"]


@pytest.mark.parametrize("db", ["A", "B"])
def test_the_default_columns_at_1280_and_the_mark_of_the_hidden_ones(page, served, db):
    from selenium.webdriver.common.action_chains import ActionChains
    from selenium.webdriver.common.keys import Keys
    drv = page
    _open(drv, f"{db}/materials.db")
    got = _columns(drv)
    U.shot(drv, f"fix_p3r_columns_{db}_1280")
    assert got["cols"] == AT_1280 and got["sideways"] <= 0, got
    hidden = [c for c in DEFAULT_COLS if c not in got["cols"]]
    # the hidden columns named in words, in the table's order: plain text, not a Tab stop (UXR2-h row 15)
    assert got["mark"] and got["mark"]["text"] == f"{len(hidden)} columns hidden at this width: " + ", ".join(hidden), got
    assert got["mark"]["name"] is None and got["mark"]["w"] > 20, got
    assert got["mark"]["tab"] == -1 and not got["filler"], got
    drv.execute_script("document.querySelector('#tab-db .dbv-more').focus()")
    ActionChains(drv).send_keys(Keys.TAB).perform()
    assert drv.execute_script("return document.querySelector('#tab-db .dbv-table').contains(document.activeElement)")
    U.reset(drv, 1920, 1080)
    _open(drv, f"{db}/materials.db")
    got = _columns(drv)
    U.shot(drv, f"fix_p3r_columns_{db}_1920")
    assert got["cols"] == DEFAULT_COLS and got["mark"] is None and got["sideways"] <= 0, got
    U.no_errors(drv)


def test_the_columns_the_mark_names_show_once_named_in_settings(page, served):
    """What the mark tells a user to do: naming the columns in Settings › Database columns shows every column it
    named at 1280 px (a named set is shown whole, sideways scroll allowed), and the mark goes."""
    drv = page
    _open(drv, "A/materials.db")
    got = _columns(drv)
    named = got["mark"]["text"].split(": ")[1].split(", ")         # UXR2-h row 15: the sentence names them
    assert named == [c for c in DEFAULT_COLS if c not in got["cols"]], got
    try:
        drv.execute_script("window.__mace.settings.set('database.columns', arguments[0])", DEFAULT_KEYS)
        drv.execute_script("window.__mace.closeAll()")          # the view draws its header again when it opens
        _open(drv, "A/materials.db")
        got = _columns(drv)
        U.shot(drv, "fix_p3r_columns_named_1280")
        assert got["cols"] == DEFAULT_COLS and all(c in got["cols"] for c in named) and got["mark"] is None, got
    finally:
        drv.execute_script("window.__mace.settings.set('database.columns', null)")
    U.no_errors(drv)


# --- F3-06: the gap filter ------------------------------------------------------------------------------------------

def test_the_gap_filter_is_the_cli_s(page, served):
    drv = page
    root = served["root"]
    text = _cli(root, "database", "--action", "query", "--filter", "gap > 5", "--db-path", "A/materials.db")
    lines = text.splitlines()
    start = next(i for i, ln in enumerate(lines) if set(ln.strip()) == {"-"})
    cli = {ln.split()[0] for ln in lines[start + 1:] if ln.strip() and not ln.startswith(("...", "Use"))}
    assert "diamond" in cli and "EC" not in cli, cli
    _open(drv, "A/materials.db")
    gaps = {m: c["Band gap (eV)"] for m, c in _cells(drv).items()}
    assert gaps["diamond"][1].startswith("Band gap of BAND "), gaps["diamond"]     # its label and run (UXR2-h row 13)
    assert "BAND" in gaps["diamond"][1]
    hint = drv.execute_script("return document.querySelector('#tab-db .dbv-addexpr').title")
    assert "e.g. gap > 3" in hint, hint
    drv.execute_script("document.querySelector('#tab-db .dbv-addexpr').click()")
    drv.execute_script("const i = document.querySelector('#tab-db .dbv-expr input'); i.value = 'gap > 5'; "
                       "document.querySelectorAll('#tab-db .dbv-tr[data-id]').forEach((r) => r.remove()); "
                       "i.dispatchEvent(new Event('change', {bubbles: true}))")
    # the filtered state: the filter is applied after its debounce (table.js, DEBOUNCE) and the unfiltered rows may be
    # drawn again before it, so wait until the drawn rows are the CLI's set or the wait ends (then the assertion below
    # says what was drawn)
    try:
        H.wait(drv, "return [...document.querySelectorAll('#tab-db .dbv-tr[data-id]')].map((r) => r.dataset.id).sort()"
                    ".join() === arguments[0]", 30, ",".join(sorted(cli)))
    except AssertionError:
        pass
    got = set(drv.execute_script("return [...document.querySelectorAll('#tab-db .dbv-tr[data-id]')].map((r) => r.dataset.id)"))
    U.shot(drv, "fix_p3d_gap_filter")
    assert got == cli, (got, cli)
    shown = {m: float(c["Band gap (eV)"][0].split()[0]) for m, c in _cells(drv).items()}     # "5.2161 (SCF mesh)"
    assert all(v > 5 for v in shown.values()), shown
    drv.execute_script("document.querySelector('#tab-db [data-act=rmexpr]').click()")
    U.no_errors(drv)


# --- F3-07: CRYSTAL17 ----------------------------------------------------------------------------------------------

def test_a_crystal17_run_reads_crystal17(page, served):
    drv = page
    U.reset(drv, 1920, 1080)                        # the Codes column (it gives way at 1280 px: the table fit)
    _open(drv, "c17/materials.db")
    cell = _cells(drv)["diamond"]["Codes"][0]
    assert cell == "CRYSTAL17 v1.0.2", cell
    U.shot(drv, "fix_p3d_crystal17_materials")
    _calc(drv, F.calc_by_type(served["c17"], "diamond", "SP"))
    line = _text(drv, "#tab-db .dbc .dbc-line")
    assert line.startswith("CRYSTAL17 v1.0.2 · ") and "CRYSTAL23" not in line, line
    U.shot(drv, "fix_p3d_crystal17_calc")
    _open(drv, "A/materials.db")
    # the suite's diamond has QE and LAMMPS runs too (merged after this test was written; §5.3 a): its cell shows the
    # CRYSTAL badge first, the other codes named in the cell's title (RF456-R1-6)
    badge = drv.execute_script("const r = document.querySelector('#tab-db .dbv-tr[data-id=\"diamond\"]'); const i = "
                               "[...document.querySelectorAll('#tab-db .dbv-head .dbv-th')].findIndex((h) => "
                               "h.innerText.trim() === 'Codes'); return r.children[i].querySelector('.badge').textContent")
    assert badge == "CRYSTAL23 v1.0.1", badge
    assert _cells(drv)["diamond"]["Codes"][1].startswith("CRYSTAL23 v1.0.1, "), _cells(drv)["diamond"]["Codes"]
    U.no_errors(drv)


# --- F3-08: the columns a folder file names ---------------------------------------------------------------------------

def test_the_explorer_columns_from_the_folder_file(page, served):
    drv = page
    base = served["base"]
    cols = ["formula", "codes", "band_gap", "finished_at"]
    st, _, out = U.req(base, "api/folder-settings", data={"set": {"database.columns": cols}})
    assert st == 200, out
    try:
        H.load(drv, base)
        _open(drv, "A/materials.db")
        heads = drv.execute_script("return [...document.querySelectorAll('#tab-db .dbv-head .dbv-th')].map((h) => h.innerText.trim()).filter(Boolean)")
        assert heads == ["Formula", "Codes", "Band gap (eV)", "Finished"], heads
        U.shot(drv, "fix_p3d_columns_from_folder")
        st, _, out = U.req(base, "api/folder-settings", data={"set": {"database.columns": ["formula", "nope"]}})
        assert st == 400 and all(c in json.dumps(out) for c in cols), out
    finally:
        U.req(base, "api/folder-settings", data={"unset": ["database.columns"]})
        H.load(drv, base)
    U.no_errors(drv)


# --- F3-09: a drawn plot follows the theme ---------------------------------------------------------------------------

def _tick_fill(drv):
    return drv.execute_script("const t = document.querySelector('#tab-db .dbc-plot[data-kind=band] .xtick text, "
                              "#tab-db .dbc-plot[data-kind=band] .ytick text'); return t && getComputedStyle(t).fill")


def test_a_drawn_band_plot_follows_a_theme_switch(page, served):
    drv = page
    _open(drv, "A/materials.db")
    _calc(drv, F.calc_by_type(served["a"] / "materials.db", "diamond", "BAND"), "Plots")
    H.wait(drv, "const s = document.querySelector('#tab-db .dbc-plot[data-kind=band]'); "
                "return s && Number(s.dataset.traces || 0) > 0", 60)
    light = _tick_fill(drv)
    drv.execute_script("window.__mace.settings.set('theme', 'dark')")
    want = drv.execute_script("return getComputedStyle(document.body).color")
    H.wait(drv, "const t = document.querySelector('#tab-db .dbc-plot[data-kind=band] .ytick text'); "
                "return t && getComputedStyle(t).fill === arguments[0]", 10, want)
    U.shot(drv, "fix_p3d_band_plot_dark_after_switch")
    assert _tick_fill(drv) == want != light
    drv.execute_script("window.__mace.settings.set('theme', 'light')")
    U.no_errors(drv)


# --- F3-36, F3-42: a pre-screen row and its page ------------------------------------------------------------------

@pytest.mark.parametrize("size", [(1280, 800), (1920, 1080)])
def test_a_pre_screen_row_in_the_calculations_view(page, served, size):
    drv = page
    U.reset(drv, *size)
    _open(drv, "B/materials.db")
    drv.execute_script("document.querySelector('#tab-db [data-seg=calcs]').click()")
    screens = [c for c, _m, step, _f in served["made"] if step == "OPT"]
    H.wait(drv, "return !!document.querySelector(`#tab-db .dbl-table tr[data-calc=\"${arguments[0]}\"]`)", 30, screens[0])
    got = drv.execute_script("""return arguments[0].map((c) => { const tr = document.querySelector(`#tab-db .dbl-table tr[data-calc="${c}"]`);
        if (!tr) return null; const chip = tr.children[1].querySelector('.chip');
        return [chip && chip.textContent.trim(), chip && chip.offsetWidth > 0, tr.querySelector('.c-key').innerText.trim()]; })""",
                             screens[:1])
    U.shot(drv, f"fix_p3d_calcs_view_screen_{size[0]}")
    assert got[0][:2] == ["pre-screen", True], got
    # add_screens' first screening key, mlip_energy_per_atom = -1.5 (E<sub>MLIP</sub>: "EMLIP" as text)
    assert re.fullmatch(r"EMLIP per atom -1\.50* eV/atom", got[0][2]), got
    plain = drv.execute_script("return [...document.querySelectorAll('#tab-db .dbl-table tr[data-calc]')].filter((tr) => "
                               "!tr.children[1].querySelector('.chip')).length")
    assert plain > 0
    U.no_errors(drv)


def test_a_pre_screen_s_calculation_page(page, served):
    drv = page
    tagged, other = served["made"][0][0], served["made"][1][0]
    _open(drv, "B/materials.db")
    for cid, tag in ((tagged, f" {F.TAG}"), (other, "")):
        _calc(drv, cid)
        line = _text(drv, "#tab-db .dbc .dbc-line")
        assert line == f"MACE MLIP engine · {T.MODEL}{' Academic' if tag else ''} · tier 1 · StubSet (made up for the tests)", line
        acts = drv.execute_script("return [...document.querySelectorAll('#tab-db .dbc .dbm-acts button')].map((b) => b.innerText.trim())")
        assert "Set Up Next Calculation…" not in acts and "Open Output" in acts, acts
    U.shot(drv, "fix_p3d_screen_calc_page")
    _calc(drv, other, "Settings")
    assert "SCF settings" not in _text(drv, "#tab-db .dbc-body")
    drv.execute_script("[...document.querySelectorAll('#tab-db .dbc .dbm-acts button')].find((b) => b.innerText.trim() === 'Open Output').click()")
    H.wait(drv, "const d = window.__mace.activeDoc(); return d && d.kind === 'text'", 30)       # opened as text
    H.wait(drv, "return document.body.innerText.includes('\"status\": \"screened\"')", 30)
    U.shot(drv, "fix_p3d_screen_index_as_text")
    U.no_errors(drv)


# --- F3-92, F3-135: the node and CPU model ------------------------------------------------------------------------

def test_the_node_and_cpu_model_on_the_provenance_tab(page, served):
    drv = page
    root = served["root"]
    doc = json.loads(_cli(root, "database", "--action", "calculations", "--material-id", "diamond", "--json",
                          "--db-path", "M/materials.db"))
    c = next(x for x in doc["calculations"] if x["calc_id"] == served["sp"])
    _open(drv, "M/materials.db")
    _calc(drv, served["sp"], "Provenance")
    kv = drv.execute_script("return Object.fromEntries([...document.querySelectorAll('#tab-db .dbc-body tr')].map((tr) => "
                            "[tr.querySelector('th').innerText.trim(), tr.querySelector('td').innerText.trim()]))")
    U.shot(drv, "fix_p3d_provenance_node")
    assert kv.get("Node") == c["host"] == F.NODE["host"] and kv.get("CPU model") == c["cpu_model"] == F.NODE["cpu_model"], kv
    _calc(drv, F.calc_by_type(served["m"] / "materials.db", "diamond", "OPT"), "Provenance")
    assert "Node" not in _text(drv, "#tab-db .dbc-body")
    U.no_errors(drv)


# --- F3-109: the by-id Results of a failed run and of a CRYSTAL child ------------------------------------------------

def test_by_id_results_of_a_failed_run_and_of_a_crystal_child(served):
    base = served["base"]
    st, _, doc = U.req(base, f"api/properties/run?db=E/materials.db&calc={served['failed']}")
    assert st == 200, doc
    assert doc["calc"]["error_type"] == "SCF_FAILED" and doc["calc"]["error_message"] == \
        "SCF did not converge in 100 cycles", doc["calc"]
    st, _, doc = U.req(base, f"api/properties/run?db=E/materials.db&calc={served['band']}")
    assert st == 200, doc
    assert "Frame 26 of the parent's trajectory (frame rule sample:3)" in (doc.get("run_info") or {}).get("handoff", []), \
        doc.get("run_info")


# --- F3-153: the reduced formula every reader of the database list shows -----------------------------------------

def test_every_reader_shows_the_reduced_formula(page, served):
    """The reduced formula of the list on the visible text of the Materials table, the Material page's header and the
    shell's Materials.db section: a carbon compound in Hill order (C, then H, then the others alphabetically; E. A.
    Hill, J. Am. Chem. Soc. 22, 478 (1900); Marcus, round 140 "6B"), so EC's stored C3H4O3 reads "C3H4O3"; a formula
    without carbon as 1.1.6 gave it (``mace/utils/formula.py`` ``reduced_formula``, Pauling electronegativity
    order: SOD's stored O2Si reads "SiO2")."""
    drv = page
    want = "C3H4O3"
    _open(drv, "A/materials.db")
    cells = _cells(drv)
    assert cells["EC"]["Formula"][0] == want and cells["SOD"]["Formula"][0] == "SiO2", cells
    assert cells["polyacetylene"]["Formula"][0] == "CH", cells
    _material(drv, "EC")
    head = drv.execute_script("return document.querySelector('#tab-db .dbm-head .dbm-formula').innerText.trim()")
    assert head == want, head
    drv.execute_script("const t = document.getElementById('db-toggle'); if (t && t.getAttribute('aria-expanded') !== 'true') t.click()")
    H.wait(drv, "return !!document.querySelector('#db-rows .db-mat[data-mat=\"EC\"] .f')", 30)
    shell = drv.execute_script("return document.querySelector('#db-rows .db-mat[data-mat=\"EC\"] .f').innerText.trim()")
    U.shot(drv, "fix_p3d_reduced_formula_readers")
    assert shell == want, shell
    U.no_errors(drv)
