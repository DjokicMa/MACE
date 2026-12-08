"""The Material page's "Magnetic orderings" card in a browser (MAG-SPEC §7.4), Firefox, and Chromium with
MACE_GUI_BROWSER=chromium.

The databases are tests/test_mag_h_rows.py's: the example suite's four magnetic studies built with the suite's own
folder build, and the copy with its doctored runs (a), (b) and (c) (that file's docstring says how each is made).
The card sits between Key results and Calculations, one table per group of comparable runs; the first row of each
reads "0 (lowest)"; the nonmagnetic run reads "Nonmagnetic"; the changed run's sentence is on the page and its mark has
the accessible name "Order changed"; a row opens its Calculation page; Compare opens with the group's runs; a material
without a group has no card; nothing scrolls sideways at 1280 x 800 (the Inspector open) and 1920 x 1200.
"Continue With…" (the copy of ``mace database --action orderings --select``): with the lowest alone ticked it writes
what ``--select lowest`` writes; with the near-degenerate FM listed ("+3 meV") and ticked, the layout of
``--select within:5`` and its closing line as the dialog's answer; the tick boxes are reached by the keyboard and
named ("FM, 3 meV above the lowest").
"""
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
from test_uxr2_h1_explorer_e2e import _open  # noqa: E402
import test_mag_h_rows as R  # noqa: E402

REAL = "real/materials.db"
DOC = "doctored/materials.db"
NOCARD = "nocard/materials.db"
NEAR = "near/materials.db"
QE = ("qe/2-dense-3d/NiO/MAGNETIC", "qe/3-slab-2d/CrI3/MAGNETIC")


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    pytest.importorskip("ase")
    pytest.importorskip("spglib")
    tmp = tmp_path_factory.mktemp("mag_h_card")
    root = tmp / "root"
    root.mkdir()
    R.build(R._copy_studies(root / "real"), tmp)
    doc = R._copy_studies(root / "doctored")
    R._doctor(doc, R._ry_per_fu(doc, "AFM-2", 2))
    R.build(doc, tmp)
    # the Quantum ESPRESSO studies with (c): NiO's runs form one table and FM is 3 meV above the lowest
    from mace.core.units import RY_TO_EV
    near = R._copy_studies(root / "near", QE)
    R._doctor_c(near / R.QE_NIO, R._ry_per_fu(near, "AFM-2", 2) + 0.003 / RY_TO_EV)
    R.build(near, tmp)
    # a copy whose NiO runs carry no magnetic result (their ordering and state rows removed)
    import shutil
    import sqlite3
    (root / "nocard").mkdir()
    shutil.copy2(root / REAL, root / NOCARD)
    with sqlite3.connect(str(root / NOCARD)) as conn:
        conn.execute("DELETE FROM properties WHERE material_id = 'NiO' AND property_name IN "
                     "('magnetic_ordering_id', 'magnetic_state_reached')")
    a = U.start_app(tmp, width=1280, height=800, root=root)
    try:
        yield a
    finally:
        U.stop_app(a)


def _material(drv, mid):
    drv.execute_script("window.__mace.dbView.openMaterial(arguments[0])", mid)
    H.wait(drv, "const t = document.querySelector('#tab-db .dbm-title'); return t && t.textContent === arguments[0] && "
                "document.querySelectorAll('#tab-db .dbm-view [data-calc]').length > 0", 30, mid)


def _rows(root, db, mid):
    from mace.gui import db as gdb
    from mace.properties import rows
    return gdb.read(root / db, lambda conn: rows.orderings(conn, mid))


def _shown(drv):
    return drv.execute_script("""return [...document.querySelectorAll('#tab-db .dbm-ord-group')].map((g) => ({
        caption: g.querySelector('.dbm-ord-cap-t').textContent,
        rows: [...g.querySelectorAll('tr.dbm-ord-row')].map((r) => [r.dataset.calc, ...[...r.cells].map((c) => c.textContent.replace(/\\s+/g, ' ').trim())])}))""")


def _no_side_scroll(drv):
    return drv.execute_script("""const d = document.documentElement, m = document.querySelector('#tab-db .dbm'),
        c = document.querySelector('#tab-db .dbm-ord');
      return {page: d.scrollWidth - d.clientWidth, material: m.scrollWidth - m.clientWidth, card: c.scrollWidth - c.clientWidth}""")


def test_the_card_sits_between_key_results_and_calculations(app):
    drv, root = app[0], app[2]
    _open(drv, REAL)
    _material(drv, "NiO")
    order = drv.execute_script("return [...document.querySelectorAll('#tab-db .dbm > section')].map((s) => "
                               "s.querySelector('h3').firstChild.textContent.trim())")
    assert order == ["Key results", "Magnetic orderings", "Calculations"], order
    want = _rows(root, REAL, "NiO")
    got = _shown(drv)
    U.shot(drv, "mag_h_card_nio_1280")
    assert [g["caption"] for g in got] == [g["caption"] for g in want["groups"]], got
    for g, w in zip(got, want["groups"]):
        assert [r[0] for r in g["rows"]] == [r["calc_id"] for r in w["rows"]]
        assert g["rows"][0][3] == "0 (lowest)", g["rows"][0]
        # each cell is the row builder's: ordering, set, ΔE, E − E(FM), state, kept, net, largest moment
        for r, x in zip(g["rows"], w["rows"]):
            assert not x["near"] and r[1:9] == [x["label"], x["set"], x["de"], x["e_vs_fm"], x["state"],
                                                x["kept_text"], x["net"], x["max_site"]], (r, x)
    qe = next(g for g in got if g["caption"].startswith("Quantum ESPRESSO"))
    assert qe["rows"][-1][1] == "Nonmagnetic"
    assert drv.execute_script("return !!document.querySelector('#inspector') && "
                              "document.querySelector('#inspector').getBoundingClientRect().width > 0")
    over = _no_side_scroll(drv)
    assert over == {"page": 0, "material": 0, "card": 0}, over
    # no word breaks inside itself: each visible cell is at least as wide as its longest word
    broken = drv.execute_script("""const out = [];
      for (const c of document.querySelectorAll('#tab-db .dbm-ord-table th, #tab-db .dbm-ord-table td')) {
        if (c.offsetParent === null || !c.textContent.trim()) continue;
        const r = document.createRange(); r.selectNodeContents(c);
        const lines = new Set([...r.getClientRects()].map((x) => Math.round(x.top)));
        for (const w of c.textContent.split(/\\s+/).filter(Boolean)) {
          const s = document.createElement('span'); s.style.whiteSpace = 'nowrap'; s.style.font = getComputedStyle(c).font;
          s.textContent = w; document.body.appendChild(s); const need = s.getBoundingClientRect().width; s.remove();
          if (need > c.clientWidth + 1) out.push([w, need, c.clientWidth]); } }
      return out""")
    assert not broken, broken
    # below 900 px of the page Symmetry, Cell and From fold under each row
    folded = drv.execute_script("""const m = document.querySelector('#tab-db .dbm').clientWidth;
      const th = document.querySelector('#tab-db .dbm-ord-table th.c-fold');
      const sub = document.querySelector('#tab-db .dbm-ord-sub .dbm-ord-fold-t');
      return {width: m, cols: getComputedStyle(th).display !== 'none', fold: getComputedStyle(sub).display !== 'none'}""")
    assert folded["cols"] == (folded["width"] > 900) and folded["fold"] == (folded["width"] <= 900), folded
    U.no_errors(drv)


def test_the_card_fits_at_1920(app):
    drv = app[0]
    _open(drv, REAL, 1920, 1200)
    _material(drv, "NiO")
    U.shot(drv, "mag_h_card_nio_1920")
    over = _no_side_scroll(drv)
    assert over == {"page": 0, "material": 0, "card": 0}, over
    U.no_errors(drv)


def test_the_changed_run_says_so_with_a_named_mark(app):
    drv, root = app[0], app[2]
    _open(drv, DOC)
    _material(drv, "NiO")
    want = _rows(root, DOC, "NiO")
    changed = [r for g in want["groups"] for r in g["rows"] if r["changed"]]
    assert len(changed) == 1 and changed[0]["ordering"] == "AFM-1"
    cid = changed[0]["calc_id"]
    got = drv.execute_script("""const r = document.querySelector(`#tab-db tr.dbm-ord-row[data-calc="${arguments[0]}"]`);
      const m = r.querySelector('.dbm-ord-mark'), sub = r.nextElementSibling;
      return {mark: m && m.getAttribute('aria-label'), role: m && m.getAttribute('role'), tint: r.classList.contains('chg'),
              note: sub.querySelector('.dbm-ord-note').textContent, kept: r.cells[5].textContent.trim(),
              bg: getComputedStyle(r).backgroundColor}""", cid)
    U.shot(drv, "mag_h_card_doctored_1280")
    assert got["mark"] == "Order changed" and got["role"] == "img" and got["tint"], got
    assert got["note"] == "Changed: 1 of 2 sites flipped, ended ferromagnetic; same state as FM", got
    assert got["kept"] == "Changed" and got["bg"] not in ("rgba(0, 0, 0, 0)", "transparent"), got
    # the near-degenerate FM, and the 60 Ry runs in a table of their own
    text = drv.execute_script("return document.querySelector('#tab-db .dbm-ord').innerText")
    assert "within 5 meV of the lowest" in text and "ecutwfc 60 Ry" in text, text
    U.no_errors(drv)


def test_a_row_opens_its_calculation_and_compare_takes_the_group(app):
    drv, root = app[0], app[2]
    _open(drv, REAL)
    _material(drv, "NiO")
    want = _rows(root, REAL, "NiO")["groups"][0]
    first = want["rows"][1]["calc_id"]
    drv.execute_script("document.querySelector(`#tab-db tr.dbm-ord-row[data-calc=\"${arguments[0]}\"] th button`).click()",
                       first)
    H.wait(drv, "const v = window.__mace.dbView.view(); return v.view === 'calc' && v.calc === arguments[0] && "
                "!!document.querySelector('#tab-db .dbc-tabs')", 30, first)
    _material(drv, "NiO")
    drv.execute_script("document.querySelector('#tab-db .dbm-ord-group [data-act=ordcmp]').click()")
    H.wait(drv, "return document.querySelectorAll('#tab-db .dbcmp-table thead [data-calc]').length === arguments[0]",
           30, len(want["compare"]))
    ids = drv.execute_script("return [...document.querySelectorAll('#tab-db .dbcmp-table thead [data-calc]')]"
                             ".map((b) => b.dataset.calc)")
    assert ids == want["compare"] and drv.execute_script("return window.__mace.dbView.view().view") == "compare", ids
    U.no_errors(drv)


def test_a_material_without_a_group_has_no_card(app):
    drv, root = app[0], app[2]
    _open(drv, REAL)
    # CRYSTAL's CrI3 has one finished run (no table) and Quantum ESPRESSO's two: the card shows that one group
    _material(drv, "CrI3")
    groups = _rows(root, REAL, "CrI3")["groups"]
    assert len(drv.execute_script("return [...document.querySelectorAll('#tab-db .dbm-ord-group')]")) == len(groups)
    # runs that carry no magnetic result: no card, and the page's payload has no orderings key
    assert _rows(root, NOCARD, "NiO")["groups"] == []
    _open(drv, NOCARD)
    _material(drv, "NiO")
    assert drv.execute_script("return document.querySelector('#tab-db .dbm-ord')") is None
    st, _, doc = U.req(app[1], f"api/db/x/material?path={NOCARD}&id=NiO")
    assert st == 200 and "orderings" not in doc, (st, sorted(doc))
    st, _, doc = U.req(app[1], f"api/db/x/material?path={REAL}&id=NiO")
    assert st == 200 and doc["orderings"]["groups"] == _rows(root, REAL, "NiO")["groups"]
    U.no_errors(drv)


def _dialog(drv):
    drv.execute_script("document.querySelector('#tab-db .dbm-ord [data-act=ordcont]').click()")
    H.wait(drv, "const d = document.getElementById('dbm-ord-continue'); return d && d.open", 10)


def _tree(p):
    return sorted(x.relative_to(p).as_posix() for x in p.rglob("*") if x.is_file())


def test_continue_with_the_lowest_writes_what_select_lowest_writes(app):
    import filecmp
    import subprocess
    drv, root = app[0], app[2]
    tmp = root.parent
    _open(drv, NEAR)
    _material(drv, "NiO")
    _dialog(drv)
    got = drv.execute_script("""const d = document.getElementById('dbm-ord-continue');
      return [...d.querySelectorAll('.dbm-ord-pick')].filter((l) => !l.hidden).map((l) => ({
        name: l.querySelector('input').getAttribute('aria-label'), on: l.querySelector('input').checked,
        text: l.innerText.replace(/\\s+/g, ' ').trim()}))""")
    U.shot(drv, "mag_h_continue_dialog")
    assert got == [{"name": "AFM-2, the lowest", "on": True, "text": "AFM-2 0 (lowest)"},
                   {"name": "FM, 3 meV above the lowest", "on": False, "text": "FM +3 meV"}], got
    drv.execute_script("""const d = document.getElementById('dbm-ord-continue');
      d.querySelector('[data-f=dest]').value = 'near/from-dialog'; d.querySelector('[data-act=ordcopy]').click()""")
    H.wait(drv, "return /Selected 1 ordering of 1 material/.test(document.querySelector('#dbm-ord-continue .dbm-ord-res').textContent)", 30)
    cli = subprocess.run([sys.executable, str(R.MACE_CLI), "--no-banner", "database", "--action", "orderings",
                          "--material-id", "NiO", "--db-path", str(root / NEAR), "--select", "lowest", "--copy-to",
                          str(root / "near" / "from-cli")], cwd=str(tmp), env=R._env(tmp), capture_output=True,
                         text=True, timeout=600)
    assert cli.returncode == 0, cli.stderr
    a, b = root / "near" / "from-dialog", root / "near" / "from-cli"
    assert _tree(a) == _tree(b) == ["NiO.mcif", "README.txt", "magnetic_ordering.json"]
    assert filecmp.cmp(a / "NiO.mcif", b / "NiO.mcif", shallow=False)
    assert drv.execute_script("return !document.querySelector('#dbm-ord-continue .dbm-ord-next').hidden")
    drv.execute_script("document.getElementById('dbm-ord-continue').close()")
    U.no_errors(drv)


def test_continue_with_the_near_degenerate_one_by_keyboard(app):
    from selenium.webdriver.common.keys import Keys
    drv, root = app[0], app[2]
    _open(drv, NEAR)
    _material(drv, "NiO")
    _dialog(drv)
    drv.execute_script("document.querySelector('#dbm-ord-continue [data-f=dest]').value = 'near/both'")
    # Tab from the folder field reaches the sequence, then the two boxes; Space ticks FM
    box = drv.switch_to.active_element
    for _ in range(6):
        if drv.execute_script("return document.activeElement.getAttribute('aria-label')") == "FM, 3 meV above the lowest":
            break
        box.send_keys(Keys.TAB)
        box = drv.switch_to.active_element
    assert drv.execute_script("return document.activeElement.getAttribute('aria-label')") == "FM, 3 meV above the lowest"
    box.send_keys(Keys.SPACE)
    assert drv.execute_script("return document.querySelector('#dbm-ord-continue input[data-ord=FM]').checked")
    drv.execute_script("document.querySelector('#dbm-ord-continue [data-act=ordcopy]').click()")
    H.wait(drv, "return /a workflow runs one ordering per structure|Selected 2 orderings/.test("
                "document.querySelector('#dbm-ord-continue .dbm-ord-res').textContent)", 30)
    U.shot(drv, "mag_h_continue_both")
    text = drv.execute_script("return document.querySelector('#dbm-ord-continue .dbm-ord-res').innerText")
    assert _tree(root / "near" / "both") == ["NiO/AFM-2/NiO.mcif", "NiO/FM/NiO.mcif", "NiO/magnetic_orderings.json",
                                             "README.txt"], text
    assert "Selected 2 orderings of 1 material" in text and "Give --sequence to also write a workflow spec." in text
    drv.execute_script("document.getElementById('dbm-ord-continue').close()")
    U.no_errors(drv)
