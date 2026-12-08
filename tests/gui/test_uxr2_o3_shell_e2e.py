"""UXR2-o3 row 1 (U-449): the shell names each document where the user reads it, in the browser MACE_GUI_BROWSER
names (Firefox, then Chromium), at 1280x800 and 1024x768 for the title bar.

The window title is cut with an ellipsis after the menu bar, never under it; the bottom Atoms tab shows the
document in focus; the status bar says "View" for the Cluster view and "Saved" for Run Analysis (never "Unsaved":
neither has a file to save); a database in a subfolder is titled by its folder ("suite/materials.db"), so two open
databases do not read alike; a Problems row from Setup names its document.
"""
import re
import shutil
from pathlib import Path

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")

REPO = Path(__file__).resolve().parents[2]
LONG = "MgO_rocksalt_conventional_cell_relaxed_with_HSEsol3c_long_name.cif"


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("o3shell")
    root = H.examples_copy(tmp)
    shutil.copy(root / "structures" / "MgO.cif", root / "structures" / LONG)
    (root / "suite").mkdir()
    shutil.copy(root / "materials.db", root / "suite" / "materials.db")
    a = U.start_app(tmp, root=root)
    try:
        yield a
    finally:
        U.stop_app(a)


@pytest.fixture
def fresh(app):
    drv = app[0]
    U.reset(drv)
    drv.execute_script("window.__mace.closeAll(true)")
    H.wait(drv, "return !document.querySelector('.doc-tab')", 10)
    for n in ("explorer", "inspector", "bottom"):
        if drv.execute_script("return document.getElementById('shell').classList.contains('no-' + arguments[0])", n):
            drv.execute_script("window.__mace.run('view.' + arguments[0])", n)
    return app


def opened(drv, path):
    assert drv.execute_async_script("const done = arguments[1]; window.__mace.open(arguments[0]).then(() => done(1), () => done(0))", path)


def st_doc(drv):
    return drv.execute_script("const e = document.getElementById('st-doc'); return e ? e.textContent : null")


@pytest.mark.parametrize("width", [1280, 1024])
def test_the_window_title_is_cut_after_the_menu_bar(fresh, width):
    drv = fresh[0]
    H.set_viewport(drv, width, 800)
    U.open_doc(drv, f"structures/{LONG}")
    H.wait(drv, "return document.getElementById('win-title').textContent.startsWith(arguments[0])", 10, LONG)
    g = drv.execute_script("""const t = document.getElementById('win-title'), r = t.getBoundingClientRect();
        const m = [...document.querySelectorAll('.menu-top')].pop().getBoundingClientRect();
        return {left: r.left, right: r.right, menu: m.right, scroll: t.scrollWidth, client: t.clientWidth,
                cut: getComputedStyle(t).textOverflow, end: document.querySelector('.menubar-end').getBoundingClientRect().left}""")
    assert g["left"] >= g["menu"] and g["right"] <= g["end"] + 1, g          # between the menus and the bar's end
    assert g["scroll"] > g["client"] and g["cut"] == "ellipsis", g           # too long: cut with an ellipsis
    U.no_errors(drv)


def test_the_atoms_tab_follows_the_document_in_focus(fresh):
    drv = fresh[0]
    U.open_doc(drv, "structures/MgO.cif")
    drv.execute_script("document.querySelector('.bottom-tab[data-bottom=atoms]').click()")
    H.wait(drv, "return /\\bMg\\b/.test(document.querySelector('.bottom-pane.atoms').innerText)", 10)
    drv.execute_script("window.__mace.openCluster()")
    H.wait(drv, "return document.querySelector('.bottom-pane.atoms').innerText.includes('No atoms: this is the cluster view.')", 10)
    assert "Mg1" not in drv.execute_script("return document.querySelector('.bottom-pane.atoms').innerText")
    U.open_doc(drv, "outputs/Si_sp.d12")
    drv.execute_script("document.querySelector('.bottom-tab[data-bottom=atoms]').click()")
    H.wait(drv, "const t = document.querySelector('.bottom-pane.atoms').innerText; return t.includes('Si1') && !t.includes('Mg1')", 10)
    U.no_errors(drv)


def test_the_status_bar_says_view_for_cluster_and_saved_for_run_analysis(fresh):
    drv = fresh[0]
    drv.execute_script("window.__mace.openCluster()")
    H.wait(drv, "return (document.getElementById('st-doc') || {}).textContent", 10)
    assert st_doc(drv).startswith("View · "), st_doc(drv)
    assert drv.execute_async_script("const d = arguments[0]; window.__maceOpenRunPlot('outputs/Ag2Br3_opt_unfinished.out').then((x) => d(!!x), () => d(false))")
    H.wait(drv, "return window.__mace.doc().kind === 'runplot' && !!document.getElementById('st-doc')", 15)
    assert st_doc(drv).startswith("Saved · "), st_doc(drv)
    U.no_errors(drv)


def test_two_databases_are_titled_by_their_folder(fresh):
    drv = fresh[0]
    opened(drv, "materials.db")
    opened(drv, "suite/materials.db")
    H.wait(drv, "return document.querySelectorAll('.doc-tab').length === 2", 15)
    titles = drv.execute_script("return window.__mace.docs().filter((d) => d.kind === 'db').map((d) => d.title)")
    assert titles == ["materials.db", "suite/materials.db"], titles
    tabs = drv.execute_script("return [...document.querySelectorAll('.doc-tab')].map((t) => t.textContent)")
    assert any("suite/materials.db" in t for t in tabs), tabs
    U.no_errors(drv)


def test_a_problems_row_from_setup_names_its_document(fresh):
    drv = fresh[0]
    opened(drv, "outputs/Si_sp.out")
    drv.execute_script("window.__mace.run('calc.setup', {open: true})")
    H.wait(drv, "return !!document.querySelector(`#inspector .su-calc [data-calc='BAND']`)", 60)
    drv.execute_script("document.querySelector(`#inspector .su-calc [data-calc='BAND']`).click()")
    H.wait(drv, "const s = window.__mace.setup.state(); return s.calc === 'BAND' && s.result && !s.busy", 120)
    drv.execute_script("document.querySelector('.bottom-tab[data-bottom=problems]').click()")
    H.wait(drv, "return !!document.querySelector('.problem-filter [data-pview=problems]')", 10)
    drv.execute_script("document.querySelector('.problem-filter [data-pview=problems]').click()")
    H.wait(drv, "return [...document.querySelectorAll('.bottom-pane.problems .p-src')].some((s) => s.textContent.startsWith('Setup'))", 20)
    src = drv.execute_script("return [...document.querySelectorAll('.bottom-pane.problems .p-src')].map((s) => s.textContent)"
                             ".filter((t) => t.startsWith('Setup'))")
    assert src and all(t == "Setup: Si_sp.out" for t in src), src
    drv.execute_script("window.__mace.run('calc.setup')")
    U.no_errors(drv)


def test_no_color_literal_in_the_lines_this_package_added():
    js = (REPO / "mace/gui/static/js/shell.js").read_text(encoding="utf-8")
    blocks = [js[js.index("const wdb = r.kind"):js.index("docs.push(d);", js.index("const wdb = r.kind"))],
              js[js.index("function problemRows() {"):js.index("/** Problems › All Notifications")],
              js[js.index('const doc = active ? `<span class="st-item" id="st-doc">'):js.index("function sideStatus()")]]
    lit = re.compile(r"#[0-9a-fA-F]{3,8}\b|\brgba?\(|\bhsla?\(")
    assert [m.group(0) for b in blocks for m in lit.finditer(b)] == []
