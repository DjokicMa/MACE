"""UXR2-n2b: the menu bar and the Explorer's right-click menu, in the browser MACE_GUI_BROWSER names (Firefox, then
Chromium).

Row 10 (U-225): "Set Up Quantum ESPRESSO Input…" and "Set Up LAMMPS Input…" are in the Calculation menu (they open
Calculation Setup; File › Export Structure downloads files and no longer lists them); their ids are unchanged.
Row 14 (U-168): View keeps the camera and what is drawn; a Window menu after it takes the panels, the views, the theme
and the UI zoom; the Builder's kinds are under one Build › Builder submenu; every Build entry has an icon. View and
Build fit a 1280x800 window; every command View and Build held before is in View, Window or Build; the arrow walk of
the menu bar reaches Window; at 1280 px and a 150 % UI scale every menu is in the bar or under "More menus".
Row 16: Replace Element… has one menu home (Edit), Coordination Analysis one (Analysis); the Results command
(Mechanical Properties Results…) is under Analysis.
Row 15 (U-172): the Explorer's right-click menu leaves out what can never apply to the file's kind: on a CIF no
Open as Structure, Plot, Compare Convergence, Phonons with Phonopy…, Submit… or Run on This Node…; on a trajectory no
structure-only rows; every command it leaves out is still in the command search.
"""
import json
import shutil

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")                 # the server reads the structures with it
from selenium.webdriver.common.action_chains import ActionChains  # noqa: E402
from selenium.webdriver.common.keys import Keys  # noqa: E402

STATIC = H.REPO_ROOT / "mace" / "gui" / "static"
TOPS = ["File", "Edit", "View", "Window", "Select", "Build", "Tools", "Calculation", "Analysis", "Help"]
# what View and Build listed at the package's base (e85c3a9da), submenus included: every one stays in View, Window
# or Build, except Build's Replace Element… (build.replace), whose one home is Edit's Replace Element… (row 16)
VIEW_AT_BASE = [
    "view.palette", "explorer.openAsText", "view.alongA", "view.alongB", "view.alongC", "view.alongAStar", "view.alongBStar",
    "view.alongCStar", "view.alongUVW", "view.rotateLeft", "view.rotateRight", "view.rotateUp", "view.rotateDown",
    "view.rotateInPlaneMinus", "view.rotateInPlanePlus", "view.rotation.free", "view.rotation.axes", "view.angleSnap.off",
    "view.angleSnap.15", "view.angleSnap.30", "view.angleSnap.45", "view.angleSnap.90", "view.angleSnap.custom",
    "view.zoomToward.center", "view.zoomToward.pointer", "view.snapNearestAxis", "view.reset", "view.frameSelection",
    "view.pivotCell", "view.pivotSelection", "view.projection", "view.cell", "view.boundary", "view.bonds", "view.labels.off",
    "view.labels.element", "view.labels.index", "view.labels.both", "view.labels.wyckoff", "view.labelsCycle", "view.axes",
    "view.measurements", "view.polyhedra", "view.range1", "view.range2", "view.range3", "view.rangeCells", "view.rangeCustom",
    "view.rangeCycle", "view.style.ballstick", "view.style.spacefill", "view.style.stick", "view.style.wireframe",
    "view.splitRight", "view.moveToOtherGroup", "view.focusOtherGroup", "view.focusLeftGroup", "view.focusRightGroup",
    "view.closeGroup", "view.linkCameras", "view.explorer", "view.sidebar.show.editors", "view.sidebar.show.files",
    "view.sidebar.show.db", "view.sidebar.show.recent", "view.resetSidebar", "view.inspector", "view.inspectorAdvanced",
    "view.expandSections", "view.collapseSections", "view.bottom", "view.activityBar", "view.hideAllPanels", "view.zen",
    "view.cluster", "view.workflows", "view.themePicker", "view.themeCycle", "view.elementColors", "view.zoomIn",
    "view.zoomOut", "view.zoomReset"]
BUILD_AT_BASE = ["build.addAtom", "build.replace", "build.delete", "build.supercell", "build.slab", "build.defect.vacancy",
                 "build.defect.substitution", "build.defect.interstitial", "build.defect.antisite", "build.transform",
                 "build.symmetrize", "build.clean", "build.calculateBonds", "build.symMode"]
WINDOW = ["view.splitRight", "view.explorer", "view.inspector", "view.bottom", "view.activityBar", "view.zen",
          "view.cluster", "view.workflows", "view.zoomIn", "view.themePicker"]
# never for a CIF (UXR-G3-42's six grayed rows)
NOT_FOR_CIF = ["explorer.openAsStructure", "explorer.plot", "explorer.compareConvergence", "explorer.phonopy",
               "explorer.submit", "explorer.runHere"]
STRUCTURE_ONLY = ["explorer.compareWithActive", "explorer.legend", "explorer.analyze", "explorer.workflow"]
MENU_TREE = """const done = arguments[arguments.length - 1];
import(document.querySelector('script[src*="/js/shell.js"]').src.replace('shell.js', 'actions.js')).then((m) => {
  const ids = (items) => items.flatMap((it) => typeof it === 'string' ? (it === '-' ? [] : [it])
    : it && Array.isArray(it.sub) ? ids(it.sub) : it && typeof it.cmd === 'string' ? [it.cmd] : []);
  try {
    const out = {};
    for (const x of m.MENUS) out[x.label] = ids(x.items);
    done(JSON.stringify({ids: out}));    // a string: with the object, Chromium 140 raised "instanceof is not callable"
  } catch (e) { done(JSON.stringify({error: String(e) + ' ' + (e.stack || '')})); }
}, (e) => done(JSON.stringify({error: String(e)})));"""


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("n2bmenus")
    root = H.examples_copy(tmp)
    # a LAMMPS dump (listed as a trajectory by its name) for the Explorer menu of that kind
    shutil.copy(root / "structures" / "MgO.cif", root / "MgO_top.cif")      # a row the Explorer always lists
    (root / "outputs" / "md_run.lammpstrj").write_text(
        "ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n1\nITEM: BOX BOUNDS pp pp pp\n0 4\n0 4\n0 4\n"
        "ITEM: ATOMS id element x y z\n1 Mg 0 0 0\n")
    a = U.start_app(tmp, root=root, MACE_GUI_MAX_WORKERS="2")
    try:
        yield a
    finally:
        U.stop_app(a)


@pytest.fixture
def fresh(app):
    drv = app[0]
    U.reset(drv)
    drv.execute_script("window.__mace.settings.set('uiScale', 100)")
    for n in ("explorer", "inspector"):
        if drv.execute_script("return document.getElementById('shell').classList.contains('no-' + arguments[0])", n):
            drv.execute_script("window.__mace.run('view.' + arguments[0])", n)
    return app


def open_top(drv, label):
    top = drv.execute_script("return [...document.querySelectorAll('.menu-top')].find((b) => b.textContent === arguments[0])", label)
    drv.execute_script("arguments[0].scrollIntoView({block: 'nearest', inline: 'nearest'})", top)
    ActionChains(drv).move_to_element(top).pause(0.05).click().perform()
    return H.wait(drv, "return document.querySelector('.menu[aria-label=\"' + arguments[0] + '\"]')", 5, label)


def close_menus(drv):
    drv.execute_script("document.body.dispatchEvent(new PointerEvent('pointerdown', {bubbles: true, button: 0}))")
    H.wait(drv, "return !document.querySelector('.menu')", 5)


def rows(drv, menu):
    return drv.execute_script("""return [...arguments[0].querySelectorAll('.menu-item')].map((b) => ({id: b.dataset.cmdId || null,
        sub: b.dataset.sub !== undefined, label: b.querySelector('.lbl') ? b.querySelector('.lbl').textContent : '',
        icon: !!b.querySelector('svg:not(.sub) use'), off: b.getAttribute('aria-disabled') === 'true'}))""", menu)


def fits(drv, menu):
    return drv.execute_script("""const m = arguments[0], r = m.getBoundingClientRect();
        return {scrolls: m.scrollHeight > m.clientHeight + 1, top: r.top, bottom: r.bottom, h: innerHeight}""", menu)


def wait_builders(drv):
    H.wait(drv, "return window.__mace.commands.some((c) => c.id.startsWith('build.') && c.category.startsWith('Build: '))", 90)


# ---------------------------------------------------------------- row 10

def test_the_qe_and_lammps_inputs_are_set_up_from_the_calculation_menu(fresh):
    drv = fresh[0]
    assert U.open_doc(drv, "structures/MgO.cif") == "structure"
    m = open_top(drv, "Calculation")
    got = rows(drv, m)
    ids = [r["id"] for r in got]
    k = ids.index("file.export.QE")
    assert ids[k + 1] == "file.export.LAMMPS" and got[k - 1]["label"] == "Code", got
    assert [got[k]["label"], got[k + 1]["label"]] == ["Set Up Quantum ESPRESSO Input…", "Set Up LAMMPS Input…"]
    close_menus(drv)
    m = open_top(drv, "File")
    sub = drv.execute_script("return [...arguments[0].querySelectorAll('.menu-item')].find((b) => b.textContent.includes('Export Structure'))", m)
    ActionChains(drv).move_to_element_with_offset(sub, int(-sub.size["width"] / 2 + 16), 0).pause(0.05).click().perform()
    exp = H.wait(drv, "return document.querySelector('.menu[aria-label=\"Export Structure\"]')", 5)
    assert [r["id"] for r in rows(drv, exp)] == ["file.export.CIF", "file.export.CIFSym", "file.export.POSCAR",
                                                 "file.export.XYZ", "file.export.extXYZ"]
    close_menus(drv)
    cats = {c["id"]: c["category"] for c in drv.execute_script("return window.__mace.commands")}
    assert cats["file.export.QE"] == cats["file.export.LAMMPS"] == "Calculation"
    U.no_errors(drv)


# ---------------------------------------------------------------- rows 14 and 16

def test_the_menu_bar_has_a_window_menu_and_keeps_every_command(fresh):
    drv = fresh[0]
    wait_builders(drv)
    assert drv.execute_script("return [...document.querySelectorAll('.menu-top')].map((b) => b.textContent)") == TOPS
    tree = json.loads(drv.execute_async_script(MENU_TREE))
    assert "error" not in tree, tree
    ids = tree["ids"]
    held = set(ids["View"]) | set(ids["Window"]) | set(ids["Build"])
    assert [x for x in VIEW_AT_BASE + BUILD_AT_BASE if x not in held and x != "build.replace"] == []
    assert set(WINDOW) <= set(ids["Window"]) and not set(WINDOW) & set(ids["View"]), ids["View"]
    # row 16: one menu home each
    homes = {cid: [m for m, xs in ids.items() if cid in xs] for cid in ("edit.replaceElement", "build.replace",
                                                                         "analysis.coordination", "tool.coordination",
                                                                         "analysis.elastic")}
    assert homes == {"edit.replaceElement": ["Edit"], "build.replace": [], "analysis.coordination": ["Analysis"],
                     "tool.coordination": [], "analysis.elastic": ["Analysis"]}, homes
    # the commands that left a menu are still in the command search
    listed = {r["id"] for r in drv.execute_script("return window.__mace.palette.results('')") if r.get("id")}
    assert {"build.replace", "tool.coordination"} <= listed
    # the Builder's kinds in one submenu, after the fixed entries
    # (read from the page's own menus, the list the menu bar draws; the imported module's Build has no Builder)
    # the manifest's kinds have arrived (test_bld_dialog_e2e.wait_kinds' wait; wait_builders above also matches the
    # "Build: Point Defect" command registered at boot, actions.js, so it can return before the Builder submenu)
    H.wait(drv, "return window.__mace.commands.some((c) => c.id === 'build.nano.tube')", 60)
    live = drv.execute_script("return window.__mace.menus().find((m) => m.label === 'Build').items")
    labels = [it if isinstance(it, str) else it["label"] for it in live]
    assert labels[-2:] == ["-", "Builder"] and labels.count("Builder") == 1, labels
    # no Alt+W for Window (Alt+W closes the tab); no clash of keys anywhere
    assert drv.execute_script("return window.__mace.keymap.conflicts('Alt+W')") == ["file.closeTab"]
    assert drv.execute_script("return window.__mace.keymap.allConflicts()") == []
    U.no_errors(drv)


@pytest.mark.parametrize("label", ["View", "Window", "Build"])
def test_view_window_and_build_fit_1280x800(fresh, label):
    drv = fresh[0]
    wait_builders(drv)
    assert U.open_doc(drv, "structures/MgO.cif") == "structure"
    m = open_top(drv, label)
    f = fits(drv, m)
    assert not f["scrolls"] and f["top"] >= 0 and f["bottom"] <= f["h"], (label, f)
    got = rows(drv, m)
    if label == "Build":
        # every entry has its icon (a check box shows its check)
        assert all(r["icon"] for r in got), [r["label"] for r in got if not r["icon"]]
        assert got[-1]["label"] == "Builder" and got[-1]["sub"], got[-1]
        sub = drv.find_elements("css selector", '.menu[aria-label="Build"] .menu-item[data-sub]')[-1]
        ActionChains(drv).move_to_element_with_offset(sub, int(-sub.size["width"] / 2 + 16), 0).pause(0.05).click().perform()
        b = H.wait(drv, "return document.querySelector('.menu[aria-label=\"Builder\"]')", 5)
        names = [r["label"] for r in rows(drv, b) if r["sub"]]
        assert names.index("Molecule") < names.index("Fetch"), names
        f = fits(drv, b)
        assert not f["scrolls"] and f["bottom"] <= f["h"], f
    close_menus(drv)
    U.no_errors(drv)


def test_the_arrow_walk_of_the_menu_bar_reaches_window(fresh):
    drv = fresh[0]
    drv.execute_script("document.body.focus()")
    U.keys(drv, Keys.F10)
    H.wait(drv, "return document.activeElement.classList.contains('menu-top') && document.activeElement.textContent === 'File'", 5)
    for want in ("Edit", "View", "Window"):
        U.keys(drv, Keys.ARROW_RIGHT)
        H.wait(drv, "return document.activeElement.textContent === arguments[0]", 5, want)
    U.keys(drv, Keys.ARROW_DOWN)
    m = H.wait(drv, "return document.querySelector('.menu[aria-label=\"Window\"]')", 5)
    assert drv.execute_script("return document.activeElement.closest('.menu') === arguments[0]", m)
    # inside an open menu, ArrowRight on a plain entry moves to the next menu, ArrowLeft back
    U.keys(drv, Keys.ARROW_LEFT)
    H.wait(drv, "return !!document.querySelector('.menu[aria-label=\"View\"]')", 5)
    U.keys(drv, Keys.ESCAPE)
    U.no_errors(drv)


MORE = """const strip = document.querySelector('#menus'), s = strip.getBoundingClientRect();
const inside = [...strip.querySelectorAll('.menu-top')].filter((b) => { const r = b.getBoundingClientRect();
  return r.left >= s.left - 1 && r.right <= s.right + 1; }).map((b) => b.textContent);
const more = document.querySelector('#menubar > .mb-more');
return {inside, more: !!more && !more.hidden};"""


@pytest.mark.parametrize("scale", [100, 150])
def test_every_menu_is_reachable_at_1280(fresh, scale):
    drv = fresh[0]
    drv.execute_script("window.__mace.settings.set('uiScale', arguments[0])", scale)
    H.wait(drv, "return document.documentElement.style.getPropertyValue('--ui-scale') === arguments[0]", 5,
           "1.5" if scale == 150 else "1")
    # the bar is fitted on the next frames (ui.js fitMenubar)
    st = drv.execute_async_script("const done = arguments[0]; requestAnimationFrame(() => requestAnimationFrame(() => "
                                  f"setTimeout(() => done((() => {{ {MORE} }})()), 100)))")
    reach = set(st["inside"])
    if st["more"]:
        drv.execute_script("document.querySelector('#menubar > .mb-more').click()")
        m = H.wait(drv, "return document.querySelector('.menu[aria-label=\"More menus\"]')", 5)
        reach |= {r["label"] for r in rows(drv, m)}
        close_menus(drv)
    assert reach == set(TOPS), (scale, st, sorted(set(TOPS) - reach))
    drv.execute_script("window.__mace.settings.set('uiScale', 100)")
    U.no_errors(drv)


# ---------------------------------------------------------------- row 15

def explorer_menu(drv, path):
    drv.execute_script("window.__mace.contextFor('explorer', {path: arguments[0]})", path)
    m = H.wait(drv, "return document.querySelector('.menu[aria-label=\"Explorer menu\"]')", 5)
    got = drv.execute_script("""return [...arguments[0].children].map((e) => e.classList.contains('menu-sep') ? '-'
        : {id: e.dataset.cmdId || null, off: e.getAttribute('aria-disabled') === 'true', title: e.title || ''})""", m)
    close_menus(drv)
    return got


def test_the_explorer_menu_leaves_out_what_never_applies(fresh):
    drv = fresh[0]
    H.wait(drv, "return !!window.MACE.fileByPath('MgO_top.cif') && !!window.MACE.fileByPath('outputs/md_run.lammpstrj')", 30)
    cif = explorer_menu(drv, "MgO_top.cif")
    ids = [r["id"] for r in cif if r != "-"]
    assert [x for x in NOT_FOR_CIF if x in ids] == [], ids
    assert len(ids) == 17 and "explorer.open" in ids and "explorer.setup" in ids, ids
    # no separator first, last or twice
    assert cif[0] != "-" and cif[-1] != "-" and all(not (a == "-" and b == "-") for a, b in zip(cif, cif[1:])), cif
    # what applies but not now stays, grayed with its reason (no structure is open to compare with)
    cmp_ = next(r for r in cif if r != "-" and r["id"] == "explorer.compareWithActive")
    assert cmp_["off"] and cmp_["title"], cmp_
    trj = [r["id"] for r in explorer_menu(drv, "outputs/md_run.lammpstrj") if r != "-"]
    assert [x for x in STRUCTURE_ONLY if x in trj] == [], trj
    assert "explorer.open" in trj and "explorer.openAsText" in trj, trj
    # a real right-click on the row opens the same menu
    row = H.wait(drv, "return document.querySelector('#file-list .file[data-path=\"MgO_top.cif\"]')", 10)
    drv.execute_script("arguments[0].scrollIntoView({block: 'center'})", row)
    ActionChains(drv).context_click(row).perform()
    m = H.wait(drv, "return document.querySelector('.menu[aria-label=\"Explorer menu\"]')", 5)
    assert [r["id"] for r in rows(drv, m)] == ids
    close_menus(drv)
    # every command the menu leaves out is still in the command search, with its reason
    listed = {r["id"] for r in drv.execute_script("return window.__mace.palette.results('')") if r.get("id")}
    assert set(NOT_FOR_CIF + STRUCTURE_ONLY) <= listed
    U.no_errors(drv)
