"""UXR2-n2b: the shell's commands, in the browser MACE_GUI_BROWSER names (Firefox, then Chromium), at 1280x800.

Row 2 (U-164): View › Style › Sticks runs from the real menu with the focus in the Explorer (the menu took the
focus, so "Needs the viewport focused" grayed all four styles); Alt+3 still sets the style only in the 3D view.
Row 4 (U-167): Ctrl+P opens the command search with a "Files" chip before the box, not a "#" in it.
Row 6 (U-175): the "=" mode is named for what it does: fractional ↔ Cartesian.
Row 8 (U-178): the Replace tool with atoms selected says how to use it; with no document, Replace and Edit › Paste
are grayed like the other tools ("Needs a structure").
Row 9 (U-188): Set Coordinates… with nothing selected answers "Select atoms first", never "Not available here".
Row 11 (U-228): the Display Range entries say how they differ: "(whole cells)" and "(fractions)".
Row 12 (U-452): Setup's toolbar tooltip; Plot Band Structure and Plot Density of States are grayed unless the open file
is the run that wrote a band (DOS) file, by MACE's one rule for a run's files (mace/gui/related.py through
/api/related, as the side panels ask it): grayed with no document, on a CIF, and beside another material's file;
offered on Si_sp.out whose band file is in a step folder beside it (which a name match beside the file misses).
"""
import shutil

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")                 # the server reads the structures with it
from selenium.webdriver.common.action_chains import ActionChains  # noqa: E402
from selenium.webdriver.common.keys import Keys  # noqa: E402

REPO = H.REPO_ROOT
BAND_REASON = "Needs a finished band-structure run"
DOS_REASON = "Needs a finished density-of-states run"


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("n2bcmd")
    root = H.examples_copy(tmp)
    # band and DOS files whose run MACE's rule for a run's files (mace/gui/related.py, /api/related) settles or not:
    # MgO's beside the CIFs (a CIF is no run), another material's (fe) beside three outputs (no one run), and Si's in a
    # step folder beside outputs/ (the SCF run of the same material in a folder beside it: outputs/Si_sp.out)
    data = REPO / "tests" / "data" / "spin_fe"
    shutil.copy(data / "fe_band.BAND.DAT", root / "structures" / "MgO_band.BAND.DAT")
    shutil.copy(data / "fe_doss.DOSS.DAT", root / "structures" / "MgO_doss.DOSS.DAT")
    shutil.copy(data / "fe_band.BAND.DAT", root / "outputs" / "fe_band.BAND.DAT")
    shutil.copy(data / "fe_doss.DOSS.DAT", root / "outputs" / "fe_doss.DOSS.DAT")
    (root / "Si_band_step").mkdir()
    shutil.copy(data / "fe_band.BAND.DAT", root / "Si_band_step" / "Si_band.BAND.DAT")
    shutil.copy(data / "fe_doss.DOSS.DAT", root / "Si_band_step" / "Si_doss.DOSS.DAT")
    # a material whose name starts MgO's: MgO's files beside it are a neighbor's, never its own
    shutil.copy(root / "structures" / "NaCl.cif", root / "structures" / "Mg.cif")
    a = U.start_app(tmp, root=root, MACE_GUI_MAX_WORKERS="2")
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
    for n in ("explorer", "inspector"):
        if drv.execute_script("return document.getElementById('shell').classList.contains('no-' + arguments[0])", n):
            drv.execute_script("window.__mace.run('view.' + arguments[0])", n)
    return app


def open_structure(drv, path="structures/MgO.cif"):
    assert U.open_doc(drv, path) == "structure"
    # the editor is loaded with the first structure: the document is editable once it is
    H.wait(drv, "return window.__mace.menuReason('edit.editCell') === ''", 30)


def reason(drv, cid):
    return drv.execute_script("return window.__mace.menuReason(arguments[0])", cid)


def open_top(drv, label):
    top = drv.execute_script("return [...document.querySelectorAll('.menu-top')].find((b) => b.textContent === arguments[0])", label)
    ActionChains(drv).move_to_element(top).pause(0.05).click().perform()
    H.wait(drv, "return !!document.querySelector('.menu[aria-label=\"' + arguments[0] + '\"]')", 5, label)


def open_sub(drv, menu, label):
    row = drv.execute_script("return [...document.querySelectorAll('.menu[aria-label=\"' + arguments[0] + '\"] .menu-item')]"
                             ".find((b) => b.querySelector('.lbl') && b.querySelector('.lbl').textContent === arguments[1])", menu, label)
    assert row is not None, (menu, label)
    w = row.size["width"]
    # straight along the row into its left end, then the click (as a user reaches a submenu)
    ActionChains(drv).move_to_element_with_offset(row, int(-w / 2 + 16), 0).pause(0.05).click().perform()
    H.wait(drv, "return !!document.querySelector('.menu[aria-label=\"' + arguments[0] + '\"]')", 5, label)


def entries(drv, menu):
    return drv.execute_script("""return [...document.querySelectorAll('.menu[aria-label="' + arguments[0] + '"] .menu-item')].map((b) =>
        ({id: b.dataset.cmdId || null, label: b.querySelector('.lbl') ? b.querySelector('.lbl').textContent : '',
          off: b.getAttribute('aria-disabled') === 'true', title: b.title || ''}))""", menu)


def close_menus(drv):
    drv.execute_script("document.body.dispatchEvent(new PointerEvent('pointerdown', {bubbles: true, button: 0}))")
    H.wait(drv, "return !document.querySelector('.menu')", 5)


def style(drv):
    return drv.execute_script("return window.__mace.viewState().style")


def focus_explorer_row(drv, path="structures/MgO.cif"):
    drv.execute_script("""const r = document.querySelector('#file-list .file[data-path="' + arguments[0] + '"]')
        || document.querySelector('#file-list .file[data-path]'); r.focus();""", path)
    H.wait(drv, "return !!document.activeElement.closest('#file-list')", 5)


# ---------------------------------------------------------------- row 2

def test_style_runs_from_the_menu_with_the_focus_in_the_explorer(fresh):
    drv = fresh[0]
    open_structure(drv)
    drv.execute_script("window.__mace.run('view.style.ballstick')")
    H.wait(drv, "return window.__mace.viewState().style === 'ballstick'", 5)
    focus_explorer_row(drv)
    open_top(drv, "View")
    open_sub(drv, "View", "Style")
    sticks = next(e for e in entries(drv, "Style") if e["id"] == "view.style.stick")
    assert not sticks["off"], sticks
    row = drv.find_element("css selector", '.menu[aria-label="Style"] [data-cmd-id="view.style.stick"]')
    ActionChains(drv).move_to_element(row).pause(0.05).click().perform()
    H.wait(drv, "return window.__mace.viewState().style === 'stick'", 5)
    # from the palette too, wherever the focus was
    focus_explorer_row(drv)
    rows = {r["id"]: r for r in drv.execute_script("return window.__mace.palette.results('wireframe')") if r.get("id")}
    assert rows["view.style.wireframe"]["why"] == "", rows["view.style.wireframe"]
    U.no_errors(drv)


def test_alt_3_sets_the_style_only_in_the_3d_view(fresh):
    drv = fresh[0]
    open_structure(drv)
    drv.execute_script("window.__mace.run('view.style.ballstick')")
    H.wait(drv, "return window.__mace.viewState().style === 'ballstick'", 5)
    focus_explorer_row(drv)
    U.keys(drv, Keys.ALT, "3")
    assert style(drv) == "ballstick"
    drv.execute_script("document.querySelector('#viewer-main').closest('.viewer-wrap').focus()")
    H.wait(drv, "return window.__mace.ctx().viewportFocus", 5)
    U.keys(drv, Keys.ALT, "3")
    H.wait(drv, "return window.__mace.viewState().style === 'stick'", 5)
    # the arrows and + still need the 3D view: from the Explorer they move in the list, the view does not turn
    view = drv.execute_script("return JSON.stringify(window.__mace.viewState().view)")
    focus_explorer_row(drv)
    U.keys(drv, "+")
    assert drv.execute_script("return JSON.stringify(window.__mace.viewState().view)") == view
    # no key pair of a command now clashes where both keys act
    assert drv.execute_script("return window.__mace.keymap.allConflicts()") == []
    U.no_errors(drv)


# ---------------------------------------------------------------- rows 4 and 6

CHIP = """const c = document.querySelector('#palette #pal-chip'), i = document.querySelector('#palette input');
if (!c) return null;
const cr = c.getBoundingClientRect(), ir = i.getBoundingClientRect(), pad = parseFloat(getComputedStyle(i).paddingLeft);
return {shown: !c.hidden && cr.width > 0, text: c.textContent, value: i.value, clear: ir.left + pad >= cr.right,
        inside: cr.top >= ir.top && cr.bottom <= ir.bottom};"""
# the box's placeholder: its text and whether it fits the room left of the padding (measured in the box's font)
PLACEHOLDER = """const i = document.querySelector('#palette input'), s = getComputedStyle(i);
const c = document.createElement('canvas').getContext('2d');
c.font = `${s.fontStyle} ${s.fontWeight} ${s.fontSize} ${s.fontFamily}`;
return {text: i.placeholder, need: Math.ceil(c.measureText(i.placeholder).width),
        room: Math.floor(i.clientWidth - parseFloat(s.paddingLeft) - parseFloat(s.paddingRight))};"""


def test_ctrl_p_shows_the_files_chip(fresh):
    drv = fresh[0]
    drv.execute_script("document.body.focus()")
    U.keys(drv, Keys.CONTROL, "p")
    H.wait(drv, "return document.querySelector('#palette').open", 5)
    chip = drv.execute_script(CHIP)
    assert chip and chip["shown"] and chip["text"] == "Files" and chip["value"] == "", chip
    assert chip["clear"] and chip["inside"], chip            # the typed text starts after the chip
    ph = drv.execute_script(PLACEHOLDER)                     # beside the chip the box asks for a file name, in full
    assert ph["text"] == "Type a file name" and ph["need"] <= ph["room"], ph
    box = drv.find_element("css selector", "#palette input")
    box.send_keys("MgO")
    H.wait(drv, "const r = document.querySelector('#palette .pal-row'); return r && r.textContent.includes('MgO.cif')", 5)
    assert drv.execute_script("return document.querySelector('#palette .pal-hint').textContent") == "Files in this folder"
    # Backspace at the start takes the chip away: the commands again
    for _ in range(4):
        box.send_keys(Keys.BACKSPACE)
    H.wait(drv, "return document.querySelector('#pal-chip').hidden", 5)
    assert drv.execute_script("return document.querySelector('#palette input').value") == ""
    assert drv.execute_script(PLACEHOLDER)["text"].startswith("Type a command · # files")
    # a "#" typed first becomes the chip
    box.send_keys("#")
    H.wait(drv, "return !document.querySelector('#pal-chip').hidden", 5)
    assert drv.execute_script("return document.querySelector('#palette input').value") == ""
    box.send_keys(Keys.ESCAPE)
    # File › Open… opens the same list with the same chip
    drv.execute_script("window.__mace.run('file.open')")
    H.wait(drv, "return document.querySelector('#palette').open", 5)
    assert drv.execute_script(CHIP)["shown"]
    drv.execute_script("window.__mace.palette.close()")
    U.no_errors(drv)


def test_the_equals_mode_names_fractional_and_cartesian(fresh):
    drv = fresh[0]
    open_structure(drv)
    drv.execute_script("window.__mace.palette.open('')")
    ph = drv.execute_script(PLACEHOLDER)
    assert ph["text"].endswith(" · = convert") and "calculator" not in ph["text"], ph
    box = drv.find_element("css selector", "#palette input")
    box.send_keys("=0.5 0 0.5")
    H.wait(drv, "const g = document.querySelector('#palette .pal-group'); return g && g.textContent === 'Fractional ↔ Cartesian'", 5)
    assert drv.execute_script("return document.querySelector('#palette .pal-hint').textContent") == \
        "Fractional ↔ Cartesian: Enter copies the result"
    drv.execute_script("window.__mace.palette.close()")
    U.no_errors(drv)


# ---------------------------------------------------------------- rows 8 and 9

def test_replace_and_paste_reasons(fresh):
    drv = fresh[0]
    # no document: grayed like the other edit tools
    for cid in ("tool.replace", "tool.move", "edit.paste"):
        assert reason(drv, cid) == "Needs a structure", (cid, reason(drv, cid))
    open_structure(drv)
    assert reason(drv, "tool.replace") == "" and reason(drv, "edit.paste") == ""
    drv.execute_script("window.__mace.editor.select([0])")
    H.wait(drv, "return window.__mace.ctx().hasSelection", 5)
    assert reason(drv, "tool.replace") == "Clear the selection to paint, or press E to replace the selected atoms"
    drv.execute_script("document.querySelectorAll('#toasts > *').forEach((t) => t.remove())")
    btn = drv.find_element("css selector", '#toolbar [data-cmd="tool.replace"]')
    ActionChains(drv).move_to_element(btn).pause(0.05).click().perform()
    H.wait(drv, "return [...document.querySelectorAll('#toasts > *')].some((t) => t.textContent.includes(arguments[0]))", 5,
           "Replace Tool: Clear the selection to paint, or press E to replace the selected atoms")
    U.no_errors(drv)


def test_set_coordinates_with_nothing_selected_says_select_atoms_first(fresh):
    drv = fresh[0]
    open_structure(drv)
    drv.execute_script("window.__mace.editor.select([])")
    H.wait(drv, "return !window.__mace.ctx().hasSelection", 5)
    assert reason(drv, "edit.setCoordinates") == "Select atoms first"
    drv.execute_script("document.querySelectorAll('#toasts > *').forEach((t) => t.remove())")
    drv.execute_script("window.__mace.run('edit.setCoordinates')")
    toast = H.wait(drv, "const t = [...document.querySelectorAll('#toasts > *')].map((x) => x.textContent).find((x) => x.includes('Set Coordinates')); return t || null", 5)
    assert "Select atoms first" in toast and "Not available here" not in toast, toast
    # the Edit menu says the same
    open_top(drv, "Edit")
    row = next(e for e in entries(drv, "Edit") if e["id"] == "edit.setCoordinates")
    assert row["off"] and row["title"] == "Select atoms first", row
    close_menus(drv)
    U.no_errors(drv)


# ---------------------------------------------------------------- row 11

def test_the_display_range_entries_say_how_they_differ(fresh):
    drv = fresh[0]
    open_structure(drv)
    want = ["N × M × L… (whole cells)", "Custom Range… (fractions)"]
    real = drv.find_element("id", "tb-range")
    ActionChains(drv).move_to_element(real).pause(0.05).click().perform()
    H.wait(drv, "return !!document.querySelector('.menu[aria-label=\"Display range\"]')", 5)
    assert [e["label"] for e in entries(drv, "Display range")][-2:] == want
    close_menus(drv)
    open_top(drv, "View")
    open_sub(drv, "View", "Display Range")
    labels = [e["label"] for e in entries(drv, "Display Range")]
    assert labels[3:5] == want, labels
    close_menus(drv)
    U.no_errors(drv)


# ---------------------------------------------------------------- row 12

def test_setup_tooltip(fresh):
    drv = fresh[0]
    open_structure(drv)
    btn = drv.find_element("css selector", '#toolbar [data-cmd="calc.setup"]')
    ActionChains(drv).move_to_element(btn).perform()
    tip = H.wait(drv, "const t = document.querySelector('#tooltip'); return t && !t.hidden && t.textContent", 5)
    assert "Set up a calculation for this structure or run" in tip and "The CLI's own questions" not in tip, tip
    U.no_errors(drv)


def gray(drv):
    return reason(drv, "analysis.band") == BAND_REASON and reason(drv, "analysis.dos") == DOS_REASON


def test_band_and_dos_need_the_open_files_own_data(fresh):
    drv = fresh[0]
    # no document: grayed, though the folder has band and DOS files
    assert gray(drv)
    # CIFs beside band and DOS files (MgO's, a neighbor of Mg.cif): a CIF is no run, grayed, the menu too
    for cif in ("structures/NaCl.cif", "structures/Mg.cif", "structures/MgO.cif"):
        open_structure(drv, cif)
        assert gray(drv), cif
    open_top(drv, "Analysis")
    band = next(e for e in entries(drv, "Analysis") if e["id"] == "analysis.band")
    assert band["off"] and band["title"] == BAND_REASON, band
    close_menus(drv)
    # an output beside another material's band and DOS files: not its own (the rule settles on no one run)
    U.open_doc(drv, "outputs/graphene_slab_sp.out", wait_atoms=False)
    # Si's SCF run: its band and DOS files are in a step folder beside outputs/ (the shared rule's sibling folders)
    U.open_doc(drv, "outputs/Si_sp.out", wait_atoms=False)
    H.wait(drv, "return window.__mace.menuReason('analysis.band') === '' && window.__mace.menuReason('analysis.dos') === ''", 30)
    drv.execute_script("window.__mace.run('analysis.band')")
    H.wait(drv, "const d = window.__mace.doc(); return d && d.path === 'Si_band_step/Si_band.BAND.DAT'", 30)
    # back on the graphene output, its answers long in: still grayed
    U.open_doc(drv, "outputs/graphene_slab_sp.out", wait_atoms=False)
    H.wait(drv, "const d = window.__mace.doc(); return d && d.path === 'outputs/graphene_slab_sp.out'", 10)
    assert gray(drv)
    U.no_errors(drv)
