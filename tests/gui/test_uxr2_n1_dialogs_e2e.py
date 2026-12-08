"""U-177 (UXR-G3b G3b-03): dialogs and the command palette take the UI scale, in Firefox and Chromium. At 150 % a
Settings section row is 1.5 times its 100 % height; every dialog that test_menus_zoom_e2e.py and test_a11y_e2e.py open
lies inside a 1280x800 window with its footer in view at 100, 130 and 150 %; a menu opened inside Settings at 150 %
has rows 1.5 times (not 2.25 times) their 100 % height; a pointer click on a Settings section at 150 % picks the
section under the pointer.

Expected values: the scales and the window are the brief's; the dialogs are the commands those two files run; every
height is the page's own at 100 %."""
import pytest

import guiharness as H
import test_uxr2_n1_toolbar_e2e as T

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

# the dialogs (modal, or the palette) that test_a11y_e2e.py's screens and DIALOG_COMMANDS and test_menus_zoom_e2e.py open
DIALOGS = ["file.settings", "help.about", "help.shortcuts", "help.tunnel", "file.saveAs", "file.new", "build.supercell",
           "build.slab", "build.symmetrize", "build.clean", "edit.editCell", "view.elementColors", "file.exportLegend",
           "view.themePicker", "file.trash"]
BOX = """const d = [...document.querySelectorAll('dialog[open]')].pop(); if (!d) return null;
const r = d.getBoundingClientRect(), f = d.querySelector(':scope > .dlg-foot'), fr = f && f.getBoundingClientRect();
return {id: d.id, cls: d.className, zoom: d.currentCSSZoom || null, box: [r.left, r.top, r.right, r.bottom].map(Math.round),
        inside: r.left >= -0.5 && r.top >= -0.5 && r.right <= innerWidth + 0.5 && r.bottom <= innerHeight + 0.5,
        foot: !f || (fr.bottom <= Math.min(r.bottom, innerHeight) + 0.5 && fr.top >= r.top - 0.5 && fr.height > 0)};"""
# a floating panel is closed by its own × (as a user does); a modal dialog by close()
CLOSE = ("document.querySelectorAll('dialog[open]').forEach((d) => { const x = d.classList.contains('dlg-panel') && d.querySelector('[data-close]');"
         " if (x) x.click(); else d.close(); });"
         "document.querySelectorAll('.menu').forEach((m) => m.remove());")


@pytest.fixture(scope="module", params=T.G.BROWSERS)
def app(request, tmp_path_factory):
    a = T.start(tmp_path_factory.mktemp(f"uxr2n1_dlg_{request.param}"), request.param)
    try:
        yield a
    finally:
        T.stop(a)


def _nav_and_menu(drv):
    """Settings' first section row's height, and the rows of a menu opened inside Settings (the Explorer menu)."""
    T.G.open_settings(drv)
    nav = drv.execute_script("return document.querySelector('#settings .set-nav-item').getBoundingClientRect().height")
    drv.execute_script("window.__mace.contextFor('explorer', {path: 'structures/MgO.cif'}, innerWidth / 2, innerHeight / 2)")
    H.wait(drv, "return !!document.querySelector('#settings .menu[aria-label=\"Explorer menu\"]')", 10)
    row = drv.execute_script("return document.querySelector('.menu[aria-label=\"Explorer menu\"] .menu-item').getBoundingClientRect().height")
    drv.execute_script(CLOSE)
    return nav, row


def test_settings_and_a_menu_inside_it_take_the_scale_once(app):
    drv = app.drv
    try:
        T.size(drv, 1280, 800)
        T.scale(drv, 100)
        nav1, row1 = _nav_and_menu(drv)
        T.scale(drv, 150)
        nav15, row15 = _nav_and_menu(drv)
        assert abs(nav15 - 1.5 * nav1) <= 1, (nav1, nav15)
        assert abs(row15 - 1.5 * row1) <= 1, (row1, row15)
    finally:
        drv.execute_script(CLOSE)
        T.scale(drv, 100)


@pytest.mark.parametrize("s", [100, 130, 150])
def test_every_dialog_lies_inside_the_window(app, s):
    drv = app.drv
    bad = []
    try:
        T.size(drv, 1280, 800)
        T.scale(drv, s)
        for cmd in DIALOGS:
            drv.execute_script(CLOSE)
            drv.execute_script("window.__mace.run(arguments[0])", cmd)
            try:
                H.wait(drv, "return !!document.querySelector('dialog[open]')", 20)
            except AssertionError:
                bad.append((cmd, "did not open", drv.execute_script(
                    "return {toasts: [...document.querySelectorAll('#toasts .toast2 .msg')].map((m) => m.textContent),"
                    " errors: window.__maceErrors.slice(-3), doc: (window.__mace.doc() || {}).title || null}")))
                continue
            got = drv.execute_script(BOX)
            want_zoom = s / 100
            if not got["inside"] or not got["foot"] or (got["zoom"] is not None and abs(got["zoom"] - want_zoom) > 0.01):
                bad.append((cmd, got))
            drv.execute_script("if (window.__mace.palette && window.__mace.palette.isOpen && window.__mace.palette.isOpen())"
                               " window.__mace.palette.close()")
        # the command palette
        drv.execute_script(CLOSE + "window.__mace.run('view.palette')")
        H.wait(drv, "return document.getElementById('palette').open", 10)
        pal = drv.execute_script("const d = document.getElementById('palette'), r = d.getBoundingClientRect();"
                                 " return {zoom: d.currentCSSZoom || null, inside: r.left >= 0 && r.top >= 0 && r.right <= innerWidth && r.bottom <= innerHeight}")
        if not pal["inside"] or (pal["zoom"] is not None and abs(pal["zoom"] - s / 100) > 0.01):
            bad.append(("view.palette", pal))
    finally:
        drv.execute_script("if (window.__mace.palette && window.__mace.palette.isOpen && window.__mace.palette.isOpen())"
                           " window.__mace.palette.close()")
        drv.execute_script(CLOSE)
        T.scale(drv, 100)
    assert not bad, bad


def test_a_pointer_click_at_150_picks_the_row_under_it(app):
    from selenium.webdriver.common.action_chains import ActionChains
    drv = app.drv
    try:
        T.size(drv, 1280, 800)
        T.scale(drv, 150)
        T.G.open_settings(drv)
        rows = drv.find_elements("css selector", "#settings .set-nav-item")
        assert len(rows) >= 5
        target = rows[4]
        key = target.get_attribute("data-sec")
        ActionChains(drv).move_to_element(target).click().perform()
        H.wait(drv, "return document.querySelector('#settings .set-nav-item.active').dataset.sec === arguments[0]", 10, key)
    finally:
        drv.execute_script(CLOSE)
        T.scale(drv, 100)
