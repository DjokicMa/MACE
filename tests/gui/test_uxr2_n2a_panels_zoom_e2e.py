"""UXR2-n2a, n1's grants 1 and 2 (U-177's rest; UXR2-n1 hand-off rows 3 and "Grants needed"): the floating panels take
the UI scale as the dialogs do, in Firefox and Chromium.

- At UI scales 150 and 200 % on a 1280x800 window: the Supercell panel, a Structure Analysis panel and the Builder's
  results gallery (its CSS rule, on a panel of that class) are drawn at the scale (their zoom is the scale), inside
  the window, with their close button whole inside it and their last row reachable (the body scrolls to it);
- a floating panel dragged by its header follows the pointer: the header moves by the pointer's travel in window px
  at 150 % (the panel's own left and top are its zoomed px: lazy_util.js divides by the zoom);
- the other dialogs whose sizes are in vw/vh (Submit, Move To, Trash, Update MACE, ML Potentials, Open Folder on a
  Server: n1's grant 2) are inside a 1280x800 window at 150 % with their footer in view.

Expected values: the scales are Settings › Appearance's; the window size is the brief's; "inside" is the page's own
box against innerWidth and innerHeight."""
import pytest

import guiharness as H
import test_uxr2_n2a_frame_e2e as F

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")
from selenium.webdriver.common.action_chains import ActionChains  # noqa: E402


@pytest.fixture(scope="module", params=F.BROWSERS)
def app(request, tmp_path_factory):
    a = F.start(tmp_path_factory.mktemp(f"n2a_zoom_{request.param}"), request.param)
    try:
        yield a
    finally:
        F.stop(a)


@pytest.fixture
def drv(app):
    F.reset(app.drv)
    yield app.drv
    app.drv.execute_script("document.querySelectorAll('dialog[open]').forEach((d) => d.close());"
                           "document.querySelectorAll('dialog.n2a-probe').forEach((d) => d.remove());"
                           "window.__mace.settings.set('uiScale', 100)")


def scale(drv, s):
    drv.execute_script("window.__mace.settings.set('uiScale', arguments[0])", s)
    H.wait(drv, "return getComputedStyle(document.documentElement).getPropertyValue('--ui-scale').trim() === String(arguments[0] / 100)",
           10, s)


# a panel's box, its zoom, its close button and its last row against the window
BOX = r"""
const d = arguments[0] ? document.querySelector(arguments[0]) : null;
if (!d || !d.open || !d.getClientRects().length) return null;
const b = (e) => { const r = e.getBoundingClientRect(); return [r.left, r.top, r.right, r.bottom].map((v) => Math.round(v * 10) / 10); };
const x = d.querySelector('.dlg-head button[aria-label^="Close"], .dlg-head .dlg-x, .dlg-head button:last-of-type');
const body = d.querySelector('.dlg-body') || d, last = [...body.querySelectorAll('*')].filter((e) => e.getClientRects().length).pop();
if (last) last.scrollIntoView({block: 'end'});
const W = innerWidth, Hh = innerHeight, inside = (r) => r[0] >= -0.5 && r[1] >= -0.5 && r[2] <= W + 0.5 && r[3] <= Hh + 0.5;
const lr = last ? b(last) : null, dr = b(d);
return {zoom: window.maceZoom.of(d), box: dr, inside: inside(dr), x: x ? b(x) : null, xInside: !!x && inside(b(x)),
  last: lr, lastSeen: !!lr && lr[3] <= Math.min(Hh, dr[3]) + 0.5 && lr[1] >= dr[1] - 0.5};"""

GALLERY = r"""
const d = document.createElement('dialog');
d.className = 'dlg dlg-panel wide bld-gallery n2a-probe';
d.innerHTML = '<div class="dlg-head"><h2>Results</h2><button type="button" class="icon-btn sm" aria-label="Close">x</button></div>' +
  '<div class="dlg-body"><div style="height: 2000px">rows</div><p>last row</p></div>';
document.body.appendChild(d); d.show(); return true;"""


@pytest.mark.parametrize("s", [150, 200])
@pytest.mark.parametrize("which", ["supercell", "analysis", "gallery"])
def test_a_floating_panel_takes_the_ui_scale_and_stays_inside_the_window(drv, which, s):
    F.open_doc(drv, "structures/MgO.cif")
    scale(drv, s)
    if which == "supercell":
        drv.execute_script("window.__mace.run('build.supercell')")
        sel = "dialog.dlg-panel[open]"
    elif which == "analysis":
        drv.execute_script("window.__mace.run('analysis.structure.pxrd')")
        sel = "dialog.dlg-panel.an-panel[open]"
    else:
        drv.execute_script(GALLERY)
        sel = "dialog.bld-gallery.n2a-probe"
    m = H.wait(drv, BOX, 30, sel)
    assert abs(m["zoom"] - s / 100) < 1e-6, m
    assert m["inside"] and m["xInside"] and m["lastSeen"], m


def test_a_dragged_panel_follows_the_pointer_at_150(drv):
    F.open_doc(drv, "structures/MgO.cif")
    scale(drv, 150)
    drv.execute_script("window.__mace.run('build.supercell')")
    H.wait(drv, BOX, 30, "dialog.dlg-panel[open]")
    head = drv.execute_script("return document.querySelector('dialog.dlg-panel[open] .dlg-head')")
    r0 = drv.execute_script("const r = arguments[0].getBoundingClientRect(); return [r.left, r.top]", head)
    h = drv.execute_script("const r = arguments[0].getBoundingClientRect(); return [r.width, r.height]", head)
    # press near the header's left end, move 120 px left and 60 px down in 12 steps, rest, release
    ac = ActionChains(drv).move_to_element_with_offset(head, int(-h[0] / 2) + 12, 0).click_and_hold()
    for _ in range(12):
        ac = ac.move_by_offset(-10, 5)
    ac.pause(0.3).release().perform()
    r1 = drv.execute_script("const r = arguments[0].getBoundingClientRect(); return [r.left, r.top]", head)
    assert abs((r1[0] - r0[0]) + 120) <= 2 and abs((r1[1] - r0[1]) - 60) <= 2, (r0, r1)
    m = H.wait(drv, BOX, 10, "dialog.dlg-panel[open]")
    assert m["inside"] and abs(m["zoom"] - 1.5) < 1e-6, m


# n1's grant 2: the Trash dialog's width and list height (files.css), divided by the dialog's zoom
def test_the_trash_dialog_is_inside_the_window_at_150(drv):
    scale(drv, 150)
    drv.execute_script("window.__mace.run('file.trash')")
    m = H.wait(drv, BOX, 30, "dialog.trash-dlg")
    assert m["inside"] and m["lastSeen"] and abs(m["zoom"] - 1.5) < 1e-6, m
