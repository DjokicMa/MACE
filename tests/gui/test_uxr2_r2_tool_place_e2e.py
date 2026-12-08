"""UXR2-r2, U-223 (e), (f) (UXR-G3b G3b-11), in Firefox and Chromium, with real pointer actions on the demo's MgO:

- (e) in Lasso a click on empty space clears the selection, as in Select, also when the pointer slips a few px while
  the button is down (a lasso of fewer than three points);
- (f) with the selected atom near the view's bottom right corner (60 px, 24 px) the Rotate wheels stay inside the view, and the
  Move by panel does not cover the gizmo (its arrows, their letters and the readout)."""
import pytest

import guiharness as H
import test_uxr2_q_guard_e2e as G
from test_uxr2_r2_cells_link_e2e import frames
from test_uxr2_r2_hover_e2e import open_mgo

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

PANEL_RECT = """const p = document.querySelector('.vp-gz-panel:not([hidden])'), c = document.querySelector('#viewer-main canvas');
  if (!p) return null; const a = p.getBoundingClientRect(), b = c.getBoundingClientRect();
  return [a.left - b.left, a.top - b.top, a.right - b.left, a.bottom - b.top];"""
CANVAS = "const r = document.querySelector('#viewer-main canvas').getBoundingClientRect(); return [r.width, r.height]"


@pytest.fixture(scope="module", params=G.BROWSERS)
def app(request, tmp_path_factory):
    a = G.start(tmp_path_factory.mktemp(f"uxr2r2_place_{request.param}"), request.param, width=1400, height=900)
    try:
        yield a
    finally:
        G.stop(a)


def overlaps(a, b):
    return a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]


def click_empty(drv, slip, at=8):
    """A click on empty space near the view's top left corner (`at` px in: two clicks at one place in quick
    succession would count as a double click)."""
    from selenium.webdriver.common.action_chains import ActionChains
    cv = H.viewer_canvas(drv)
    ac = ActionChains(drv).move_to_element_with_offset(cv, -cv.size["width"] // 2 + at, -cv.size["height"] // 2 + at).click_and_hold()
    if slip:
        ac.move_by_offset(6, 0).move_by_offset(0, 2)
    ac.release().perform()
    frames(drv)


@pytest.mark.parametrize("slip", [False, True], ids=["still", "slipped"])
def test_a_lasso_click_on_empty_space_clears_the_selection(app, slip):
    drv = app.drv
    open_mgo(drv)
    for tool, at in (("select", 8), ("lasso", 48)):
        drv.execute_script("window.__mace.editor.select([0, 1, 2, 3, 4, 5, 6, 7], 'replace'); window.__mace.run('tool.' + arguments[0])", tool)
        frames(drv)
        click_empty(drv, slip, at)
        assert drv.execute_script("return window.__mace.editor.selection()") == [], tool
    drv.execute_script("window.__mace.run('tool.select')")


def corner_atom(drv, gap=24):
    """Atom 0 panned to `gap` px from the view's bottom right corner."""
    w, h = drv.execute_script(CANVAS)
    p = H.atom_screen(drv, 0)
    drv.execute_script("const c = window.__mace.editor.E.cam(); c.pan(arguments[0], arguments[1]); window.__mace.editor.E.tools.syncGizmos()",
                       w - gap - p["x"], h - gap - p["y"])
    frames(drv, 6)
    p = H.atom_screen(drv, 0)
    assert abs(p["x"] - (w - gap)) < 3 and abs(p["y"] - (h - gap)) < 3, (p, w, h)
    return w, h


def test_the_rotate_wheels_stay_in_the_view(app):
    drv = app.drv
    open_mgo(drv)
    # 60 px from the corner: the default wheels (an outer one of about 145 px here) reached past the view's edges
    w, h = corner_atom(drv, 60)
    drv.execute_script("window.__mace.editor.select([0], 'replace'); window.__mace.run('tool.rotate')")
    H.wait(drv, "return !!document.querySelector('.vp-gz-panel[data-for=rotate]:not([hidden])')", 10)
    frames(drv, 6)
    g = drv.execute_script("const g = window.__mace.editor.E.tools.rotateTool.geometry(); return {ps: g.center, Rv: g.Rv, target: g.target}")
    assert g["target"] == "selection", g
    box = [g["ps"][0] - g["Rv"], g["ps"][1] - g["Rv"], g["ps"][0] + g["Rv"], g["ps"][1] + g["Rv"]]
    assert box[0] >= 0 and box[1] >= 0 and box[2] <= w and box[3] <= h, (box, w, h)
    drv.execute_script("window.__mace.run('tool.select')")


def test_the_move_panel_keeps_clear_of_the_gizmo(app):
    drv = app.drv
    open_mgo(drv)
    corner_atom(drv)
    drv.execute_script("window.__mace.editor.select([0], 'replace'); window.__mace.run('tool.move')")
    H.wait(drv, "return !!document.querySelector('.vp-gz-panel[data-for=move]:not([hidden])')", 10)
    frames(drv, 6)
    h = drv.execute_script("return window.__mace.editor.E.tools.moveGizmo.screenHandles(window.__mace.editor.doc())")
    xs = [h["center"][0]] + [a["tip"][0] for a in h["axes"].values()]
    ys = [h["center"][1]] + [a["tip"][1] for a in h["axes"].values()]
    box = [min(xs) - 12, min(ys) - 12, max(xs) + 12, max(ys) + 12]
    panel = drv.execute_script(PANEL_RECT)
    assert not overlaps(panel, box), (panel, box)
    drv.execute_script("window.__mace.run('tool.select')")
