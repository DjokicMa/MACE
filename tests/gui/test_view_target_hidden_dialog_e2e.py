"""A preview's dialog hidden while another document is shown, in Firefox and Chromium (js/lazy/builder_util.js hide()
and show(), js/lazy/slab_dialog.js, js/view_target.js current()).

A Builder dialog stays open while its document is not shown, hidden with it. The Slab dialog's pane lies over the
structure view: it is hidden with its dialog, so a click on the shown document's view lands there and the View keys
turn that view. Back on the first document the dialog and its preview show again as they were, with the preview's
camera and own display state (its Cell, Bonds, Style) as the user left them. The Supercell frame draws in the
document's own view: the next document's view draws its own atoms only. Other Builder dialogs hide and show as before."""
import pytest

import guiharness as H
import view_commands_table as T
from test_view_commands_every_view_e2e import app, open_view, real_click, press, CAMS_JS, FIND_JS, STEP_JS  # noqa: F401

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")

DISPLAY_JS = ("return JSON.stringify(['view.cell', 'view.bonds', 'view.style.spacefill']"
              ".map((c) => window.__mace.commandChecked(c)))")
BOX_JS = "const e = document.getElementById(arguments[0]); return e ? e.getClientRects().length > 0 : null;"
DLG_JS = ("const d = document.querySelector(arguments[0]);"
          " return d ? {open: d.open, hidden: d.hidden, shown: d.getClientRects().length > 0} : null;")
# what the main view holds when a count differs: each model's atoms, the Builder frame, the preview layer, the dialogs
SEEN_JS = r"""const v = window.MACE.state.viewers['viewer-main'], ms = [], seen = new Set();
for (let i = 0; i < 20; i++) { let m = null; try { m = v.getModel(i); } catch (e) {} if (!m || seen.has(m)) break; seen.add(m); ms.push(m.selectedAtoms({}).length); }
const d = window.__mace.activeDoc(), f = window.__mace.builderFrame(), s = window.__mace.viewState();
return {doc: d && (d.path || d.title), models: ms, frame: f && f.name, preview: window.__mace.viewport.models(), range: s && s.range,
  dialogs: [...document.querySelectorAll('dialog[open]')].map((x) => [x.id, x.getClientRects().length > 0])};"""
ATOMS_JS = ("const v = window.MACE.state.viewers['viewer-main']; let n = 0;"
            " try { n = v.getModel().selectedAtoms({}).length; } catch (e) {} return n;")


def _steps(drv, steps):
    for kind, arg in steps:
        if kind == "run":
            H.wait(drv, "try { window.__mace.menuReason(arguments[0]); return true; } catch (e) { return false; }", 30, arg)
        r = drv.execute_async_script(STEP_JS, kind, arg)
        assert r and r.get("ok"), (kind, arg, r)
        if kind == "open":
            H.wait(drv, "return document.readyState === 'complete'", 30)


def _still(drv, js, *args):
    drv.execute_script("window.__stillV = null;")
    H.wait(drv, "const s = JSON.stringify((function () { " + js + " }).apply(null, arguments)), t = performance.now();"
           " if (window.__stillV !== s) { window.__stillV = s; window.__stillT = t; return false; } return t - window.__stillT >= 1000;",
           20, *args)


def _turned(drv, target):
    """The pane turned by its key as a user turns it (Right) and zoomed in (Zoom In acts on the view in use), then its
    camera once it is still."""
    before = drv.execute_script(CAMS_JS, [target])
    press(drv, "Right")
    H.wait(drv, "const c = (function () { " + CAMS_JS + " })(arguments[0]); return c[0] !== arguments[1];", 5, [target], before[0])
    turned = drv.execute_script(CAMS_JS, [target])
    drv.execute_script("window.__mace.run('view.zoomIn3D')")
    H.wait(drv, "const c = (function () { " + CAMS_JS + " })(arguments[0]); return c[0] !== arguments[1];", 5, [target], turned[0])
    _still(drv, CAMS_JS, [target])
    return drv.execute_script(CAMS_JS, [target])


def _shot(drv, name):
    import os
    from pathlib import Path
    if os.environ.get("MACE_GUI_TABLE_OUT"):
        d = Path(os.environ["MACE_GUI_TABLE_OUT"]) / "cap"
        d.mkdir(parents=True, exist_ok=True)
        drv.save_screenshot(str(d / f"{name}-{drv.capabilities.get('browserName', 'browser')}.png"))


def test_the_slab_pane_is_hidden_with_its_dialog(app):
    drv = app[0]
    try:
        target, _, _ = open_view(drv, "SLAB")
        real_click(drv, target)
        drv.execute_script("window.__mace.run('view.bonds')")       # the pane's own display state, changed
        left = drv.execute_script(DISPLAY_JS)
        cam0 = _turned(drv, target)
        _steps(drv, [("open", "s/hBN.cif")])
        H.wait(drv, f"return !!(function () {{ {FIND_JS} }})(arguments[0])", 90, "viewer-main")
        sel = 'dialog.builder-dialog[data-builder="slab"]'
        assert drv.execute_script(DLG_JS, sel) == {"open": True, "hidden": True, "shown": False}
        assert drv.execute_script(BOX_JS, target) is False, "the Slab pane is shown over another document"
        assert not drv.execute_script("const w = document.getElementById('viewer-main').closest('.viewer-wrap'); return w.classList.contains('has-preview-pane')")
        _still(drv, CAMS_JS, ["viewer-main"])
        _shot(drv, "hidden-slab-hBN")
        focus = real_click(drv, "viewer-main")
        assert focus != target, focus
        assert drv.execute_script("return window.__macePane.ctx().viewTarget") == ""
        for chord in ("Right", "Up", "Home"):
            before = drv.execute_script(CAMS_JS, ["viewer-main", target])
            if chord == "Home":      # Reset View: the view turned first
                press(drv, "Right")
                H.wait(drv, "const c = (function () { " + CAMS_JS + " })(arguments[0]); return c[0] !== arguments[1];", 5, ["viewer-main"], before[0])
                before = drv.execute_script(CAMS_JS, ["viewer-main", target])
            press(drv, chord)
            H.wait(drv, "const c = (function () { " + CAMS_JS + " })(arguments[0]); return c[0] !== arguments[1];", 5, ["viewer-main"], before[0])
            assert drv.execute_script(CAMS_JS, [target]) == before[1:], f"{chord} moved the hidden pane"
        # back to the first document: the dialog and its pane as they were, the pane's own display kept
        _steps(drv, [("open", "s/diamond_opt.cif")])
        H.wait(drv, "const d = document.querySelector(arguments[0]); return !!d && !d.hidden && d.getClientRects().length > 0", 30, sel)
        H.wait(drv, BOX_JS, 10, target)
        assert drv.execute_script("const w = document.getElementById(arguments[0]).closest('.viewer-wrap'); return w.classList.contains('has-preview-pane')", target)
        _still(drv, CAMS_JS, [target])
        assert drv.execute_script(CAMS_JS, [target]) == cam0, "the pane's camera is not as it was left"
        real_click(drv, target)
        assert drv.execute_script(DISPLAY_JS) == left
        _shot(drv, "hidden-slab-back")
        # the camera is kept once: a change of the slab's inputs after the return draws and fits the pane as before
        drv.execute_script("const i = document.querySelector('dialog.builder-dialog[data-builder=\"slab\"] [data-k=\"layers\"]');"
                           " i.value = String(Number(i.value) + 1); i.dispatchEvent(new Event('input', {bubbles: true}));"
                           " i.dispatchEvent(new Event('change', {bubbles: true}));")
        H.wait(drv, "const c = (function () { " + CAMS_JS + " })(arguments[0]); return c[0] !== arguments[1];", 30, [target], cam0[0])
        _still(drv, CAMS_JS, [target])
        assert drv.execute_script(CAMS_JS, [target]) != cam0
    finally:
        drv.execute_script("document.querySelectorAll('dialog[open]').forEach((d) => d.close())")


@pytest.mark.parametrize("view", ("RED", "NANO"))
def test_a_builder_pane_keeps_its_display_across_a_document_switch(app, view):
    """Reduce Symmetry works on its document: its dialog is hidden while another document is shown. Nanotube builds
    a new document from nothing (it opens in a new tab): its dialog stays open and shown on every document, as
    before. Either way the pane comes back with its camera and its own display as the user left them."""
    drv = app[0]
    try:
        target, _, _ = open_view(drv, view)
        real_click(drv, target)
        drv.execute_script("const p = window.__mace; ['view.bonds', 'view.style.spacefill', 'view.cell'].forEach((c) => p.run(c));")
        left = drv.execute_script(DISPLAY_JS)
        cam0 = _turned(drv, target)
        bid = drv.execute_script("const d = document.getElementById(arguments[0]).closest('dialog'); return d && d.id", target)
        _steps(drv, [("open", "s/hBN.cif")])
        H.wait(drv, f"return !!(function () {{ {FIND_JS} }})(arguments[0])", 90, "viewer-main")
        sel = "#" + bid.replace(".", "\\.")
        if view == "NANO":
            assert drv.execute_script(DLG_JS, sel) == {"open": True, "hidden": False, "shown": True}
        else:     # hidden as before: the dialog open with no box
            assert drv.execute_script(DLG_JS, sel) == {"open": True, "hidden": True, "shown": False}
            assert drv.execute_script("return window.__macePane.ctx().viewTarget") == ""
        _steps(drv, [("open", "s/diamond_opt.cif")])
        H.wait(drv, "const d = document.getElementById(arguments[0]); return !!d && !d.hidden && d.getClientRects().length > 0", 30, bid)
        H.wait(drv, BOX_JS, 10, target)
        _still(drv, CAMS_JS, [target])
        assert drv.execute_script(CAMS_JS, [target]) == cam0, "the pane's camera is not as it was left"
        real_click(drv, target)
        assert drv.execute_script(DISPLAY_JS) == left
    finally:
        drv.execute_script("document.querySelectorAll('dialog[open]').forEach((d) => d.close())")


def _near(a, b, tol=0.02):
    """Two cameras (getView, 3 decimals) equal within tol of each value's size (a fit computed again)."""
    x, y = [float(v) for v in a.split(",")], [float(v) for v in b.split(",")]
    return len(x) == len(y) and all(abs(p - q) <= tol * max(1.0, abs(p), abs(q)) for p, q in zip(x, y))


@pytest.mark.parametrize("view", ("RED", "NANO"))
def test_a_dragged_pane_comes_back_as_left_and_home_fits_it_again(app, view):
    """The camera a drag gave the pane is the pane's camera: kept while its document is not shown (Reduce Symmetry)
    or another document is (Nanotube), used by the camera commands after the return (Zoom In keeps the drag's turn),
    and Home fits the preview again (as Home fits it before the drag: the preview drawn now, Reduce Symmetry's picked
    group with its new origin included)."""
    from test_view_target_display_e2e import MIDDLE_JS, CHANGED_JS, drag
    drv = app[0]
    try:
        target, _, _ = open_view(drv, view)
        real_click(drv, target)
        _still(drv, CAMS_JS, [target])
        press(drv, "Home")
        _still(drv, CAMS_JS, [target])
        fit = drv.execute_script(CAMS_JS, [target])[0]
        drag(drv, drv.execute_script(MIDDLE_JS, target))
        H.wait(drv, CHANGED_JS, 5, [target], fit)
        _still(drv, CAMS_JS, [target])
        dragged = drv.execute_script(CAMS_JS, [target])[0]
        bid = drv.execute_script("const d = document.getElementById(arguments[0]).closest('dialog'); return d && d.id", target)
        _steps(drv, [("open", "s/hBN.cif")])
        H.wait(drv, f"return !!(function () {{ {FIND_JS} }})(arguments[0])", 90, "viewer-main")
        _steps(drv, [("open", "s/diamond_opt.cif")])
        H.wait(drv, "const d = document.getElementById(arguments[0]); return !!d && !d.hidden && d.getClientRects().length > 0", 30, bid)
        H.wait(drv, BOX_JS, 10, target)
        _still(drv, CAMS_JS, [target])
        assert drv.execute_script(CAMS_JS, [target])[0] == dragged, "the pane's camera is not as the drag left it"
        real_click(drv, target)
        drv.execute_script("window.__mace.run('view.zoomIn3D')")
        H.wait(drv, CHANGED_JS, 5, [target], dragged)
        _still(drv, CAMS_JS, [target])
        zoomed = drv.execute_script(CAMS_JS, [target])[0]
        # 3Dmol's getView: [x, y, z, zoom distance, q.x, q.y, q.z, q.w]: the turn is the drag's
        assert zoomed.split(",")[4:] == dragged.split(",")[4:] and zoomed.split(",")[3] != dragged.split(",")[3], (dragged, zoomed)
        press(drv, "Home")
        H.wait(drv, CHANGED_JS, 5, [target], zoomed)
        _still(drv, CAMS_JS, [target])
        home = drv.execute_script(CAMS_JS, [target])[0]
        assert _near(home, fit), (fit, home)
    finally:
        drv.execute_script("document.querySelectorAll('dialog[open]').forEach((d) => d.close())")


IDLE_JS = ("const d = arguments[0]; window.__mace.lazyIdle().then(() => requestAnimationFrame(() => requestAnimationFrame(() => setTimeout(d, 500))))")


def test_a_builder_dialog_opens_for_the_document_it_was_asked_for(app):
    """Supercell asked for on MgO and the document switched to hBN in the same moment (the dialog opens in a later
    task, once its module has answered): the dialog is MgO's: none on hBN, whose view is unchanged; with MgO shown
    again MgO's Supercell is there. Asked for on MgO and MgO closed in the same moment: no dialog opens for the other
    document, and the command says why."""
    drv = app[0]
    try:
        open_view(drv, "S2")
        _steps(drv, [("open", "s/MgO.cif")])
        H.wait(drv, "try { window.__mace.menuReason('build.supercell'); return true; } catch (e) { return false; }", 30)
        docs = drv.execute_script("return window.__mace.docs().map((d) => [d.id, d.path])")
        i_hbn = next(k for k, (_, p) in enumerate(docs) if p == "s/hBN.cif")
        i_mgo, mgo = next((k, i) for k, (i, p) in enumerate(docs) if p == "s/MgO.cif")
        drv.execute_script("window.__mace.run('build.supercell'); window.__mace.activate(arguments[0]);", i_hbn)
        drv.execute_async_script(IDLE_JS)
        seen = drv.execute_script(SEEN_JS)
        assert seen["doc"] == "s/hBN.cif" and seen["frame"] is None and seen["models"] == [4], seen
        assert not any(x[0] == "builder-supercell" and x[1] for x in seen["dialogs"]), seen
        drv.execute_script("window.__mace.activate(arguments[0])", i_mgo)
        H.wait(drv, "const f = window.__mace.builderFrame(); return !!f && f.name === 'MgO_2x2x2'"
                    " && !!document.getElementById('builder-supercell') && document.getElementById('builder-supercell').getClientRects().length > 0", 30)
        drv.execute_script("document.querySelector('#builder-supercell [data-act=\"cancel\"]').click()")
        H.wait(drv, "return !window.__mace.builderFrame()", 10)
        # MgO closed in the moment the command was given (by its tab's close button)
        drv.execute_script("document.querySelectorAll('#toasts > *').forEach((t) => t.remove());"
                           " window.__mace.run('build.supercell');"
                           " document.querySelector(`.doc-tab[data-doc=\"${arguments[0]}\"] [data-close]`).click();", mgo)
        drv.execute_async_script(IDLE_JS)
        seen = drv.execute_script(SEEN_JS)
        assert seen["doc"] == "s/hBN.cif" and seen["frame"] is None and seen["models"] == [4], seen
        assert not any(x[0] == "builder-supercell" for x in seen["dialogs"]), seen
        told = drv.execute_script("return [...document.querySelectorAll('#toasts > *')].map((t) => t.textContent)")
        assert any("Supercell" in t and "Needs a structure" in t for t in told), told
    finally:
        drv.execute_script("document.querySelectorAll('dialog[open]').forEach((d) => d.close())")


def test_the_supercell_frame_stays_with_its_document(app):
    drv = app[0]
    open_view(drv, "S2")
    _still(drv, ATOMS_JS)
    n0 = drv.execute_script(ATOMS_JS)
    try:
        _steps(drv, T.VIEWS["SUP"]["open"])
        H.wait(drv, f"return !!(function () {{ {FIND_JS} }})(arguments[0])", 90, "viewer-main")
        # the dialog's module loads on its first use and the dialog binds the document shown once it has: the switch
        # waits for MgO's Supercell (switching before binds it to the next document: a defect older than this case)
        H.wait(drv, "const f = window.__mace.builderFrame(); return !!f && f.name === 'MgO_2x2x2' && window.__mace.viewport.models().ghost > 0", 30)
        _steps(drv, [("open", "s/hBN.cif")])
        H.wait(drv, f"return !!(function () {{ {FIND_JS} }})(arguments[0])", 90, "viewer-main")
        _still(drv, ATOMS_JS)
        assert drv.execute_script(ATOMS_JS) == n0, drv.execute_script(SEEN_JS)
    finally:
        drv.execute_script("document.querySelectorAll('dialog[open]').forEach((d) => d.close())")
