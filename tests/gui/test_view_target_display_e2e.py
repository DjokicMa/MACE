"""A preview's display state and keys, in Firefox and Chromium (js/view_target.js).

Show Unit Cell, Show Bonds, the labels, the style and the display range act on a preview while it is the view in use:
a state of its own, shown by the View menu's checkmarks, dropped when its dialog closes, never the document's (the
structure view under the dialog is not drawn again). While a Builder dialog (modal) holds a preview, a View key reaches
the preview only when the preview has the focus: typing in the dialog's fields never turns a view, Esc still closes
the dialog, and no other key passes. The views that have no state of their own draw as before."""
import json
import os
from pathlib import Path

import pytest

import guiharness as H
from test_view_commands_every_view_e2e import app, menu_click, open_view, press, real_click  # noqa: F401
from test_view_commands_every_view_e2e import CAMS_JS, DISTURB_JS

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
from selenium.webdriver.common.action_chains import ActionChains  # noqa: E402
from selenium.webdriver.common.by import By  # noqa: E402
from selenium.webdriver.common.keys import Keys  # noqa: E402

# what a view draws, read from its model: atoms, the first atom's style, shapes, labels
DRAWN_JS = r"""
const v = window.MACE.state.viewers[arguments[0]]; if (!v) return null;
let n = 0, st = '';
try { const a = v.getModel() ? v.getModel().selectedAtoms({}) : []; n = a.length; st = JSON.stringify(a[0] && a[0].style || {}); } catch (e) {}
// 3Dmol answers an index past the last model with the last model: the models are read until one repeats (at most 50)
const ms = [], seen = new Set();
for (let i = 0; i < 50; i++) { let m = null; try { m = v.getModel(i); } catch (e) { m = null; } if (!m || seen.has(m)) break; seen.add(m); ms.push(m.selectedAtoms({}).length); }
return {atoms: n, models: ms, style: st, shapes: (v.shapes || []).length, labels: (v.labels || []).length, own: !!v.maceView};
"""
DOC_JS = "const s = window.__mace.viewState(); return JSON.stringify([s.cell, s.bonds, s.labels, s.range, s.style]);"


def settle(drv):
    """Two frames and 300 ms: what a key would have done is drawn by then."""
    drv.execute_async_script("const d = arguments[0]; requestAnimationFrame(() => requestAnimationFrame(() => setTimeout(d, 300)));")


def drawn(drv, vid):
    return drv.execute_script(DRAWN_JS, vid)


def still_for_a_second(drv, js, *args):
    """Wait (at most 20 s) until what js returns has not changed for 1 s: the structure view under a preview's dialog
    may still draw its document's boundary atoms and fit itself after the dialog opened."""
    drv.execute_script("window.__stillV = null;")
    H.wait(drv, "const s = JSON.stringify((function () { " + js + " }).apply(null, arguments)), t = performance.now();"
           " if (window.__stillV !== s) { window.__stillV = s; window.__stillT = t; return false; } return t - window.__stillT >= 1000;",
           20, *args)


def checked(drv, cid):
    """The View menu's checkmark of an entry, read from the open menu (the menu opened, read, closed)."""
    top = [b for b in drv.find_elements(By.CSS_SELECTOR, "#menus .menu-top, #menus > button, #menus [role=menuitem]")
           if b.text.strip().startswith("View")]
    ActionChains(drv).move_to_element(top[0]).click().perform()
    H.wait(drv, "return !!document.querySelector('.menu .menu-item')", 10)
    # an entry in a submenu (Show Labels, Display Range, the styles): each submenu opened as a user opens it until it shows
    find = f"return [...document.querySelectorAll('.menu .menu-item[data-cmd-id=\"{cid}\"]')].length > 0"
    for sub in drv.find_elements(By.CSS_SELECTOR, ".menu .menu-item[aria-haspopup]"):
        if drv.execute_script(find):
            break
        ActionChains(drv).move_to_element(sub).click().perform()
    H.wait(drv, f"return [...document.querySelectorAll('.menu .menu-item[data-cmd-id=\"{cid}\"]')].length > 0", 10)
    got = drv.execute_script(f"const e = document.querySelector('.menu .menu-item[data-cmd-id=\"{cid}\"]'); return e && e.getAttribute('aria-checked');")
    # Esc closes the submenu first, then the menu
    for _ in range(3):
        if not drv.execute_script("return !!document.querySelector('.menu .menu-item')"):
            break
        ActionChains(drv).send_keys(Keys.ESCAPE).perform()
    return got


def test_a_preview_has_its_own_display_state(app):
    drv = app[0]
    target, _, still = open_view(drv, "RED")
    still_for_a_second(drv, DRAWN_JS, "viewer-main")
    doc0, main0 = drv.execute_script(DOC_JS), drawn(drv, "viewer-main")
    still_for_a_second(drv, DRAWN_JS, target)     # the preview draws the picked group once its list has answered
    first = drawn(drv, target)
    real_click(drv, target)
    assert checked(drv, "view.bonds") == "true"
    drv.execute_script("const p = window.__mace; ['view.bonds', 'view.labels.element', 'view.range2', 'view.style.spacefill'].forEach((c) => p.run(c));")
    H.wait(drv, "const d = (function () { " + DRAWN_JS + " })(arguments[0]); return d && d.labels > 0;", 10, target)
    now = drawn(drv, target)
    assert now["labels"] > 0 and now["atoms"] > first["atoms"] and now["style"] != first["style"], (first, now)
    assert checked(drv, "view.bonds") == "false" and checked(drv, "view.labels.element") == "true"
    assert checked(drv, "view.range2") == "true" and checked(drv, "view.style.spacefill") == "true"
    # the document's own display and the structure view under the dialog: unchanged throughout
    assert drv.execute_script(DOC_JS) == doc0 and drawn(drv, "viewer-main") == main0
    # closed and opened again: the preview draws as it first did
    target, _, _ = open_view(drv, "RED")
    H.wait(drv, "const d = (function () { " + DRAWN_JS + " })(arguments[0]); return d && d.atoms > 0;", 30, target)
    still_for_a_second(drv, DRAWN_JS, target)
    again = drawn(drv, target)
    assert again["labels"] == first["labels"] and again["style"] == first["style"] and again["atoms"] == first["atoms"], (first, again)
    real_click(drv, target)
    assert checked(drv, "view.bonds") == "true" and checked(drv, "view.labels.element") == "false"
    assert drv.execute_script(DOC_JS) == doc0


@pytest.mark.parametrize("key", ["1", "0", "f", "Home"])
def test_typing_in_the_dialog_turns_no_view(app, key):
    drv = app[0]
    target, _, still = open_view(drv, "RED")
    field = drv.execute_script("return [...document.querySelectorAll('dialog[open] input')].find((e) => e.offsetParent"
                               " && !['checkbox', 'radio', 'button', 'range'].includes(e.type) && !e.disabled) || null")
    assert field is not None, "no text or number field in the dialog"
    field.click()
    # the views are read once they are still (the structure view under the dialog may finish its first fit late)
    still_for_a_second(drv, CAMS_JS, [target, *still])
    before = drv.execute_script(CAMS_JS, [target, *still])
    ActionChains(drv).send_keys(Keys.HOME if key == "Home" else key).perform()
    settle(drv)
    assert drv.execute_script(CAMS_JS, [target, *still]) == before
    assert drv.execute_script("return document.activeElement === arguments[0]", field)


# three single keys of other menus (Select, Move, the Explorer's...), found in the page's registry
OTHER_KEYS_JS = r"""
return window.__mace.commands.filter((c) => c.category !== 'View' && (c.keys || []).some((k) => /^[A-Z]$/.test(k)))
  .map((c) => [c.id, c.keys.find((k) => /^[A-Z]$/.test(k))]).slice(0, 3);
"""


def test_a_focused_preview_takes_only_view_keys_and_esc_closes(app):
    drv = app[0]
    target, _, still = open_view(drv, "RED")
    others = drv.execute_script(OTHER_KEYS_JS)
    assert len(others) == 3, others
    for cid, key in others:
        real_click(drv, target)
        before = drv.execute_script("const l = window.__mace.lastCommand(); return l ? l.t : 0")
        press(drv, key)
        settle(drv)
        last = drv.execute_script("return window.__mace.lastCommand()")
        assert not last or last["t"] == before or last["id"] != cid, f"{cid} ({key}) ran with the preview focused"
    real_click(drv, target)
    assert drv.execute_script(CAMS_JS, [target])[0] is not None
    drv.execute_script(DISTURB_JS, [target])
    moved_before = drv.execute_script(CAMS_JS, [target, *still])
    press(drv, "Home")
    H.wait(drv, "const c = (function () { " + CAMS_JS + " })(arguments[0]); return c[0] !== arguments[1];", 5, [target, *still], moved_before[0])
    assert drv.execute_script(CAMS_JS, still) == moved_before[1:]
    real_click(drv, target)
    ActionChains(drv).send_keys(Keys.ESCAPE).perform()
    H.wait(drv, "return !document.querySelector('dialog.builder-dialog[open]')", 10)


SIG_VIEWS = {"S3": "viewer-main", "OPT": "viewer-before", "FREQ": "viewer-freq", "CUBE": "viewer-volume"}


def test_the_document_views_draw_as_before(app):
    """The structure, run, mode and volume views have no display state of their own: what they draw is the same
    reading at the base and at the head (written to MACE_GUI_TABLE_OUT for that comparison)."""
    drv = app[0]
    got = {}
    for view, vid in SIG_VIEWS.items():
        open_view(drv, view)
        H.wait(drv, "const d = (function () { " + DRAWN_JS + " })(arguments[0]); return d && d.atoms > 0;", 30, vid)
        got[view] = drawn(drv, vid)
        assert not got[view]["own"], f"{vid} has a display state of its own"
    if os.environ.get("MACE_GUI_TABLE_OUT"):
        out = Path(os.environ["MACE_GUI_TABLE_OUT"]) / f"sig-{drv.capabilities.get('browserName', 'browser')}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(got, indent=1, sort_keys=True))


# the Builder previews that share one pane (js/lazy/builder_preview.js): the table's two and two more kinds, each opened
# over diamond_opt.cif (Nanowire cuts it; Nanoribbon builds from nothing)
MORE_PANES = {"RIBBON": "build.nano.ribbon", "WIRE": "build.nano.wire"}
MIDDLE_JS = ("const r = document.getElementById(arguments[0]).getBoundingClientRect();"
             " return {x: Math.round(r.left + r.width / 2), y: Math.round(r.top + r.height / 2)};")
CHANGED_JS = "const c = (function () { " + CAMS_JS + " })(arguments[0]); return c[0] !== arguments[1];"


def open_pane(drv, view):
    """A Builder preview opened as the table's column opens it (another kind: its command over diamond_opt.cif);
    returns (the pane's viewer id, the views that must not move)."""
    from test_view_commands_every_view_e2e import FIND_JS, OWN_JS, STEP_JS
    if view not in MORE_PANES:
        target, _, still = open_view(drv, view)
        return target, still
    drv.execute_script("window.__mace.closeAll(); document.querySelectorAll('dialog[open]').forEach((d) => d.close());")
    for kind, arg in (("open", "s/diamond_opt.cif"), ("run", MORE_PANES[view])):
        if kind == "run":
            H.wait(drv, "try { window.__mace.menuReason(arguments[0]); return true; } catch (e) { return false; }", 30, arg)
        r = drv.execute_async_script(STEP_JS, kind, arg)
        assert r and r.get("ok"), f"{view}: opening step {kind} {arg}: {r}"
        if kind == "open":
            H.wait(drv, "return document.readyState === 'complete'", 30)
    H.wait(drv, f"return !!(function () {{ {FIND_JS} }})(arguments[0])", 90, "bld-preview-gl")
    H.wait(drv, "const p = document.querySelector('dialog.builder-dialog[open] .bp-pane'); return !!p && p.dataset.drawn === 'atoms'", 90)
    H.wait(drv, OWN_JS, 30)
    return drv.execute_script(FIND_JS, "bld-preview-gl"), ["viewer-main"]


def drag(drv, pt):
    a = ActionChains(drv)
    a.w3c_actions.pointer_action.move_to_location(pt["x"], pt["y"])
    a.w3c_actions.pointer_action.pointer_down()
    for k in range(1, 7):
        a.w3c_actions.pointer_action.move_to_location(pt["x"] + 12 * k, pt["y"] + 4 * k)
    a.w3c_actions.pointer_action.pointer_up()
    a.perform()


@pytest.mark.parametrize("view", ("RED", "NANO", "RIBBON", "WIRE"))
def test_a_drag_that_starts_in_the_pane_turns_it_and_leaves_it_the_focus(app, view):
    """A drag that starts at the middle of a Builder preview (press, moves, release) turns that preview and the wheel
    zooms it: the preview's own camera, the document's view under the dialog does not move; the focus is the
    preview's after the release, so its keys reach it."""
    from selenium.webdriver.common.actions.wheel_input import ScrollOrigin
    from test_view_commands_every_view_e2e import FOCUS_JS
    drv = app[0]
    target, still = open_pane(drv, view)
    real_click(drv, target)
    pt = drv.execute_script(MIDDLE_JS, target)
    # the pane's middle is the pane's canvas (nothing drawn over it takes the pointer)
    assert drv.execute_script("const e = document.elementFromPoint(arguments[0], arguments[1]);"
                              " return !!e && e.tagName === 'CANVAS' && document.getElementById(arguments[2]).contains(e)",
                              pt["x"], pt["y"], target)
    host = drv.execute_script(CAMS_JS, still)
    before = drv.execute_script(CAMS_JS, [target])
    drag(drv, pt)
    H.wait(drv, CHANGED_JS, 5, [target], before[0])
    settle(drv)
    assert drv.execute_script(FOCUS_JS, False) == target
    turned = drv.execute_script(CAMS_JS, [target])
    ActionChains(drv).scroll_from_origin(ScrollOrigin.from_viewport(pt["x"], pt["y"]), 0, -240).perform()
    H.wait(drv, CHANGED_JS, 5, [target], turned[0])
    settle(drv)
    assert drv.execute_script(CAMS_JS, still) == host, "the document's view moved"


# a view's models: the document's own atoms first (model 0), a preview's ghost atoms after it
LAYERS_JS = r"""const v = window.MACE.state.viewers['viewer-main'];
let doc = null; try { doc = v.getModel(0).selectedAtoms({}).length; } catch (e) {}
return {doc, ghost: window.__mace.viewport.models().ghost, boundary: window.__mace.commandChecked('view.boundary')};"""


def test_a_supercell_preview_draws_its_own_cell_without_boundary_atoms(app):
    """Boundary Atoms on: the Supercell preview (MgO 2 x 2 x 2) draws the new cell's own atoms, 8 x 8 = 64, while the
    document's view keeps its boundary atoms: rock salt's conventional cell is 4 Mg at the fcc sites and 4 O at the
    edge centers and the body center; with the atoms on its faces, edges and corners drawn it shows 8 + 6 = 14 Mg
    (corners, face centers) and 12 + 1 = 13 O (edge centers, body center), 27 atoms. Turning Boundary Atoms off
    changes the document's view only."""
    drv = app[0]
    try:
        open_view(drv, "SUP")
        if not drv.execute_script("return window.__mace.commandChecked('view.boundary')"):
            drv.execute_script("window.__mace.run('view.boundary')")
        H.wait(drv, "const s = (function () { " + LAYERS_JS + " })(); return s.ghost === 64 && s.doc === 27 && s.boundary === true;", 30)
        drv.execute_script("window.__mace.run('view.boundary')")
        H.wait(drv, "const s = (function () { " + LAYERS_JS + " })(); return s.ghost === 64 && s.doc === 8 && s.boundary === false;", 30)
        drv.execute_script("window.__mace.run('view.boundary')")
        H.wait(drv, "const s = (function () { " + LAYERS_JS + " })(); return s.ghost === 64 && s.doc === 27 && s.boundary === true;", 30)
    finally:
        drv.execute_script("document.querySelectorAll('dialog[open]').forEach((d) => d.close())")
