"""What a preview, the player and a split window's group draw by themselves, in Firefox and Chromium.

Show Boundary Atoms and Show Polyhedra in a preview act on the preview's own display state (js/view_target.js,
app.js addModel): the preview draws them, the View menu's checkmark shows them, and the document under the dialog keeps
its own. Boundary Atoms draw in the mode and volume views where an atom lies on a cell face (polyacetylene's chain).
The table's NOTHING_TO_SHOW cells (view_commands_table.py) read only a checkmark: these cases show the same commands
drawing on structures that have something to show. Orthographic / Perspective in a split window turns the focused
group's views only; the setting, which a new document opens with, stays. Open Context Menu chosen from the View menu or
the palette opens the menu of the view in use at its middle, and Esc gives the focus back to that view."""
import pytest

import guiharness as H
from test_view_commands_every_view_e2e import STEP_JS, app, open_view, palette_run  # noqa: F401

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
from selenium.webdriver.common.action_chains import ActionChains  # noqa: E402
from selenium.webdriver.common.keys import Keys  # noqa: E402

# a viewer's atoms over all its models, its shapes and its projection ("side": in the right group's page)
COUNT_JS = r"""
const [id, side] = arguments, f = document.querySelector('iframe.group-frame'), W = side ? f && f.contentWindow : window;
const v = W && W.MACE && W.MACE.state.viewers[id]; if (!v) return null;
let n = 0, prev = null;
for (let i = 0; i < 50; i++) { let m = null; try { m = v.getModel(i); } catch (e) { m = null; } if (!m || m === prev) break; prev = m; n += m.selectedAtoms({}).length; }
return {atoms: n, shapes: (v.shapes || []).length, ortho: v.camera ? !!v.camera.ortho : null};
"""
PRESS_JS = r"""
const el = document.getElementById(arguments[0]);
(el.querySelector('canvas') || el).dispatchEvent(new PointerEvent('pointerdown', {bubbles: true, button: 0}));
return true;
"""
CHECKED_JS = "return window.__mace.commandChecked(arguments[0])"


def fresh(drv):
    drv.execute_script("if (document.querySelector('iframe.group-frame')) { try { window.__mace.run('view.closeGroup'); } catch (e) {} }"
                       " window.__mace.closeAll();"
                       "document.querySelectorAll('dialog[open]').forEach((d) => d.close());")


def step(drv, kind, arg=""):
    if kind == "run":
        H.wait(drv, "try { window.__mace.menuReason(arguments[0]); return true; } catch (e) { return false; }", 30, arg)
    r = drv.execute_async_script(STEP_JS, kind, arg)
    assert r and r.get("ok"), f"step {kind} {arg}: {r}"
    if kind in ("open", "toSide"):
        H.wait(drv, "return document.readyState === 'complete'", 30)


def count(drv, vid, side=False):
    return drv.execute_script(COUNT_JS, vid, side)


def drawn(drv, vid, side=False):
    H.wait(drv, f"const c = (function () {{ {COUNT_JS} }})(arguments[0], arguments[1]); return !!c && c.atoms > 0", 90, vid, side)
    return count(drv, vid, side)


def toggled(drv, cid, vid, field):
    """Run cid; wait until the viewer's field changes; return the reading."""
    c0 = count(drv, vid)
    drv.execute_script("window.__mace.run(arguments[0])", cid)
    H.wait(drv, f"const c = (function () {{ {COUNT_JS} }})(arguments[0], false); return !!c && c[arguments[1]] !== arguments[2]",
           30, vid, field, c0[field])
    return count(drv, vid)


@pytest.mark.parametrize("what", ["polyhedra", "boundary"])
def test_a_pane_draws_its_own(app, what):
    """MgO's (001) slab in the Slab pane: its MgO polyhedra and its face atoms, drawn by the pane alone."""
    drv, _ = app
    fresh(drv)
    step(drv, "open", "s/MgO.cif")
    step(drv, "run", "build.slab")
    pane = "viewer-slab-preview"
    a = drawn(drv, pane)
    drv.execute_script(PRESS_JS, pane)
    cid, key, field = ("view.polyhedra", "showPolyhedra", "shapes") if what == "polyhedra" else ("view.boundary", "showBoundary", "atoms")
    doc0, main0 = drv.execute_script(f"return window.MACE.setting('{key}')"), count(drv, "viewer-main")
    chk0 = drv.execute_script(CHECKED_JS, cid)
    b = toggled(drv, cid, pane, field)
    assert b[field] > a[field], f"{cid} drew nothing more in the pane: {a} -> {b}"
    assert drv.execute_script(CHECKED_JS, cid) is (not chk0), "the View menu's checkmark did not follow the pane"
    assert drv.execute_script(f"return window.MACE.setting('{key}')") == doc0, "the document's own value changed"
    assert count(drv, "viewer-main") == main0, "the structure view under the dialog was drawn again"
    c = toggled(drv, cid, pane, field)
    assert c[field] == a[field] and drv.execute_script(CHECKED_JS, cid) is chk0
    fresh(drv)


@pytest.mark.parametrize("path,vid", [("p/polyacetylene_freq.out", "viewer-freq"), ("p/polyacetylene_DENS.CUBE", "viewer-volume")])
def test_boundary_atoms_draw_in_the_mode_and_volume_views(app, path, vid):
    """Polyacetylene's carbons and hydrogens lie at x = -0.003 of its chain's period: Boundary Atoms add their images."""
    drv, _ = app
    fresh(drv)
    step(drv, "open", path)
    if vid == "viewer-freq":
        step(drv, "pauseModes")
    a = drawn(drv, vid)
    on = bool(drv.execute_script("return window.MACE.setting('showBoundary')"))
    b = toggled(drv, "view.boundary", vid, "atoms")
    assert (b["atoms"] < a["atoms"]) if on else (b["atoms"] > a["atoms"]), f"Show Boundary Atoms drew no image in {vid}: {a} -> {b}"
    c = toggled(drv, "view.boundary", vid, "atoms")
    assert c["atoms"] == a["atoms"]
    fresh(drv)


def test_projection_in_a_split_window_turns_the_focused_side_only(app):
    drv, _ = app
    fresh(drv)
    step(drv, "open", "s/MgO.cif")
    step(drv, "toSide", "s/hBN.cif")
    step(drv, "run", "view.focusLeftGroup")
    drawn(drv, "viewer-main")
    drawn(drv, "viewer-main", True)
    setting = drv.execute_script("return window.__mace.settings.get('projection')")
    left, right = count(drv, "viewer-main")["ortho"], count(drv, "viewer-main", True)["ortho"]
    drv.execute_script("window.__mace.run('view.projection')")
    H.wait(drv, f"return (function () {{ {COUNT_JS} }})('viewer-main', false).ortho !== arguments[0]", 10, left)
    assert count(drv, "viewer-main", True)["ortho"] == right, "the right group's view turned too"
    assert drv.execute_script("return window.__mace.settings.get('projection')") == setting, "the setting changed"
    # the right group, focused: its own views only
    step(drv, "run", "view.focusRightGroup")
    drv.execute_script("window.__mace.run('view.projection')")
    H.wait(drv, f"return (function () {{ {COUNT_JS} }})('viewer-main', true).ortho !== arguments[0]", 10, right)
    assert count(drv, "viewer-main")["ortho"] is (not left), "the left group's view turned back"
    # a document opened afterwards draws with the setting's projection
    step(drv, "run", "view.closeGroup")
    step(drv, "open", "s/diamond_opt.cif")
    drawn(drv, "viewer-main")
    H.wait(drv, f"return (function () {{ {COUNT_JS} }})('viewer-main', false).ortho === arguments[0]", 10, setting == "orthographic")
    fresh(drv)


MENU_JS = r"""
// a menu is position: fixed (css/shell.css): it has no offsetParent, only its boxes
const m = [...document.querySelectorAll('.menu[role=menu]')].find((e) => e.getClientRects().length && e.getAttribute('aria-label') === 'Viewport menu');
if (!m) return null;
const r = m.getBoundingClientRect(); return {x: r.left, y: r.top};
"""
TARGET_JS = r"""
const v = window.MACE.state.viewers[arguments[0]], r = v.getCanvas().getBoundingClientRect(), a = document.activeElement;
// the view's own focus frame (.vp-focus, app.js attachViewport) holds the focus
return {cx: r.left + r.width / 2, cy: r.top + r.height / 2, inside: !!a && !!a.closest && a.closest('.vp-focus') === v.getCanvas().closest('.vp-focus')};
"""


# Open Context Menu is in no menu-bar menu: its routes are a command run (as the toolbar and a menu run one) and the palette
@pytest.mark.parametrize("route", ["run", "palette"])
@pytest.mark.parametrize("view", ["S3", "SLAB"])
def test_open_context_menu_from_a_menu_opens_the_view_menu(app, view, route):
    drv, _ = app
    target, _, _ = open_view(drv, view)
    if view == "SLAB":
        drv.execute_script(PRESS_JS, target)
    if route == "run":
        drv.execute_script("window.__mace.run('view.contextMenu')")
    else:
        palette_run(drv, "view.contextMenu")
    at = H.wait(drv, MENU_JS, 10)
    t = drv.execute_script(TARGET_JS, target)
    assert abs(at["x"] - t["cx"]) < 60 and abs(at["y"] - t["cy"]) < 60, f"the menu opened at {at}, not at the view's middle {t}"
    ActionChains(drv).send_keys(Keys.ESCAPE).perform()
    H.wait(drv, f"return !(function () {{ {MENU_JS} }})()", 10)
    assert drv.execute_script(TARGET_JS, target)["inside"], "Esc did not give the focus back to the view"
    if view == "SLAB":
        assert drv.execute_script("return !!document.querySelector('dialog.builder-dialog[open]')"), "the Slab dialog closed"
    fresh(drv)


FRAME_JS = r"""
const s = document.querySelector('.bottom-pane.properties .thm-frame');
if (!s || +s.max < 1) return false;
s.value = String(+s.value >= 1 ? 0 : 1); s.dispatchEvent(new Event('input', {bubbles: true})); s.dispatchEvent(new Event('change', {bubbles: true}));
return true;
"""


def test_the_player_keeps_its_own_range(app):
    """Display Range N x M x L in the Thermo player: its own range, named in the dialog, kept from frame to frame,
    never the document's, and gone when the player closes."""
    drv, _ = app
    target, _, _ = open_view(drv, "THM")
    drv.execute_script(PRESS_JS, target)
    a = drawn(drv, target)
    doc0 = drv.execute_script("return JSON.stringify(window.__mace.viewState().range)")
    drv.execute_script("window.__mace.run('view.rangeCells')")
    H.wait(drv, "const d = document.getElementById('cells-panel'); return !!d && d.open && !!d.querySelector('.dlg-subject')", 10)
    subject = drv.execute_script("return document.querySelector('#cells-panel .dlg-subject').textContent")
    assert subject.startswith("For the frame view of "), subject
    drv.execute_script("const i = document.getElementById('cells-dlg-0'); i.value = '2';"
                       "i.dispatchEvent(new Event('input', {bubbles: true})); i.dispatchEvent(new Event('change', {bubbles: true}));")
    H.wait(drv, f"const c = (function () {{ {COUNT_JS} }})(arguments[0], false); return !!c && c.atoms === 2 * arguments[1]", 20, target, a["atoms"])
    drv.execute_script("document.getElementById('cells-panel').close()")
    assert drv.execute_script("return JSON.stringify(window.__mace.viewState().range)") == doc0, "the document's range changed"
    assert drv.execute_script(FRAME_JS), "the player has one frame only"
    H.wait(drv, f"const c = (function () {{ {COUNT_JS} }})(arguments[0], false); return !!c && c.atoms === 2 * arguments[1]", 20, target, a["atoms"])
    # the player closed (another bottom tab) and opened again: it draws as it first did
    drv.execute_script("const t = [...document.querySelectorAll('.bottom-tab')].find((b) => b.dataset.bottom !== 'properties'); t.click();")
    H.wait(drv, "return !document.getElementById('thm-view-gl') || !document.getElementById('thm-view-gl').getClientRects().length", 10)
    drv.execute_script("window.__mace.menuReason('view.cell')")      # the page reads the view in use again
    drv.execute_script("document.querySelector('.bottom-tab[data-bottom=properties]').click()")
    H.wait(drv, f"const c = (function () {{ {COUNT_JS} }})(arguments[0], false); return !!c && c.atoms === arguments[1]", 30, target, a["atoms"])


def test_the_player_exports_the_legend_of_what_it_draws(app):
    drv, _ = app
    target, _, _ = open_view(drv, "THM")
    drv.execute_script(PRESS_JS, target)
    drawn(drv, target)
    log = drv.execute_script("return window.__mace.activeDoc ? window.__mace.activeDoc().title : document.title")
    drv.execute_script("window.__mace.run('file.exportLegend')")
    # the dialog's title is Export Element Legend; its first line (#lg-scope, js/lazy/legend_dialog.js) says what it is of
    H.wait(drv, "const p = document.getElementById('lg-scope'); return !!p && p.closest('dialog[open]') && /^Elements of the frame view of /.test(p.textContent)", 15)
    title = drv.execute_script("return document.getElementById('lg-scope').textContent")
    assert log in title, f"the legend does not name the run's log: {title!r} ({log!r})"
    text = drv.execute_script("return [...document.querySelectorAll('dialog[open]')].pop().textContent")
    assert "C" in text
    drv.execute_script("document.querySelectorAll('dialog[open]').forEach((d) => { if (!d.classList.contains('builder-dialog')) d.close(); })")


FOCUS_ID_JS = "const a = document.activeElement; return a ? (a.id || a.tagName + '.' + String(a.className).slice(0, 40)) : null;"


@pytest.mark.parametrize("cid", ["view.reset", "view.axes", "view.cell"])
def test_the_palette_gives_the_focus_back_after_a_command_that_leaves_it(app, cid):
    """A command run from the palette that does not move the focus: the focus goes back to where the palette opened."""
    drv, _ = app
    target, _, _ = open_view(drv, "SLAB")
    drv.execute_script(PRESS_JS, target)
    H.wait(drv, "return document.activeElement === document.getElementById(arguments[0])", 10, target)
    palette_run(drv, cid)
    H.wait(drv, "return !document.querySelector('#palette[open]')", 10)
    drv.execute_async_script("const d = arguments[0]; requestAnimationFrame(() => requestAnimationFrame(() => setTimeout(d, 200)));")
    assert drv.execute_script(FOCUS_ID_JS) == target
    if cid != "view.reset":
        drv.execute_script("window.__mace.run(arguments[0])", cid)
    fresh(drv)


def test_esc_on_the_palette_gives_the_focus_back(app):
    drv, _ = app
    target, _, _ = open_view(drv, "SLAB")
    drv.execute_script(PRESS_JS, target)
    H.wait(drv, "return document.activeElement === document.getElementById(arguments[0])", 10, target)
    drv.execute_script("window.__mace.run('view.palette')")
    H.wait(drv, "return !!document.querySelector('#palette[open]')", 10)
    ActionChains(drv).send_keys(Keys.ESCAPE).perform()
    H.wait(drv, "return !document.querySelector('#palette[open]')", 10)
    drv.execute_async_script("const d = arguments[0]; requestAnimationFrame(() => requestAnimationFrame(() => setTimeout(d, 200)));")
    assert drv.execute_script(FOCUS_ID_JS) == target
    assert drv.execute_script("return !!document.querySelector('dialog.builder-dialog[open]')"), "the Slab dialog closed"
    fresh(drv)
