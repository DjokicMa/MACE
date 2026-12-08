"""A side panel opened while a preview's dialog is open, in Firefox and Chromium (js/lazy/lazy_util.js panel()).

One side panel at a time still holds among side panels: opening one closes the other. A Builder, Slab, Reduce
Symmetry, Nanotube or Supercell dialog that holds a preview is not closed by a View command's panel: the panel opens
beside it, on neither the dialog nor its preview pane, and the preview, its fields, its camera and its own display
state stay as they were. Esc closes the panel only; the focus goes back to the preview's view, which stays the view in
use; the next Esc closes the dialog. Closing the dialog first leaves the panel open, as closing a document does."""
import json
import os
from pathlib import Path

import pytest

import guiharness as H
import view_commands_table as T
from test_view_commands_every_view_e2e import app, open_view, real_click, CAMS_JS, FIND_JS, STEP_JS  # noqa: F401

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
from selenium.webdriver.common.action_chains import ActionChains  # noqa: E402
from selenium.webdriver.common.by import By  # noqa: E402
from selenium.webdriver.common.keys import Keys  # noqa: E402

PREVIEWS = ("SLAB", "RED", "NANO", "SUP")
PANELS = ("view.alongUVW", "view.rangeCells", "view.rangeCustom")
SIZES = ((1280, 800), (1920, 1200))
# no place beside these dialogs at this size is free of their controls: the panel closes the dialog, as one side panel
# replaces another, and its first line says so (none since a panel opens in the widest free strip, at least 280 px wide:
# RED and NANO at 1280x800 get 308 px, SLAB 288 px, over the Explorer)
NO_ROOM = set()
# the shown Builder dialog holding the preview: a Builder dialog of another document stays open while that document is
# not shown (hidden with it), so the first open one is not always the one on the screen
# a panel's labels, fields and buttons whose box leaves the panel's own (clipped), and the panel's width
CLIP_JS = r"""
const bd = [...document.querySelectorAll('dialog.builder-dialog[open]')].find((e) => e.getClientRects().length);
const d = [...document.querySelectorAll('dialog.dlg-panel[open]')].find((x) => x !== bd);
if (!d) return null;
const r = d.getBoundingClientRect();
const out = [...d.querySelectorAll('label, input, select, button, .note, h2')].filter((e) => e.getClientRects().length).filter((e) => {
  const b = e.getBoundingClientRect(); return b.left < r.left - 0.5 || b.right > r.right + 0.5 || (e.scrollWidth > e.clientWidth + 1 && e.tagName !== 'INPUT'); })
  .map((e) => e.tagName + '.' + (e.textContent || e.value || '').trim().slice(0, 20));
return {width: r.width, clipped: out};
"""

# the preview's dialog, its fields' values, the panels open, and what each covers
STATE_JS = r"""
const bd = [...document.querySelectorAll('dialog.builder-dialog[open]')].find((e) => e.getClientRects().length);
const vals = bd ? [...bd.querySelectorAll('input, select, textarea')].map((e) => (e.type === 'checkbox' || e.type === 'radio') ? String(e.checked) : e.value) : null;
const panels = [...document.querySelectorAll('dialog.dlg-panel[open]')].filter((d) => d !== bd);
const box = (e) => { const r = e.getBoundingClientRect(); return [r.left, r.top, r.right, r.bottom]; };
const hit = (a, b) => a[0] < b[2] && b[0] < a[2] && a[1] < b[3] && b[1] < a[3];
const keep = bd ? [bd, ...document.querySelectorAll('.preview-pane')].filter((e) => e.getClientRects().length).map(box) : [];
return {open: !!bd, vals: JSON.stringify(vals), panels: panels.map((d) => d.id),
  covers: panels.filter((d) => keep.some((k) => hit(box(d), k))).map((d) => d.id),
  inside: panels.every((d) => { const b = box(d); return b[0] >= 0 && b[1] >= 0 && b[2] <= innerWidth + 0.5 && b[3] <= innerHeight + 0.5; }),
  ctx: window.__macePane.ctx().viewTarget, active: document.activeElement ? (document.activeElement.id || document.activeElement.tagName) : null};
"""
# the view in use's display, as the View menu's checkmarks show it
DISPLAY_JS = ("return JSON.stringify(['view.cell', 'view.bonds', 'view.labelsCycle', 'view.style.spacefill', 'view.range2']"
              ".map((c) => window.__mace.commandChecked(c)))")


PANEL_BOX_JS = ("return [...document.querySelectorAll('dialog.dlg-panel[open]')].map((d) => { const r = d.getBoundingClientRect();"
                " return [d.id, r.left, r.top, r.width, r.height]; })")


def _placed(drv):
    """Read once the open panels have kept their place and size for 300 ms: a panel opened where its last opening's
    width is still in effect for a frame or two is placed again when its own width arrives."""
    drv.execute_script("window.__stillV = null;")
    H.wait(drv, "const s = JSON.stringify((function () { " + PANEL_BOX_JS + " })()), t = performance.now();"
           " if (window.__stillV !== s) { window.__stillV = s; window.__stillT = t; return false; } return t - window.__stillT >= 300;", 10)


def size(drv, w, h):
    """The page's inner size set to w x h (the window's frame added)."""
    drv.set_window_size(w, h)
    iw, ih = drv.execute_script("return [innerWidth, innerHeight]")
    drv.set_window_size(w + (w - iw), h + (h - ih))
    H.wait(drv, "return Math.abs(innerWidth - arguments[0]) < 2 && Math.abs(innerHeight - arguments[1]) < 2", 10, w, h)


def shot(drv, name):
    if os.environ.get("MACE_GUI_TABLE_OUT"):
        d = Path(os.environ["MACE_GUI_TABLE_OUT"]) / "cap"
        d.mkdir(parents=True, exist_ok=True)
        drv.save_screenshot(str(d / f"{name}-{drv.capabilities.get('browserName', 'browser')}.png"))


def test_one_side_panel_at_a_time_still(app):
    drv = app[0]
    open_view(drv, "S3")
    drv.execute_script("window.__mace.run('view.alongUVW')")
    H.wait(drv, "return !!document.querySelector('#along-uvw[open]')", 10)
    drv.execute_script("window.__mace.run('view.rangeCustom')")
    H.wait(drv, "return !!document.querySelector('#range-custom[open]')", 10)
    assert not drv.execute_script("return !!document.querySelector('#along-uvw[open]')")
    drv.execute_script("document.querySelectorAll('dialog[open]').forEach((d) => d.close())")


@pytest.mark.parametrize("w,h", SIZES)
@pytest.mark.parametrize("view", PREVIEWS)
def test_a_panel_opens_beside_a_preview(app, view, w, h):
    drv = app[0]
    size(drv, w, h)
    try:
        target, _, still = open_view(drv, view)
        bad = []
        for cid in PANELS:
            target, _, still = open_view(drv, view)
            real_click(drv, target)
            if view != "SUP":
                drv.execute_script("window.__mace.run('view.bonds')")      # the pane's own display state, changed
            s0, cams0, disp0 = drv.execute_script(STATE_JS), drv.execute_script(CAMS_JS, [target, *still]), drv.execute_script(DISPLAY_JS)
            drv.execute_script("window.__mace.run(arguments[0])", cid)
            try:
                H.wait(drv, "return [...document.querySelectorAll('dialog.dlg-panel[open]')].some((d) => !d.classList.contains('builder-dialog'))", 10)
            except AssertionError:
                bad.append(f"{cid}: no panel opened")
                continue
            _placed(drv)
            s1 = drv.execute_script(STATE_JS)
            # placed again only as its size changed, never up to the safety bound (8 an opening)
            again = drv.execute_script("return [...document.querySelectorAll('dialog.dlg-panel[open]')].map((d) => d.__besideN || 0)")
            if max(again, default=0) >= 8:
                bad.append(f"{cid}: placed again {again} times")
            shot(drv, f"panel-{view}-{cid.split('.')[-1]}-{w}x{h}")
            clip = drv.execute_script(CLIP_JS)
            if clip and (clip["width"] < 279.5 or clip["clipped"]):
                bad.append(f"{cid}: the panel is {clip['width']:.0f} px wide with {clip['clipped']} clipped")
            if (view, w) not in NO_ROOM:     # both themes, every panel: the captures are looked at
                drv.execute_script("window.__mace.settings.set('theme', 'dark')")
                drv.execute_async_script("const d = arguments[0]; requestAnimationFrame(() => requestAnimationFrame(() => d()));")
                shot(drv, f"panel-{view}-{cid.split('.')[-1]}-{w}x{h}-dark")
                drv.execute_script("window.__mace.settings.set('theme', 'light')")
            said = drv.execute_script("const p = document.querySelector('dialog.dlg-panel[open] .dlg-replaced'); return p ? p.textContent : null")
            if (view, w) in NO_ROOM:
                if s1["open"] or not said or "closed: no room beside it" not in said:
                    bad.append(f"{cid}: wants the dialog closed with its sentence, got open={s1['open']} {said!r}")
                drv.execute_script("window.__mace.settings.set('theme', 'dark')")
                shot(drv, f"panel-{view}-{cid.split('.')[-1]}-{w}x{h}-dark")
                drv.execute_script("window.__mace.settings.set('theme', 'light')")
                drv.execute_script("document.querySelectorAll('dialog[open]').forEach((d) => d.close())")
                continue
            if not s1["open"] or said:
                bad.append(f"{cid}: the preview's dialog closed ({said!r})")
                continue
            if s1["vals"] != s0["vals"]:
                bad.append(f"{cid}: the dialog's fields changed")
            # View Along [uvw] turns the view in use while it is open (Esc puts it back: read below); no other camera moves
            skip = 1 if cid == "view.alongUVW" else 0
            if drv.execute_script(CAMS_JS, [target, *still])[skip:] != cams0[skip:]:
                bad.append(f"{cid}: a camera moved")
            if drv.execute_script(DISPLAY_JS) != disp0:
                bad.append(f"{cid}: the preview's own display changed")
            if s1["covers"] or not s1["inside"]:
                bad.append(f"{cid}: the panel lies on the dialog or its preview ({s1['covers']}) or outside the window;"
                           f" Builder dialogs open (id, shown): {drv.execute_script(DLGS_JS)}")
            # Esc in the panel: the panel only; the focus back in the preview's view, still the view in use
            ActionChains(drv).send_keys(Keys.ESCAPE).perform()
            H.wait(drv, "return ![...document.querySelectorAll('dialog.dlg-panel[open]')].some((d) => !d.classList.contains('builder-dialog'))", 10)
            s2 = drv.execute_script(STATE_JS)
            if drv.execute_script(CAMS_JS, [target, *still]) != cams0:
                bad.append(f"{cid}: the cameras are not as before after Esc")
            if not s2["open"]:
                bad.append(f"{cid}: Esc in the panel closed the preview's dialog")
            if view != "SUP" and s2["ctx"] != "pane":
                bad.append(f"{cid}: the preview is no longer the view in use after the panel closed ({s2['ctx']}, focus {s2['active']})")
        assert not bad, "\n".join(bad)
    finally:
        size(drv, 1280, 800)


@pytest.mark.parametrize("view", ("SLAB", "RED"))
def test_esc_closes_the_panel_then_the_dialog(app, view):
    drv = app[0]
    target, _, _ = open_view(drv, view)
    real_click(drv, target)
    drv.execute_script("window.__mace.run('view.alongUVW')")
    H.wait(drv, "return !!document.querySelector('#along-uvw[open]')", 10)
    ActionChains(drv).send_keys(Keys.ESCAPE).perform()
    H.wait(drv, "return !document.querySelector('#along-uvw[open]')", 10)
    assert drv.execute_script("return !!document.querySelector('dialog.builder-dialog[open]')")
    ActionChains(drv).send_keys(Keys.ESCAPE).perform()
    H.wait(drv, "return !document.querySelector('dialog.builder-dialog[open]')", 10)


def test_closing_the_dialog_leaves_the_panel(app):
    """As a closed document's panels do: the panel stays; nothing is in use but the document's own view."""
    drv = app[0]
    target, _, _ = open_view(drv, "SLAB")
    real_click(drv, target)
    drv.execute_script("window.__mace.run('view.rangeCells')")
    H.wait(drv, "return [...document.querySelectorAll('dialog.dlg-panel[open]')].some((d) => !d.classList.contains('builder-dialog'))", 10)
    drv.execute_script("document.querySelector('dialog.builder-dialog[open] [data-act=\"cancel\"]').click()")
    H.wait(drv, "return !document.querySelector('dialog.builder-dialog[open]')", 10)
    st = drv.execute_script(STATE_JS)
    assert st["panels"] and st["ctx"] == "", st
    drv.execute_script("document.querySelectorAll('dialog[open]').forEach((d) => d.close())")
    if os.environ.get("MACE_GUI_TABLE_OUT"):
        Path(os.environ["MACE_GUI_TABLE_OUT"], "panels-closed.json").write_text(json.dumps(st))


def test_the_cells_field_keeps_its_keys_and_esc_closes_its_panel(app):
    """Display Range N x M x L: digits, f and Home typed in its field turn no view; Esc there closes that panel only."""
    drv = app[0]
    target, _, still = open_view(drv, "SLAB")
    real_click(drv, target)
    drv.execute_script("window.__mace.run('view.rangeCells')")
    H.wait(drv, "return !!document.querySelector('#cells-panel[open] input')", 10)
    field = drv.execute_script("return document.querySelector('#cells-panel[open] input')")
    field.click()
    before = drv.execute_script(CAMS_JS, [target, *still])
    for k in ("1", "f", Keys.HOME):
        ActionChains(drv).send_keys(k).perform()
    drv.execute_async_script("const d = arguments[0]; requestAnimationFrame(() => requestAnimationFrame(() => setTimeout(d, 300)));")
    assert drv.execute_script(CAMS_JS, [target, *still]) == before
    ActionChains(drv).send_keys(Keys.ESCAPE).perform()
    H.wait(drv, "return !document.querySelector('#cells-panel[open]')", 10)
    assert drv.execute_script("return !!document.querySelector('dialog.builder-dialog[open]')")


# where a panel is (window px) and whether it lies on the preview's dialog or its pane, or leaves the window
WHERE_JS = r"""
const d = document.getElementById(arguments[0]), bd = [...document.querySelectorAll('dialog.builder-dialog[open]')].find((e) => e.getClientRects().length);
if (!d || !d.open) return null;
const box = (e) => { const r = e.getBoundingClientRect(); return [r.left, r.top, r.right, r.bottom]; };
const hit = (a, b) => a[0] < b[2] && b[0] < a[2] && a[1] < b[3] && b[1] < a[3];
const keep = bd ? [bd, ...document.querySelectorAll('.preview-pane')].filter((e) => e.getClientRects().length).map(box) : [];
const b = box(d);
return {x: Math.round(b[0]), y: Math.round(b[1]), covers: keep.some((k) => hit(b, k)), placedAgain: d.__besideN || 0,
  inside: b[0] >= -0.5 && b[1] >= -0.5 && b[2] <= innerWidth + 0.5 && b[3] <= innerHeight + 0.5};
"""


BOX_JS = r"""const d = document.getElementById(arguments[0]); if (!d || !d.open) return null; const r = d.getBoundingClientRect();
return {l: r.left, t: r.top, r: r.right, b: r.bottom, iw: innerWidth, ih: innerHeight};"""


def _uvw(drv, target):
    real_click(drv, target)
    drv.execute_script("window.__mace.run('view.alongUVW')")
    H.wait(drv, "return !!document.querySelector('#along-uvw[open]')", 10)
    _placed(drv)
    return drv.execute_script(WHERE_JS, "along-uvw")


def _close_uvw(drv):
    drv.execute_script("const d = document.getElementById('along-uvw'); if (d && d.open) d.querySelector('[data-close]').click();")
    H.wait(drv, "return !document.querySelector('#along-uvw[open]')", 10)


@pytest.mark.parametrize("w,h", SIZES)
def test_a_panel_never_dragged_is_placed_beside_the_dialog_at_every_opening(app, w, h):
    """A panel the user never dragged opens beside the preview's dialog each time: also after the window was resized
    while it was open (the panel kept inside the window then) and after it grew once it was open (its stylesheet or
    its content arriving late): neither makes its place a dragged one."""
    drv = app[0]
    other = (1920, 1200) if (w, h) == (1280, 800) else (1280, 800)
    size(drv, w, h)
    try:
        target, _, _ = open_view(drv, "RED")
        first = _uvw(drv, target)
        assert first and first["inside"] and not first["covers"], (first, drv.execute_script(DLGS_JS))
        # placed again as it changed size after opening: it settles (at most 2 placements after the first)
        assert first["placedAgain"] <= 2, first
        # the window resized with the panel open, and back
        size(drv, *other)
        size(drv, w, h)
        _close_uvw(drv)
        again = _uvw(drv, target)
        assert again and again["inside"] and not again["covers"], ("after a resize", again)
        # the panel grows after it opened, past the window's bottom (kept inside by the page), then opens again
        drv.execute_script("const p = document.createElement('div'); p.style.height = (innerHeight + 200) + 'px';"
                           " document.querySelector('#along-uvw .dlg-body').appendChild(p);")
        drv.execute_async_script("const d = arguments[0]; requestAnimationFrame(() => requestAnimationFrame(() => setTimeout(d, 200)));")
        _close_uvw(drv)
        third = _uvw(drv, target)
        assert third and third["inside"] and not third["covers"], ("after it grew", third)
        assert (third["x"], third["y"]) == (again["x"], again["y"]) == (first["x"], first["y"]), (first, again, third)
        _close_uvw(drv)
        # closed: nothing places it any more (the placement is let go with the opening, by the dialog's close event,
        # which the page fires in a task after close())
        H.wait(drv, "return document.getElementById('along-uvw').__beside === null", 5)
    finally:
        size(drv, 1280, 800)


def test_a_dragged_panel_keeps_its_place_across_openings(app):
    """A panel dragged by its head keeps that place when it opens again, also once the window grew smaller and the
    page moved it back inside: then it keeps the place it was moved to."""
    drv = app[0]
    size(drv, 1920, 1200)
    try:
        target, _, _ = open_view(drv, "RED")
        _uvw(drv, target)
        head = drv.find_element(By.CSS_SELECTOR, "#along-uvw .dlg-head h2")
        r = drv.execute_script("const r = arguments[0].getBoundingClientRect(); return [r.left, r.top];", head)
        a = ActionChains(drv)
        a.w3c_actions.pointer_action.move_to_location(int(r[0]) + 5, int(r[1]) + 5)
        a.w3c_actions.pointer_action.pointer_down()
        a.w3c_actions.pointer_action.move_to_location(1700, 1000)
        a.w3c_actions.pointer_action.pointer_up()
        a.perform()
        # Firefox's driver may return before the drag's last moves reach the page: read once the place is still
        drv.execute_script("window.__stillV = null;")
        H.wait(drv, "const s = JSON.stringify((function () { " + WHERE_JS + " })(arguments[0])), t = performance.now();"
               " if (window.__stillV !== s) { window.__stillV = s; window.__stillT = t; return false; } return t - window.__stillT >= 300;",
               10, "along-uvw")
        dragged = drv.execute_script(WHERE_JS, "along-uvw")
        _close_uvw(drv)
        back = _uvw(drv, target)
        assert (back["x"], back["y"]) == (dragged["x"], dragged["y"]), (dragged, back)
        # the window smaller: the dragged panel is moved back as a panel is kept while it is dragged (whole across,
        # its head inside: its top at most 40 px above the window's bottom), and opens there again
        size(drv, 1280, 800)
        nudged = drv.execute_script(WHERE_JS, "along-uvw")
        box = drv.execute_script(BOX_JS, "along-uvw")
        assert box["l"] >= -0.5 and box["r"] <= box["iw"] + 0.5 and -0.5 <= box["t"] <= box["ih"] - 40 + 0.5, (nudged, box)
        _close_uvw(drv)
        again = _uvw(drv, target)
        assert (again["x"], again["y"]) == (nudged["x"], nudged["y"]), (nudged, again)
        _close_uvw(drv)
    finally:
        size(drv, 1280, 800)


# the Builder dialogs open in the page: id, shown (with boxes) or hidden with a document that is not shown
DLGS_JS = "return [...document.querySelectorAll('dialog.builder-dialog[open]')].map((d) => [d.id, d.getClientRects().length > 0])"


def _steps(drv, steps):
    for kind, arg in steps:
        if kind == "run":
            H.wait(drv, "try { window.__mace.menuReason(arguments[0]); return true; } catch (e) { return false; }", 30, arg)
        r = drv.execute_async_script(STEP_JS, kind, arg)
        assert r and r.get("ok"), (kind, arg, r)
        if kind == "open":
            H.wait(drv, "return document.readyState === 'complete'", 30)


def test_a_panel_opens_while_another_documents_dialog_is_open_and_hidden(app):
    """A Builder dialog of another document stays open, hidden while that document is not shown: a View command's
    panel opened in the shown document opens (placed as without a preview's dialog), never by the hidden dialog."""
    drv = app[0]
    # a new page: no panel dragged before in this page (a dragged panel keeps its place while the page is open)
    drv.refresh()
    H.ready(drv)
    drv.execute_script("window.__mace.settings.set('theme', 'light'); window.__mace.settings.set('reduceMotion', 'on')")
    try:
        open_view(drv, "S3")
        _steps(drv, [("run", "build.slab")])
        H.wait(drv, "return !!document.querySelector('dialog.builder-dialog[data-builder=slab][open]')", 30)
        _steps(drv, [("open", "s/hBN.cif")])
        H.wait(drv, f"return !!(function () {{ {FIND_JS} }})(arguments[0])", 90, "viewer-main")
        dlgs = drv.execute_script(DLGS_JS)
        # the case is about a hidden one: it is open and has no box
        assert dlgs and not any(x[1] for x in dlgs), dlgs
        drv.execute_script("window.__mace.run('view.alongUVW')")
        H.wait(drv, "return !!document.querySelector('#along-uvw[open]')", 10)
        at = drv.execute_script(WHERE_JS, "along-uvw")
        assert at and at["inside"] and not at["covers"], (at, dlgs)
        # placed as with no preview's dialog on the screen: at its own place, nothing placing it beside a dialog
        assert drv.execute_script("const d = document.getElementById('along-uvw'); return [d.style.left, typeof d.__beside]") == ["", "object"]
        # opened whole: its first field has the focus, and nothing failed on the way
        assert drv.execute_script("return !!document.activeElement && !!document.activeElement.closest('#along-uvw')")
        assert H.errors(drv) == []
        _close_uvw(drv)
    finally:
        drv.execute_script("document.querySelectorAll('dialog[open]').forEach((d) => d.close())")


def test_a_panel_never_dragged_opens_at_its_own_place_once_the_preview_is_gone(app):
    """Placed beside a preview's dialog, then opened again in a document without one: a panel the user never dragged
    opens at its own place (the window's right edge, below the toolbars), never where the last opening put it."""
    drv = app[0]
    drv.refresh()
    H.ready(drv)
    drv.execute_script("window.__mace.settings.set('theme', 'light'); window.__mace.settings.set('reduceMotion', 'on')")
    try:
        open_view(drv, "S3")
        _uvw(drv, "viewer-main")
        own = drv.execute_script("const r = document.getElementById('along-uvw').getBoundingClientRect(); return [r.right, r.top];")
        _close_uvw(drv)
        target, _, _ = open_view(drv, "RED")
        beside = _uvw(drv, target)
        assert beside and not beside["covers"], beside
        _close_uvw(drv)
        open_view(drv, "S3")
        _uvw(drv, "viewer-main")
        again = drv.execute_script("const d = document.getElementById('along-uvw'), r = d.getBoundingClientRect(); return [r.right, r.top, d.style.left];")
        assert again[:2] == own and again[2] == "", (own, again, beside)
        _close_uvw(drv)
    finally:
        drv.execute_script("document.querySelectorAll('dialog[open]').forEach((d) => d.close())")
