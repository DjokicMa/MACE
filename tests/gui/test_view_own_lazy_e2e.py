"""The View commands' module for every view but a single structure view (js/lazy/view_own.js), in Firefox and
Chromium: a page with one structure view open never loads it and is the page built before it was split off; a
view's first open waits for it (no View command acts on the view before it has loaded: the View menu shows the
view's commands enabled only once it has), and the page loads it once.

``tests/data/ux/f12b_dom_structure.json`` holds the structure page's views, Inspector and View menu as the page
built them before the module was split off, per browser (``MACE_UX_DOM_WRITE=1`` writes it into
``MACE_GUI_TABLE_OUT``)."""
import json
import os
import re
from pathlib import Path

import pytest

import guiharness as H
from test_view_commands_every_view_e2e import app, open_view, palette_run  # noqa: F401

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
from selenium.webdriver.common.action_chains import ActionChains  # noqa: E402
from selenium.webdriver.common.by import By  # noqa: E402
from selenium.webdriver.common.keys import Keys  # noqa: E402

DOM = H.REPO_ROOT / "tests" / "data" / "ux" / "f12b_dom_structure.json"
WRITE = os.environ.get("MACE_UX_DOM_WRITE") == "1"
LOADED = """return performance.getEntriesByType('resource').map((r) => new URL(r.name).pathname)
  .filter((n) => n.endsWith('/js/lazy/view_own.js')).length"""
DOM_JS = """const out = (e) => { if (!e) return null; const c = e.cloneNode(true); c.querySelectorAll('canvas').forEach((x) => x.remove());
    return c.outerHTML; };
  return {views: out(document.getElementById('views')), inspector: out(document.getElementById('inspector'))}"""
MENU_JS = """const m = [...document.querySelectorAll('.menu')].filter((e) => e.offsetParent || getComputedStyle(e).position === 'fixed');
  return m.length ? m[m.length - 1].outerHTML : null"""
# View commands a structure view runs (each put back): none of them loads the module
RUNS = ["view.zoomIn3D", "view.zoomOut3D", "view.rotate15Left", "view.rotate15Right", "view.alongA", "view.alongCStar", "view.snapNearestAxis",
        "view.pivotCell", "view.reset", "view.projection", "view.projection", "view.labels.element", "view.labels.off", "view.cell", "view.cell",
        "view.bonds", "view.bonds", "view.rangeCycle", "view.rangeCycle", "view.rangeCycle", "view.style.spacefill", "view.style.ballstick",
        "view.boundary", "view.boundary", "view.polyhedra", "view.polyhedra", "view.axes", "view.axes", "view.contextMenu"]
MOVED = "const v = window.MACE.state.viewers[arguments[0]]; return v.getView().map((x) => +x.toFixed(3)).join(',') !== arguments[1]"
CAM = "const v = window.MACE.state.viewers[arguments[0]]; return v ? v.getView().map((x) => +x.toFixed(3)).join(',') : null"


def _root(html):
    """The run's own folder, as the welcome page names it (a temporary folder of each run)."""
    m = re.search(r'id="welcome-root"[^>]*>([^<]+)<', html or "")
    return m.group(1) if m else None


def _norm(html, root=None):
    """The page as the pin holds it: the static files' version in their paths, a file's age and the run's own folder
    left out."""
    html = re.sub(r"static/v-[0-9A-Za-z]+/", "static/v-X/", html or "")
    if root:
        html = html.replace(root, "ROOT")
    # a command button's enabled state as the toolbar's last refresh wrote it (before or after the welcome page was
    # built): "false" and no attribute are the same state
    html = html.replace(' aria-disabled="false"', "")
    return re.sub(r"\d+(?:\.\d+)? (?:s|min|h) ago", "N ago", html)


def _same(got, want, key):
    got, want = _norm(got), _norm(want)
    if got == want:
        return
    i = next((k for k in range(min(len(got), len(want))) if got[k] != want[k]), min(len(got), len(want)))
    raise AssertionError(f"{key} differs at {i}: {got[max(0, i - 150):i + 150]!r} != {want[max(0, i - 150):i + 150]!r}")


def _fresh(drv):
    """A new page: nothing loaded that another view loaded before."""
    drv.refresh()
    H.ready(drv)
    drv.execute_script("window.__mace.settings.set('theme', 'light'); window.__mace.settings.set('reduceMotion', 'on')")


def _settled(drv):
    drv.execute_async_script("const d = arguments[0]; window.__mace.lazyIdle().then(() => requestAnimationFrame(() => requestAnimationFrame(() => setTimeout(d, 300))))")


def _view_menu(drv):
    top = [b for b in drv.find_elements(By.CSS_SELECTOR, "#menus .menu-top, #menus > button, #menus [role=menuitem]")
           if b.text.strip().startswith("View")]
    ActionChains(drv).move_to_element(top[0]).click().perform()
    H.wait(drv, "return !!(function () { " + MENU_JS + " })()", 10)
    html = drv.execute_script(MENU_JS)
    ActionChains(drv).send_keys(Keys.ESCAPE).perform()
    H.wait(drv, "return !(function () { " + MENU_JS + " })()", 10)
    return html


def test_a_structure_page_never_loads_the_views_module(app):  # noqa: F811
    """One structure view open: the module is never asked for, while the View commands a structure view has run; the
    views, the Inspector and the View menu are the ones the page built before the module was split off."""
    drv, br = app
    _fresh(drv)
    open_view(drv, "S3")
    # the welcome page under the document is rebuilt when the profile arrives, which may be before or after the open
    # put the file in Recent: built again here, it shows the Recent list as it is (as when the last document closes)
    drv.execute_script("window.__mace.renderRecent()")
    _settled(drv)
    got = {**drv.execute_script(DOM_JS), "view_menu": _view_menu(drv)}
    root = _root(got["views"])
    got = {k: _norm(v, root) for k, v in got.items()}
    if WRITE:
        out = Path(os.environ["MACE_GUI_TABLE_OUT"]) / DOM.name
        old = json.loads(out.read_text(encoding="utf-8")) if out.is_file() else {}
        old[br] = got
        out.write_text(json.dumps(old, indent=1, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    else:
        want = json.loads(DOM.read_text(encoding="utf-8"))[br]
        wroot = _root(want["views"])
        for key in ("views", "inspector", "view_menu"):
            _same(got[key], _norm(want[key], wroot), key)
    for cid in RUNS:
        assert drv.execute_script("return window.__mace.menuReason(arguments[0])", cid) == "", cid
        drv.execute_script("window.__mace.run(arguments[0])", cid)
        if cid == "view.contextMenu":
            H.wait(drv, "return [...document.querySelectorAll('.menu, .ctx-menu')].some((e) => e.offsetParent || getComputedStyle(e).position === 'fixed')", 10)
            ActionChains(drv).send_keys(Keys.ESCAPE).perform()
    _settled(drv)
    assert drv.execute_script(LOADED) == 0
    assert drv.execute_script("return window.MACE.own === undefined")
    assert H.errors(drv) == []


def test_a_view_s_first_open_waits_for_the_views_module(app):  # noqa: F811
    """The Thermo player (its document, a log, draws no structure) opened while the module's load is held: its View
    commands stay grayed and its keys move nothing; once the module has loaded they are enabled and act on the
    player (from the command palette), and the page has asked for the module once."""
    drv, br = app
    _fresh(drv)
    drv.execute_script("window.__maceOwnHold = new Promise((r) => { window.__maceOwnGo = r; })")
    target, _, _ = open_view_held(drv)
    assert drv.execute_script(LOADED) == 0 and drv.execute_script("return window.MACE.own === undefined")
    el = drv.find_element(By.ID, target)
    ActionChains(drv).move_to_element(el).click().perform()
    before = drv.execute_script(CAM, target)
    for cid in ("view.zoomIn3D", "view.reset", "view.alongA", "view.cell"):
        assert drv.execute_script("return window.__mace.menuReason(arguments[0])", cid) != "", cid
    ActionChains(drv).send_keys("+").perform()
    drv.execute_async_script("const d = arguments[0]; requestAnimationFrame(() => requestAnimationFrame(() => setTimeout(d, 300)))")
    assert drv.execute_script(CAM, target) == before
    drv.execute_script("window.__maceOwnGo()")
    H.wait(drv, "return !!window.MACE.own", 30)
    assert drv.execute_script("return window.__mace.menuReason('view.zoomIn3D')") == ""
    palette_run(drv, "view.zoomIn3D")       # Zoom In is in no menu-bar menu: the palette, which holds the focus
    H.wait(drv, MOVED, 10, target, before)
    assert drv.execute_script(LOADED) == 1
    assert H.errors(drv) == []


def open_view_held(drv):
    """The Thermo player opened as the table opens it, without the wait for the module (its load is held)."""
    import test_view_commands_every_view_e2e as E
    old = E.STRUCTURE_ONLY
    E.STRUCTURE_ONLY = (*old, "THM")
    try:
        return open_view(drv, "THM")
    finally:
        E.STRUCTURE_ONLY = old
