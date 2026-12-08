"""The menu bar's cut menus (U6-EH-7), in Firefox and Chromium. Below 1024 px of its own width the menu bar lets its
menus scroll sideways with no scroll bar, so a mouse user saw nothing of the menus that were cut. Now "⋯" (More menus)
shows after the menus whenever they are cut; it lists exactly the cut ones, and each opens scrolled into view. Cases:
an 800x600 window at the UI scale 150 %, and the two capture sizes 1280x800 and 1920x1080 with the shell drawn at 2
and 3 times (a browser zoomed in on the window: the shell's own zoom, ``--ui-scale``, set past the setting's 150 %).

Expected values: the menus are the page's own (``.menu-top``); the boxes are measured; the label is the button's."""
import pytest

import guiharness as H
import test_uxr2_n1_toolbar_e2e as T

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

# (width, height, how the shell is scaled: the UI scale setting, or the shell's zoom past it)
CASES = [(800, 600, ("setting", 150)), (1280, 800, ("zoom", 2)), (1920, 1080, ("zoom", 3))]
STATE = r"""
const ms = document.getElementById('menus'), s = ms.getBoundingClientRect(), more = document.querySelector('#menubar .mb-more');
const z = window.maceZoom ? window.maceZoom.of(ms) : 1;           // one of the strip's own px (Firefox's rounding)
const inside = (r, q) => r.left >= q.left - z && r.right <= q.right + z;
const win = {left: 0, right: innerWidth};
const tops = [...ms.querySelectorAll('.menu-top')];
const shown = !!more && !more.hidden && more.offsetParent !== null && more.getBoundingClientRect().width > 0;
return {over: ms.scrollWidth > ms.clientWidth + 0.5, compact: document.getElementById('menubar').classList.contains('mb-compact'),
  cut: tops.filter((t) => !inside(t.getBoundingClientRect(), s)).map((t) => t.textContent.trim()),
  more: shown ? {name: more.getAttribute('aria-label'), inside: inside(more.getBoundingClientRect(), win)} : null};"""
ITEMS = "const m = [...document.querySelectorAll('.menu')].pop(); return m ? [...m.querySelectorAll('.menu-item')].map((r) => r.textContent.trim()) : null"


@pytest.fixture(scope="module", params=T.G.BROWSERS)
def app(request, tmp_path_factory):
    a = T.start(tmp_path_factory.mktemp(f"fix6b_menubar_{request.param}"), request.param)
    try:
        yield a
    finally:
        T.stop(a)


def _frame(drv):
    """The shell laid out again (as after a resize or a zoom), then two frames for the overflow pass."""
    drv.execute_script("window.dispatchEvent(new Event('resize')); document.dispatchEvent(new CustomEvent('mace-toolbar'))")
    drv.execute_async_script("const d = arguments[0]; requestAnimationFrame(() => requestAnimationFrame(() => d(1)))")


def _scaled(drv, w, h, how):
    T.size(drv, w, h)
    kind, v = how
    if kind == "setting":
        T.scale(drv, v)
    else:
        T.scale(drv, 100)
        drv.execute_script("document.documentElement.style.setProperty('--ui-scale', String(arguments[0]))", v)
    _frame(drv)


def _reset(drv):
    # the shell keeps the setting's value in the same inline property: put the 100 % value back, then the setting
    drv.execute_script("document.documentElement.style.setProperty('--ui-scale', '1')")
    T.scale(drv, 100)
    T.size(drv, 1280, 800)
    _frame(drv)


@pytest.mark.parametrize("w,h,how", CASES, ids=[f"{w}x{h}-{k}{v}" for w, h, (k, v) in CASES])
def test_cut_menus_show_under_more_menus(app, w, h, how):
    from test_a11y_e2e import _axe
    drv = app.drv
    try:
        _scaled(drv, w, h, how)
        st = drv.execute_script(STATE)
        assert st["compact"] and st["over"] and st["cut"], st          # the case cuts menus
        assert st["more"] == {"name": "More menus", "inside": True}, st
        drv.find_element("css selector", "#menubar .mb-more").click()
        H.wait(drv, "return !!document.querySelector('.menu')", 10)
        assert drv.execute_script(ITEMS) == st["cut"], (drv.execute_script(ITEMS), st)
        found = _axe(drv, "more menus", include=[["#menubar"], [".menu"]])
        assert not found, found
        last = st["cut"][-1]
        row = drv.execute_script("return [...[...document.querySelectorAll('.menu')].pop().querySelectorAll('.menu-item')]"
                                 ".find((r) => r.textContent.trim() === arguments[0])", last)
        row.click()
        H.wait(drv, "const t = [...document.querySelectorAll('#menus .menu-top')].find((b) => b.textContent.trim() === arguments[0]);"
               " return t.getAttribute('aria-expanded') === 'true' && !!document.querySelector(`.menu[data-top=\"${t.dataset.menu}\"]`)", 10, last)
        # whole to within one of the strip's own px (Firefox rounds a zoomed strip's scroll width: measured 0.97
        # screen px at 2x with the strip scrolled to its end)
        whole = drv.execute_script("const m = document.getElementById('menus'), ms = m.getBoundingClientRect(), t = [...document.querySelectorAll('#menus .menu-top')]"
                                   ".find((b) => b.textContent.trim() === arguments[0]).getBoundingClientRect(), z = window.maceZoom ? window.maceZoom.of(m) : 1;"
                                   " return [t.left >= ms.left - z && t.right <= ms.right + z, t.left, t.right, ms.left, ms.right, z]", last)
        assert whole[0], (last, whole)
    finally:
        drv.execute_script(T.CLOSE)
        _reset(drv)


def test_no_more_menus_when_every_menu_fits(app):
    drv = app.drv
    try:
        for w, h in ((1280, 800), (1920, 1080)):
            _scaled(drv, w, h, ("setting", 100))
            st = drv.execute_script(STATE)
            assert not st["over"] and not st["cut"] and st["more"] is None, (w, h, st)
    finally:
        _reset(drv)
