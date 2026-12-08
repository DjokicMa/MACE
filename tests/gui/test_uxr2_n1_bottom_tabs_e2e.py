"""U-171 (UXR-G3 G3-27): the bottom panel's tab strip at 1280x800 with the Inspector open, in Firefox and Chromium
(run it under DejaVu Sans and under Noto Sans: the fonts the node and UXR-G3b used). The strip still scrolls, and a
"⋯" button (All tabs) beside its × lists every tab, the shown one checked; choosing a tab the strip had scrolled out
of view shows it and brings its button inside the strip's visible box. The menu passes axe.

Expected values: the tabs are the strip's own buttons (their text and whether they are hidden), read from the page."""
import pytest

import guiharness as H
import test_uxr2_n1_toolbar_e2e as T

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

MORE = "#bottom .bottom-more"
TABS = ("return [...document.querySelectorAll('#bottom-tabs .bottom-tab')].filter((t) => !t.hidden).map((t) => {"
        " const s = document.getElementById('bottom-tabs').getBoundingClientRect(), r = t.getBoundingClientRect();"
        " return [t.textContent.trim(), t.dataset.bottom, t.classList.contains('active'), r.left >= s.left - 1 && r.right <= s.right + 1]; })")


@pytest.fixture(scope="module", params=T.G.BROWSERS)
def app(request, tmp_path_factory):
    a = T.start(tmp_path_factory.mktemp(f"uxr2n1_tabs_{request.param}"), request.param)
    try:
        yield a
    finally:
        T.stop(a)


def test_every_tab_is_reachable_through_the_more_menu(app):
    from test_a11y_e2e import _axe
    drv = app.drv
    T.size(drv, 1280, 800)
    T.scale(drv, 100)
    assert drv.execute_script("return document.getElementById('inspector').getBoundingClientRect().width") > 200
    s = drv.execute_script("const s = document.getElementById('bottom-tabs'); return [s.scrollWidth, s.clientWidth]")
    assert s[0] > s[1], f"the strip fits at 1280x800 with the Inspector open: {s}"
    H.wait(drv, f"const b = document.querySelector('{MORE}'); return !!b && b.offsetParent !== null", 10)
    # beside the ×, outside the scroller, inside the panel
    where = drv.execute_script(f"const b = document.querySelector('{MORE}'), x = document.querySelector('#bottom > .panel-hide'),"
                               " s = document.getElementById('bottom-tabs'), p = document.getElementById('bottom');"
                               " const r = b.getBoundingClientRect(), q = x.getBoundingClientRect(), t = s.getBoundingClientRect(), o = p.getBoundingClientRect();"
                               " return {inStrip: s.contains(b), label: b.getAttribute('aria-label'), popup: b.getAttribute('aria-haspopup'),"
                               " left_of_x: r.right <= q.left + 1, right_of_strip: r.left >= t.right - 1, in_panel: r.top >= o.top - 1 && r.right <= o.right + 1}")
    assert where == {"inStrip": False, "label": "All tabs", "popup": "menu", "left_of_x": True, "right_of_strip": True,
                     "in_panel": True}, where
    tabs = drv.execute_script(TABS)
    hidden = [t for t in tabs if not t[3]]
    assert hidden, tabs
    entries = T.more_menu(drv, MORE, "All tabs")
    assert [e[0] for e in entries] == [t[0] for t in tabs], (entries, tabs)
    checked = drv.execute_script("return [...document.querySelectorAll('.menu[aria-label=\"All tabs\"] .menu-item')]"
                                 ".map((b) => [b.getAttribute('role'), b.getAttribute('aria-checked')])")
    assert [c[1] for c in checked] == [str(t[2]).lower() for t in tabs] and {c[0] for c in checked} == {"menuitemradio"}, checked
    found = _axe(drv, "All tabs", include=[['.menu[aria-label="All tabs"]']])
    assert not found, found
    # the last tab out of view, chosen from the menu: shown, and its button inside the strip's visible box
    name, key = hidden[-1][0], hidden[-1][1]
    drv.execute_script("[...document.querySelectorAll('.menu[aria-label=\"All tabs\"] .menu-item')]"
                       ".find((b) => b.textContent.trim() === arguments[0]).click()", name)
    H.wait(drv, f"return document.querySelector('.bottom-tab[data-bottom=\"{key}\"]').classList.contains('active')", 10)
    H.wait(drv, "const t = document.querySelector('.bottom-tab.active').getBoundingClientRect(),"
                " s = document.getElementById('bottom-tabs').getBoundingClientRect(); return t.left >= s.left - 1 && t.right <= s.right + 1", 10)
    assert not drv.execute_script("return document.querySelector('.menu[aria-label=\"All tabs\"]')")
    drv.execute_script("document.querySelector('.bottom-tab[data-bottom=\"atoms\"]').click()")
    assert not H.errors(drv), H.errors(drv)


def test_no_more_button_while_the_strip_fits(app):
    drv = app.drv
    try:
        T.size(drv, 1920, 1080)
        H.wait(drv, "const s = document.getElementById('bottom-tabs'); return s.scrollWidth <= s.clientWidth", 10)
        H.wait(drv, f"const b = document.querySelector('{MORE}'); return !b || b.offsetParent === null", 10)
    finally:
        T.size(drv, 1280, 800)
