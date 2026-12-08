"""UXR2-r2, U-159's second half (UXR-G3 G3-26, G3-29), in Firefox and Chromium: the cells picker's link toggle under
Inspector › Range (and wherever the picker is used) is a labeled text toggle "Same on All Axes", its tooltip and pressed
state kept, not a lone "=". The helpers below open the demo's MgO for the other UXR2-r2 Inspector files too."""
import pytest

import guiharness as H
import test_uxr2_q_guard_e2e as G

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")


@pytest.fixture(scope="module", params=G.BROWSERS)
def app(request, tmp_path_factory):
    a = G.start(tmp_path_factory.mktemp(f"uxr2r2_cells_{request.param}"), request.param, width=1400, height=900)
    try:
        yield a
    finally:
        G.stop(a)


def open_mgo(drv):
    drv.execute_script("document.querySelectorAll('dialog[open]').forEach((d) => d.close()); window.__mace.closeAll();"
                       "window.__mace.settings.set('reduceMotion', 'on')")
    kind = drv.execute_async_script("const done = arguments[1]; window.__mace.open(arguments[0]).then((d) => done(d && d.kind))",
                                    "structures/MgO.cif")
    assert kind == "structure", kind
    H.wait(drv, "return !!document.querySelector('#inspector .insp-section[data-key=range] .dp') && window.__mace.viewport.displayed() > 0", 30)
    drv.execute_script("const m = window.__mace.display, a = window.__mace.activeDoc(); m.reset(a, 'range'); m.reset(a, 'render'); m.reset(a, 'style');")
    frames(drv, 6)

def frames(drv, n=3):
    """Wait n animation frames of the page (a draw, a layout, a toast after an answer), not a fixed time."""
    drv.execute_async_script("const done = arguments[arguments.length - 1]; let k = arguments[0];"
                             "const f = () => (--k > 0 ? requestAnimationFrame(f) : done()); requestAnimationFrame(f);", n)


def expand(drv, key):
    drv.execute_script("const s = document.querySelector(`#inspector .insp-section[data-key=${arguments[0]}]`);"
                       "if (s.classList.contains('collapsed')) s.querySelector('.insp-head').click(); s.scrollIntoView({block: 'start'})", key)
    H.wait(drv, "return !document.querySelector(`#inspector .insp-section[data-key=${arguments[0]}]`).classList.contains('collapsed')", 5, key)
    frames(drv)


def test_the_cells_link_is_a_labeled_toggle(app):
    drv = app.drv
    open_mgo(drv)
    expand(drv, "range")
    b = drv.execute_script("""const b = document.querySelector('#inspector .cells-pick .cells-link');
      return {text: b.textContent.trim(), cls: b.className, aria: b.getAttribute('aria-label'), title: b.title, pressed: b.getAttribute('aria-pressed')};""")
    assert b["text"] == "Same on All Axes", b
    assert "tb-btn-text" in b["cls"].split() and "cells-link" in b["cls"].split(), b
    assert b["aria"] in (None, b["text"]), b
    assert b["title"] == "Same along every periodic direction" and b["pressed"] == "false", b
    # one line, inside the Inspector
    box = drv.execute_script("""const b = document.querySelector('#inspector .cells-pick .cells-link'), r = b.getBoundingClientRect(),
      i = document.getElementById('inspector').getBoundingClientRect(), lh = parseFloat(getComputedStyle(b).lineHeight) || 16;
      return {h: r.height, right: r.right, inspRight: i.right, sw: b.scrollWidth, cw: b.clientWidth, lh};""")
    assert box["right"] <= box["inspRight"] + 0.5 and box["sw"] <= box["cw"] + 1, box
    drv.find_element("css selector", "#inspector .cells-pick .cells-link").click()
    H.wait(drv, "return document.querySelector('#inspector .cells-pick .cells-link').getAttribute('aria-pressed') === 'true'", 5)
    drv.find_element("css selector", "#inspector .cells-pick .cells-link").click()
    H.wait(drv, "return document.querySelector('#inspector .cells-pick .cells-link').getAttribute('aria-pressed') === 'false'", 5)
