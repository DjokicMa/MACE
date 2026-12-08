"""UXR2-r2, U-223 (b), (c), (d), (g) (UXR-G3b G3b-11), in Firefox and Chromium, with real pointer actions: the Orbit
readout shows one angle, the shorter way round, with its sign; after a finished measurement (four atoms) the chip says
how to start another; Lasso and Orbit have cursors of their own; Rotate › View with nothing selected names its pivot,
the view's center."""
import re

import pytest

import guiharness as H
import test_uxr2_q_guard_e2e as G
from test_uxr2_r2_cells_link_e2e import frames
from test_uxr2_r2_hover_e2e import chip, n_atoms, open_mgo, toasts

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")


@pytest.fixture(scope="module", params=G.BROWSERS)
def app(request, tmp_path_factory):
    a = G.start(tmp_path_factory.mktemp(f"uxr2r2_hints_{request.param}"), request.param, width=1400, height=900)
    try:
        yield a
    finally:
        G.stop(a)


def test_the_orbit_readout_shows_one_angle(app):
    from selenium.webdriver.common.action_chains import ActionChains
    drv = app.drv
    open_mgo(drv)
    drv.execute_script("window.__mace.run('tool.orbit')")
    cv = H.viewer_canvas(drv)
    ac = ActionChains(drv).move_to_element(cv).click_and_hold()
    for _ in range(14):
        ac.move_by_offset(30, 0).pause(0.03)
    ac.perform()
    try:
        H.wait(drv, "const c = document.querySelector('#viewer-main').closest('.viewer-wrap').querySelector('.vp-chip'); return c && /^Orbit/.test(c.textContent)", 10)
        text = chip(drv)
    finally:
        ActionChains(drv).release().perform()
    m = re.fullmatch(r"Orbit · turned ([+−]?)(\d+\.\d)°", text)
    assert m, text
    assert float(m.group(2)) <= 180.0, text


def test_a_finished_measurement_says_how_to_start_another(app):
    drv = app.drv
    open_mgo(drv)
    drv.execute_script("window.__mace.run('tool.measure')")
    # four atoms the pointer can reach (not behind another), each clicked once
    picks = []
    for i in range(8):
        p = H.atom_screen(drv, i)
        hit = drv.execute_script("return window.__mace.viewport.pickAt(arguments[0], arguments[1])", p["x"], p["y"])
        if hit and hit["i"] == i:
            picks.append(i)
    assert len(picks) >= 4, picks
    for i in picks[:4]:
        H.click_atom(drv, i)
        frames(drv)
    H.wait(drv, "return window.__mace.editor.E.measure.pending === 4", 10)
    assert chip(drv).startswith("Measure · Click an atom to start another measurement"), chip(drv)


def test_rotate_the_view_with_nothing_selected_names_its_pivot(app):
    drv = app.drv
    open_mgo(drv)
    drv.execute_script("window.__mace.editor.select([], 'replace'); window.__mace.run('tool.rotate')")
    H.wait(drv, "return !!document.querySelector('.gz-pivot')", 10)
    H.wait(drv, "return !!document.querySelector('.gz-target [aria-checked=true]')", 10)
    frames(drv)
    r = drv.execute_script("""const s = document.querySelector('.gz-pivot'); const t = document.querySelector('.gz-target [aria-checked=true]');
      return {target: t && t.dataset.t, shown: s.options[s.selectedIndex] ? s.options[s.selectedIndex].textContent : '', disabled: s.disabled,
              label: s.closest('label').textContent.replace(s.textContent, '').trim()};""")
    assert r["target"] == "view", r
    assert r["shown"] == "View center" and r["disabled"] is True, r
    drv.execute_script("window.__mace.run('tool.select')")


def test_lasso_and_orbit_have_their_own_cursors(app):
    drv = app.drv
    open_mgo(drv)
    cur = {}
    for tool in ("select", "lasso", "orbit", "pan", "move"):
        drv.execute_script("window.__mace.run('tool.' + arguments[0])", tool)
        frames(drv)
        cur[tool] = drv.execute_script("return getComputedStyle(document.getElementById('viewer-main')).cursor")
    drv.execute_script("window.__mace.run('tool.select')")
    assert cur["lasso"] not in ("default", "auto") and cur["orbit"] not in ("default", "auto"), cur
    assert len({cur["lasso"], cur["orbit"], cur["pan"], cur["move"]}) == 4, cur
