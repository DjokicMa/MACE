"""UXR2-r2, U-216 (UXR-G3 G3-26), in Firefox and Chromium: Inspector › Range reads what the scene drew ("27 atoms drawn
(8 in the cell)" for the demo's MgO with its boundary atoms), not an estimate made before drawing; the Cell and Symmetry
sections' button rows are grids from the left edge."""
import pytest

import guiharness as H
import test_uxr2_q_guard_e2e as G
from test_uxr2_r2_cells_link_e2e import expand, open_mgo

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")


@pytest.fixture(scope="module", params=G.BROWSERS)
def app(request, tmp_path_factory):
    a = G.start(tmp_path_factory.mktemp(f"uxr2r2_range_{request.param}"), request.param, width=1400, height=900)
    try:
        yield a
    finally:
        G.stop(a)


def test_range_reads_what_is_drawn(app):
    drv = app.drv
    open_mgo(drv)
    expand(drv, "range")
    H.wait(drv, "return /atoms drawn/.test(document.querySelector('.dp-est').textContent)", 10)
    r = drv.execute_script("return [document.querySelector('.dp-est').textContent, window.__mace.viewport.displayed()]")
    assert r == ["27 atoms drawn (8 in the cell)", 27], r
    # 2 × 2 × 2: the count follows the drawing
    drv.execute_script("window.__mace.display.setCells(window.__mace.activeDoc(), [2, 2, 2])")
    H.wait(drv, "return window.__mace.viewport.displayed() === 125", 20)
    H.wait(drv, "return document.querySelector('.dp-est').textContent === '125 atoms drawn (8 in the cell)'", 10)
    drv.execute_script("window.__mace.display.reset(window.__mace.activeDoc(), 'range')")


def test_the_cell_and_symmetry_buttons_line_up_from_the_left(app):
    drv = app.drv
    open_mgo(drv)
    expand(drv, "cell")
    expand(drv, "symmetry")
    rows = drv.execute_script("""return ['.ins-editcell', '.ins-reduce'].map((s) => { const row = document.querySelector('#inspector ' + s).closest('.ins-row');
      const cs = getComputedStyle(row), pad = parseFloat(cs.paddingLeft) || 0, left = row.getBoundingClientRect().left + pad;
      return {display: cs.display, left, buttons: [...row.querySelectorAll('button')].map((b) => { const q = b.getBoundingClientRect(); return [b.textContent, q.left, q.top]; })}; });""")
    for row in rows:
        assert row["display"] == "grid", row
        lines = {}
        for _, x, y in row["buttons"]:
            lines.setdefault(round(y), []).append(x)
        assert all(abs(min(xs) - row["left"]) <= 1 for xs in lines.values()), row
        # the columns line up from one line to the next
        cols = sorted(lines.values(), key=len, reverse=True)[0]
        assert all(any(abs(x - c) <= 1 for c in cols) for xs in lines.values() for x in xs), row
