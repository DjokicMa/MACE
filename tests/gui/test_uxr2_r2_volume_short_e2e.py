"""UXR2-r2, U-158 (UXR-G3 G3-14; m2's row, by line grant on css/volume.css), in Firefox and Chromium, on the example
suite's diamond density with its slice map: on a page about 600 px high the slice map never covers the 3D view. The 3D
view keeps its 120 px, the map keeps the height it had (38 % of the document, at least 160 px: a smaller map box breaks
plotly's contour at UI scale 125 %, m2's hand-off), and the document scrolls to the rest. At 1280x800 the layout is the
one before."""
import pytest

import guiharness as H
import p4util as U
from test_uxr2_m2_volume_e2e import app, dens, settled  # noqa: F401  (the fixtures: the density open with its map)

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("plotly")

BOXES = """const r = (s) => { const e = document.querySelector(s); if (!e) return null; const b = e.getBoundingClientRect(); return [b.left, b.top, b.right, b.bottom]; };
  const vv = document.querySelector('#volume-host .vv');
  return {vv: r('#volume-host .vv'), head: r('#volume-host .vv-head'), main: r('#volume-host .vv-main'), slice: r('#volume-host .vv-slice'),
    map: r('#volume-host .vv-slice-plot'), canvas: r('#viewer-volume canvas'), view: r('#volume-host .vv-view'),
    scroll: [vv.scrollHeight, vv.clientHeight]}"""


def height(b):
    return b[3] - b[1]


def test_on_a_short_page_the_slice_map_never_covers_the_3d_view(dens):  # noqa: F811
    drv = dens[0]
    b = drv.execute_script(BOXES)
    want = max(0.38 * height(b["vv"]), 160)
    assert abs(height(b["slice"]) - want) <= 1.5, (b, want)
    assert abs(height(b["main"]) - (height(b["vv"]) - height(b["head"]) - height(b["slice"]))) <= 1.5, b
    assert b["scroll"][0] <= b["scroll"][1] + 1, b               # 1280x800: nothing to scroll
    try:
        H.set_viewport(drv, 1280, 600)
        H.wait(drv, "const v = document.querySelector('#volume-host .vv').getBoundingClientRect(); return v.height < 300", 10)
        settled(drv)
        b = drv.execute_script(BOXES)
        c, m = b["canvas"], b["map"]
        apart = c[3] <= m[1] + 0.5 or m[3] <= c[1] + 0.5 or c[2] <= m[0] + 0.5 or m[2] <= c[0] + 0.5
        assert apart, ("the map covers the 3D view", b)
        assert height(b["view"]) >= 119.5 and height(c) >= 119.5, b
        assert height(b["slice"]) >= 159.5, b
        # the rest is reached by scrolling the document: the map's foot comes into view
        drv.execute_script("const v = document.querySelector('#volume-host .vv'); v.scrollTop = v.scrollHeight")
        b2 = drv.execute_script(BOXES)
        assert b2["scroll"][0] > b2["scroll"][1] and b2["map"][3] <= b2["vv"][3] + 0.5, b2
        U.shot(drv, f"uxr2r2_short_page_{dens[1]}")
    finally:
        drv.execute_script("const v = document.querySelector('#volume-host .vv'); if (v) v.scrollTop = 0")
        H.set_viewport(drv, 1280, 800)
    U.no_errors(drv)
