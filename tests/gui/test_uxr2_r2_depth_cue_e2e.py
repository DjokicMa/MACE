"""UXR2-r2, depth cueing in one number format (CB-122), in Firefox and Chromium: Settings › Viewport prints the value as
a percentage ("40 %") as Inspector › Rendering does; the stored value stays 0 to 1."""
import pytest

import guiharness as H
import test_uxr2_q_guard_e2e as G
from test_uxr2_r2_cells_link_e2e import expand, open_mgo

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")


@pytest.fixture(scope="module", params=G.BROWSERS)
def app(request, tmp_path_factory):
    a = G.start(tmp_path_factory.mktemp(f"uxr2r2_depth_{request.param}"), request.param, width=1400, height=900)
    try:
        yield a
    finally:
        G.stop(a)


def test_depth_cueing_reads_as_a_percentage_in_settings_and_the_inspector(app):
    drv = app.drv
    open_mgo(drv)
    drv.execute_script("window.__mace.settings.set('depthCue', 0.4)")
    try:
        expand(drv, "render")
        H.wait(drv, "const o = document.querySelector('#dp-depthCue + output'); return o && o.textContent === '40 %'", 10)
        G.open_settings(drv, "viewport")
        drv.execute_script("const d = document.querySelector('#set-depthCue').closest('details'); if (d) d.open = true")
        assert drv.execute_script("return document.querySelector('#set-depthCue + output').textContent") == "40 %"
        # a move of the slider prints the same form; the stored value stays a fraction
        drv.execute_script("const e = document.getElementById('set-depthCue'); e.value = '0.65'; e.dispatchEvent(new Event('input', {bubbles: true}))")
        H.wait(drv, "return document.querySelector('#set-depthCue + output').textContent === '65 %'", 5)
        H.wait(drv, "return window.__mace.settings.get('depthCue') === 0.65", 5)
    finally:
        drv.execute_script("document.querySelectorAll('dialog[open]').forEach((d) => d.close()); window.__mace.settings.set('depthCue', 0.15)")
