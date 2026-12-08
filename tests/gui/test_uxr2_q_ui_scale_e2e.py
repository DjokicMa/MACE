"""U-210 (UXR-G3b G3b-05): the UI scale has one range, 80 to 150 %, in Settings › Appearance and in View › Zoom UI,
in Firefox and Chromium: after Zoom UI In up to 150 % Settings shows 150 % selected, and 80 % chosen in Settings
applies. (Only the selected choice and the applied scale: how a dialog looks at 150 % is not this file's case.)"""
import pytest

import guiharness as H
import test_uxr2_q_guard_e2e as G

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

CHECKED = "const b = document.querySelector('#settings [data-key=\"uiScale\"][aria-checked=\"true\"]'); return b && b.dataset.val"


@pytest.fixture(scope="module", params=G.BROWSERS)
def app(request, tmp_path_factory):
    a = G.start(tmp_path_factory.mktemp(f"uxr2q_scale_{request.param}"), request.param)
    try:
        yield a
    finally:
        G.stop(a)


def test_zoom_ui_and_settings_share_one_range(app):
    drv = app.drv
    try:
        drv.execute_script("window.__mace.settings.reset('uiScale')")
        for _ in range(8):
            drv.execute_script("window.__mace.run('view.zoomIn')")
        assert drv.execute_script("return window.__mace.settings.get('uiScale')") == 150
        G.open_settings(drv, "appearance")
        choices = drv.execute_script("return [...document.querySelectorAll('#settings [data-key=\"uiScale\"]')].map((b) => Number(b.dataset.val))")
        assert choices == [80, 90, 100, 110, 120, 130, 140, 150], choices
        assert drv.execute_script(CHECKED) == "150"
        drv.execute_script("document.querySelector('#settings [data-key=\"uiScale\"][data-val=\"80\"]').click()")
        H.wait(drv, "return window.__mace.settings.get('uiScale') === 80", 10)
        H.wait(drv, "return getComputedStyle(document.documentElement).getPropertyValue('--ui-scale').trim() === '0.8'", 10)
        assert drv.execute_script(CHECKED) == "80"
        # Zoom UI Out stops at the same lower end
        drv.execute_script("window.__mace.run('view.zoomOut')")
        assert drv.execute_script("return window.__mace.settings.get('uiScale')") == 80
    finally:
        drv.execute_script("document.querySelectorAll('dialog[open]').forEach((d) => d.close()); window.__mace.settings.reset('uiScale')")
    assert not H.errors(drv), H.errors(drv)
