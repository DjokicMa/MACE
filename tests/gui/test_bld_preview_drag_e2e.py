"""A Builder preview without WebGL (js/lazy/builder_preview.js, css/builder_preview.css), in Firefox and Chromium.

The preview's SVG drawing lies over the pane's 3D view: it only draws (no control on it), so the pointer passes
through it to the 3D view, which a drag turns. Without WebGL the SVG is the picture and the 3D view is hidden: a press
and a drag on it leave the picture, the dialog and the documents as they were. WebGL is turned off by each browser's
own setting (the page's one WebGL probe then finds none), as for a user whose browser has no WebGL."""
import pytest

import guiharness as H
from test_bld_preview_e2e import served, run, opened, fresh, bp, n_docs, _chromium_or_skip  # noqa: F401

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
from selenium.webdriver.common.action_chains import ActionChains  # noqa: E402

KID = "nano.tube"
VIEW_JS = ("const v = document.querySelector('#builder-nano\\\\.tube .bp-view'), r = v.getBoundingClientRect();"
           " return {x: Math.round(r.left + r.width / 2), y: Math.round(r.top + r.height / 2)};")


@pytest.fixture(params=["firefox", "chromium"])
def no_webgl(request, served):
    if request.param == "firefox":
        drv = H.firefox(1280, 800, prefs={"webgl.disabled": True})
    else:
        _chromium_or_skip()
        drv = H.chromium(1280, 800, args=("--disable-webgl", "--disable-3d-apis"))
    try:
        H.load(drv, served["base"])
        H.wait(drv, "return window.__mace.commands.some((c) => c.id === 'build.nano.tube')", 60)
        yield drv
    finally:
        drv.quit()


def test_without_webgl_a_drag_on_the_drawing_leaves_it_as_it_was(no_webgl):
    drv = no_webgl
    assert drv.execute_script("return window.MACE.webgl ? window.MACE.webgl.ok : null") is not True
    run(drv, "build.nano.tube")
    opened(drv, KID)
    fresh(drv, KID)
    assert bp(drv, KID, "b.el.dataset.drawn") == "svg"
    picture = bp(drv, KID, "b.el.querySelector('.bp-svg').innerHTML")
    assert picture.count("<circle") == 24
    assert bp(drv, KID, "b.el.querySelector('.bp-gl').hidden") is True
    docs = n_docs(drv)
    pt = drv.execute_script(VIEW_JS)
    a = ActionChains(drv)
    a.w3c_actions.pointer_action.move_to_location(pt["x"], pt["y"])
    a.w3c_actions.pointer_action.pointer_down()
    for k in range(1, 7):
        a.w3c_actions.pointer_action.move_to_location(pt["x"] + 12 * k, pt["y"] + 4 * k)
    a.w3c_actions.pointer_action.pointer_up()
    a.perform()
    a = ActionChains(drv)
    a.w3c_actions.pointer_action.move_to_location(pt["x"], pt["y"])
    a.w3c_actions.pointer_action.click()
    a.perform()
    drv.execute_async_script("const d = arguments[0]; requestAnimationFrame(() => requestAnimationFrame(() => setTimeout(d, 300)));")
    assert bp(drv, KID, "d.open && b.el.dataset.drawn") == "svg"
    assert bp(drv, KID, "b.el.querySelector('.bp-svg').innerHTML") == picture
    assert n_docs(drv) == docs
    assert H.errors(drv) == []
