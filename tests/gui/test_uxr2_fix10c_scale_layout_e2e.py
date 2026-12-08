"""UXR2-FIX10c: the narrow layout (the Inspector a drawer over the viewport) follows the UI scale just set, in the
browser MACE_GUI_BROWSER names (Firefox, then Chromium).

The scale is changed several times in a row with no window resize in between: by Settings > Appearance > UI scale,
by Window > Zoom UI > In, Out and Reset, and by their shortcuts. After each change, within one second, the layout is
the one the shell's own width asks for: the drawer below 1100 px of its own (1280 px of window at 120 % is 1067),
docked from 1100 px up (1375 px of window at 125 %, 1650 px at 150 %), and at 100 % the Inspector is docked again.
The cases run with Reduce motion on (Settings > Appearance), and the setting's case also with it at System: with no
transition running, nothing in the page brings Firefox's style up to date before the layout is decided.
"""
import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
from selenium.webdriver.common.keys import Keys  # noqa: E402

NARROW = 1100
STATE = """const sh = document.getElementById('shell'), i = document.querySelector('.inspector');
return {scale: window.__mace.settings.get('uiScale'), narrow: sh.classList.contains('layout-narrow'),
        hidden: sh.classList.contains('no-inspector'), position: getComputedStyle(i).position,
        own: Math.round(innerWidth * 100 / window.__mace.settings.get('uiScale'))};"""
RIGHT = ("const m = (() => {" + STATE + "})();"
         "return m.scale === arguments[0] && m.narrow === arguments[1]"
         " && (arguments[1] ? m.hidden : !m.hidden && m.position === 'static') && m;")


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    a = U.start_app(tmp_path_factory.mktemp("fix10c_scale"), MACE_GUI_MAX_WORKERS="2")
    try:
        yield a
    finally:
        U.stop_app(a)


def start(drv, width, motion="on"):
    """A window of `width` x 800 at 100 % with MgO open and the Inspector docked; Reduce motion `motion`."""
    U.reset(drv, width, 800)
    drv.execute_script("window.__mace.settings.set('reduceMotion', arguments[0])", motion)
    H.wait(drv, "return window.__mace.settings.get('uiScale') === 100", 10)
    if drv.execute_script("return document.getElementById('shell').classList.contains('no-inspector')"):
        drv.execute_script("window.__mace.run('view.inspector')")
    U.open_doc(drv, "structures/MgO.cif")
    H.wait(drv, RIGHT, 10, 100, False)


def expect(drv, pct, width, how):
    want = width * 100 / pct < NARROW
    try:
        H.wait(drv, RIGHT, 1, pct, want)
    except AssertionError:   # H.wait: not right within the second
        m = drv.execute_script(STATE)
        pytest.fail(f"{how}: at {pct} % in a {width} px window ({m['own']} px of its own) the Inspector should be "
                    f"{'the drawer' if want else 'docked'} within 1 s; got {m}")


def by_setting(drv, pct):
    drv.find_element("css selector", f'#settings [data-key="uiScale"][data-val="{pct}"]').click()


def by_menu(drv, entry):
    drv.execute_script("document.body.focus()")
    [b for b in drv.find_elements("css selector", ".menu-top") if b.text == "Window"][0].click()
    H.wait(drv, "return [...document.querySelectorAll('.menu .menu-item[data-sub]')].some((x) => x.textContent.includes('Zoom UI'))", 5)
    [b for b in drv.find_elements("css selector", ".menu .menu-item[data-sub]") if "Zoom UI" in b.text][0].click()
    H.wait(drv, "return !!document.querySelector(`.menu .menu-item[data-cmd-id='${arguments[0]}']`)", 5, entry)
    drv.find_element("css selector", f".menu .menu-item[data-cmd-id='{entry}']").click()
    H.wait(drv, "return !document.querySelector('.menu')", 5)


KEYS = {"view.zoomIn": "=", "view.zoomOut": "-", "view.zoomReset": "0"}


def by_shortcut(drv, entry):
    drv.execute_script("document.body.focus()")
    U.keys(drv, Keys.CONTROL, KEYS[entry])


# Window > Zoom UI's entries in turn, and the scale each one sets (from 100 %)
ZOOM = [("view.zoomIn", 110), ("view.zoomIn", 120), ("view.zoomOut", 110), ("view.zoomIn", 120),
        ("view.zoomIn", 130), ("view.zoomIn", 140), ("view.zoomIn", 150), ("view.zoomReset", 100),
        ("view.zoomIn", 110), ("view.zoomIn", 120), ("view.zoomReset", 100)]


@pytest.mark.parametrize("motion", ["on", "system"])
def test_the_setting_sets_the_layout_at_once(app, motion):
    drv = app[0]
    start(drv, 1280, motion)
    try:
        drv.execute_script("window.__mace.run('file.settings')")
        H.wait(drv, "return !!document.querySelector('dialog#settings[open]')", 20)
        drv.execute_script("document.querySelector(\"#settings .set-nav-item[data-sec='appearance']\").click()")
        H.wait(drv, "return !!document.querySelector('#settings [data-key=\"uiScale\"]')", 10)
        for pct in [150, 100, 120, 100, 110, 120, 150, 100]:
            by_setting(drv, pct)
            expect(drv, pct, 1280, "Settings > UI scale")
    finally:
        drv.execute_script("document.querySelectorAll('dialog[open]').forEach((d) => d.close()); window.__mace.settings.set('uiScale', 100)")
    U.no_errors(drv)


@pytest.mark.parametrize("how", ["menu", "shortcut"])
def test_zoom_ui_sets_the_layout_at_once(app, how):
    drv = app[0]
    start(drv, 1280)
    try:
        for entry, pct in ZOOM:
            (by_menu if how == "menu" else by_shortcut)(drv, entry)
            expect(drv, pct, 1280, f"Window > Zoom UI > {entry} ({how})")
    finally:
        drv.execute_script("window.__mace.settings.set('uiScale', 100)")
    U.no_errors(drv)


@pytest.mark.parametrize("width,pct", [(1360, 125), (1400, 125), (1640, 150), (1660, 150)])
def test_the_edge_is_1100_px_of_the_shells_own(app, width, pct):
    drv = app[0]
    start(drv, width)
    try:
        drv.execute_script("window.__mace.settings.set('uiScale', arguments[0])", pct)
        expect(drv, pct, width, "the setting")
        drv.execute_script("window.__mace.settings.set('uiScale', 100)")
        expect(drv, 100, width, "the setting back")
    finally:
        drv.execute_script("window.__mace.settings.set('uiScale', 100)")
        U.reset(drv)
    U.no_errors(drv)
