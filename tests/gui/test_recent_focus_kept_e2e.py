"""The keyboard focus stays in the Explorer's Recent list when the list is drawn again.

Recent is one Tab stop (U-198); a reload of the profile, a pin and the Recent toggle draw it again. The row that held
the focus keeps it (the same file), the toggle keeps it across a fold and an unfold, and a row taken out of Recent
hands the focus to the row that takes its place; the next Tab then leaves Recent. Before, the focus fell to the page's
body and the next Tab landed on the toggle (both browsers). The real `mace gui` on a copy of examples/gui, in Firefox
and, when a chromedriver is found, in Chromium."""
import os
import shutil

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
from selenium.webdriver.common.action_chains import ActionChains  # noqa: E402
from selenium.webdriver.common.keys import Keys  # noqa: E402

OPENED = ("structures/MgO.cif", "structures/diamond.cif", "structures/hBN.cif")
WHERE = """const e = document.activeElement; if (!e || e === document.body) return 'body';
  if (e.id === 'recent-toggle') return 'toggle'; if (e.dataset && e.dataset.recent) return 'row:' + e.dataset.recent;
  return e.closest('#recent-files') ? 'recent:' + e.tagName : 'out'"""
ROWS = "return [...document.querySelectorAll('#recent-rows .recent-row')].map((r) => r.dataset.recent)"
FOCUS_ROW = "const r = document.querySelector(`#recent-rows .recent-row[data-recent=\"${arguments[0]}\"]`); r.focus(); return !!r"
REDRAWS = {
    "a profile reload": "return Promise.resolve(window.__mace.profile.reload()).then(() => 1)",
    "another row pinned": "window.__mace.run('file.recent.pin', {path: window.__recentPaths[2]}); return Promise.resolve(1)",
}


def _chromium_or_skip():
    driver = os.environ.get("MACE_GUI_CHROMEDRIVER") or shutil.which("chromedriver")
    binary = os.environ.get("MACE_GUI_CHROME") or next((shutil.which(n) for n in H.CHROME_NAMES if shutil.which(n)),
                                                      None)
    if not (driver and binary):
        pytest.skip("[needs Chromium] no chromedriver or no Chromium-family browser found "
                    "(set MACE_GUI_CHROMEDRIVER and MACE_GUI_CHROME)")
    return H.chromium()


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("recent_focus")
    root = H.examples_copy(tmp)
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_TEST_HOOKS="1")
    yield base
    proc.terminate()
    proc.wait(timeout=15)


@pytest.fixture(scope="module", params=["firefox", "chromium"])
def browser(request, served):
    drv = H.firefox() if request.param == "firefox" else _chromium_or_skip()
    try:
        H.load(drv, served)
        yield drv
    finally:
        drv.quit()


@pytest.fixture
def page(browser):
    drv = browser
    U.reset(drv)
    for p in OPENED:
        U.open_doc(drv, p, wait_atoms=False)
    drv.execute_script("const p = window.__mace.profile; p.setUi('explorer', {...(p.ui('explorer', {}) || {}), recentOpen: true})")
    H.wait(drv, "return document.querySelectorAll('#recent-rows .recent-row').length >= 3", 20)
    # the opened files are in the stored profile, so a reload reads the same list back
    drv.execute_async_script("const d = arguments[0]; window.__mace.profile.flush().then(() => d(1))")
    yield drv
    U.no_errors(drv)


def _where(drv):
    return drv.execute_script(WHERE)


def _settled(drv, want, timeout=5):
    """The focus once the redraw is done (`want`, or what holds it when it does not come)."""
    try:
        H.wait(drv, "return (() => {" + WHERE + "})() === arguments[0]", timeout, want)
    except AssertionError:
        pass
    return _where(drv)


def _mark(drv):
    drv.execute_script("window.__recentWas = document.getElementById('recent-rows')")


def _redrawn(drv):
    """Recent was drawn again since _mark (its rows are a new element)."""
    H.wait(drv, "return document.getElementById('recent-rows') !== window.__recentWas", 10)


def _tab(drv):
    ActionChains(drv).send_keys(Keys.TAB).perform()
    return _where(drv)


@pytest.mark.parametrize("how", sorted(REDRAWS))
def test_the_focused_row_keeps_the_focus_across_a_redraw(page, how):
    drv = page
    paths = drv.execute_script(ROWS)
    drv.execute_script("window.__recentPaths = arguments[0]", paths)
    assert drv.execute_script(FOCUS_ROW, paths[1])
    assert _where(drv) == f"row:{paths[1]}"
    _mark(drv)
    drv.execute_async_script("const done = arguments[arguments.length - 1]; (new Function(arguments[0]))().then(done, (e) => done(String(e)))",
                             REDRAWS[how])
    _redrawn(drv)
    assert _settled(drv, f"row:{paths[1]}") == f"row:{paths[1]}"
    after = _tab(drv)
    assert after == "out", after                                        # the next Tab leaves Recent


def test_the_toggle_keeps_the_focus_across_a_fold_and_an_unfold(page):
    drv = page
    drv.execute_script("document.getElementById('recent-toggle').focus()")
    _mark(drv)
    ActionChains(drv).send_keys(Keys.ENTER).perform()
    H.wait(drv, "const r = document.getElementById('recent-rows'); return r && r.hidden", 5)
    _redrawn(drv)
    assert _settled(drv, "toggle") == "toggle"
    _mark(drv)
    ActionChains(drv).send_keys(Keys.ENTER).perform()
    H.wait(drv, "const r = document.getElementById('recent-rows'); return r && !r.hidden", 5)
    _redrawn(drv)
    assert _settled(drv, "toggle") == "toggle"


def test_a_row_taken_out_hands_the_focus_to_the_next(page):
    drv = page
    paths = drv.execute_script(ROWS)
    assert drv.execute_script(FOCUS_ROW, paths[1])
    _mark(drv)
    drv.execute_script("window.__mace.run('file.recent.remove', {path: arguments[0]})", paths[1])
    _redrawn(drv)
    H.wait(drv, f"return !({ROWS.replace('return ', '')}).includes(arguments[0])", 5, paths[1])
    assert _settled(drv, f"row:{paths[2]}") == f"row:{paths[2]}"
