"""F456-179: the harness's wait between two documents.

Right after a navigation (a reload, a sign-in, the app reloading itself) a script can run while the new document has
no root element yet: `document.documentElement.dataset` then throws "Cannot read properties of null (reading
'dataset')" (Chromium; Firefox: "document.documentElement is null"), and guiharness.wait let that script error end
the test (INT-FIX-P3's class 9; f2's probe `agents/fix-p456f2-c9dd/probe_root.py` shows it on a real reload in
Chromium CfT 140, 3 of 3). Here the page's root element is taken out and put back 0.5 s later, which is the state a
new document is in before the parser makes <html>. The wait must take that as "not yet"; a script error on a
settled page still ends the wait at once, and a root that never comes back fails at the deadline with the text."""
import time

import pytest

import guiharness as H

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
from selenium.common.exceptions import JavascriptException  # noqa: E402

OLD_READY = "return document.documentElement.dataset.appReady === '1'"     # the harness's own load wait before


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("harness_wait")
    root = H.examples_copy(tmp)
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_NO_WARMUP="1")
    yield base
    proc.terminate()
    proc.wait(timeout=30)


@pytest.fixture(scope="module", params=["firefox", "chromium"])
def drv(request, served):
    try:
        d = H.browser(request.param)
    except Exception as e:                       # noqa: BLE001
        if request.param == "chromium":
            pytest.skip(f"no Chromium: {e}")
        raise
    try:
        H.load(d, served)
        yield d
    finally:
        d.quit()


@pytest.fixture(autouse=True)
def _root_back(drv):
    """Each case ends with the root element in place (a red case may leave it out)."""
    yield
    drv.execute_script("if (!document.documentElement && window.__root) document.appendChild(window.__root)")
    H.wait(drv, "const r = document.documentElement; return !!r && r.dataset.appReady === '1'", 10)


def _take_root(drv, back_ms):
    """Remove the root element; put it back after back_ms (never, for None)."""
    drv.execute_script("const r = document.documentElement; window.__root = r; r.remove();"
                       "if (arguments[0] !== null) setTimeout(() => document.appendChild(window.__root), arguments[0])",
                       back_ms)


def test_the_ready_wait_takes_a_missing_root_as_not_yet(drv):
    _take_root(drv, 500)
    t0 = time.time()
    assert H.wait(drv, OLD_READY, 10) is True
    assert 0.3 < time.time() - t0 < 10
    _take_root(drv, 500)
    assert H.ready(drv, 10) is True


@pytest.mark.parametrize("back_ms", [5, 10, 20])
def test_a_root_back_before_the_error_is_looked_at_is_still_not_yet(drv, back_ms):
    """The page's state is read when the script fails, not in a second call: with the root back a few ms later,
    that second call saw a settled page and the wait raised the error (the Chromium list at 7b869328e: the 500 ms
    case under load on dev-amd20; 5-20 ms: 15-20 of 20 on both browsers on an idle node)."""
    for _ in range(10):
        _take_root(drv, back_ms)
        assert H.wait(drv, OLD_READY, 10) is True
        H.wait(drv, "const r = document.documentElement; return !!r && r.dataset.appReady === '1'", 10)


def test_a_script_error_on_a_settled_page_still_ends_the_wait_at_once(drv):
    t0 = time.time()
    with pytest.raises(JavascriptException):
        H.wait(drv, "return noSuchName.length > 0", 10)
    assert time.time() - t0 < 5


def test_a_root_that_never_comes_back_fails_at_the_deadline_with_the_script_error(drv):
    _take_root(drv, None)
    t0 = time.time()
    with pytest.raises(AssertionError) as caught:
        H.wait(drv, OLD_READY, 2)
    assert time.time() - t0 >= 2
    assert "between documents" in str(caught.value) and "null" in str(caught.value), caught.value
