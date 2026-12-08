"""guiharness.set_viewport says when a window did not reach the size a test
asked for, on a driver stub (no browser): a headless browser has no display
limit, so a short window fails the test; a real display too small for the
window skips it (fails under MACE_GUI_REQUIRE_BROWSER=1); a display large
enough that still gives a short window fails it."""
import pytest

import guiharness as H

CHROME_W, CHROME_H = 0, 80                    # the window's frame and toolbars, outer - inner


class StubDriver:
    """set_window_size clamps the outer window to `limit`; the page reports
    the inner size, the outer size, the screen and navigator.webdriver."""

    def __init__(self, limit, screen, caps=None, url="http://127.0.0.1:1/"):
        self.limit, self.screen, self.capabilities, self.current_url = limit, screen, caps or {}, url
        self.outer = (800, 600)
        self.sizes, self.scripts = [], []
        self.agent = "Mozilla/5.0 (X11; Linux x86_64; rv:140.0) Gecko/20100101 Firefox/140.0"

    def set_window_size(self, width, height):
        self.sizes.append((width, height))
        self.outer = (min(width, self.limit[0]), min(height, self.limit[1]))

    def execute_script(self, script, *args):
        self.scripts.append(script)
        inner = [self.outer[0] - CHROME_W, self.outer[1] - CHROME_H]
        if "outerWidth" in script:
            return inner + [self.outer[0], self.outer[1], self.screen[0], self.screen[1], True, self.agent]
        return inner


@pytest.fixture(autouse=True)
def _no_switches(monkeypatch):
    monkeypatch.delenv("MOZ_HEADLESS", raising=False)
    monkeypatch.delenv(H.REQUIRE, raising=False)
    monkeypatch.setattr(H, "VIEWPORT_SETTLE", 0.3)


def test_a_late_resize_is_waited_for():
    # the window takes its size only on the second look
    drv = StubDriver(limit=(4000, 3000), screen=(4000, 3000), caps={"moz:headless": True})
    sized = drv.set_window_size
    def late(width, height):
        if drv.sizes:
            drv.sizes.append((width, height))
            drv.pending = (width, height)
        else:
            sized(width, height)
    drv.set_window_size = late
    looks = drv.execute_script
    def look(script, *args):
        if "outerWidth" in script and getattr(drv, "pending", None) and drv.scripts.count(script) >= 1:
            drv.outer, drv.pending = drv.pending, None
        return looks(script, *args)
    drv.execute_script = look
    assert H.set_viewport(drv, 1280, 800) is None


def test_reached_returns_none():
    drv = StubDriver(limit=(4000, 3000), screen=(4000, 3000))
    assert H.set_viewport(drv, 1280, 800) is None
    assert drv.sizes == [(1280, 800), (1280, 880)]


def test_page_not_on_http_is_not_read():
    drv = StubDriver(limit=(1000, 780), screen=(1000, 780), url="about:blank")
    assert H.set_viewport(drv, 1280, 800) is None
    assert drv.sizes == [(1280, 800)] and drv.scripts == []


def test_headless_short_window_fails():
    drv = StubDriver(limit=(1000, 780), screen=(1000, 780), caps={"moz:headless": True})
    with pytest.raises(AssertionError, match=r"window reached 1000x700, not 1280x800"):
        H.set_viewport(drv, 1280, 800)


def test_headless_by_environment_never_skips(monkeypatch):
    monkeypatch.setenv("MOZ_HEADLESS", "1")
    drv = StubDriver(limit=(1000, 780), screen=(1000, 780))
    with pytest.raises(AssertionError, match=r"window reached 1000x700, not 1280x800"):
        H.set_viewport(drv, 1280, 800)


def test_headless_chromium_never_skips():
    drv = StubDriver(limit=(1000, 780), screen=(1000, 780))
    drv.agent = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) HeadlessChrome/131.0.0.0 Safari/537.36"
    with pytest.raises(AssertionError, match=r"window reached 1000x700"):
        H.set_viewport(drv, 1280, 800)


def test_screen_the_size_of_the_window_asked_for_is_headless():
    # headless Firefox reports the window it was asked for as the screen (1280 + 280, 800 + 100)
    drv = StubDriver(limit=(1000, 780), screen=(1560, 900))
    with pytest.raises(AssertionError, match=r"window reached 1000x700"):
        H.set_viewport(drv, 1280, 800)


def test_small_display_skips_with_the_reason():
    drv = StubDriver(limit=(1000, 700), screen=(1000, 700))
    with pytest.raises(pytest.skip.Exception, match=r"the display cannot hold a 1280x800 viewport "
                                                    r"\(screen 1000x700, reached 1000x620\)"):
        H.set_viewport(drv, 1280, 800)


def test_small_display_fails_when_a_browser_is_required(monkeypatch):
    monkeypatch.setenv(H.REQUIRE, "1")
    drv = StubDriver(limit=(1000, 700), screen=(1000, 700))
    with pytest.raises(pytest.fail.Exception, match=r"the display cannot hold a 1280x800 viewport"):
        H.set_viewport(drv, 1280, 800)


def test_large_display_short_window_fails():
    drv = StubDriver(limit=(1000, 780), screen=(2560, 1440))
    with pytest.raises(AssertionError, match=r"window reached 1000x700, not 1280x800"):
        H.set_viewport(drv, 1280, 800)


def test_one_css_pixel_off_is_reached():
    # Firefox rounds a window at a fractional pixel ratio
    drv = StubDriver(limit=(1279, 879), screen=(2560, 1440))
    assert H.set_viewport(drv, 1280, 800) is None
