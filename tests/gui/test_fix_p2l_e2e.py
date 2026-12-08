"""The Builder's kind manifest after the first paint whatever order the page loads in (BUILDER BK87), and the
Plot options of a broadened spectrum while its read is slow. Through the real `mace gui` child process in Firefox
and, when a chromedriver is found, in Chromium.

(a) A first paint held back 1.2 s (a script that runs before the page's own hides the page until then): the
    manifest still starts after the first paint. It used to start at the idle time after the first frame, and a
    page's frames run before anything is painted.
(b) The bounded wait: a page that reports no paint entry and is never visible (both faked by a script that runs
    before the page's own) asks for the manifest once, the bounded wait after its load event, with no input;
    a Build menu the user opens before that shows "Loading the builders…" and asks at once, the bounded wait asks
    nothing more, and the menu lists the kinds once they have arrived.
(c) With the spectrum's answer held back 1.5 s by the page: a Raman spectrum opened after the IR one of the same
    .out reports drawn only once its own figure is drawn, and the peak width, the line shape and the Lorentzian
    share keep the keyboard focus while the spectrum is read again after each key.

Sources (V2): the bounded wait and the loading entry's words are read from js/actions.js; the kinds from the
manifest the server answers; the controls' ids from js/docs/plot.js's Plot options (po-fwhm, po-shape, po-eta).
"""
import json
import re

import pytest

import guiharness as H
import p4util as U
import test_bld_dialog_e2e as B
import test_parity_controls_e2e as P
from test_bld_dialog_e2e import served  # noqa: F401  (the server with the test kinds)
from test_parity_controls_e2e import app, fresh  # noqa: F401  (the parity fixtures' server and browser)

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")
from selenium.webdriver.common.action_chains import ActionChains  # noqa: E402
from selenium.webdriver.common.by import By  # noqa: E402
from selenium.webdriver.common.keys import Keys  # noqa: E402

ACTIONS = (B.STATIC / "js" / "actions.js").read_text(encoding="utf-8")
WAIT_MS = int(re.search(r"setTimeout\(onPaint, (\d+)\)", ACTIONS).group(1)) if "onPaint" in ACTIONS else 3000
LOADING = re.search(r'label: "(Loading the builders[^"]*)"', ACTIONS).group(1)

# the manifest's two requests (the module, then the route) and the page's paint entries, in the page's clock
TIMES = """return {
  man: performance.getEntriesByType('resource').filter((r) => r.name.includes('/js/lazy/builder_manifest.js')).map((r) => r.startTime),
  api: performance.getEntriesByType('resource').filter((r) => r.name.includes('/api/builder/manifest')).map((r) => r.startTime),
  paint: performance.getEntriesByType('paint').map((p) => [p.name, p.startTime]),
  load: performance.getEntriesByType('navigation').map((n) => n.loadEventStart)[0],
  shown: window.__p2lShown || null}"""

# (a) hidden (display: none on the root: no box, nothing painted) until 1.2 s after the document starts
HELD = """() => {
  const sheet = new CSSStyleSheet();
  sheet.replaceSync("html { display: none !important; }");
  document.adoptedStyleSheets = [...document.adoptedStyleSheets, sheet];
  setTimeout(() => { sheet.replaceSync(""); window.__p2lShown = performance.now(); }, 1200);
}"""
# (b) no paint entry is ever reported (paint timing claimed, never delivered) and the page is never visible
UNSEEN = """() => {
  window.PerformanceObserver = class { observe() {} disconnect() {} takeRecords() { return []; }
    static get supportedEntryTypes() { return ["paint"]; } };
  Object.defineProperty(Document.prototype, "visibilityState", { get: () => "hidden", configurable: true });
  Object.defineProperty(Document.prototype, "hidden", { get: () => true, configurable: true });
}"""


def _driver(name):
    """firefox() or chromium() with WebDriver BiDi on, for a script that runs before the page's own."""
    from selenium import webdriver
    if name == "chromium":
        B._chromium_or_skip().quit()             # the [needs Chromium] skip, as the Builder's e2e file has it
    attr = "ChromeOptions" if name == "chromium" else "FirefoxOptions"
    plain = getattr(webdriver, attr)

    class Bidi(plain):
        def __init__(self):
            super().__init__()
            self.enable_bidi = True
    setattr(webdriver, attr, Bidi)
    try:
        return H.chromium() if name == "chromium" else H.firefox()
    finally:
        setattr(webdriver, attr, plain)


@pytest.fixture(params=["firefox", "chromium"])
def bidi(request):
    drv = _driver(request.param)
    try:
        yield drv
    finally:
        drv.quit()


def _open(drv, served, script):  # noqa: F811
    drv.script.add_preload_script(script)
    H.load(drv, served["base"])


def test_the_manifest_starts_after_a_late_first_paint(bidi, served):  # noqa: F811
    drv = bidi
    _open(drv, served, HELD)
    B.wait_kinds(drv)
    H.wait(drv, "return window.__p2lShown && performance.getEntriesByType('paint').length > 0", 30)
    t = drv.execute_script(TIMES)
    first = min((s for n, s in t["paint"] if n in ("first-paint", "first-contentful-paint")), default=None)
    assert t["shown"] and first is not None and first >= t["shown"], t      # the paint was held back
    assert len(t["man"]) == 1 and len(t["api"]) == 1, t
    assert t["man"][0] > first and t["api"][0] > first, t
    U.no_errors(drv)


def test_the_manifest_comes_after_the_bounded_wait_without_paint_or_input(bidi, served):  # noqa: F811
    drv = bidi
    _open(drv, served, UNSEEN)
    assert drv.execute_script("return document.visibilityState") == "hidden"
    B.wait_kinds(drv, timeout=WAIT_MS / 1000 + 30)
    t = drv.execute_script(TIMES)
    assert len(t["man"]) == 1 and len(t["api"]) == 1, t
    # from the bounded wait after load (setTimeout may run late, never early), not from a frame or an idle time
    assert t["man"][0] >= t["load"] + WAIT_MS - 5, t
    U.no_errors(drv)


def _build_menu(drv):
    """The Build menu as the user opens it (a real click on the menu bar), its entries' labels; then closed."""
    top = drv.find_element(By.XPATH, "//button[contains(@class, 'menu-top') and normalize-space() = 'Build']")
    ActionChains(drv).move_to_element(top).click().perform()
    H.wait(drv, "return !!document.querySelector('.menu[data-top]')", 10)
    labels = drv.execute_script("return [...document.querySelectorAll('.menu[data-top] .menu-item')].map((e) => e.textContent.trim())")
    if "Builder" in labels:
        # the kinds are in Build › Builder once they are listed
        drv.execute_script("[...document.querySelectorAll('.menu[data-top] .menu-item')].find((e) => e.textContent.trim() === 'Builder').click()")
        H.wait(drv, "return !!document.querySelector('.menu[aria-label=\"Builder\"]')", 10)
        labels += drv.execute_script("return [...document.querySelectorAll('.menu[aria-label=\"Builder\"] .menu-item')].map((e) => e.textContent.trim())")
        ActionChains(drv).send_keys(Keys.ESCAPE).perform()
    ActionChains(drv).send_keys(Keys.ESCAPE).perform()
    return labels


def test_a_build_menu_opened_before_the_wait_asks_once_and_lists_the_kinds(bidi, served):  # noqa: F811
    drv = bidi
    _open(drv, served, UNSEEN)
    assert drv.execute_script(TIMES)["man"] == []                           # nothing asked before the open
    first = _build_menu(drv)
    assert any(LOADING in x for x in first), first
    B.wait_kinds(drv, 30)
    # past the bounded wait: still the one request the open made
    H.wait(drv, f"return performance.now() > {WAIT_MS} + 1500", WAIT_MS / 1000 + 10)
    t = drv.execute_script(TIMES)
    assert len(t["man"]) == 1 and len(t["api"]) == 1, t
    # opened again: the kinds, a kind placed in Build itself by its menu title, one in a Build: <name> submenu by
    # that name (BK89); an entry's text is its label, then its shortcut or reason
    want = {k["placement"].get("menu_title") or f"{k['title']}…" if not k["placement"]["category"].startswith("Build: ")
            else k["placement"]["category"][7:] for k in B.entries(served)}
    again = _build_menu(drv)
    assert not any(LOADING in x for x in again), again
    assert [w for w in want if not any(x.startswith(w) for x in again)] == [], (sorted(want), again)
    U.no_errors(drv)


# ------------------------------------------------------------------ (c) the Plot options during a slow read

SLOW = """if (!window.__slowSpectrum) {
  const plain = window.fetch;
  window.fetch = function (url, ...rest) {
    const p = plain.call(window, url, ...rest);
    return String(url).includes('api/spectrum') ? p.then((r) => new Promise((ok) => setTimeout(() => ok(r), window.__slowSpectrum))) : p;
  };
}
window.__slowSpectrum = arguments[0];"""
STATE = "const v = window.__mace.plotView, s = v && v.state(); return s && "


def _active(drv):
    return drv.execute_script("return document.activeElement && document.activeElement.id")


def test_plot_options_keep_the_focus_while_the_spectrum_is_read_again(fresh):  # noqa: F811
    drv = fresh[0]
    P.open_path(drv, "bare_freq.out")
    H.wait(drv, "const s = window.__mace.freqView && window.__mace.freqView.state(); return s && s.mode", 60)
    P.click(drv, P.visible(drv, "#freq-host .fv-ir")[0])
    H.wait(drv, STATE + "s.kind === 'ir' && s.source === 'modes' && s.data && s.drawn", 60)
    drv.execute_script(SLOW, 1500)
    # the peak width, one step up by the arrow key: read again (1.5 s), and the field keeps the focus
    width = drv.find_element(By.ID, "po-fwhm")
    P.click(drv, width)
    up = int(width.get_attribute("value")) + 1
    ActionChains(drv).send_keys(Keys.ARROW_UP).perform()
    H.wait(drv, STATE + f"s.opts.fwhm === {up} && s.data && s.drawn", 30)
    assert _active(drv) == "po-fwhm"
    # Tab to the line shape, a key changes it: read again, the select keeps the focus
    ActionChains(drv).send_keys(Keys.TAB).perform()
    assert _active(drv) == "po-shape"
    ActionChains(drv).send_keys(Keys.ARROW_DOWN).perform()
    H.wait(drv, STATE + "s.opts.shape === 'gaussian' && s.data && s.drawn", 30)
    assert _active(drv) == "po-shape"
    # the Raman spectrum of the same .out: drawn only once its own figure is (its read takes 1.5 s)
    P.open_path(drv, "bare_freq.out")
    H.wait(drv, "const d = window.__mace.doc(); return d && d.kind === 'freq'", 30)
    P.click(drv, P.visible(drv, "#freq-host .fv-raman")[0])
    H.wait(drv, STATE + "s.kind === 'raman' && s.source === 'modes' && s.drawn", 60)
    st = P.plot_state(drv)
    assert st["data"] and st["peaks"] > 0, json.dumps(st)[:400]
    # Tab from the peak width to the Lorentzian share; each arrow step is read again, the slider keeps the focus
    P.click(drv, drv.find_element(By.ID, "po-fwhm"))
    ActionChains(drv).send_keys(Keys.TAB).perform()
    assert _active(drv) == "po-eta"
    for eta in (0.9, 0.8):
        ActionChains(drv).send_keys(Keys.ARROW_LEFT).perform()
        H.wait(drv, STATE + f"Math.abs(s.opts.eta - {eta}) < 1e-9 && s.data && s.drawn", 30)
        assert _active(drv) == "po-eta", eta
    P.no_errors(drv)
