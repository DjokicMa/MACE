"""UXR2-FIX10c: Settings > Keyboard's When cell stays inside its own 32 px row, in the browser MACE_GUI_BROWSER names
(Firefox, then Chromium): every row of the list, scrolled through, at 1280x800 and 1920x1200, UI scale 100 % and
150 %. A long context ("..., viewport focused") wraps to two lines at most and ends with an ellipsis; its full text is
the cell's title.
"""
import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")

# every row the list draws while it is scrolled through, a frame after each step: the When cell's box against its row's
ROWS = """const done = arguments[arguments.length - 1];
const sc = document.querySelector('#settings .km-scroll');
const frame = () => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
const bad = {}, seen = new Set();
(async () => {
  for (let top = 0; ; top += Math.max(32, sc.clientHeight - 64)) {
    sc.scrollTop = top;
    sc.dispatchEvent(new Event('scroll'));
    await frame();
    for (const r of sc.querySelectorAll('.km-row')) {
      const w = r.querySelector('.km-when');
      if (!w || !w.textContent.trim()) continue;
      const id = r.dataset.id || r.textContent.trim();
      seen.add(id);
      const a = r.getBoundingClientRect(), b = w.getBoundingClientRect();
      if (b.top < a.top - 0.5 || b.bottom > a.bottom + 0.5 || w.scrollWidth > w.clientWidth + 1)
        bad[id] = {text: w.textContent, over: [Math.round(a.top - b.top), Math.round(b.bottom - a.bottom)]};
    }
    if (sc.scrollTop + sc.clientHeight >= sc.scrollHeight - 1) break;
  }
  done({n: seen.size, bad});
})();"""


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    a = U.start_app(tmp_path_factory.mktemp("fix10c_keymap_when"), MACE_GUI_MAX_WORKERS="2")
    try:
        yield a
    finally:
        U.stop_app(a)


@pytest.mark.parametrize("pct", [100, 150])
@pytest.mark.parametrize("w,h", [(1280, 800), (1920, 1200)], ids=["1280x800", "1920x1200"])
def test_every_when_cell_stays_inside_its_row(app, w, h, pct):
    drv = app[0]
    U.reset(drv, w, h)
    try:
        drv.execute_script("window.__mace.settings.set('uiScale', arguments[0])", pct)
        U.open_doc(drv, "structures/MgO.cif")
        drv.execute_script("window.__mace.run('file.settings')")
        H.wait(drv, "return !!document.querySelector('dialog#settings[open]')", 20)
        drv.execute_script("document.querySelector(\"#settings .set-nav-item[data-sec='keyboard']\").click()")
        H.wait(drv, "return document.querySelectorAll('#settings .km-row').length > 0", 20)
        got = drv.execute_async_script(ROWS)
        assert got["n"] > 100 and not got["bad"], (len(got["bad"]), sorted(got["bad"]), got["n"])
        # the full text stays in reach: the cell's title
        full = drv.execute_script("return [...document.querySelectorAll('#settings .km-when[title]')].every((e) => e.title === e.textContent)")
        assert full
    finally:
        drv.execute_script("document.querySelectorAll('dialog[open]').forEach((d) => d.close()); window.__mace.settings.set('uiScale', 100)")
    U.no_errors(drv)
