"""Settings > Keyboard: a When cell clamped to two lines (it ends in an ellipsis at 1280 wide) is readable in full
without a pointer. The row a keyboard user focuses shows its whole context in the line under the list, and the
row's buttons are described by the whole text (a screen reader reads it); the rows stay 32 px high and nothing
covers the next row. In the browser MACE_GUI_BROWSER names, at 1280x800.

Sources of the expected values (V2): the cell's own text (the readable context the column shows, cut only by its
CSS clamp), which its title holds whole."""
import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")

# the first row whose When cell is cut by its clamp, scrolled to; then its keybinding button focused
CLAMPED = """const done = arguments[arguments.length - 1];
const sc = document.querySelector('#settings .km-scroll');
const frame = () => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
(async () => {
  for (let top = 0; ; top += Math.max(32, sc.clientHeight - 64)) {
    sc.scrollTop = top; sc.dispatchEvent(new Event('scroll')); await frame();
    for (const r of sc.querySelectorAll('.km-row[data-id]')) {
      const w = r.querySelector('.km-when');
      if (w && w.scrollHeight > w.clientHeight + 1) {
        r.scrollIntoView({block: 'center'}); await frame();
        const row = sc.querySelector(`.km-row[data-id="${CSS.escape(r.dataset.id)}"]`), b = row.querySelector('.km-keys');
        b.focus(); await frame();
        const d = (b.getAttribute('aria-describedby') || '').split(/\\s+/).map((i) => document.getElementById(i))
          .filter(Boolean).map((e) => e.textContent).join(' ');
        const line = document.querySelector('#settings .km-focus-when');
        const lb = line ? line.getBoundingClientRect() : null, sb = sc.getBoundingClientRect();
        done({id: row.dataset.id, full: row.querySelector('.km-when').title, described: d,
              line: line && line.offsetParent !== null ? line.textContent : null,
              below: !!lb && lb.top >= sb.bottom - 0.5, height: Math.round(row.getBoundingClientRect().height)});
        return;
      }
    }
    if (sc.scrollTop + sc.clientHeight >= sc.scrollHeight - 1) break;
  }
  done(null);
})();"""


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    a = U.start_app(tmp_path_factory.mktemp("keymap_when_full"), MACE_GUI_MAX_WORKERS="2")
    try:
        yield a
    finally:
        U.stop_app(a)


def test_the_focused_rows_whole_context_is_readable_without_a_pointer(app):
    drv = app[0]
    U.reset(drv, 1280, 800)
    try:
        U.open_doc(drv, "structures/MgO.cif")
        drv.execute_script("window.__mace.run('file.settings')")
        H.wait(drv, "return !!document.querySelector('dialog#settings[open]')", 20)
        drv.execute_script("document.querySelector(\"#settings .set-nav-item[data-sec='keyboard']\").click()")
        H.wait(drv, "return document.querySelectorAll('#settings .km-row').length > 0", 20)
        got = drv.execute_async_script(CLAMPED)
        assert got is not None, "no When cell is cut at 1280x800"
        assert got["full"] and got["line"] == f"When: {got['full']}", got
        assert got["described"] == got["full"] and got["below"] and got["height"] == 32, got
        U.shot(drv, f"keymap_when_focused_{drv.name}")
        # nothing focused in the list: the line is empty
        drv.execute_script("document.querySelector('#settings .km-filter').focus()")
        assert drv.execute_script("return document.querySelector('#settings .km-focus-when').textContent") == ""
    finally:
        drv.execute_script("document.querySelectorAll('dialog[open]').forEach((d) => d.close())")
    U.no_errors(drv)
