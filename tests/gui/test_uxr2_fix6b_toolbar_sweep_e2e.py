"""The sweep the wave 6 verifier owed n1 (V1-UXR2.w6.EH.md E.5), in Firefox and Chromium: at every window size and UI
scale of n1's toolbar file, every control inside a toolbar group that folded into "⋯" (More tools) is one More tools
can stand for: a ``button[data-cmd]`` (it enters the menu as its command) or the View Along and Display Range buttons
(their own submenus). A control of any other kind (a field, a link, a button without a command, anything with its
own tab stop) would be lost with its group.

Expected values: the sizes and scales are n1's (``test_uxr2_n1_toolbar_e2e.CASES``); the controls are the page's own."""
import pytest

import test_uxr2_n1_toolbar_e2e as T

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

SWEEP = r"""
const tb = document.getElementById('toolbar'), out = [...tb.querySelectorAll(':scope > .tb-out, :scope > * .tb-out, :scope > button.tb-out')];
const CONTROL = 'button, input, select, textarea, a[href], [tabindex], [role=button], [role=radio], [role=checkbox], [role=menuitem], [contenteditable]';
const seen = [], odd = [];
for (const g of out) {
  if (g.classList.contains('tb-sep')) continue;
  const all = g.matches(CONTROL) ? [g, ...g.querySelectorAll(CONTROL)] : [...g.querySelectorAll(CONTROL)];
  for (const c of all) {
    const ok = (c.matches('button[data-cmd]')) || c.id === 'tb-along' || c.id === 'tb-range';
    (ok ? seen : odd).push((g.dataset.tb || '?') + ': ' + (c.dataset.cmd || c.id || c.tagName.toLowerCase() + '.' + c.className));
  }
}
return {folded: out.filter((g) => !g.classList.contains('tb-sep')).map((g) => g.dataset.tb), seen, odd};"""


@pytest.fixture(scope="module", params=T.G.BROWSERS)
def app(request, tmp_path_factory):
    a = T.start(tmp_path_factory.mktemp(f"fix6b_sweep_{request.param}"), request.param)
    try:
        yield a
    finally:
        T.stop(a)


def test_every_folded_control_is_one_more_tools_stands_for(app):
    drv = app.drv
    folded_somewhere, odd = set(), []
    try:
        for w, h, s in T.CASES:
            T.size(drv, w, h)
            T.scale(drv, s)
            drv.execute_async_script("const d = arguments[0]; requestAnimationFrame(() => requestAnimationFrame(() => d(1)))")
            r = drv.execute_script(SWEEP)
            folded_somewhere.update(r["folded"])
            odd += [f"{w}x{h} {s}%: {x}" for x in r["odd"]]
    finally:
        T.scale(drv, 100)
        T.size(drv, 1280, 800)
    assert folded_somewhere, "no case folds a group: the sweep saw nothing"
    assert not odd, odd
