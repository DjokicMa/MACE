"""UXR2-FIX10c: the Inspector's tab row (Inspector | Setup, then the Basic | Advanced switch 8 px or more to the right),
in the browser MACE_GUI_BROWSER names (Firefox, then Chromium), at 1280x800 with MgO open.

Where the tabs, the 8 px gap and the switch fit in the row, they are one line; where they do not, the switch goes to a
line of its own with no label cut. Under Noto Sans the row is one line at the Inspector's default 300 px (35 px tall,
as before the wrap was added). Under DejaVu Sans, wider, it wraps at 300 px and is one line from an Inspector of about
322 px (measured: 302.4 px of tabs, gap and switch before the switch's padding was trimmed by 8 px, plus the row's
padding and the Inspector's scrollbar); checked at 332 px.
"""
import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
from selenium.webdriver.common.action_chains import ActionChains  # noqa: E402

ROW = """const row = document.querySelector('#inspector > .insp-tabs'); if (!row || !row.getClientRects().length) return null;
const R = (e) => e.getBoundingClientRect(), r = R(row), cs = getComputedStyle(row);
const list = row.querySelector('.insp-tabs-list'), tier = row.querySelector('.insp-tier'), tabs = [...row.querySelectorAll('.insp-tab')];
const parts = [...tabs, ...(tier ? tier.querySelectorAll('button') : [])];
const need = tabs.reduce((s, t) => s + R(t).width, 0) + 2 * (tabs.length - 1) + parseFloat(cs.columnGap) + (tier ? R(tier).width : 0);
return {insp: Math.round(R(document.getElementById('inspector')).width), height: Math.round(r.height),
  room: r.width - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight), need,
  one: !!tier && Math.abs(R(tier).top - R(list).top) < 4,
  cut: parts.filter((b) => b.scrollWidth > b.clientWidth + 0.5 || R(b).right > r.right + 0.5 || R(b).left < r.left - 0.5).map((b) => b.textContent.trim()),
  gap: tier ? Math.round(R(tier).left - R(tabs[tabs.length - 1]).right) : null,
  // the font the tabs are drawn in: their label's width against the same label in Noto Sans and in DejaVu Sans
  font: (() => { const t = tabs[0], s = getComputedStyle(t), w = (f) => { const e = document.createElement('span');
                   e.style.cssText = `position:absolute;visibility:hidden;white-space:nowrap;font:${s.fontWeight} ${s.fontSize} ${f}`;
                   e.textContent = 'Inspector Setup Basic Advanced'; document.body.appendChild(e); const x = e.getBoundingClientRect().width; e.remove(); return x; };
                 const sys = w(s.fontFamily), noto = w('"Noto Sans"'), dv = w('"DejaVu Sans"');
                 return noto === dv ? 'other' : sys === noto ? 'noto' : sys === dv ? 'dejavu' : 'other'; })()};"""


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    a = U.start_app(tmp_path_factory.mktemp("fix10c_tabs"), MACE_GUI_MAX_WORKERS="2")
    try:
        yield a
    finally:
        U.stop_app(a)


@pytest.fixture
def drv(app):
    d = app[0]
    U.reset(d)
    if d.execute_script("return document.getElementById('shell').classList.contains('no-inspector')"):
        d.execute_script("window.__mace.run('view.inspector')")
    U.open_doc(d, "structures/MgO.cif")
    H.wait(d, "return !!(() => {" + ROW + "})()", 10)
    width(d, 300)       # its default (a case before may have dragged it)
    return d


def width(drv, px):
    """The Inspector to `px` by its splitter, dragged as a user does (it grows to the left)."""
    now = drv.execute_script("return Math.round(document.getElementById('inspector').getBoundingClientRect().width)")
    if now == px:
        return H.wait(drv, "return (() => {" + ROW + "})()", 10)
    sp = drv.find_element("css selector", "#split-inspector")
    ActionChains(drv).click_and_hold(sp).move_by_offset(-(px - now) // 2, 0).move_by_offset(-(px - now) + (px - now) // 2, 0).release().perform()
    return H.wait(drv, "const m = (() => {" + ROW + "})(); return m && Math.abs(m.insp - arguments[0]) <= 1 && m", 10, px)


def test_the_row_is_one_line_where_it_fits_and_nothing_is_cut(drv):
    m = H.wait(drv, "return (() => {" + ROW + "})()", 10)
    assert not m["cut"] and (not m["one"] or m["gap"] >= 8 - 0.5), m
    # one line exactly when the parts fit the row
    assert m["one"] == (m["need"] <= m["room"] + 0.5), m
    if m["font"] == "noto":
        assert m["one"] and m["height"] == 35, m
    elif m["font"] == "dejavu":
        assert not m["one"], m
    U.no_errors(drv)


@pytest.mark.parametrize("px", [260, 332])
def test_at_other_widths(drv, px):
    m = width(drv, px)
    assert not m["cut"] and (not m["one"] or m["gap"] >= 8 - 0.5), m
    assert m["one"] == (m["need"] <= m["room"] + 0.5), m
    if px == 260:
        assert not m["one"], m
    elif m["font"] in ("noto", "dejavu"):
        assert m["one"] and m["height"] == 35, m
    U.no_errors(drv)
