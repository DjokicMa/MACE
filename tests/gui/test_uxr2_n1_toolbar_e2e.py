"""U-165 (UXR-G3 G3-05, G3b-04): the toolbar, the menu bar and the status bar under the UI scale, in Firefox and
Chromium. At 1280x800 and 1024x700 and UI scales 80, 100, 110, 130 and 150 %: no toolbar or menu-bar box is outside
the window, the toolbar does not scroll sideways, Save, Clean… and Setup are in the bar, every command the bar holds
at 1920x1080 is in the bar or in its "⋯" menu (More tools), and the status bar's connection and save state are whole,
also after the bar is drawn again. The "⋯" menu opens from the keyboard, passes axe and gives the focus back.

Expected values: the commands are the toolbar's own buttons at 1920x1080 and 100 % (``data-tb``, the shell's hook);
the window sizes and scales are the brief's; the boxes are the page's own. The other UXR2-n1 files import ``start``,
``stop``, ``scale``, ``size``, ``open_doc`` and ``more_menu`` from here."""
import pytest

import guiharness as H
import test_uxr2_q_guard_e2e as G

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

SIZES = ((1280, 800), (1024, 700))
SCALES = (80, 100, 110, 130, 150)
CASES = [(w, h, s) for (w, h) in SIZES for s in SCALES]
# a "⋯" entry that opens a group's own menu stands for that group's button
OWN = {"View Along": "view.along", "Display Range": "view.range"}

# what is wrong with the frame now: boxes outside the window, a toolbar that scrolls, a pinned button gone, a cut status
FRAME = r"""
const W = innerWidth, Hh = innerHeight, bad = [];
const shown = (e) => !!e && e.offsetParent !== null && e.getBoundingClientRect().width > 0;
const out = (e) => { const r = e.getBoundingClientRect(); return r.left < -0.5 || r.top < -0.5 || r.right > W + 0.5 || r.bottom > Hh + 0.5; };
const name = (b) => b.dataset.tb || b.getAttribute('aria-label') || b.id || b.textContent.trim();
const tb = document.getElementById('toolbar'), mb = document.getElementById('menubar');
if (out(tb)) bad.push('the toolbar box is outside the window');
if (tb.scrollWidth > tb.clientWidth + 1) bad.push(`the toolbar overflows: ${tb.scrollWidth} > ${tb.clientWidth}`);
if (getComputedStyle(tb).overflowX !== 'hidden') bad.push('the toolbar scrolls sideways: ' + getComputedStyle(tb).overflowX);
for (const b of tb.querySelectorAll('button')) if (shown(b) && out(b)) bad.push('toolbar button outside: ' + name(b));
for (const id of ['file.save', 'build.clean', 'calc.setup']) if (!shown(tb.querySelector(`[data-tb="${id}"]`))) bad.push(id + ' is not in the bar');
if (out(mb)) bad.push('the menu bar box is outside the window');
for (const e of mb.querySelectorAll('.brand-mark, .menus, .menubar-end button')) if (shown(e) && out(e)) bad.push('menu bar item outside: ' + name(e));
for (const id of ['st-conn', 'st-doc']) {
  const e = document.getElementById(id);
  if (!shown(e) || out(e) || e.scrollWidth > e.clientWidth + 1) bad.push(`the status bar's ${id} is not whole: ` + (e ? e.textContent : 'missing'));
}
return bad;"""
IN_BAR = ("const tb = document.getElementById('toolbar'); return [...tb.querySelectorAll('button[data-tb]')]"
          ".filter((b) => b.offsetParent !== null && b.getBoundingClientRect().width > 0 && b.dataset.tb !== 'more').map((b) => b.dataset.tb)")
MORE = "#toolbar .tb-more"
CLOSE = "document.body.dispatchEvent(new PointerEvent('pointerdown', {bubbles: true, button: 0}))"


def start(tmp, browser, width=1280, height=800, **env):
    a = G.start(tmp, browser, width=width, height=height, **env)
    try:
        open_doc(a.drv, "structures/MgO.cif")
    except BaseException:
        G.stop(a)
        raise
    return a


stop = G.stop


def open_doc(drv, path, atoms=True):
    kind = drv.execute_async_script("const done = arguments[1]; window.__mace.open(arguments[0]).then((d) => done(d && d.kind),"
                                    " (e) => done('ERR ' + e))", path)
    assert kind and not str(kind).startswith("ERR"), kind
    if atoms and kind == "structure":
        H.wait(drv, "return window.__mace.viewport && window.__mace.viewport.displayed() > 0", 40)
    return kind


def size(drv, w, h):
    H.set_viewport(drv, w, h)
    H.wait(drv, "return innerWidth === arguments[0] && innerHeight === arguments[1]", 10, w, h)


def scale(drv, s):
    drv.execute_script("window.__mace.settings.set('uiScale', arguments[0])", s)
    H.wait(drv, "return getComputedStyle(document.documentElement).getPropertyValue('--ui-scale').trim() === String(arguments[0] / 100)",
           10, s)


def more_menu(drv, button, label):
    """Open a "⋯" menu by a click on its button; its entries as (command id or label, aria-disabled)."""
    drv.execute_script("document.querySelector(arguments[0]).click()", button)
    H.wait(drv, f"return !!document.querySelector('.menu[aria-label=\"{label}\"]')", 10)
    return drv.execute_script(f"return [...document.querySelector('.menu[aria-label=\"{label}\"]').querySelectorAll('.menu-item')]"
                              ".map((b) => [b.dataset.cmdId || b.querySelector('.lbl').textContent, b.getAttribute('aria-disabled')])")


@pytest.fixture(scope="module", params=G.BROWSERS)
def app(request, tmp_path_factory):
    a = start(tmp_path_factory.mktemp(f"uxr2n1_tb_{request.param}"), request.param)
    try:
        size(a.drv, 1920, 1080)
        scale(a.drv, 100)
        a.full = a.drv.execute_script(IN_BAR)
        yield a
    finally:
        stop(a)


def _settle(drv):
    """The frame after a size or scale change: wait until nothing is wrong (or time out and show what is)."""
    try:
        H.wait(drv, "return (function () {" + FRAME + "})().length === 0", 10)
    except AssertionError:
        pass
    return drv.execute_script(FRAME)


@pytest.mark.parametrize("w,h,s", CASES, ids=[f"{w}x{h}-{s}" for (w, h, s) in CASES])
def test_the_frame_stays_inside_the_window(app, w, h, s):
    drv = app.drv
    assert len(app.full) >= 25, app.full                  # the toolbar's commands at 1920x1080
    try:
        size(drv, w, h)
        scale(drv, s)
        bad = _settle(drv)
        assert not bad, (w, h, s, bad)
        here = drv.execute_script(IN_BAR)
        moved = []
        if drv.execute_script(f"const b = document.querySelector('{MORE}'); return !!b && b.offsetParent !== null"):
            moved = [OWN.get(k, k) for k, _ in more_menu(drv, MORE, "More tools")]
            drv.execute_script(CLOSE)
        assert sorted(set(here) | set(moved)) == sorted(app.full), (w, h, s, sorted(set(app.full) - set(here) - set(moved)))
        assert not set(here) & set(moved), set(here) & set(moved)
        # the status bar drawn again (a panel shown and hidden): the save state is still whole
        drv.execute_script("window.__mace.run('view.inspector')")
        assert not _settle(drv), (w, h, s, drv.execute_script(FRAME))
        drv.execute_script("window.__mace.run('view.inspector')")
        assert not _settle(drv), (w, h, s, drv.execute_script(FRAME))
    finally:
        drv.execute_script(CLOSE)
        scale(drv, 100)
        size(drv, 1280, 800)
    assert not H.errors(drv), H.errors(drv)


def test_the_more_menu_by_keyboard(app):
    from selenium.webdriver.common.action_chains import ActionChains
    from selenium.webdriver.common.keys import Keys
    from test_a11y_e2e import _axe
    drv = app.drv
    try:
        size(drv, 1280, 800)
        scale(drv, 150)
        H.wait(drv, f"const b = document.querySelector('{MORE}'); return !!b && b.offsetParent !== null", 10)
        btn = drv.execute_script(f"return document.querySelector('{MORE}')")
        assert btn.get_attribute("aria-haspopup") == "menu" and btn.get_attribute("aria-label") == "More tools"
        drv.execute_script("arguments[0].focus()", btn)
        ActionChains(drv).send_keys(Keys.ENTER).perform()
        H.wait(drv, "const m = document.querySelector('.menu[aria-label=\"More tools\"]');"
                    " return !!m && m.contains(document.activeElement)", 10)
        assert btn.get_attribute("aria-expanded") == "true"
        found = _axe(drv, "More tools", include=[['.menu[aria-label="More tools"]']])
        assert not found, found
        # every entry is named, with its shortcut where it has one
        rows = drv.execute_script("return [...document.querySelectorAll('.menu[aria-label=\"More tools\"] .menu-item')]"
                                  ".map((b) => [b.querySelector('.lbl').textContent.trim(), b.querySelector('kbd') ? b.querySelector('kbd').textContent : ''])")
        assert rows and all(r[0] for r in rows), rows
        ActionChains(drv).send_keys(Keys.ESCAPE).perform()
        H.wait(drv, "return !document.querySelector('.menu[aria-label=\"More tools\"]') && document.activeElement"
                    f" === document.querySelector('{MORE}')", 10)
        assert btn.get_attribute("aria-expanded") == "false"
    finally:
        drv.execute_script(CLOSE)
        scale(drv, 100)


def test_a_group_menu_from_the_more_menu(app):
    """A group's own menu (Display range) opens from its "⋯" entry, next to "⋯" and inside the window (a window
    narrower than 1024 px at 150 %, where the range group has moved there)."""
    drv = app.drv
    gone = "const b = document.getElementById('tb-range'); return !!b && b.offsetParent === null"
    try:
        scale(drv, 150)
        for w, h in ((800, 600), (700, 560), (600, 500)):
            try:
                size(drv, w, h)
                H.wait(drv, gone, 5)
                break
            except AssertionError:
                continue
        assert drv.execute_script(gone), drv.execute_script("return [innerWidth, innerHeight]")
        entries = dict(more_menu(drv, MORE, "More tools"))
        assert "Display Range" in entries, entries
        drv.execute_script("[...document.querySelectorAll('.menu[aria-label=\"More tools\"] .menu-item')]"
                           ".find((b) => b.textContent.trim() === 'Display Range').click()")
        H.wait(drv, "return !!document.querySelector('.menu[aria-label=\"Display range\"]')", 10)
        box = drv.execute_script("const r = document.querySelector('.menu[aria-label=\"Display range\"]').getBoundingClientRect(),"
                                 f" m = document.querySelector('{MORE}').getBoundingClientRect();"
                                 " return [r.left, r.top, r.right, r.bottom, m.top, m.bottom, innerWidth, innerHeight]")
        assert box[0] >= -0.5 and box[1] >= -0.5 and box[2] <= box[6] + 0.5 and box[3] <= box[7] + 0.5, box
        assert box[1] >= box[5] - 1 or box[3] <= box[4] + 1, box        # under "⋯" (or over it, near the bottom)
    finally:
        drv.execute_script(CLOSE)
        scale(drv, 100)
        size(drv, 1280, 800)
