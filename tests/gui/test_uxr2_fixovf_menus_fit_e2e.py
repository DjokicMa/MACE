"""UXR2-FIXOVF (round 403): every menu and control of the Setup form stays inside its column and the window, open
or closed, in Firefox and Chromium.

Marcus met it in CRYSTAL's OPT: the Optimization type menu's list ran past the monitor's edge, its last entry being
"6 - INTREDUN (cell and atoms, in redundant internal coordinates)". A browser draws a menu's open list as wide as its
longest entry, from the menu's left edge, and leaves it to the desktop to keep it on the monitor (on an X11 screen
both browsers move it back; where the browser does not know where its window is, it is not). The rule
(``mace/gui/static/js/fitlist.js``): a menu whose list, drawn from its left edge, would run past the window opens
MACE's own list in the page instead, inside the window and inside the pane, its long entries wrapped; every other
menu keeps the browser's list.

The walk takes every code of the pane (CRYSTAL, Quantum ESPRESSO, LAMMPS) and every calculation type it offers on
the examples' diamond (``structures/diamond.cif``), at 1280x800 and 1920x1080 (UI scale 100 %) and at 1280x800 with
the UI scale at 125 %. For each visible control: its box inside its parent's content box, the pane's visible box and
the window. For each enabled menu: the list a browser draws from the menu's left edge (as wide as its longest entry)
inside the window, or, where that would run past it, the list opened by a person's click inside the window and the
pane. Boxes are read in screen px (the UI scale is a CSS zoom: an element's own lengths are divided by it).
No entry's text, key or deck changes: the open list's entries are the menu's own texts, and a pick posts what the
browser's list posts."""
import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
from selenium.webdriver.common.action_chains import ActionChains  # noqa: E402
from selenium.webdriver.common.keys import Keys  # noqa: E402

BROWSERS = ("firefox", "chromium")
DOC = "structures/diamond.cif"
LONGEST = "6 - INTREDUN (cell and atoms, in redundant internal coordinates)"

READY = """const m = window.__mace.setup; if (!m || !m.state || !document.querySelector('#inspector .setup')) return false;
  const s = m.state(); if (!s || s.busy || s.pendingRun) return false; const c = s.code;
  if (!c || !c.name || c.name === 'crystal') return !!s.result;
  return !!(c.form && document.querySelector('#inspector .sf-layout') && (!c.cmd || c.cmd.form === c.form))"""

CALCS = """return [...document.querySelectorAll('#inspector .su-calc [data-calc], #inspector [data-cs-calc]')].filter((b) => b.offsetParent !== null)
  .map((b) => [b.dataset.calc || b.dataset.csCalc, b.disabled || b.classList.contains('refused') || b.getAttribute('aria-disabled') === 'true'])"""

# shared: screen-px boxes under the UI scale's zoom
GEOM = r"""const zf = (e) => (window.maceZoom ? window.maceZoom.of(e) : 1);
const px = (e, p) => parseFloat(getComputedStyle(e)[p]) || 0;
const content = (e) => { const r = e.getBoundingClientRect(), z = zf(e);
  return {l: r.left + (px(e, 'borderLeftWidth') + px(e, 'paddingLeft')) * z, r: r.right - (px(e, 'borderRightWidth') + px(e, 'paddingRight')) * z}; };
const pane = (c) => { for (let s = c.parentElement; s && s !== document.body; s = s.parentElement) {
    if (/(auto|scroll|hidden|clip)/.test(getComputedStyle(s).overflowX)) { const r = s.getBoundingClientRect(), z = zf(s);
      return {l: r.left + s.clientLeft * z, r: r.left + (s.clientLeft + s.clientWidth) * z}; } }
  return {l: 0, r: document.documentElement.clientWidth}; };
const name = (c) => { const f = c.closest('[data-key]'); return (f && f.dataset.key) || c.id || c.getAttribute('aria-label') || c.textContent.trim().slice(0, 40) || c.tagName; };
const cv = document.createElement('canvas').getContext('2d');
const listWidth = (s) => { const cs = getComputedStyle(s); cv.font = `${cs.fontStyle} ${cs.fontWeight} ${cs.fontSize} ${cs.fontFamily}`;
  let w = 0; for (const o of s.querySelectorAll('option, optgroup')) w = Math.max(w, cv.measureText((o.tagName === 'OPTGROUP' ? o.label : o.textContent) || '').width);
  return (w + px(s, 'paddingLeft') + px(s, 'paddingRight') + 28) * zf(s); };
"""

# every visible control: [name, what is outside] for each one outside its column, the pane or the window
CLOSED = GEOM + r"""const W = document.documentElement.clientWidth, out = [], root = document.querySelector('#inspector .setup');
for (const c of root.querySelectorAll('select, input:not([type=hidden]), textarea, button, [role=button]')) {
  if (c.offsetParent === null) continue; const r = c.getBoundingClientRect(); if (!r.width || !r.height) continue;
  const p = content(c.parentElement), q = pane(c), bad = [];
  if (r.left < -1 || r.right > W + 1) bad.push(`window 0-${W}`);
  if (r.left < p.l - 1 || r.right > p.r + 1) bad.push(`column ${Math.round(p.l)}-${Math.round(p.r)}`);
  if (r.left < q.l - 1 || r.right > q.r + 1) bad.push(`pane ${Math.round(q.l)}-${Math.round(q.r)}`);
  if (bad.length) out.push([name(c), Math.round(r.left), Math.round(r.right), bad.join(', ')]);
}
return out;"""

# every visible enabled menu: [index, name, the browser's list from the menu's left edge fits, MACE opens its own list]
MENUS = GEOM + r"""const W = document.documentElement.clientWidth, root = document.querySelector('#inspector .setup'), fl = window.__maceFitList;
return [...root.querySelectorAll('select')].filter((s) => s.offsetParent !== null && !s.disabled && !s.multiple).map((s, i) => {
  s.setAttribute('data-ovf', String(i)); const r = s.getBoundingClientRect(), w = Math.max(r.width, listWidth(s));
  return [i, name(s), r.left + w <= W - 3, Math.round(r.left + w), !!(fl && fl.needs(s))]; });"""

# the open list of MACE's and its menu: [left, right, top, bottom, the pane's left and right, the window, its entries'
# texts, the menu's entries' texts]; null when no list is open
OPEN = GEOM + r"""const fl = window.__maceFitList, b = fl && fl.open, s = fl && fl.sel; if (!b || !s || !s.isConnected) return null;
const r = b.getBoundingClientRect(), q = pane(s);
return [r.left, r.right, r.top, r.bottom, q.l, q.r, document.documentElement.clientWidth, innerHeight,
  [...b.querySelectorAll('[role=option]')].map((o) => o.textContent.replace(/^\u2713/, '')), [...s.options].map((o) => o.textContent)];"""


@pytest.fixture(scope="module", params=BROWSERS)
def app(request, tmp_path_factory):
    tmp = tmp_path_factory.mktemp(f"fixovf_{request.param}")
    root = H.examples_copy(tmp)
    (tmp / "pseudo").mkdir()
    (tmp / "site.toml").write_text("")
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_TEST_HOOKS="1", MACE_SITE_CONFIG=str(tmp / "site.toml"),
                                   MACE_QE_PSEUDO_ROOT=str(tmp / "pseudo"))
    drv = None
    try:
        drv = H.browser(request.param, width=1280, height=800)
        drv.set_script_timeout(120)
        H.load(drv, base)
        drv.execute_script("window.__mace.settings.set('reduceMotion', 'on')")
        yield drv
    finally:
        if drv is not None:
            drv.quit()
        proc.terminate()
        proc.wait(timeout=15)


def ready(drv, timeout=180):
    H.wait(drv, READY, timeout)


def setup(drv, width, height, scale):
    U.reset(drv, width, height)
    drv.execute_script("window.__mace.settings.set('uiScale', arguments[0])", scale)
    H.wait(drv, "return window.__mace.settings.get('uiScale') === arguments[0]", 10, scale)
    drv.execute_script("try { Object.keys(localStorage).filter((k) => k.startsWith('mace.gui.setup.')).forEach((k) => localStorage.removeItem(k)); } catch (e) {}")
    U.open_doc(drv, DOC)
    if not drv.execute_script("return !!document.querySelector('#inspector .setup')"):
        drv.execute_script("window.__mace.run('calc.setup', {open: true})")
    if drv.execute_script("return document.getElementById('shell').classList.contains('no-inspector')"):
        drv.execute_script("window.__mace.run('view.inspector')")
    ready(drv)


def pick_code(drv, code):
    drv.execute_script("""const s = document.querySelector('#inspector #su-code-name'); if (!s || s.value === arguments[0]) return;
        s.value = arguments[0]; s.dispatchEvent(new Event('change', {bubbles: true}));""", code)
    ready(drv)


# the pane shows calculation type arguments[0]: CRYSTAL's run, or the code's form drawn for it (not the last type's)
SHOWS = READY.replace("return !!s.result;", "return !!s.result && s.calc === arguments[0];").replace(
    "(!c.cmd || c.cmd.form === c.form))", "(!c.cmd || c.cmd.form === c.form) && c.calc_type === arguments[0]"
    " && !!c.form.subject && c.form.subject.calc_type === arguments[0])")


def pick_calc(drv, calc):
    drv.execute_script("""const b = document.querySelector(`#inspector .su-calc [data-calc="${arguments[0]}"], #inspector [data-cs-calc="${arguments[0]}"]`);
        b.scrollIntoView({block: 'nearest'}); b.click();""", calc)
    H.wait(drv, SHOWS, 180, calc)


def deck(drv):
    return drv.execute_script("const s = window.__mace.setup.state(); return s.result && s.result.deck || ''")


def click_open(drv, name):
    """A person's click on the menu `name` (scrolled into view first) and what opened. The pane may draw its form again
    while a run answers (a menu taken out of the page closes its list): then the menu is found again and clicked
    again, at most three times."""
    for _ in range(3):
        ready(drv)
        menus = {m[1]: m for m in drv.execute_script(MENUS)}
        if name not in menus:
            return "the menu is gone"
        el = drv.execute_script("const s = document.querySelector(`[data-ovf=\"${arguments[0]}\"]`); s.scrollIntoView({block: 'center'}); return s",
                                str(menus[name][0]))
        ActionChains(drv).move_to_element(el).click().perform()
        try:
            H.wait(drv, "return !!(window.__maceFitList && window.__maceFitList.open)", 5)
        except AssertionError:
            continue
        got = drv.execute_script(OPEN)
        if got is not None:
            return got
    return drv.execute_script("""const s = document.querySelector(`[data-ovf="${arguments[0]}"]`); if (!s) return 'the menu is gone';
        const r = s.getBoundingClientRect(), e = document.elementFromPoint((r.left + r.right) / 2, (r.top + r.bottom) / 2);
        return `no list: the menu at ${r.left | 0}-${r.right | 0}, ${r.top | 0}-${r.bottom | 0}; at its middle ${e ? e.tagName + '.' + e.className : 'nothing'}`
          + `; focused ${document.activeElement && document.activeElement.className}""", str(menus[name][0]))


def escape(drv):
    ActionChains(drv).send_keys(Keys.ESCAPE).perform()
    H.wait(drv, "return !(window.__maceFitList && window.__maceFitList.open)", 5)


def check_screen(drv, where, bad):
    for name, left, right, what in drv.execute_script(CLOSED):
        bad.append(f"{where}: {name} at {left}-{right} outside the {what}")
    for i, name, fits, right, own in drv.execute_script(MENUS):
        if not own:
            if not fits:
                bad.append(f"{where}: {name}'s list, drawn from its left edge, runs to x {right} past the window")
            continue
        got = click_open(drv, name)
        if not isinstance(got, list):
            bad.append(f"{where}: {name}: {got}")
            continue
        left, right_, top, bottom, pl, pr, w, h, texts, own_texts = got
        if left < max(pl, 0) - 1 or right_ > min(pr, w) + 1 or top < -1 or bottom > h + 1:
            bad.append(f"{where}: {name}'s open list at x {left:.0f}-{right_:.0f}, y {top:.0f}-{bottom:.0f} outside the pane "
                       f"{pl:.0f}-{pr:.0f} or the window {w}x{h}")
        if texts != own_texts:
            bad.append(f"{where}: {name}'s open list reads {texts}, the menu {own_texts}")
        escape(drv)


@pytest.mark.parametrize("width,height,scale", [(1280, 800, 100), (1920, 1080, 100), (1280, 800, 125)])
def test_every_setup_menu_and_control_stays_inside_its_column_and_the_window(app, width, height, scale):
    drv, bad, seen = app, [], []
    setup(drv, width, height, scale)
    codes = drv.execute_script("const s = document.querySelector('#inspector #su-code-name'); return s ? [...s.options].filter((o) => !o.disabled).map((o) => o.value) : ['crystal']")
    assert {"crystal", "qe", "lammps"} <= set(codes), codes
    for code in ("crystal", "qe", "lammps"):
        setup(drv, width, height, scale)
        pick_code(drv, code)
        for calc, refused in drv.execute_script(CALCS):
            if refused:
                continue
            pick_calc(drv, calc)
            seen.append(f"{code} {calc}")
            check_screen(drv, f"{code} {calc} {width}x{height} {scale} %", bad)
    drv.execute_script("window.__mace.settings.set('uiScale', 100)")
    assert {"crystal OPT", "qe OPT", "lammps MD"} <= set(seen), seen
    assert not bad, "\n".join(bad)
    U.no_errors(drv)


@pytest.mark.parametrize("width,height,scale", [(1920, 1080, 100), (1280, 800, 125)])
def test_the_optimization_type_list_opens_inside_and_picks_as_the_browsers_list(app, width, height, scale):
    """Marcus's case: the list inside the window and the pane, its entries the menu's own; Escape closes it without a
    pick, the menu focused; End and Enter pick the last entry, INTREDUN, and the pane runs again with it."""
    drv = app
    setup(drv, width, height, scale)
    pick_code(drv, "crystal")
    pick_calc(drv, "OPT")
    menus = {m[1]: m for m in drv.execute_script(MENUS)}
    _, _, fits, right, own = menus["opt_type"]
    assert not fits and own, (fits, right, own)
    assert "FULLOPTG" in deck(drv)
    left, right_, top, bottom, pl, pr, w, h, texts, own_texts = click_open(drv, "opt_type")
    assert texts == own_texts and texts[-1] == LONGEST, texts
    assert pl - 1 <= left and right_ <= min(pr, w) + 1 and 0 <= top and bottom <= h + 1, (left, right_, top, bottom, pl, pr, w, h)
    escape(drv)
    assert drv.execute_script("return document.activeElement === document.querySelector('#inspector .sf-field[data-key=\"opt_type\"] select')")
    assert "FULLOPTG" in deck(drv) and "INTREDUN" not in deck(drv)
    assert isinstance(click_open(drv, "opt_type"), list)
    ActionChains(drv).send_keys(Keys.END).send_keys(Keys.ENTER).perform()
    H.wait(drv, "return !(window.__maceFitList && window.__maceFitList.open)", 5)
    ready(drv)
    H.wait(drv, "const s = document.querySelector('#inspector .sf-field[data-key=\"opt_type\"] select'); return !!s && s.selectedOptions[0].textContent === arguments[0]", 30, LONGEST)
    assert "INTREDUN" in deck(drv)
    drv.execute_script("window.__mace.settings.set('uiScale', 100)")
    U.no_errors(drv)
