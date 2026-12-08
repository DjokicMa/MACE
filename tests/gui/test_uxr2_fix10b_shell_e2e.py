"""UXR2-FIX10b: shell rows, in the browser MACE_GUI_BROWSER names (Firefox, then Chromium), at 1280x800.

Row b3: after a UI scale change that leaves the bottom panel's tab strip overflowing, the active tab is whole inside
the strip (the strip narrows by the scale; it kept its old scroll).
Row b4: the Problems tab's list carries no role axe-core reports as not allowed on it (aria-allowed-role), and is
still a list.
Row b5: every menu the shell looks up is found by its label: with a menu inserted at any place before boot, the app
boots, File > Open Recent and Select > Selection Sets have their entries and the toolbar's View along opens.
Row b6: the narrow layout (the Inspector a drawer over the viewport) follows the shell's own width under the UI
scale: 1280x800 at 150 % is 853 px of its own and at 125 % 1024 px, both below 1100; at 100 % the layout is as before.
Row b7: the command search's placeholder fits its box at 1280x800 and 1024x700; with the box empty the hint under it
names the five modes in full and whole; a mode character gives way to that mode's hint ("%": "Open documents").
"""
import os
import re
import shutil
import subprocess
import sys

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
from selenium.webdriver.common.keys import Keys  # noqa: E402

OPT = "outputs/Ag2Br3_opt_unfinished.out"


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    a = U.start_app(tmp_path_factory.mktemp("fix10b_shell"), MACE_GUI_MAX_WORKERS="2")
    try:
        yield a
    finally:
        U.stop_app(a)


def scale(drv, pct):
    drv.execute_script("window.__mace.settings.set('uiScale', arguments[0])", pct)
    H.wait(drv, "return Math.abs(window.maceZoom.of(document.getElementById('shell')) - arguments[0]) < 1e-3", 10, pct / 100)


@pytest.fixture
def fresh(app):
    drv = app[0]
    U.reset(drv)
    scale(drv, 100)
    drv.execute_script("window.__mace.closeAll(true)")
    H.wait(drv, "return !document.querySelector('.doc-tab')", 10)
    for n in ("explorer", "inspector", "bottom"):
        if drv.execute_script("return document.getElementById('shell').classList.contains('no-' + arguments[0])", n):
            drv.execute_script("window.__mace.run('view.' + arguments[0])", n)
    yield app
    scale(drv, 100)


# ---------------------------------------------------------------- b3

STRIP = """const strip = document.querySelector('#bottom-tabs'), s = strip.getBoundingClientRect();
const a = strip.querySelector('.bottom-tab.active'), r = a.getBoundingClientRect();
return {over: document.querySelector('#bottom').classList.contains('tabs-more'), tab: a.dataset.bottom,
        inside: r.left >= s.left - 1 && r.right <= s.right + 1, tabbox: [Math.round(r.left), Math.round(r.right)],
        strip: [Math.round(s.left), Math.round(s.right)]};"""


@pytest.mark.parametrize("scales", [(100, 125), (100, 150), (125, 150)], ids=["100-125", "100-150", "125-150"])
def test_the_active_bottom_tab_stays_in_view_after_a_scale_change(fresh, scales):
    drv = fresh[0]
    U.open_doc(drv, OPT, wait_atoms=False)
    scale(drv, scales[0])
    last = H.wait(drv, "const t = [...document.querySelectorAll('#bottom-tabs .bottom-tab')].filter((x) => !x.hidden);"
                       " return t.length > 6 && t[t.length - 1].dataset.bottom", 20)
    drv.execute_script("document.querySelector(`#bottom-tabs .bottom-tab[data-bottom='${arguments[0]}']`).click()", last)
    H.wait(drv, "const m = (() => {" + STRIP + "})(); return m.tab === arguments[0] && m.inside", 10, last)
    scale(drv, scales[1])
    try:
        H.wait(drv, "const m = (() => {" + STRIP + "})(); return m.inside", 5)
    except AssertionError:   # H.wait: timed out
        pass
    m = drv.execute_script(STRIP)
    assert m["over"] and m["tab"] == last and m["inside"], (scales, m)
    U.no_errors(drv)


# ---------------------------------------------------------------- b4

def test_the_problem_list_role_is_one_axe_allows(fresh):
    drv = fresh[0]
    U.open_doc(drv, "structures/MgO.cif")
    drv.execute_script("window.__maceToast('A problem for axe to read', 'error')")
    drv.execute_script("document.querySelector(\".bottom-tab[data-bottom='problems']\").click()")
    H.wait(drv, "const l = document.querySelector('.bottom-pane.problems .problem-list');"
                " return l && l.offsetParent !== null && l.textContent.includes('A problem for axe to read')", 10)
    axe_mod = pytest.importorskip("axe_selenium_python")
    axe = axe_mod.Axe(drv)
    axe.inject()
    drv.set_script_timeout(120)
    res = drv.execute_async_script("const done = arguments[arguments.length - 1];"
                                   "axe.run({include: [['.bottom-pane.problems']]}, {runOnly: {type: 'rule', values: ['aria-allowed-role']}})"
                                   ".then((r) => done(r), (e) => done({error: String(e)}))")
    assert "error" not in res, res
    assert [n["target"] for v in res["violations"] for n in v["nodes"]] == []
    # still a list of its rows: a <ul> of <li>
    assert drv.execute_script("const l = document.querySelector('.bottom-pane.problems .problem-list');"
                              " return l.tagName + ':' + [...l.children].every((c) => c.tagName === 'LI')") == "UL:true"
    drv.execute_script("document.querySelectorAll('#toasts > *').forEach((t) => t.remove())")


# ---------------------------------------------------------------- b5

# the server's static folder, a copy whose actions.js inserts one menu before boot at the place the page's
# session names (sessionStorage "fix10b-insert-at"); nothing else differs from the repository's files
INSERT = """
// UXR2-FIX10b row b5's test copy: one menu inserted before boot at the place the session names
{ const at = sessionStorage.getItem("fix10b-insert-at");
  if (at !== null) MENUS.splice(Number(at), 0, { label: "Inserted", items: ["view.palette"] }); }
"""
RUNNER = """import runpy, sys
from pathlib import Path
static, cli = Path(sys.argv[1]), sys.argv[2]
sys.path.insert(0, str(Path(cli).resolve().parent))
import mace.gui.server as server
server.STATIC = static
sys.argv = [cli] + sys.argv[3:]
runpy.run_path(cli, run_name="__main__")
"""
MENU_COUNT = 10   # File, Edit, View, Window, Select, Build, Tools, Calculation, Analysis, Help
SUBMENU = """const top = [...document.querySelectorAll('.menu-top')].find((x) => x.textContent === arguments[0]);
top.dispatchEvent(new PointerEvent('pointerdown', {bubbles: true, button: 0}));
const r = [...document.querySelectorAll('.menu .menu-item')].find((x) => x.textContent.includes(arguments[1]));
if (!r) return null;
r.dispatchEvent(new PointerEvent('pointerenter', {bubbles: true})); r.click();
const menus = [...document.querySelectorAll('.menu')];
return menus.length > 1 ? [...menus.pop().querySelectorAll('.menu-item')].map((x) => x.textContent.trim()) : null;"""


def submenu(drv, top, entry):
    """The entries of ``top`` > ``entry``'s submenu as the menubar draws them (None: no submenu opened)."""
    got = drv.execute_script(SUBMENU, top, entry)
    drv.execute_script("document.dispatchEvent(new Event('mace-overlay'))")     # the shell closes every menu
    H.wait(drv, "return !document.querySelector('.menu')", 5)
    return got


@pytest.fixture(scope="module")
def inserted(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("fix10b_menus")
    static = tmp / "static"
    shutil.copytree(H.REPO_ROOT / "mace" / "gui" / "static", static)
    act = static / "js" / "actions.js"
    act.write_text(act.read_text(encoding="utf-8") + INSERT, encoding="utf-8")
    root = H.examples_copy(tmp)
    proc = H.ServerProcess(
        [sys.executable, "-c", RUNNER, str(static), str(H.MACE_CLI), "--no-banner", "gui", "--dir", str(root),
         "--port", "0", "--token", H.TOKEN],
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        env=H.env(tmp / "xdg", MACE_GUI_TEST_HOOKS="1"), start_new_session=True, preexec_fn=H.die_with_pytest)
    base, lines = None, []
    for _ in range(40):
        line = proc.stdout.readline()
        if not line:
            break
        lines.append(line)
        m = re.search(H.URL_RE, line)
        if m:
            base = m.group(1)
            break
    if base is None:
        proc.kill()
        pytest.fail("the server printed no URL: " + "".join(lines))
    drv = None
    try:
        pick = H.chromium if os.environ.get("MACE_GUI_BROWSER", "firefox").startswith("chrom") else H.firefox
        drv = pick(1280, 800)
        drv.set_script_timeout(60)
        H.load(drv, base)
        yield drv
    finally:
        if drv is not None:
            drv.quit()
        proc.terminate()
        proc.wait(timeout=15)


@pytest.mark.parametrize("at", range(MENU_COUNT + 1))
def test_menus_are_found_by_their_label_wherever_a_menu_is_inserted(inserted, at):
    drv = inserted
    drv.execute_script("sessionStorage.setItem('fix10b-insert-at', String(arguments[0]))", at)
    drv.refresh()
    try:
        H.ready(drv, 30)
    except AssertionError:   # H.wait: timed out
        pytest.fail(f"no boot with a menu inserted at {at}: {H.errors(drv)}")
    assert H.errors(drv) == [], (at, H.errors(drv))
    tops = drv.execute_script("return [...document.querySelectorAll('.menu-top')].map((b) => b.textContent)")
    assert tops[at] == "Inserted" and tops.count("File") == 1, tops
    # Open Recent and Selection Sets: their entries are filled when the menu opens
    recent = submenu(drv, "File", "Open Recent")
    assert recent and len(recent) >= 2, (at, recent)
    sets = submenu(drv, "Select", "Selection Sets")
    assert sets and len(sets) >= 1, (at, sets)
    assert H.errors(drv) == [], (at, H.errors(drv))
    # the toolbar's View along opens its menu
    U.open_doc(drv, "structures/MgO.cif")
    H.wait(drv, "const b = document.getElementById('tb-along'); return b && b.offsetParent !== null", 20)
    drv.execute_script("document.getElementById('tb-along').click()")
    try:
        H.wait(drv, "return [...document.querySelectorAll('.menu[role=menu]')].some((m) => m.getBoundingClientRect().height > 0"
                    " && m.textContent.includes('View Along'))", 5)     # a menu is position: fixed (no offsetParent)
    except AssertionError:   # H.wait: timed out
        pytest.fail(f"View along opened no menu with a menu inserted at {at}: {H.errors(drv)}")
    assert H.errors(drv) == [], (at, H.errors(drv))
    drv.execute_script("document.dispatchEvent(new Event('mace-overlay')); sessionStorage.removeItem('fix10b-insert-at')")


# ---------------------------------------------------------------- b6

LAYOUT = """const sh = document.getElementById('shell'), i = document.querySelector('.inspector'), r = i.getBoundingClientRect();
return {hidden: sh.classList.contains('no-inspector'), position: getComputedStyle(i).position, width: Math.round(r.width),
        own: Math.round(innerWidth / window.maceZoom.of(sh))};"""


@pytest.mark.parametrize("pct", [100, 125, 150])
def test_the_inspector_is_a_drawer_when_the_shell_is_narrow(fresh, pct):
    drv = fresh[0]
    U.open_doc(drv, "structures/MgO.cif")
    scale(drv, pct)
    if pct == 100:
        # as before: a docked column of 300 px
        m = H.wait(drv, "const m = (() => {" + LAYOUT + "})(); return !m.hidden && m", 10)
        assert m["position"] == "static" and m["width"] == 300 and m["own"] == 1280, m
        return
    # below 1100 px of its own: the Inspector is shut until asked for, then a drawer over the viewport
    try:
        H.wait(drv, "return document.getElementById('shell').classList.contains('no-inspector')", 5)
    except AssertionError:   # H.wait: timed out
        pass
    m = drv.execute_script(LAYOUT)
    assert m["own"] < 1100 and m["hidden"], (pct, m)
    drv.execute_script("window.__mace.run('view.inspector')")
    m = H.wait(drv, "const m = (() => {" + LAYOUT + "})(); return !m.hidden && m", 10)
    assert m["position"] == "fixed", (pct, m)
    # a press on the viewport shuts it again
    drv.execute_script("document.getElementById('center').dispatchEvent(new PointerEvent('pointerdown', {bubbles: true}))")
    H.wait(drv, "return document.getElementById('shell').classList.contains('no-inspector')", 5)
    U.no_errors(drv)


# ---------------------------------------------------------------- b7

PLACEHOLDER = """const i = document.querySelector('#palette input'), s = getComputedStyle(i);
const c = document.createElement('canvas').getContext('2d');
c.font = `${s.fontStyle} ${s.fontWeight} ${s.fontSize} ${s.fontFamily}`;
return {text: i.placeholder, need: Math.ceil(c.measureText(i.placeholder).width),
        room: Math.floor(i.clientWidth - parseFloat(s.paddingLeft) - parseFloat(s.paddingRight))};"""
HINT = """const h = document.querySelector('#palette .pal-hint'), d = document.querySelector('#palette').getBoundingClientRect();
const r = h.getBoundingClientRect();
return {shown: !h.hidden && r.height > 0, text: h.textContent,
        whole: h.scrollWidth <= h.clientWidth + 1 && h.scrollHeight <= h.clientHeight + 1
          && r.left >= d.left - 1 && r.right <= d.right + 1 && r.bottom <= d.bottom + 1 && r.bottom <= innerHeight};"""
RULED = "Type a command · # files · @ atoms · % documents · : step · = convert"
MODES = "# files · @ atoms · % open documents · : step · = fractional ↔ Cartesian"


@pytest.mark.parametrize("size", [(1280, 800), (1024, 700)], ids=["1280x800", "1024x700"])
def test_the_placeholder_fits_and_the_hint_names_every_mode(fresh, size):
    drv = fresh[0]
    U.reset(drv, *size)
    drv.execute_script("window.__mace.palette.open('')")
    H.wait(drv, "return document.querySelector('#palette').open", 5)
    ph = drv.execute_script(PLACEHOLDER)
    assert ph["text"] == RULED and ph["need"] <= ph["room"], ph
    assert drv.execute_script(HINT) == {"shown": True, "text": MODES, "whole": True}
    box = drv.find_element("css selector", "#palette input")
    box.send_keys("%")
    H.wait(drv, "const h = document.querySelector('#palette .pal-hint'); return !h.hidden && h.textContent === 'Open documents'", 5)
    box.send_keys(Keys.BACKSPACE)
    H.wait(drv, "return document.querySelector('#palette .pal-hint').textContent === arguments[0]", 5, MODES)
    box.send_keys("cell")
    H.wait(drv, "return document.querySelector('#palette .pal-hint').hidden", 5)
    drv.execute_script("window.__mace.palette.close()")
    U.no_errors(drv)
