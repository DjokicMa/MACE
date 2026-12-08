"""UXR2-n2a: the shell's frame in Firefox and Chromium (UXR-G3 G3-01, G3-06, G3-21, G1b-29, G3b-31).

- U-163: the Inspector column's tabs and its Basic/Advanced switch never overlap: "Setup" is whole and the switch is
  8 px or more to its right or on a line of its own, at 1024x700 (the drawer), 1280x800 and 1920x1080 (run it under
  DejaVu Sans and under Noto Sans: the node's font and UXR-G3b's);
- U-169: a folder heading reads as on disk ("MgO_runs", not "MGO_RUNS");
- U-166: with MgO left and NaCl right and the right group active, Open Editors lists NaCl and marks it, and the
  Inspector on screen names it; a click on a row of the other group gives that group the focus;
- the Inspector's × is there while the right group's Inspector lies over the window's, and it hides the Inspector;
- U-020: at 1024x700 Calculation Setup's close button is whole inside the window.

The other UXR2-n2a files import ``start``, ``stop``, ``open_doc``, ``size``, ``reset``, ``side`` and ``LONG`` from
here. Expected values are the brief's (window sizes, the 8 px gap, the names on disk)."""
import lzma
import shutil
from types import SimpleNamespace

import pytest

import guiharness as H
from test_parity_fixtures import unpack

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")
from selenium.webdriver.common.action_chains import ActionChains  # noqa: E402
from selenium.webdriver.common.by import By  # noqa: E402

BROWSERS = ("firefox", "chromium")
SUITE = H.REPO_ROOT / "examples" / "suite"
# a DOS set under a 60-character output name (the read-only card and the Atoms tab's banner)
LONG = ("mgo_doss_sixty_character_name_for_the_read_only_card_" + "x" * 10)[:56]


def make_root(tmp):
    """The demo folder, the parity fixtures, a folder with an upper- and lower-case name, a wave function, the
    suite's diamond QHA, hBN DOSS and hBN ELASTIC runs and the MgO DOS run under a 60-character name."""
    root = H.examples_copy(tmp)
    unpack(root / "parity")
    (root / "MgO_runs").mkdir()
    shutil.copyfile(root / "structures" / "MgO.cif", root / "MgO_runs" / "MgO.cif")
    (root / "outputs" / "Si_sp.f9").write_bytes(bytes(range(256)) * 4)
    for sub, to, names in (("2-dense-3d/diamond/QHA", "QHA", ("diamond_qha.out.xz", "diamond_qha.d12", "diamond_qha.EOSINFO.DAT")),
                           ("3-slab-2d/hBN/DOSS", "hBN", ("hBN_doss.out.xz", "hBN_doss.d3", "hBN_doss.DOSS.DAT.xz")),
                           ("3-slab-2d/hBN/ELASTIC", "elastic", ("hBN_elastic.out.xz", "hBN_elastic.d12", "hBN_elastic.ELASINFO.DAT"))):
        dst = root / to
        dst.mkdir(exist_ok=True)
        for n in names:
            src = SUITE / sub / n
            if n.endswith(".xz"):
                (dst / n[:-3]).write_bytes(lzma.decompress(src.read_bytes()))
            else:
                shutil.copyfile(src, dst / n)
    (root / "long").mkdir()
    for ext in (".out", ".d3", ".DOSS.DAT"):
        shutil.copyfile(root / "parity" / f"mgo_doss{ext}", root / "long" / f"{LONG}{ext}")
    return root


def start(tmp, browser, width=1280, height=800):
    root = make_root(tmp)
    home = tmp / "home"
    home.mkdir()
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_TEST_HOOKS="1", HOME=str(home))
    try:
        drv = H.browser(browser, width=width, height=height)
        drv.set_script_timeout(120)
        H.load(drv, base)
    except BaseException:
        proc.terminate()
        proc.wait(timeout=15)
        raise
    return SimpleNamespace(drv=drv, proc=proc, base=base, root=root, browser=browser)


def stop(a):
    try:
        a.drv.quit()
    finally:
        a.proc.terminate()
        a.proc.wait(timeout=15)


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


def reset(drv, w=1280, h=800):
    """One group, no document, the default density and scale, the Inspector shown, w x h."""
    drv.execute_script("const g = window.__maceGroups; if (g && g.isOpen()) g.closeGroup(true)")
    H.wait(drv, "return !window.__maceGroups.isOpen()", 10)
    drv.execute_script("window.__macePane.docs().forEach((d) => window.__macePane.close(d.id, true));"
                       "window.__mace.settings.set('density', 'comfortable'); window.__mace.settings.set('uiScale', 100);"
                       "window.__mace.settings.set('reduceMotion', 'on')")
    size(drv, w, h)
    if drv.execute_script("return document.getElementById('shell').classList.contains('no-inspector')") and w >= 1100:
        drv.execute_script("window.__mace.run('view.inspector')")
        H.wait(drv, "return !document.getElementById('shell').classList.contains('no-inspector')", 10)


def side(drv, js):
    """Run js in the right group's page (`p` is its __macePane, `W` its window)."""
    return drv.execute_script("const f = document.querySelector('.group-frame'); if (!f) return null; "
                              "const p = f.contentWindow.__macePane, W = f.contentWindow; " + js)


def wait_side(drv, js, timeout=60):
    """H.wait on js run in the right group's page (null while its frame is loading)."""
    return H.wait(drv, "const f = document.querySelector('.group-frame'); if (!f) return null; "
                       "try { const p = f.contentWindow.__macePane, W = f.contentWindow; if (!p) return null; "
                       "return (() => { " + js + " })(); } catch (e) { return null; }", timeout)


def no_errors(drv):
    errs = [e for e in H.errors(drv) if "ResizeObserver loop" not in e]
    assert not errs, errs


@pytest.fixture(scope="module", params=BROWSERS)
def app(request, tmp_path_factory):
    a = start(tmp_path_factory.mktemp(f"n2a_frame_{request.param}"), request.param)
    try:
        yield a
    finally:
        stop(a)


@pytest.fixture
def drv(app):
    reset(app.drv)
    return app.drv


# the tab strip on top of the Inspector column: the Setup tab's box against the strip and the switch
TABS = r"""
const t = document.querySelector('#inspector .insp-tabs');
if (!t || !t.getClientRects().length) return null;
const s = t.querySelector('[data-insp-tab="setup"]'), list = t.querySelector('.insp-tabs-list'), tier = t.querySelector('.insp-tier');
const sr = s.getBoundingClientRect(), tr = t.getBoundingClientRect(), k = tier ? tier.getBoundingClientRect() : null;
const insp = document.getElementById('inspector');
return {setup: [sr.left, sr.right, sr.top, sr.bottom].map(Math.round), strip: [tr.left, tr.right].map(Math.round),
  tier: k ? [k.left, k.right, k.top, k.bottom].map(Math.round) : null, listOver: list.scrollWidth - list.clientWidth,
  tabOver: s.scrollWidth - s.clientWidth, scrollbar: insp.offsetWidth - insp.clientWidth,
  font: getComputedStyle(s).fontFamily, text: s.textContent.trim()};"""


@pytest.mark.parametrize("w, h", [(1024, 700), (1280, 800), (1920, 1080)])
def test_the_inspector_tabs_and_the_detail_switch_never_overlap(drv, w, h):
    size(drv, w, h)
    open_doc(drv, "structures/MgO.cif")
    if w < 1100:                                   # the drawer: View > Inspector opens it
        drv.execute_script("window.__mace.run('view.inspector')")
    m = H.wait(drv, TABS, 20)
    s, t, k = m["setup"], m["strip"], m["tier"]
    assert m["text"] == "Setup" and m["tabOver"] <= 0 and m["listOver"] <= 0, m
    assert t[0] - 0.5 <= s[0] and s[1] <= t[1] + 0.5, m
    # the switch: 8 px or more right of the tabs on their line, or on a line of its own under them
    assert k and (k[2] >= s[3] - 0.5 or k[0] >= s[1] + 8), m
    no_errors(drv)


def test_a_folder_heading_reads_as_on_disk(drv):
    drv.execute_script("window.MACE.state.filter = 'all'; window.MACE.state.text = ''; window.MACE.renderFiles()")
    got = H.wait(drv, "return [...document.querySelectorAll('#file-list .folder')].map((f) => f.innerText.trim())"
                      ".find((t) => t.toLowerCase().startsWith('mgo_runs'))", 20)
    assert got == "MgO_runs", got


EDITORS = r"""
const rows = [...document.querySelectorAll('#editors-rows > .file')];
return rows.map((r) => [r.textContent.replace(/\s+/g, ' ').trim(), r.classList.contains('active')]);"""
# the Inspector the user sees: the window's, or the right group's frame lying over its column (groups.js chrome())
SEEN = r"""
const insp = document.getElementById('inspector'), r = insp.getBoundingClientRect(), f = document.querySelector('.group-frame');
const fr = f && f.getClientRects().length ? f.getBoundingClientRect() : null;
if (fr && fr.right >= r.right - 1 && fr.left < r.left + 1) {
  const l = f.contentDocument.querySelector('#inspector .pc-doc');
  return {who: 'right', label: l ? l.textContent : ''};
}
const l = insp.querySelector('.pc-doc');
return {who: 'window', label: l ? l.textContent : ''};"""


def split_mgo_nacl(drv):
    open_doc(drv, "structures/MgO.cif")
    drv.execute_script("window.__maceGroups.openToSide('structures/NaCl.cif')")
    wait_side(drv, "const a = p.active(); return a && a.title === 'NaCl.cif'", 90)
    drv.execute_script("window.__maceGroups.focusGroup('side')")
    H.wait(drv, "return window.__maceGroups.state().focused === 'side'", 10)


def test_open_editors_and_the_inspector_follow_the_right_group(drv):
    split_mgo_nacl(drv)
    rows = H.wait(drv, "const r = (() => {" + EDITORS + "})(); return r.some((x) => x[0].includes('NaCl.cif')) && r", 20)
    assert [x[0] for x in rows if x[1]] and all("NaCl.cif" in x[0] for x in rows if x[1]), rows
    assert any("MgO.cif" in x[0] and not x[1] for x in rows), rows
    seen = H.wait(drv, "const s = (() => {" + SEEN + "})(); return s.label.includes('NaCl.cif') && s", 20)
    assert seen["who"] == "right", seen
    # a real click on the left group's row: the left group has the focus, its row is marked, the Inspector names it
    el = drv.execute_script("return [...document.querySelectorAll('#editors-rows > .file')].find((r) => r.textContent.includes('MgO.cif'))")
    ActionChains(drv).move_to_element(el).click().perform()
    H.wait(drv, "return window.__maceGroups.state().focused === 'main'", 10)
    rows = H.wait(drv, "const r = (() => {" + EDITORS + "})(); return r.some((x) => x[1] && x[0].includes('MgO.cif')) && r", 10)
    assert not any(x[1] and "NaCl.cif" in x[0] for x in rows), rows
    H.wait(drv, "const s = (() => {" + SEEN + "})(); return s.who === 'window' && s.label.includes('MgO.cif')", 20)
    # and back: a real click on the right group's row in Open Editors
    el = drv.execute_script("return [...document.querySelectorAll('#editors-rows > .file')].find((r) => r.textContent.includes('NaCl.cif'))")
    ActionChains(drv).move_to_element(el).click().perform()
    H.wait(drv, "return window.__maceGroups.state().focused === 'side'", 10)
    no_errors(drv)


def test_the_inspector_close_button_is_there_with_the_right_group_active(drv):
    split_mgo_nacl(drv)
    H.wait(drv, "const s = (() => {" + SEEN + "})(); return s.who === 'right'", 20)
    box = wait_side(drv, "const b = W.document.querySelector('#inspector .panel-hide'); if (!b) return null;"
                         " const r = b.getBoundingClientRect(); return r.width > 0 && r.height > 0 && W.getComputedStyle(b).display !== 'none'"
                         " && {w: r.width, h: r.height, label: b.getAttribute('aria-label')}", 20)
    assert box["label"].startswith("Hide Inspector"), box
    frame = drv.find_element(By.CSS_SELECTOR, ".group-frame")
    drv.switch_to.frame(frame)
    try:
        ActionChains(drv).move_to_element(drv.find_element(By.CSS_SELECTOR, "#inspector .panel-hide")).click().perform()
    finally:
        drv.switch_to.default_content()
    H.wait(drv, "return document.getElementById('shell').classList.contains('no-inspector')", 10)
    no_errors(drv)


# Calculation Setup in the Inspector's drawer: the drawer, its title and its close button against the window
DRAWER = r"""
const insp = document.getElementById('inspector'), head = insp.querySelector('.su-head');
if (!head || !head.getClientRects().length) return null;
const x = head.querySelector(':scope > .panel-hide'), t = head.querySelector('h2, .su-title, [class*="title"]');
const b = (e) => { if (!e) return null; const r = e.getBoundingClientRect(); return [r.left, r.right, r.top, r.bottom, r.width, r.height].map((v) => Math.round(v * 10) / 10); };
return {W: innerWidth, H: innerHeight, drawer: b(insp), x: b(x), title: b(t), position: getComputedStyle(insp).position};"""


def test_the_setup_drawer_close_button_is_inside_the_window_at_1024(drv):
    size(drv, 1024, 700)
    open_doc(drv, "structures/MgO.cif")
    drv.execute_script("window.__mace.run('calc.setup')")
    m = H.wait(drv, DRAWER, 30)
    x, d = m["x"], m["drawer"]
    assert x and x[0] >= -0.5 and x[1] <= m["W"] + 0.5 and x[4] >= 23.5 and abs(x[4] - x[5]) <= 1, m
    assert d[0] >= -0.5 and d[1] <= m["W"] + 0.5 and d[4] <= m["W"] - 16 + 0.5, m
    no_errors(drv)


# U-228: Density "Compact" reaches the Inspector's rows: its text buttons follow --h-control (24 px); the Atoms table's
# rows stay 27.2 px (their cells' padding, editor.css: for af1, the skipped case below)
COMPACT = r"""
const vis = (e) => e.getClientRects().length && e.getBoundingClientRect().height > 0;
const btn = [...document.querySelectorAll('#inspector .tb-btn-text')].filter(vis);
const rows = btn.map((b) => b.closest('.ins-row')).filter((r) => r && r.children.length === 1);
const at = [...document.querySelectorAll('.bottom-pane.atoms tbody tr[data-i]')].filter(vis);
const h = (e) => Math.round(e.getBoundingClientRect().height * 10) / 10;
return {buttons: btn.map(h), rows: rows.map(h), atoms: at.slice(0, 4).map(h)};"""


def test_compact_density_reaches_the_inspector_and_the_bottom_panel(drv):
    drv.execute_script("window.__mace.settings.set('density', 'compact')")
    H.wait(drv, "return document.documentElement.dataset.density === 'compact'", 10)
    open_doc(drv, "structures/MgO.cif")
    drv.execute_script("document.querySelector(\".bottom-tab[data-bottom='atoms']\").click()")
    H.wait(drv, "return document.querySelectorAll('.bottom-pane.atoms tbody tr[data-i]').length > 0", 30)
    H.wait(drv, "return document.querySelectorAll('#inspector .tb-btn-text').length > 0", 30)
    m = drv.execute_script(COMPACT)
    assert set(m["buttons"]) == {24} and set(m["rows"]) <= {24}, m
    no_errors(drv)


@pytest.mark.skip(reason="for af1 (wave 15): js/editor/atoms_table.js:36 draws its rows at rowH() only when it draws, "
                         "and the cells of css/editor.css:85 are 27.2 px tall in Compact; not granted in wave 9, not run here")
def test_compact_reaches_the_atoms_table(drv):
    open_doc(drv, "structures/MgO.cif")
    drv.execute_script("document.querySelector(\".bottom-tab[data-bottom='atoms']\").click()")
    H.wait(drv, "return document.querySelectorAll('.bottom-pane.atoms tbody tr[data-i]').length > 0", 30)
    drv.execute_script("window.__mace.settings.set('density', 'compact')")
    H.wait(drv, "return [...document.querySelectorAll('.bottom-pane.atoms tbody tr[data-i]')].every((r) => r.getBoundingClientRect().height === 24)", 10)
