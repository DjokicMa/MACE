"""Accessibility gate (plan section 5.4), in headless Firefox through the real
`mace gui`.

* axe-core (axe-selenium-python, test-only) on every main screen and dialog,
  light and dark: no serious or critical WCAG 2 A/AA violation;
* a keyboard walkthrough: Tab reaches the menu bar, the explorer, the tab
  strip, the toolbar and the status bar, focus always moves (no trap), every
  dialog closes on Esc and gives focus back to what opened it;
* every icon-only button has an accessible name;
* the 3D views have a text alternative, and the atoms table is a keyboard stop;
* reduced motion (Firefox's ui.prefersReducedMotion) stops every animation;
* the logo is named "MACE" once per place, its decorative copies are hidden.

The token contrast check is tests/gui/test_tokens_contrast.py (no browser).
"""
import shutil
import sys
import time

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")
from selenium.webdriver.common.keys import Keys  # noqa: E402

sys.path.insert(0, str(H.REPO_ROOT / "tests"))

# The 3D views are WebGL canvases: axe cannot read them, and their text
# alternative is checked below (role and label on their containers).
AXE_EXCLUDE = [["#viewer-main canvas"], ["#viewer-before canvas"], ["#viewer-after canvas"], [".fm-view canvas"]]
AXE_OPTIONS = '{"runOnly": {"type": "tag", "values": ["wcag2a", "wcag2aa"]}}'


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("a11y")
    root = H.examples_copy(tmp)
    try:
        import plotly  # noqa: F401
        from test_gui_results import write_band
        (root / "results").mkdir()
        write_band(root / "results")
    except ImportError:
        pass
    _md_run(root / "md")
    (root / "bio").mkdir()                       # a protein for the Biomolecule panel (PDB entry 1P9I, CC0 1.0)
    shutil.copyfile(H.REPO_ROOT / "tests" / "data" / "builder_fetch" / "rcsb" / "1P9I.cif", root / "bio" / "1P9I.cif")
    a = U.start_app(tmp, root=root)
    try:
        yield a
    finally:
        U.stop_app(a)


def _md_run(folder):
    """A LAMMPS MD run (the committed h5-diamond-md fixture) stored in ``folder/materials.db``: the Properties tab's
    Thermo view (REVIEW-P1-A finding 23 (d): the axe gate opens it)."""
    import json
    from test_codes_lammps_read import assemble
    from mace.codes.lammps import extract, read
    from mace.database.materials import MaterialDatabase
    folder.mkdir()
    log = assemble("h5-diamond-md", folder / "h5-diamond-md")
    db = MaterialDatabase(str(folder / "materials.db"), str(folder / "structures.db"))
    mid = json.loads(log.with_suffix(".mace.json").read_text(encoding="utf-8"))["material_id"]
    db.create_material(mid, "X")
    cid = db.create_calculation(mid, read.Run(log).kind, input_file=str(log.with_suffix(".lmp")), work_dir=str(log.parent))
    extract.store(db, log, calc_id=cid)


@pytest.fixture
def fresh(app):
    # Calculation Setup left open by a test before re-renders the inspector when its preview lands
    app[0].execute_script("if (window.__mace.ctx().setupOpen) window.__mace.run('calc.setup')")
    U.reset(app[0])
    return app


def _axe(drv, label, include=None):
    axe_mod = pytest.importorskip("axe_selenium_python")
    axe = axe_mod.Axe(drv)
    axe.inject()
    ctx = {"exclude": AXE_EXCLUDE, **({"include": include} if include else {})}
    # axe over a full page on a loaded node can take longer than WebDriver's default 30 s for a script (F1-94)
    prev = drv.timeouts.script
    drv.set_script_timeout(120)
    try:
        res = drv.execute_async_script(
            "const done = arguments[arguments.length - 1];"
            f"axe.run({__import__('json').dumps(ctx)}, {AXE_OPTIONS}).then((r) => done(r), (e) => done({{error: String(e)}}))")
    finally:
        drv.set_script_timeout(prev)
    assert "error" not in res, res
    out = []
    for v in res["violations"]:
        if v.get("impact") not in ("serious", "critical"):
            continue
        nodes = [n["target"] for n in v["nodes"] if (v["id"], (n["target"] or [""])[-1]) not in KNOWN_OLD_AXE
                 and not _unreadable_background(v["id"], n)]
        if nodes:
            out.append((label, v["id"], v["impact"], nodes[:5]))
    return out


def _unreadable_background(rule, node):
    """axe-core 3.1.1 reads no CSS Color 4 value: a color-mix() background computes to
    color(srgb ...), which it reports as "#0NaN0NaN0NaN" with no ratio. Not a finding; the
    tests that show such a box measure its contrast themselves (_contrast)."""
    return rule == "color-contrast" and any("NaN" in str((c.get("data") or {}).get("bgColor", "")) for c in node.get("any", []))


def _contrast(drv, selector):
    """The WCAG contrast ratio of an element's text on the nearest background behind it,
    with every color resolved by the browser (a canvas reads color-mix() and color())."""
    return drv.execute_script("""const e = document.querySelector(arguments[0]); if (!e) return null;
        const c = document.createElement('canvas'); c.width = c.height = 1; const g = c.getContext('2d', {willReadFrequently: true});
        const rgba = (css) => { g.clearRect(0, 0, 1, 1); g.fillStyle = '#000'; g.fillStyle = css; g.fillRect(0, 0, 1, 1); return [...g.getImageData(0, 0, 1, 1).data]; };
        let b = e, bg = null;
        while (b) { const v = getComputedStyle(b).backgroundColor; const px = rgba(v); if (px[3] === 255 && v !== 'transparent') { bg = px; break; } b = b.parentElement; }
        bg = bg || [255, 255, 255, 255];
        const fg = rgba(getComputedStyle(e).color);
        const lum = (p) => { const f = (x) => { x /= 255; return x <= 0.03928 ? x / 12.92 : ((x + 0.055) / 1.055) ** 2.4; }; return 0.2126 * f(p[0]) + 0.7152 * f(p[1]) + 0.0722 * f(p[2]); };
        const a = lum(fg), z = lum(bg); return (Math.max(a, z) + 0.05) / (Math.min(a, z) + 0.05);""", selector)


def _theme(drv, theme):
    drv.execute_script("window.__mace.settings.set('theme', arguments[0])", theme)
    time.sleep(0.2)


# the page's requests in flight and the time of the last start or end (installed once per page)
NET_WATCH = ("if (!window.__a11yNet) { const n = window.__a11yNet = {busy: 0, t: 0}, f0 = window.fetch;"
             " window.fetch = (...a) => { n.busy++; n.t = performance.now();"
             " return f0(...a).finally(() => { n.busy--; n.t = performance.now(); }); }; }"
             "window.__a11yNet.t = performance.now()")
# the run: screens that are not a <dialog>: Calculation Setup is a panel, the Plot Gallery a document, Documentation
# a browser tab (the page's requests settle there)
NOT_A_DIALOG = {"run:calc.setup": "return !!window.__mace.ctx().setupOpen",
                "run:analysis.gallery": "const d = window.__mace.activeDoc(); return !!d && d.kind === 'gallery'",
                "run:help.docs": "return true"}


def _ready(drv, how):
    """The screen a run: step opened is scanned once it is up and settled, never after a fixed time (F456-110: a
    1 s sleep scanned the Slab dialog before its terminations came, on a loaded node): its dialog is open (or its
    panel, document or tab), a Builder dialog has drawn its first preview, and no request of the page has been in
    flight for 0.3 s."""
    H.wait(drv, NOT_A_DIALOG.get(how, "return !!document.querySelector('dialog[open]')"), 60)
    H.wait(drv, "const d = document.querySelector('dialog.builder-dialog[open]');"
                " return !d || 'previewN' in d.dataset || !!(d.querySelector('.bld-error') || {}).textContent", 60)
    H.wait(drv, "const n = window.__a11yNet; return n.busy === 0 && performance.now() - n.t > 300", 60)


def _close_dialogs(drv):
    drv.execute_script("document.querySelectorAll('dialog[open]').forEach((d) => d.close());"
                       "document.querySelectorAll('.menu').forEach((m) => m.remove());"
                       "if (window.__mace.palette && window.__mace.palette.isOpen && window.__mace.palette.isOpen()) window.__mace.palette.close()")


SCREENS = [
    ("welcome", None),
    ("structure", "open:structures/MgO.cif"),
    ("trajectory", "open:outputs/Ag2Br3_opt_unfinished.out"),
    ("database", "open:materials.db"),
    ("band", "open:results/mgo_band.BAND.DAT"),
    ("settings", "run:file.settings"),
    ("about", "run:help.about"),
    ("docs", "run:help.docs"),
    ("shortcuts", "run:help.shortcuts"),
    ("save-as", "run:file.saveAs"),
    ("new-structure", "run:file.new"),
    ("supercell", "run:build.supercell"),
    ("slab", "run:build.slab"),
    ("clean", "run:build.clean"),
    ("setup", "run:calc.setup"),
    ("tasks", "bottom:tasks"),
    ("menu", "menu:Build"),
    ("menu-window", "menu:Window"),
    # 1.1.6's dialogs and pickers
    ("element-colors", "run:view.elementColors"),
    ("legend", "run:file.exportLegend"),
    ("color-theme", "run:view.themePicker"),
    ("gallery", "run:analysis.gallery"),
    # an MD run's Thermo view in the Properties tab (its plots, the stored values and the frame player)
    ("md-thermo", "thermo:md/h5-diamond-md/job.log"),
    # the Biomolecule panel's switches, Edit Cell's radio group, the Trash (empty) (UXR-G3-17)
    ("biomolecule", "bio:bio/1P9I.cif"),
    ("edit-cell", "run:edit.editCell"),
    ("trash", "run:file.trash"),
]
# every theme a user can pick (View › Color Theme…; "system" is light or dark): light and dark on every
# screen, the others on the screens that show each kind of surface (and 1.1.6's dialogs)
THEMES = ["light", "dark", "hc-light", "hc-dark", "cvd", "sepia", "black",
          "catppuccin-mocha", "catppuccin-latte", "dracula", "gruvbox-dark", "nord", "one-dark",
          "solarized-dark", "solarized-light", "tokyo-night", "tokyo-night-storm"]
THEME_SCREENS = {"welcome", "structure", "band", "settings", "setup", "menu", "element-colors", "legend", "color-theme", "gallery"}
# axe-core 3.1.1 (what axe-selenium-python bundles) checks a combobox by ARIA 1.1, where it had to own a
# textbox and a listbox; the command search's <input role="combobox" aria-controls=listbox> is ARIA 1.2's
# pattern (no required children; axe-core 4 accepts it), so that one finding is not a defect
KNOWN_OLD_AXE = {("aria-required-children", 'input[role="combobox"]')}
NO_STRUCTURE = {"run:file.settings", "run:help.about", "run:help.docs", "run:help.shortcuts", "run:file.new",
                "run:view.themePicker", "run:analysis.gallery"}


# the CI gui-smoke job (repo data only) runs axe on these: light, dark and one high-contrast theme
SMOKE_THEMES = {"light", "dark", "hc-dark"}


@pytest.mark.parametrize("theme", [pytest.param(t, marks=pytest.mark.guismoke) if t in SMOKE_THEMES else t for t in THEMES])
def test_axe_finds_no_serious_violation(fresh, theme):
    drv, root = fresh[0], fresh[2]
    found = []
    for label, how in SCREENS:
        if theme not in ("light", "dark") and label not in THEME_SCREENS:
            continue
        _close_dialogs(drv)
        _theme(drv, theme)
        if how is None:
            drv.execute_script("window.__mace.closeAll()")
        elif how.startswith("open:"):
            path = how[5:]
            if not (root / path).exists():
                continue
            U.open_doc(drv, path, wait_atoms=path.endswith(".cif"))
            time.sleep(0.8)
        elif how.startswith("run:"):
            if how not in NO_STRUCTURE:
                U.open_doc(drv, "structures/MgO.cif")
            drv.execute_script(NET_WATCH)
            drv.execute_script("window.__mace.run(arguments[0])", how[4:])
            _ready(drv, how)
            if len(drv.window_handles) > 1:                     # help.docs opened GitHub in a tab
                main = drv.window_handles[0]
                for h in drv.window_handles[1:]:
                    drv.switch_to.window(h)
                    drv.close()
                drv.switch_to.window(main)
        elif how.startswith("bio:"):
            path = how[4:]
            if not (root / path).exists():
                continue
            # the Inspector shows the document's sections, not Calculation Setup (opened by the "setup" screen)
            drv.execute_script("if (window.__mace.ctx().setupOpen) window.__mace.run('calc.setup')")
            U.open_doc(drv, path)
            H.wait(drv, "return !!document.querySelector('#inspector .insp-section[data-key=bio] .bio .bio-strip')", 30)
            drv.execute_script("const s = document.querySelector('#inspector .insp-section[data-key=bio]');"
                               "if (s.classList.contains('collapsed')) s.querySelector('.insp-head').click();")
            H.wait(drv, "return !document.querySelector('#inspector .insp-section[data-key=bio]').classList.contains('collapsed')", 10)
        elif how.startswith("thermo:"):
            path = how[7:]
            if not (root / path).exists():
                continue
            U.open_doc(drv, path, wait_atoms=False)
            drv.execute_script("document.querySelector('.bottom-tab[data-bottom=properties]').click()")
            H.wait(drv, "return !!document.querySelector('.bottom-pane.properties [data-pview=thermo]')", 60)
            drv.execute_script("document.querySelector('.bottom-pane.properties [data-pview=thermo]').click()")
            H.wait(drv, "return [...document.querySelectorAll('.bottom-pane.properties .thm-chart')].length > 0 && "
                        "[...document.querySelectorAll('.bottom-pane.properties .thm-chart')].every((c) => "
                        "c.querySelector('.main-svg')) && !!document.querySelector('.bottom-pane.properties .thm-play')", 60)
        elif how.startswith("bottom:"):
            drv.execute_script("document.querySelector('.bottom-tab[data-bottom=\"' + arguments[0] + '\"]').click()", how[7:])
            time.sleep(0.3)
        elif how.startswith("menu:"):
            drv.execute_script(
                "const b = [...document.querySelectorAll('.menu-top')].find((x) => x.textContent === arguments[0]);"
                "b.dispatchEvent(new PointerEvent('pointerdown', {bubbles: true, button: 0}))", how[5:])
            time.sleep(0.3)
        U.shot(drv, f"a11y_{theme}_{label}")
        found += _axe(drv, label)
    _close_dialogs(drv)
    dump = __import__("os").environ.get("MACE_A11Y_DUMP")
    if dump:
        with open(f"{dump}_{theme}.json", "w") as fh:
            __import__("json").dump(found, fh, indent=1)
    assert not found, found


# The Builder dialogs' choice lists (role="listbox") while they have nothing to choose (F456-110: axe's "listitem"
# finding on the Slab dialog's "…" row, seen when the scan ran before the terminations came): the dialog, the list,
# and how its empty state is reached ("hold": every request of the page waits, so the list stays as it opens)
EMPTY_LISTS = [
    ("slab", "build.slab", "[data-k=terms]", "hold"),                   # "…" until the preview brings the terminations
    ("defect", "build.defect.vacancy", "[data-k=sites]", "hold"),       # "Finding the sites…"
    ("symmetrize", "build.symmetrize", "[data-k=sweep]", "hold"),       # "Asking spglib…"
    ("reduce", "build.crystal.reduce", ".br-list", "filter"),           # "No subgroup matches"
    ("crystal", "build.crystal.build", ".bc-pos", None),                # "Choose a space group"
]
HOLD_REQUESTS = ("window.__held = []; const f0 = window.__fetch0 = window.fetch;"
                 "window.fetch = (...a) => new Promise((ok, no) => window.__held.push(() => f0(...a).then(ok, no)))")
RELEASE_REQUESTS = "if (window.__fetch0) { window.fetch = window.__fetch0; delete window.__fetch0; (window.__held || []).splice(0).forEach((go) => go()); }"


@pytest.mark.guismoke
@pytest.mark.parametrize("label,command,listsel,how", EMPTY_LISTS, ids=[c[0] for c in EMPTY_LISTS])
def test_an_empty_choice_list_passes_axe(fresh, label, command, listsel, how):
    """A choice list with nothing to choose yet (or nothing that matches) shows one row that says so: a screen reader
    meets it as an unavailable option of the list, and axe finds nothing serious in the list (no list item outside
    a list)."""
    drv = fresh[0]
    _close_dialogs(drv)
    _theme(drv, "light")
    if label != "crystal":
        U.open_doc(drv, "structures/MgO.cif")
    lst = f"dialog.builder-dialog[open] {listsel}"
    try:
        if how == "hold":
            drv.execute_script(HOLD_REQUESTS)
        drv.execute_script("window.__mace.run(arguments[0])", command)
        if how == "filter":
            H.wait(drv, f"return document.querySelectorAll('{lst} li[data-n]').length > 0", 60)
            drv.execute_script("const f = document.querySelector('dialog.builder-dialog[open] .br-filter'); f.value = 'no such group';"
                               "f.dispatchEvent(new Event('input', {bubbles: true}))")
        H.wait(drv, f"const e = document.querySelector('{lst} .bld-empty'); return !!e && e.textContent.trim().length > 0", 60)
        U.shot(drv, f"a11y_empty_{label}")
        found = _axe(drv, label, include=[[lst]])
    finally:
        drv.execute_script(RELEASE_REQUESTS)
        _close_dialogs(drv)
    assert not found, found


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_axe_on_the_spin_orbit_section(fresh, theme):
    """Calculation Setup's spin-orbit coupling section (1.1.6): on (PbTe SP, an external basis
    and PBE0, the CLI's "SOC deck:" lines), off with the CLI's reason (OPT), and STUTSC grayed
    out with its reason (Hf)."""
    from test_setup_e2e import READY
    from test_setup_soc_api import HFO_CIF, PBTE_CIF
    from test_setup_soc_e2e import SOC_READY         # the external basis picked in the one Basis set row
    drv, root = fresh[0], fresh[2]
    d = root / "soc"
    if not d.is_dir():
        d.mkdir()
        (d / "PbTe.cif").write_text(PBTE_CIF)
        (d / "HfO.cif").write_text(HFO_CIF)
        drv.execute_script("window.MACE.loadFiles()")
        time.sleep(0.5)
    drv.execute_script("try { Object.keys(localStorage).filter((k) => k.startsWith('mace.gui.setup.')).forEach((k) => localStorage.removeItem(k)); } catch (e) {}")
    _theme(drv, theme)

    def ready():
        H.wait(drv, READY, 180)
        time.sleep(0.3)

    def setup(path, calc):
        U.open_doc(drv, path)
        if not drv.execute_script("return window.__mace.ctx().setupOpen"):
            drv.execute_script("window.__mace.run('calc.setup', {open: true})")
        H.wait(drv, "return !!document.querySelector('#inspector .setup')", 30)
        ready()
        if calc != drv.execute_script("return window.__mace.setup.state().calc"):
            drv.execute_script("document.querySelector(`#inspector .su-calc [data-calc='${arguments[0]}']`).click()", calc)
            ready()

    def soc_on():
        drv.execute_script("const s = document.querySelector('#sf-soc'); s.scrollIntoView({block: 'center'}); s.click()")
        H.wait(drv, "const s = window.__mace.setup.state(); return s.patches.soc === true && s.result && !s.busy && !s.pendingRun && s.result.soc.values.soc === true", 180)
        time.sleep(0.3)

    found = []
    setup("soc/PbTe.cif", "OPT")
    assert drv.execute_script("return !document.querySelector('#sf-soc') && !!document.querySelector('#inspector .sf-sec[data-sec=soc] .sf-note')")
    found += _axe(drv, "soc-off-opt")
    setup("soc/PbTe.cif", "SP")
    for fid, v in SOC_READY.items():
        import setup_dom as D
        drv.execute_script(D.SET, fid, v)
        ready()
    soc_on()
    assert drv.execute_script("return document.querySelectorAll('#su-soc-notes .su-soc-changes li').length") > 0
    drv.execute_script("document.querySelector('#su-soc-notes').scrollIntoView({block: 'center'})")
    U.shot(drv, f"a11y_{theme}_soc_on")
    found += _axe(drv, "soc-on-pbte")
    drv.execute_script("window.__mace.closeAll()")
    setup("soc/HfO.cif", "SP")
    soc_on()
    assert drv.execute_script("return [...document.querySelectorAll('#sf-soc_ecp option')].find((o) => o.textContent.startsWith('STUTSC')).disabled")
    found += _axe(drv, "soc-stutsc-hf")
    # the CLI's refusal (the defaults: an internal basis) in its tinted box, and the reason under STUTSC
    for sel in ("#su-soc-notes .su-soc-refusal p", '.sf-field[data-key="soc_ecp"] > .sf-grayed', '.sf-field[data-key="soc_ecp"] > .sf-help'):
        ratio = _contrast(drv, sel)
        assert ratio is not None and ratio >= 4.5, (theme, sel, ratio)
    drv.execute_script("window.__mace.closeAll()")
    assert not found, found


def test_icon_only_buttons_have_names(fresh):
    drv = fresh[0]
    U.open_doc(drv, "structures/MgO.cif")
    unnamed = drv.execute_script("""
      return [...document.querySelectorAll('button, [role=button]')].filter((b) => b.offsetParent !== null)
        .filter((b) => !b.textContent.trim())
        .filter((b) => !(b.getAttribute('aria-label') || b.getAttribute('title') || b.getAttribute('aria-labelledby')))
        .map((b) => b.outerHTML.slice(0, 160));""")
    assert not unnamed, unnamed


def _region(drv):
    return drv.execute_script("""
      const a = document.activeElement; if (!a || a === document.body) return 'body';
      for (const [sel, name] of [['#menubar', 'menubar'], ['#toolbar', 'toolbar'], ['.explorer, #explorer', 'explorer'],
                                 ['#doc-tabs', 'tabs'], ['.statusbar, #statusbar', 'status'], ['#inspector', 'inspector'],
                                 ['.bottom, #bottom', 'bottom'], ['.views', 'views']])
        if (a.closest(sel)) return name;
      return a.tagName.toLowerCase() + (a.id ? '#' + a.id : '');""")


@pytest.mark.guismoke
def test_tab_reaches_every_region_without_a_trap(fresh):
    drv = fresh[0]
    U.open_doc(drv, "structures/MgO.cif")
    # start the walk at the top of the page: Firefox resumes sequential focus
    # navigation from the selection/caret, which an earlier test can leave inside
    # the inspector; blur() alone keeps that starting point
    drv.execute_script("document.activeElement && document.activeElement.blur(); document.body.focus();"
                       "getSelection().collapse(document.body, 0)")
    seen, last, stuck = [], None, 0
    want = {"menubar", "toolbar", "explorer", "tabs", "status"}
    for _ in range(600):
        if want <= set(seen):
            break
        U.keys(drv, Keys.TAB)
        if not drv.execute_script("return document.hasFocus()"):
            # Tab past the last stop moves into the browser's own UI: the page wraps, no trap
            # and no ring to look at; the next Tabs come back to the top of the page
            last, stuck = None, 0
            continue
        el = drv.execute_script("return document.activeElement")
        stuck = stuck + 1 if el == last else 0
        assert stuck < 3, f"focus stuck on {drv.execute_script('return document.activeElement.outerHTML.slice(0, 120)')}"
        last = el
        seen.append(_region(drv))
        # a visible focus indicator: the element looks different focused than not
        # an element a re-render replaced meanwhile (detached) has no ring to compare: not a finding
        # the ring check once more after a moment when the first look races a re-render or a transition
        for _try in range(2):
            ring = drv.execute_script("""const a = document.activeElement; if (!a || a === document.body || !a.isConnected) return true;
              const look = () => { const cs = getComputedStyle(a); return [cs.outlineStyle, cs.outlineWidth, cs.outlineColor,
                cs.boxShadow, cs.backgroundColor, cs.borderColor, cs.color].join('|'); };
              const on = look(); a.blur(); const off = look(); a.focus();
              return on !== off;""")
            if ring:
                break
            time.sleep(0.15)
        assert ring, drv.execute_script("return document.activeElement.outerHTML.slice(0, 160)")
    for region in ("menubar", "toolbar", "explorer", "tabs", "status"):
        assert region in seen, (region, sorted(set(seen)))
    # and back with Shift+Tab: focus moves too
    before = drv.execute_script("return document.activeElement")
    U.keys(drv, Keys.SHIFT, Keys.TAB)
    assert drv.execute_script("return document.activeElement") != before


DIALOG_COMMANDS = ["file.settings", "help.about", "help.docs", "help.shortcuts", "help.tunnel", "file.saveAs",
                   "file.new", "build.supercell", "build.slab", "build.symmetrize", "build.clean", "edit.editCell"]


@pytest.mark.parametrize("cmd", [pytest.param(c, marks=pytest.mark.guismoke) if c == "file.settings" else c for c in DIALOG_COMMANDS])
def test_every_dialog_closes_on_esc_and_returns_focus(fresh, cmd):
    drv = fresh[0]
    U.open_doc(drv, "structures/MgO.cif")
    drv.execute_script("document.getElementById('theme-btn').focus()")
    drv.execute_script("window.__mace.run(arguments[0])", cmd)
    H.wait(drv, "return document.querySelector('dialog[open]') !== null", 15)
    main = drv.window_handles[0]
    for h in drv.window_handles[1:]:
        drv.switch_to.window(h)
        drv.close()
    drv.switch_to.window(main)
    time.sleep(0.3)
    inside = drv.execute_script("const d = document.querySelector('dialog[open]'); return d.contains(document.activeElement)")
    assert inside, cmd
    U.keys(drv, Keys.ESCAPE)
    H.wait(drv, "return document.querySelector('dialog[open]') === null", 10)
    assert drv.execute_script("return document.activeElement.id") == "theme-btn", cmd
    U.no_errors(drv)


def test_3d_views_have_a_text_alternative_and_the_atoms_table_is_a_stop(fresh):
    drv = fresh[0]
    U.open_doc(drv, "structures/MgO.cif")
    label = drv.execute_script("return document.getElementById('viewer-main').closest('.viewer-wrap').getAttribute('aria-label')")
    assert "MgO" in label and "Fm-3m" in label and "4.212" in label and "Atoms tab" in label, label
    assert drv.execute_script("return document.querySelector('.bottom-tab[data-bottom=\"atoms\"]').offsetParent !== null")
    drv.execute_script("document.querySelector('.bottom-tab[data-bottom=\"atoms\"]').focus()")
    U.keys(drv, Keys.ENTER)
    assert drv.execute_script("return document.querySelector('.bottom-tab.active').dataset.bottom") == "atoms"
    U.open_doc(drv, "outputs/Ag2Br3_opt_unfinished.out", wait_atoms=False)
    H.wait(drv, "const h = document.getElementById('opt-viewers'); return h && h.getAttribute('role') === 'img'", 30)
    assert "Optimization" in drv.execute_script("return document.getElementById('opt-viewers').getAttribute('aria-label')")


def test_logo_is_named_once_per_place(fresh):
    drv = fresh[0]
    drv.execute_script("window.__mace.closeAll()")
    time.sleep(0.3)
    brand = drv.execute_script("""const b = document.querySelector('.brand-mark');
      return [b.getAttribute('role'), b.getAttribute('aria-label'), b.querySelector('img').getAttribute('alt'),
              b.querySelector('svg').getAttribute('aria-hidden'), b.querySelector('img').naturalWidth]""")
    assert brand[:4] == ["img", "MACE", "", "true"] and brand[4] > 0, brand
    imgs = drv.execute_script("""return [...document.querySelectorAll('.welcome-logo img')]
      .map((i) => [i.alt, i.naturalWidth, getComputedStyle(i).display !== 'none'])""")
    assert [i[0] for i in imgs] == ["MACE", "MACE"] and all(i[1] > 0 for i in imgs)
    assert sum(1 for i in imgs if i[2]) == 1                     # one per theme is shown


def test_reduced_motion_stops_every_animation(tmp_path):
    root = H.examples_copy(tmp_path)
    proc, base, _ = H.start_server(root, tmp_path / "xdg", MACE_GUI_TEST_HOOKS="1")
    drv = None
    try:
        drv = H.firefox(prefs={"ui.prefersReducedMotion": 1})
        H.load(drv, base)
        assert drv.execute_script("return matchMedia('(prefers-reduced-motion: reduce)').matches")
        U.open_doc(drv, "structures/MgO.cif")
        drv.execute_script("window.__mace.run('build.supercell')")
        time.sleep(0.5)
        long = drv.execute_script("""
          const out = [];
          for (const el of document.querySelectorAll('*')) {
            const cs = getComputedStyle(el);
            const t = Math.max(...cs.transitionDuration.split(',').map(parseFloat));
            const a = cs.animationName !== 'none' ? Math.max(...cs.animationDuration.split(',').map(parseFloat)) : 0;
            if (t > 0.01 || a > 0.01) out.push(el.tagName + '.' + el.className + ' ' + cs.transitionDuration + ' ' + cs.animationDuration);
          }
          return out.slice(0, 10);""")
        assert not long, long
        # Settings › Reduce motion › Off ("full") overrides the OS for those who want it
        drv.execute_script("window.__mace.settings.set('reduceMotion', 'off')")
        time.sleep(0.2)
        assert drv.execute_script("return document.documentElement.dataset.motion") == "full"
    finally:
        if drv is not None:
            drv.quit()
        proc.terminate()
        proc.wait(timeout=10)
