"""In Firefox and Chromium at 1280x800: what a few screens of the Database view, the plots, Settings and the Explorer
show, and that a screen reader is told the same (axe-core's rules on each screen):

* Settings › Files and data: "Custom number of days" cannot be typed in while "Empty the trash" is not "after a
  number of days", and its dimmed label reads at 4.5:1 or more in Light, Catppuccin Latte and Colorblind Safe;
* the Build tab of a Database material not saved from the Builder: the neutral sentence, not an error;
* the transport plot's y-axis title stays inside the figure for every quantity, the unit included;
* an IR spectrum whose drawn curve is zero everywhere says so in the plot;
* Explorer › Recent: a file below the four folder levels the Explorer lists is not "Missing"; one that is gone is;
* the keymap, the Quick Open list with selected files, an empty History list and the Update Database grid: no
  aria-required-children, aria-required-parent or aria-allowed-attr finding;
* a calculation page, the Welcome page, the material timeline and the status bar: no heading-order or
  aria-allowed-role finding;
* an optimization run's axis triad sits on its 3D view, clear of the toolbar's controls under it.

Real files: examples/gui (its materials.db, MgO.cif, the unfinished Ag2Br3 optimization) and the example suite's
diamond TRANSPORT and FREQ runs. Captures (MACE_GUI_SHOTS) are taken before each check."""
import lzma
import shutil

import pytest

import guiharness as H
import p4util as U
import test_uxr2_q_guard_e2e as G
from test_uxr2_r2_cells_link_e2e import frames

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")

SUITE = H.REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond"
ZERO_IR = "Every IR intensity in this spectrum is zero"
QUANTITIES = ("SEEBECK", "SIGMA", "SIGMAS", "KAPPA", "TDF", "pf", "kappa_e", "zt", "lorenz", "sigma_tau", "pf_tau")
DEEP = "deep/l1/l2/l3/l4"
#: the themes the readable-label check runs in: Light and the two of lowest text contrast (css/tokens.css)
LOW = ("light", "catppuccin-latte", "cvd")
RULES = ["aria-required-children", "aria-required-parent", "aria-allowed-attr", "aria-allowed-role", "heading-order"]
# axe-core 3.1.1 (axe-selenium-python's) reads a combobox by ARIA 1.1, where a text input may not take that role;
# ARIA 1.2 allows it (test_a11y_e2e.py KNOWN_OLD_AXE): the command search's input is not a finding
OLD_AXE = {("aria-allowed-role", 'input[type="text"]')}


@pytest.fixture(scope="module", params=G.BROWSERS)
def app(request, tmp_path_factory):
    if not (SUITE / "TRANSPORT").is_dir():
        pytest.skip("examples/suite not present")
    tmp = tmp_path_factory.mktemp(f"shown_{request.param}")
    a = G.start(tmp, request.param, width=1280, height=800)
    H.set_viewport(a.drv, 1280, 800)          # the page itself 1280x800, as the review measured (not the window)
    for folder in ("TRANSPORT", "FREQ"):
        (a.root / folder).mkdir()
        for f in (SUITE / folder).iterdir():
            name = f.name[:-3] if f.name.endswith(".xz") else f.name
            (a.root / folder / name).write_bytes(lzma.decompress(f.read_bytes()) if f.name.endswith(".xz") else f.read_bytes())
    (a.root / DEEP).mkdir(parents=True)
    shutil.copyfile(a.root / "structures" / "MgO.cif", a.root / DEEP / "MgO.cif")
    a.drv.execute_async_script("const done = arguments[0]; window.MACE.loadFiles().then(() => done(1), () => done(0))")
    H.wait(a.drv, "return !!window.MACE.fileByPath('TRANSPORT/diamond_transport.KAPPA.DAT')", 30)
    try:
        yield a
    finally:
        G.stop(a)


@pytest.fixture
def page(app):
    drv = app.drv
    drv.execute_script("document.querySelectorAll('dialog[open]').forEach((d) => d.close()); window.__mace.closeAll();"
                       "window.__mace.settings.set('theme', 'light')")
    return drv


def theme(drv, name):
    drv.execute_script("window.__mace.settings.set('theme', arguments[0])", name)
    H.wait(drv, "return document.documentElement.dataset.theme === arguments[0]", 10, name)
    frames(drv, 3)


def shots(drv, name, themes=("light", "dark", "catppuccin-latte")):
    for t in themes:
        theme(drv, t)
        U.shot(drv, f"{name}__{t}_{drv.name}")
    theme(drv, "light")


def axe(drv, include, rules=RULES):
    """axe-core's findings of ``rules`` inside ``include``: [(rule, impact, targets)]."""
    mod = pytest.importorskip("axe_selenium_python")
    a = mod.Axe(drv)
    a.inject()
    prev = drv.timeouts.script
    drv.set_script_timeout(120)
    try:
        res = drv.execute_async_script(
            "const done = arguments[arguments.length - 1];"
            "axe.run({include: arguments[0]}, {runOnly: {type: 'rule', values: arguments[1]}})"
            ".then((r) => done(r.violations.map((v) => [v.id, v.impact, v.nodes.map((n) => n.target)])), (e) => done(String(e)))",
            include, list(rules))
    finally:
        drv.set_script_timeout(prev)
    assert isinstance(res, list), res
    return [[rule, impact, [t for t in targets if (rule, t[-1]) not in OLD_AXE]] for rule, impact, targets in res
            if [t for t in targets if (rule, t[-1]) not in OLD_AXE]]


# ---------------------------------------------------------------- Settings › Files and data
LABEL_RATIO = """const l = document.querySelector('#settings [data-row="files.trashDays"] > label');
  const c = document.createElement('canvas').getContext('2d');
  const px = (css) => { c.clearRect(0, 0, 1, 1); c.fillStyle = '#000'; c.fillStyle = css; c.fillRect(0, 0, 1, 1); return [...c.getImageData(0, 0, 1, 1).data]; };
  let b = l, bg = null, op = 1;
  while (b) { const s = getComputedStyle(b); op *= Number(s.opacity); const p = px(s.backgroundColor); if (p[3] === 255) { bg = p; break; } b = b.parentElement; }
  bg = bg || px(getComputedStyle(document.body).backgroundColor);
  let fg = px(getComputedStyle(l).color); const al = fg[3] / 255 * op; fg = fg.map((v, i) => i < 3 ? v * al + bg[i] * (1 - al) : 255);
  const lum = (p) => { const f = (x) => { x /= 255; return x <= 0.03928 ? x / 12.92 : ((x + 0.055) / 1.055) ** 2.4; }; return 0.2126 * f(p[0]) + 0.7152 * f(p[1]) + 0.0722 * f(p[2]); };
  const a = lum(fg), z = lum(bg); return (Math.max(a, z) + 0.05) / (Math.min(a, z) + 0.05);"""


def days_row(drv):
    return drv.execute_script("""const r = document.querySelector('#settings [data-row="files.trashDays"]');
        return r && {off: r.classList.contains('off'), disabled: r.querySelector('input').disabled}""")


def test_custom_days_is_disabled_until_chosen_and_its_dimmed_label_reads(page):
    drv = page
    drv.execute_script("window.__mace.settings.set('files.trashRetention', '')")
    G.open_settings(drv, "files")
    H.wait(drv, "return !!document.querySelector('#settings [data-row=\"files.trashDays\"]')", 10)
    drv.execute_script("document.querySelector('#settings [data-row=\"files.trashDays\"]').scrollIntoView({block: 'center'})")
    shots(drv, "set_files_days_off", ("light", "dark") + LOW[1:])
    ratios = {}
    for t in LOW:
        theme(drv, t)
        ratios[t] = round(drv.execute_script(LABEL_RATIO), 2)
    theme(drv, "light")
    assert days_row(drv) == {"off": True, "disabled": True}
    assert all(r >= 4.5 for r in ratios.values()), ratios
    drv.execute_script("window.__mace.settings.set('files.trashRetention', 'days')")
    H.wait(drv, "const r = document.querySelector('#settings [data-row=\"files.trashDays\"]'); return r && !r.classList.contains('off')", 10)
    assert days_row(drv) == {"off": False, "disabled": False}
    U.shot(drv, f"set_files_days_on__light_{drv.name}")
    drv.execute_script("window.__mace.settings.set('files.trashRetention', '')")
    H.wait(drv, "const r = document.querySelector('#settings [data-row=\"files.trashDays\"]'); return r && r.querySelector('input').disabled", 10)
    U.no_errors(drv)


# ---------------------------------------------------------------- the Build tab of a Database material
def test_a_material_not_saved_from_the_builder_gets_the_neutral_sentence(page):
    drv = page
    U.open_doc(drv, "materials.db", wait_atoms=False)
    H.wait(drv, "return !!document.querySelector('#tab-db .dbv-tr[data-id=\"Si\"]')", 60)
    drv.execute_script("document.querySelector('#tab-db .dbv-tr[data-id=\"Si\"]').click()")
    H.wait(drv, "return window.__mace.ctx().selectedMaterial", 30)
    drv.execute_script("document.querySelector('.bottom-tab[data-bottom=\"build\"]').click()")
    H.wait(drv, "const b = document.querySelector('.bottom-pane.build'); return b && !!b.querySelector('.bt-none, .bt-msg.err')", 30)
    shots(drv, "db_bottom_build")
    got = drv.execute_script("""const b = document.querySelector('.bottom-pane.build');
        return {none: [...b.querySelectorAll('.bt-none p')].map((p) => p.textContent), err: !!b.querySelector('.bt-msg.err'),
                role: b.querySelector('.bt-none') && b.querySelector('.bt-none').getAttribute('role')}""")
    assert got == {"none": ["No build record: Si was not saved from the Builder.",
                            "The Build tab applies to structures made with the Builder, and materials saved from one."],
                   "err": False, "role": "status"}, got
    U.no_errors(drv)


# ---------------------------------------------------------------- the transport plot's y axis
def test_every_transport_y_title_stays_inside_its_figure(page):
    drv = page
    U.open_doc(drv, "TRANSPORT/diamond_transport.KAPPA.DAT", wait_atoms=False)
    H.wait(drv, "const v = window.__mace.plotView; const s = v && v.state(); return !!(s && s.drawn && s.transport)", 60)
    shots(drv, "pl_transport_kappa")
    out = {}
    on = drv.execute_script("return [...document.querySelectorAll('#inspector .po-tq button')]"
                            ".filter((b) => !b.disabled && b.getAttribute('aria-disabled') !== 'true').map((b) => b.dataset.tquantity)")
    assert {"KAPPA", "kappa_e", "SIGMAS", "TDF"} <= set(on), on
    for q in [x for x in QUANTITIES if x in on]:
        drv.execute_script("document.querySelector(`#inspector .po-tq [data-tquantity='${arguments[0]}']`).click()", q)
        H.wait(drv, "const v = window.__mace.plotView; const s = v && v.state(); return s.drawn && s.transport.quantity === arguments[0]"
                    " && !!v.el().querySelector('.g-ytitle text')", 60, q)
        out[q] = drv.execute_script("""const el = window.__mace.plotView.el(), t = el.querySelector('.g-ytitle').getBoundingClientRect(),
            p = el.getBoundingClientRect(); return {inside: t.top >= p.top - 0.5 && t.bottom <= p.bottom + 0.5 && t.left >= p.left - 0.5,
            title: el.layout.yaxis.title.text, t: [Math.round(t.top), Math.round(t.bottom)], p: [Math.round(p.top), Math.round(p.bottom)]}""")
    assert not [q for q, r in out.items() if not r["inside"]], out
    assert out["KAPPA"]["title"] == "Thermal coefficient κ<sub>0</sub> (W m<sup>−1</sup> K<sup>−1</sup>)", out["KAPPA"]
    U.no_errors(drv)


# ---------------------------------------------------------------- an IR spectrum that is zero everywhere
def test_an_ir_spectrum_whose_drawn_curve_is_zero_says_so(page):
    drv = page
    U.open_doc(drv, "FREQ/diamond_freq_IRSPEC.DAT", wait_atoms=False)
    H.wait(drv, "const v = window.__mace.plotView; const s = v && v.state(); return !!(s && s.drawn)", 60)
    shots(drv, "pl_ir")
    note = drv.execute_script("""const el = window.__mace.plotView.el();
        return {layout: (el.layout.annotations || []).map((a) => a.text), shown: [...el.querySelectorAll('.annotation-text')].map((t) => t.textContent)}""")
    assert note == {"layout": [ZERO_IR], "shown": [ZERO_IR]}, note
    U.open_doc(drv, "FREQ/diamond_freq_RAMSPEC.DAT", wait_atoms=False)
    H.wait(drv, "const v = window.__mace.plotView; const s = v && v.state(); return !!(s && s.drawn) && window.__mace.doc().path.endsWith('RAMSPEC.DAT')", 60)
    assert ZERO_IR not in drv.execute_script("return (window.__mace.plotView.el().layout.annotations || []).map((a) => a.text).join()")
    U.no_errors(drv)


# ---------------------------------------------------------------- Explorer › Recent
def test_a_deep_recent_file_that_exists_is_not_missing(page):
    drv = page
    there, gone = f"{DEEP}/MgO.cif", f"{DEEP}/Gone.cif"
    drv.execute_script("window.__mace.profile.setRecentFiles(arguments[0].map((p) => ({path: p, t: Date.now(), pinned: false})))", [there, gone])
    drv.execute_async_script("const done = arguments[0]; window.MACE.loadFiles().then(() => { window.__mace.renderRecent(); done(1); }, (e) => done(e.message))")
    H.wait(drv, "const b = document.querySelector(`#recent-files [data-recent='${arguments[0]}']`); return b && b.classList.contains('missing')", 15, gone)
    shots(drv, "ex_recent_deep")
    rows = drv.execute_script("return [...document.querySelectorAll('#recent-files [data-recent]')].map((b) => [b.dataset.recent, b.classList.contains('missing')])")
    assert rows == [[there, False], [gone, True]], rows
    # the chip of a file the listing does not hold: the neutral one (no white letters on no fill)
    chip = drv.execute_script("""const k = document.querySelector(`#recent-files [data-recent='${arguments[0]}'] .kb`);
        const s = getComputedStyle(k); return {cls: k.className, bg: s.backgroundColor, color: s.color}""", there)
    assert chip["cls"] == "kb none" and chip["bg"] in ("rgba(0, 0, 0, 0)", "transparent"), chip
    assert not drv.execute_script("return !!window.MACE.fileByPath(arguments[0])", there)          # below the listed depth
    drv.execute_script("window.__mace.profile.setRecentFiles([])")
    U.no_errors(drv)


# ---------------------------------------------------------------- what a screen reader is told
def test_the_keymap_quick_open_history_and_update_database_have_their_roles(page):
    drv = page
    found = {}
    G.open_settings(drv, "keyboard")
    H.wait(drv, "return document.querySelectorAll('#settings .km-row').length > 5", 20)
    U.shot(drv, f"set_keyboard__light_{drv.name}")
    found["keyboard"] = axe(drv, [["#settings"]])
    drv.execute_script("document.querySelectorAll('dialog[open]').forEach((d) => d.close())")
    # two files selected in the Explorer, then Quick Open
    drv.execute_script("""for (const p of ['structures/MgO.cif', 'structures/NaCl.cif']) {
        const b = document.querySelector(`#file-list .file[data-path='${p}']`);
        b.dispatchEvent(new MouseEvent('click', {bubbles: true, ctrlKey: true, metaKey: true})); }""")
    H.wait(drv, "return document.querySelectorAll('#file-list .file.msel').length === 2", 10)
    drv.execute_script("window.__mace.run('file.quickOpen')")
    H.wait(drv, "return !!document.querySelector('dialog#palette[open] input')", 10)
    drv.execute_script("const i = document.querySelector('dialog#palette input'); i.value = 'MgO'; i.dispatchEvent(new Event('input', {bubbles: true}))")
    H.wait(drv, "return document.querySelectorAll('#pal-list [role=option]').length > 0", 10)
    U.shot(drv, f"ex_quick_open__light_{drv.name}")
    found["quick_open"] = axe(drv, [["body"]])
    drv.execute_script("document.querySelectorAll('dialog[open]').forEach((d) => d.close())")
    # History of a file MACE never replaced: the empty list
    U.open_doc(drv, "structures/MgO.cif")
    drv.execute_script("window.__mace.run('file.history')")
    H.wait(drv, "const l = document.querySelector('dialog[open] .hist-list'); return l && l.children.length > 0", 20)
    U.shot(drv, f"ex_history__light_{drv.name}")
    found["history"] = axe(drv, [["dialog[open]"]])
    drv.execute_script("document.querySelectorAll('dialog[open]').forEach((d) => d.close())")
    # Update Database as it opens (before its preview) and with its preview
    drv.execute_script("window.__mace.run('db.build')")
    H.wait(drv, "return !!document.querySelector('dialog#db-build[open] .dbb-rows')", 20)
    found["db_build_open"] = axe(drv, [["dialog#db-build"]])
    H.wait(drv, "return !/Reading/.test(document.querySelector('#db-build .dbb-pnote').textContent)", 60)
    U.shot(drv, f"db_build_dialog__light_{drv.name}")
    found["db_build_read"] = axe(drv, [["dialog#db-build"]])
    drv.execute_script("document.querySelectorAll('dialog[open]').forEach((d) => d.close())")
    assert not {k: v for k, v in found.items() if v}, found
    U.no_errors(drv)


def test_a_calculation_page_the_welcome_page_the_timeline_and_the_status_bar_have_their_roles(page):
    drv = page
    found = {}
    U.shot(drv, f"ex_welcome__light_{drv.name}")
    found["welcome"] = axe(drv, [["#tab-welcome"], ["#statusbar"]])
    U.open_doc(drv, "materials.db", wait_atoms=False)
    H.wait(drv, "return !!document.querySelector('#tab-db .dbv-tr[data-id=\"Si\"]')", 60)
    drv.execute_script("window.__mace.dbView.openMaterial('Si')")
    H.wait(drv, "return !!document.querySelector('#tab-db .dbx-view[data-view=material]:not([hidden]) [data-calc]')", 30)
    drv.execute_script("const b = document.querySelector('#tab-db .dbx-view[data-view=material] [data-mode=\"timeline\"]'); if (b) b.click()")
    H.wait(drv, "return !!document.querySelector('#tab-db .dbm-time .dbm-bar')", 20)
    U.shot(drv, f"db_material_timeline__light_{drv.name}")
    found["timeline"] = axe(drv, [["#tab-db"]])
    cid = drv.execute_script("return document.querySelector('#tab-db .dbx-view[data-view=material] [data-calc]').dataset.calc")
    drv.execute_script("window.__mace.dbView.openCalc(arguments[0])", cid)
    H.wait(drv, "return !!document.querySelector('#tab-db .dbx-view[data-view=calc]:not([hidden]) [data-tab]')", 30)
    for tab in ("Results", "Settings", "Provenance"):
        drv.execute_script("document.querySelector(`#tab-db .dbx-view[data-view=calc] [data-tab='${arguments[0]}']`).click()", tab)
        H.wait(drv, "return document.querySelector('#tab-db .dbc-body').getAttribute('aria-label') === arguments[0]", 20, tab)
        U.shot(drv, f"db_calc_{tab.lower()}__light_{drv.name}")
        found[f"calc_{tab}"] = axe(drv, [["#tab-db"]])
    assert not {k: v for k, v in found.items() if v}, found
    U.no_errors(drv)


# ---------------------------------------------------------------- an optimization run's axis triad
def test_the_optimization_view_s_axis_triad_sits_on_the_3d_view(page):
    drv = page
    drv.execute_script("window.__mace.settings.set('showAxes', true)")
    U.open_doc(drv, "outputs/Ag2Br3_opt_unfinished.out", wait_atoms=False)
    H.wait(drv, "const t = document.getElementById('axis-triad-opt'); return !!(t && t.getClientRects().length && t.innerHTML)", 60)
    shots(drv, "tr_opt_triad", ("light", "dark"))
    got = drv.execute_script("""const t = document.getElementById('axis-triad-opt').getBoundingClientRect();
        const v = document.getElementById('opt-viewers').getBoundingClientRect();
        const hit = [...document.querySelectorAll('#tab-opt .viewer-wrap :is(button, input, select, label)')]
          .filter((e) => !e.closest('#opt-viewers') && e.getClientRects().length).map((e) => [e, e.getBoundingClientRect()])
          .filter(([e, r]) => r.left < t.right && r.right > t.left && r.top < t.bottom && r.bottom > t.top).map(([e]) => e.id || e.className || e.tagName);
        return {inside: t.left >= v.left - 0.5 && t.bottom <= v.bottom + 0.5, hit}""")
    assert got == {"inside": True, "hit": []}, got
    U.no_errors(drv)
