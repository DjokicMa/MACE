"""Sitting SF2c of UXR2-SF2: the small rows of the Setup pane. Row 4 (U-013, G1-13): with no document that holds a
structure (the pane beside Workflows, Jobs, Batch) the pane asks for one and offers no button; with a structure Setup
cannot read from a file it offers Save As CIF. Row 9 (U-020, G1b-29): the pane's title is one line. Row 10 (U-021,
G1-21): after a click on a calculation the chosen cell has the focus. Row 11 (U-016 j, G1-35): the Atom writing list
shows its entry whole or cut with its text as its title. Row 7 (U-014 a to c, G1-22): the Charged system section's
note, its switch, the command line's flag only in the tooltip. The vanished rows: no "settings key" text in the pane.
Run in Firefox and Chromium (``MACE_GUI_BROWSER``)."""
import pytest

import guiharness as H
import p4util as U
import setup_dom as D
from test_setup_code_switch import open_setup

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")
from selenium.webdriver.common.by import By  # noqa: E402

MGO = "structures/MgO.cif"
OPT = "outputs/Ag2Br3_opt_unfinished.out"
NO_STRUCTURE = "Open a structure, a finished output or an input to set up a calculation."
NOT_A_FILE = "A new calculation needs this structure as a CIF. Save it as CIF?"
CHARGED_NOTE = "Net charge, ion charges and starting spins."
EMPTY = """const e = document.querySelector('#inspector .setup .su-empty');
    return e && {text: e.querySelector('p').textContent.trim(),
      buttons: [...e.querySelectorAll('button')].map((b) => [b.dataset.act || b.dataset.cmd || '', b.textContent.trim()])}"""
IDLE = "const s = window.__mace.setup.state(); return !!s && !!s.result && !s.busy && !s.pendingRun"


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("sf2_small")
    site = tmp / "site.toml"
    site.write_text("")
    a = U.start_app(tmp, width=1280, height=800, MACE_SITE_CONFIG=str(site))
    try:
        yield a
    finally:
        U.stop_app(a)


def _setup_open(drv):
    drv.execute_script("if (!document.querySelector('#inspector .setup')) window.__mace.run('calc.setup', {open: true})")
    H.wait(drv, "return !!document.querySelector('#inspector .setup')", 30)


def test_beside_a_view_the_pane_asks_for_a_structure_and_offers_no_button(app):
    drv = app[0]
    U.reset(drv, 1280, 800)
    drv.execute_script("window.__mace.run('view.workflows')")
    H.wait(drv, "const a = window.__mace.activeDoc(); return !!a && a.kind === 'workflows'", 30)
    _setup_open(drv)
    got = H.wait(drv, EMPTY, 30)
    assert got == {"text": NO_STRUCTURE, "buttons": []}, got
    U.no_errors(drv)


def test_a_structure_setup_cannot_read_from_a_file_offers_save_as_cif(app):
    drv = app[0]
    U.reset(drv, 1280, 800)
    U.open_doc(drv, OPT, wait_atoms=False)
    drv.execute_script("window.__mace.run('analysis.compareInput')")
    H.wait(drv, "return /vs its input/.test((window.__mace.activeDoc() || {}).title || '')", 60)
    _setup_open(drv)
    got = H.wait(drv, EMPTY, 30)
    assert got == {"text": NOT_A_FILE, "buttons": [["saveAsCif", "Save As CIF…"]]}, got
    U.no_errors(drv)


def test_the_title_is_one_line(app):
    drv = app[0]
    U.reset(drv, 1280, 800)
    open_setup(drv, MGO)
    got = drv.execute_script("""const t = document.querySelector('#inspector .su-title'), c = getComputedStyle(t);
        document.querySelector('#inspector .setup').style.width = '150px';
        const r = t.getBoundingClientRect(), h = parseFloat(c.fontSize);
        const out = {ws: c.whiteSpace, ov: c.overflowX, to: c.textOverflow, mw: c.minWidth, lines: Math.round(r.height / (h * 1.2))};
        document.querySelector('#inspector .setup').style.width = ''; return out""")
    assert got == {"ws": "nowrap", "ov": "hidden", "to": "ellipsis", "mw": "0px", "lines": 1}, got
    U.no_errors(drv)


def test_a_clicked_calculation_has_the_focus(app):
    drv = app[0]
    U.reset(drv, 1280, 800)
    open_setup(drv, "outputs/Si_sp.out")           # ELASTIC follows a finished SP or OPT run
    drv.find_element(By.CSS_SELECTOR, "#inspector .su-calc [data-calc='SP']").click()
    H.wait(drv, "const s = window.__mace.setup.state(); return s.calc === 'SP' && !s.busy && !s.pendingRun", 120)
    drv.find_element(By.CSS_SELECTOR, "#inspector .su-calc [data-calc='ELASTIC']").click()
    H.wait(drv, """return !!document.querySelector('#inspector [data-mod="ELASTIC"] [data-f="numderiv"]')""", 120)
    got = drv.execute_script("const a = document.activeElement; return a && a.dataset ? a.dataset.calc || null : null")
    assert got == "ELASTIC", got
    # a browser whose click does not focus a button (Safari, Firefox on macOS): the focus was on SP (a Tab or an
    # earlier pick) and the click on 4 ELASTIC left it there, ring and all (G1-21)
    drv.find_element(By.CSS_SELECTOR, "#inspector .su-calc [data-calc='SP']").click()
    H.wait(drv, "const s = window.__mace.setup.state(); return s.calc === 'SP' && !s.busy && !s.pendingRun", 120)
    drv.execute_script("""document.querySelector("#inspector .su-calc [data-calc='SP']").focus();
        document.querySelector("#inspector .su-calc [data-calc='ELASTIC']").click()""")
    H.wait(drv, """return !!document.querySelector('#inspector [data-mod="ELASTIC"] [data-f="numderiv"]')""", 120)
    got = drv.execute_script("""const a = document.activeElement;
        return [a && a.dataset ? a.dataset.calc || null : null,
          [...document.querySelectorAll('#inspector .su-calc [aria-checked=true]')].map((b) => b.dataset.calc)]""")
    assert got == ["ELASTIC", ["ELASTIC"]], got
    U.no_errors(drv)


def test_the_atom_writing_list_shows_its_entry_or_its_title(app):
    drv = app[0]
    U.reset(drv, 1280, 800)
    open_setup(drv, MGO)
    drv.execute_script("""const b = document.querySelector('#inspector [data-su-tier-sec] [data-su-tier="advanced"]'); if (b) b.click();""")
    sel = D.field("atom_writing") + " .sf-ctl select"
    H.wait(drv, "return !!document.querySelector(arguments[0])", 30, sel)
    drv.execute_script("""const s = document.querySelector(arguments[0]);
        const i = [...s.options].findIndex((o) => o.text.includes('Write unique atoms only'));
        s.selectedIndex = i; s.dispatchEvent(new Event('change', {bubbles: true}));""", sel)
    H.wait(drv, IDLE, 120)
    got = drv.execute_script("""const s = document.querySelector(arguments[0]), o = s.options[s.selectedIndex];
        const c = getComputedStyle(s), cut = s.scrollWidth > s.clientWidth + 1;
        const m = document.createElement('span'); m.style.font = c.font; m.style.whiteSpace = 'pre'; m.textContent = o.text;
        document.body.appendChild(m); const need = m.getBoundingClientRect().width; m.remove();
        const room = s.clientWidth - parseFloat(c.paddingLeft) - parseFloat(c.paddingRight) - 16;
        return {text: o.text, whole: need <= room, ellipsis: c.textOverflow === 'ellipsis', title: s.title, cut}""", sel)
    assert "Write unique atoms only" in got["text"], got
    assert got["whole"] or (got["ellipsis"] and got["title"] == got["text"]), got
    U.no_errors(drv)


def test_the_charged_system_section_has_its_note_its_switch_and_the_flag_as_tooltip(app):
    drv = app[0]
    U.reset(drv, 1280, 800)
    open_setup(drv, MGO)
    got = drv.execute_script("""const sec = document.querySelector(arguments[0]);
        const note = sec.querySelector('.sf-note'), sw = sec.querySelector('.sf-field[data-key="charged"] .sf-ctl input');
        return {note: note ? note.textContent.trim() : null, switch: !!sw && sw.type === 'checkbox' && sw.getAttribute('role') === 'switch',
          box: !!sec.querySelector('input[type=checkbox]:not([role=switch])')}""", D.section("charged"))
    assert got == {"note": CHARGED_NOTE, "switch": True, "box": False}, got
    drv.execute_script(D.SET, "charged", True)
    H.wait(drv, "return !!document.querySelector(arguments[0])", 60, D.field("charge.net_charge"))
    rows = drv.execute_script("""return [...document.querySelectorAll(arguments[0] + ' .sf-field[data-key^="charge."]')].map((r) => {
        const l = r.querySelector(':scope > label'), seen = [...r.querySelectorAll('.sf-meta, .sf-fnote, .sf-help')]
          .filter((p) => p.offsetParent !== null).map((p) => p.textContent).join(' ');
        return [r.dataset.key, (l && l.title) || '', seen]; })""", D.section("charged"))
    assert rows, rows
    for key, title, seen in rows:
        assert "Command line: --" in title, (key, title)
        assert "--" not in seen, (key, seen)
    U.no_errors(drv)


def test_every_label_of_the_method_section_is_one_line(app):
    """"Dispersion correction" was one line in the legacy pane and wrapped in the form's label column (SF2a part 3)."""
    drv = app[0]
    U.reset(drv, 1280, 800)
    open_setup(drv, MGO)
    got = drv.execute_script("""return [...document.querySelectorAll(arguments[0] + ' .sf-field > label')].filter((l) => l.offsetParent !== null)
        .map((l) => { const c = getComputedStyle(l), h = parseFloat(c.lineHeight) || parseFloat(c.fontSize) * 1.25;
          return [l.textContent.trim(), Math.round(l.getClientRects()[0].height / h)]; })
        .filter((x) => x[1] > 1)""", D.section("method"))
    assert got == [], got
    U.no_errors(drv)


def test_no_text_of_the_pane_names_a_settings_key(app):
    drv = app[0]
    U.reset(drv, 1280, 800)
    open_setup(drv, MGO)
    drv.find_element(By.CSS_SELECTOR, "#inspector .su-calc [data-calc='SP']").click()
    H.wait(drv, "const s = window.__mace.setup.state(); return s.calc === 'SP' && !s.busy && !s.pendingRun", 120)
    drv.execute_script(D.SET, "soc", True)
    H.wait(drv, IDLE, 120)
    drv.execute_script("document.querySelector(`#inspector .su-head [data-act='expandAll']`).click()")
    got = drv.execute_script("""const p = document.querySelector('#inspector .setup');
        const titles = [...p.querySelectorAll('[title]')].map((e) => e.title);
        return [p.innerText, ...titles].filter((t) => /settings keys? /.test(t))""")
    assert got == [], got
    U.no_errors(drv)
