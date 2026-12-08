"""The Builder dialogs' own controls (UX-BLD1 §1.1; BUILDER_UX_AUDIT.md §4.0 B3, B4, B7, B9, B12) through the real
`mace gui` child process in headless Firefox: the element chip and the periodic-table picker, Wulff's empty start with
its hint and the remembered element, the atom chip from the selection (following a new one), the nanowire's preset
chips, the SMILES line, the Wulff lattice segments and their titles, the nanotube's m row, and a section's Basic or
Advanced kept across opens.

Sources of the expected values (V2): every label, chip text, hint and title is UX-BLD1 §1.1-§1.2's (copied); atom
numbers are the GUI's, counted from 1 (``schema._surface``: atom index 5 is "H6" of the methanol file written here,
whose sixth line of atoms is an H); the Wulff build's size is not checked here (``tests/test_bld_nano.py`` owns it).
"""
import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

METHANOL = """6
methanol
C -0.0467 0.6629 0.0
O -0.0467 -0.7590 0.0
H -1.0869 0.9751 0.0
H 0.4377 1.0700 0.8892
H 0.4377 1.0700 -0.8892
H 0.8694 -1.0628 0.0
"""
MOL = "structures/methanol.xyz"
MGO = "structures/MgO.cif"
DSEL = "dialog.builder-dialog[open]"
CLEAR = "Object.keys(localStorage).filter((k) => k.startsWith('mace.gui.builder.')).forEach((k) => localStorage.removeItem(k))"


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("bldpick")
    root, xdg = H.examples_copy(tmp), tmp / "xdg"
    (root / MOL).write_text(METHANOL)
    proc, base, _ = H.start_server(root, xdg, MACE_GUI_TEST_HOOKS="1", MACE_GUI_NO_WARMUP="1", MACE_GUI_MAX_WORKERS="2",
                                   MACE_SITE_CONFIG=str(tmp / "site.toml"))
    yield {"base": base, "root": root}
    proc.terminate()
    proc.wait(timeout=15)


@pytest.fixture(scope="module")
def browser(served):
    drv = H.firefox()
    try:
        H.load(drv, served["base"])
        yield drv
    finally:
        drv.quit()


@pytest.fixture
def page(browser):
    drv = browser
    drv.execute_script("window.__mace.closeAll && window.__mace.closeAll()")
    drv.execute_script(CLEAR)
    U.reset(drv)
    H.wait(drv, "return window.__mace.commands.some((c) => c.id === 'build.nano.tube')", 60)
    yield drv
    drv.execute_script(f"for (const d of document.querySelectorAll('{DSEL}')) {{ const c = d.querySelector('[data-act=cancel]'); if (c) c.click(); else d.close(); }}")
    drv.execute_script("const p = document.querySelector('.ptable'); if (p) p.remove()")


def js(drv, src, *a):
    return drv.execute_script(src, *a)


def open_kind(drv, kid):
    js(drv, "window.__mace.run(arguments[0])", f"build.{kid}")
    H.wait(drv, "const d = document.getElementById(arguments[0]); return d && d.open && !!d.querySelector('.sf-form .sf-field')", 40, f"builder-{kid}")


def q(drv, sel):
    return js(drv, f"const e = document.querySelector('{DSEL} ' + arguments[0]); return e ? e.textContent.trim() : null", sel)


def chip_text(drv, key):
    return js(drv, f"""const b = document.querySelector('{DSEL} .sf-field[data-key="' + arguments[0] + '"] [data-sf-pick]');
        return b ? b.textContent.replace(/\\s+/g, ' ').trim() : null""", key)


def pick(drv, key):
    js(drv, f"document.querySelector('{DSEL} .sf-field[data-key=\"' + arguments[0] + '\"] [data-sf-pick]').click()", key)
    H.wait(drv, "return !!document.querySelector('.ptable')", 10)


def test_the_element_chip_opens_the_picker_anchored_to_it_and_takes_a_click_or_a_typed_symbol(page):
    drv = page
    open_kind(drv, "nano.tube")
    assert chip_text(drv, "tube.element") == "C ▾"
    aria = js(drv, f"return document.querySelector('{DSEL} [data-sf-pick]').getAttribute('aria-label')")
    assert aria == "Element: C, change"
    pick(drv, "tube.element")
    # anchored: the picker opens just below (or above) the chip, starting at its left edge or pushed inside the window
    geo = js(drv, f"""const c = document.querySelector('{DSEL} [data-sf-pick]').getBoundingClientRect(),
        p = document.querySelector('.ptable').getBoundingClientRect(); return [c.left, c.top, c.bottom, p.left, p.top, p.bottom, innerWidth]""")
    cl, ct, cb, pl, pt, pb, iw = geo
    assert abs(pt - cb) < 20 or abs(pb - ct) < 20, geo
    assert abs(pl - cl) < 20 or pl + 8 >= 0 and pl <= iw, geo
    js(drv, "document.querySelector('.ptable .pt-grid [data-sym=\"Au\"]').click()")
    H.wait(drv, f"return !document.querySelector('.ptable') && !!document.querySelector('{DSEL} [data-sf-pick]')", 10)
    assert chip_text(drv, "tube.element") == "Au ▾"
    assert js(drv, f"return document.querySelector('{DSEL} #sf-tube_element').value") == "Au"
    # typing in the picker's search: P, t, Enter picks Pt
    pick(drv, "tube.element")
    from selenium.webdriver.common.keys import Keys
    s = drv.find_element("css selector", ".ptable .pt-search")
    s.send_keys("P")
    s.send_keys("t")
    s.send_keys(Keys.ENTER)
    H.wait(drv, "return !document.querySelector('.ptable')", 10)
    H.wait(drv, f"return document.querySelector('{DSEL} #sf-tube_element').value === 'Pt'", 10)
    assert chip_text(drv, "tube.element") == "Pt ▾"
    U.no_errors(drv)


def test_wulff_opens_empty_with_its_hint_and_remembers_the_element(page):
    drv = page
    open_kind(drv, "nano.wulff")
    assert chip_text(drv, "wulff.element") == "Pick…"
    H.wait(drv, f"const h = document.querySelector('{DSEL} .bld-hint'); return h && !h.hidden", 20)
    assert q(drv, ".bld-hint") == "Choose an element to see the particle"
    # no red line: no refusal under a field and none at the top; Create waits with the reason as its tooltip
    assert not js(drv, f"return document.querySelectorAll('{DSEL} .bld-field-refusal').length")
    assert js(drv, f"return document.querySelector('{DSEL} .bld-refusals').hidden")
    go = js(drv, f"const b = document.querySelector('{DSEL} .bld-go'); return [b.disabled, b.title]")
    assert go == [True, "Element needs a value"]
    pick(drv, "wulff.element")
    js(drv, "document.querySelector('.ptable .pt-grid [data-sym=\"Au\"]').click()")
    H.wait(drv, f"return document.querySelector('{DSEL} #sf-wulff_element').value === 'Au'", 10)
    # the unset lattice constant names ASE's value for the element just picked (UX-BLD1 §1.2;
    # ase.data.reference_states[79] = {'symmetry': 'fcc', 'a': 4.08}, ASE 3.25.0)
    H.wait(drv, f"""const m = document.querySelector('{DSEL} .sf-field[data-key="wulff.lattice"] .sf-meta');
        return m && m.textContent === arguments[0]""", 20, "Not set: ASE's reference, 4.08 Å for Au")
    js(drv, f"""const i = document.querySelector('{DSEL} #sf-wulff_e111'); i.value = '1';
        i.dispatchEvent(new Event('input', {{bubbles: true}})); i.dispatchEvent(new Event('change', {{bubbles: true}}))""")
    H.wait(drv, f"return document.querySelector('{DSEL} .bld-readout').textContent.includes('atoms')", 60)
    assert js(drv, f"return document.querySelector('{DSEL} .bld-hint').hidden")
    n = len(js(drv, "return window.__mace.docs()"))
    H.wait(drv, f"return !document.querySelector('{DSEL} .bld-go').disabled", 30)
    js(drv, f"document.querySelector('{DSEL} .bld-go').click()")
    H.wait(drv, "return window.__mace.docs().length === arguments[0]", 90, n + 1)
    open_kind(drv, "nano.wulff")
    assert chip_text(drv, "wulff.element") == "Au ▾"                       # round 58 Q2 (a): the last values
    U.no_errors(drv)


def test_the_atom_chip_shows_the_selection_follows_it_and_has_no_reset(page, served):
    drv = page
    U.open_doc(drv, MOL)
    js(drv, "window.__mace.editor.select([5], 'replace')")
    H.wait(drv, "return window.__mace.menuReason('build.fragment.attach') === '' || window.__mace.menuReason('build.fragment.attach').includes('RDKit')", 10)
    if js(drv, "return window.__mace.menuReason('build.fragment.attach')"):
        pytest.skip("RDKit is not installed: Attach Group is grayed")
    open_kind(drv, "fragment.attach")
    assert q(drv, ".sf-field[data-key='attach.atom'] [data-sf-atoms]") == "H6"
    assert js(drv, f"return document.querySelector('{DSEL} #sf-attach_atom').value") == "6"
    row = js(drv, f"""const r = document.querySelector('{DSEL} .sf-field[data-key="attach.atom"]');
        const reset = r.querySelector('[data-sf-reset]'); return {{reset: !!reset && reset.offsetWidth > 0, meta: r.querySelectorAll('.sf-meta').length,
        use: !!r.querySelector('[data-sf-usesel]'), edit: !!r.querySelector('[data-sf-atomedit]')}}""")
    assert row == {"reset": False, "meta": 0, "use": True, "edit": True}, row
    js(drv, "window.__mace.editor.select([3], 'replace')")
    H.wait(drv, f"""const c = document.querySelector('{DSEL} .sf-field[data-key="attach.atom"] [data-sf-atoms]'); return c && c.textContent === 'H4'""", 10)
    # the edit button turns the chip into the text field with the numbers
    js(drv, f"document.querySelector('{DSEL} [data-sf-atomedit]').click()")
    H.wait(drv, f"const i = document.querySelector('{DSEL} #sf-attach_atom'); return i && i.type === 'text' && i.value === '4'", 10)
    # the form route answers the numbers it was given (issue 17)
    st, _, f = U.post(served["base"], "api/builder/form/fragment.attach", {"values": {"attach.atom": [4]}})
    assert st == 200 and f["values"]["attach.atom"] == [4], f
    U.no_errors(drv)


def test_the_nanowire_preset_fills_the_axis(page):
    drv = page
    U.open_doc(drv, MGO)
    open_kind(drv, "nano.wire")
    texts = js(drv, f"return [...document.querySelectorAll('{DSEL} [data-sf-preset]')].map((b) => b.textContent)")
    assert texts == ["[001]", "[110]", "[111]"]
    js(drv, f"document.querySelector('{DSEL} [data-sf-preset=\"1\"]').click()")
    H.wait(drv, f"""return ['#sf-wire_direction', '#sf-wire_direction-1', '#sf-wire_direction-2']
        .map((s) => document.querySelector('{DSEL} ' + s).value).join(' ') === '1 1 0'""", 10)
    assert js(drv, f"return document.querySelector('{DSEL} [data-sf-preset=\"1\"]').getAttribute('aria-pressed')") == "true"
    U.no_errors(drv)


def test_smiles_is_one_monospace_line(page):
    drv = page
    open_kind(drv, "molecule.from_smiles")
    got = js(drv, f"""const i = document.querySelector('{DSEL} #sf-smiles_text');
        return [i.tagName, i.classList.contains('sf-mono'), getComputedStyle(i).fontFamily]""")
    assert got[0] == "INPUT" and got[1], got
    mono = js(drv, "const s = document.createElement('span'); s.style.fontFamily = 'monospace'; document.body.appendChild(s); const f = getComputedStyle(s).fontFamily; s.remove(); return f")
    assert "mono" in got[2].lower() or got[2] == mono, got
    H.wait(drv, f"const h = document.querySelector('{DSEL} .bld-hint'); return h && !h.hidden", 20)
    assert q(drv, ".bld-hint") == "Type or paste a SMILES"
    U.no_errors(drv)


def test_wulff_lattice_segments_and_the_tubes_m_row(page):
    drv = page
    open_kind(drv, "nano.wulff")
    segs = js(drv, f"""return [...document.querySelectorAll('{DSEL} .sf-field[data-key="wulff.structure"] [data-seg-i]')]
        .map((b) => [b.textContent, b.title])""")
    assert segs == [["fcc", "Face-centered cubic"], ["bcc", "Body-centered cubic"], ["sc", "Simple cubic"]]
    js(drv, f"document.querySelector('{DSEL} [data-act=cancel]').click()")
    open_kind(drv, "nano.tube")
    m_hidden = f"return document.querySelector('{DSEL} .sf-field[data-key=\"tube.m\"]').hidden"
    assert js(drv, m_hidden) is True
    kinds = js(drv, f"return [...document.querySelectorAll('{DSEL} .sf-field[data-key=\"tube.kind\"] [data-seg-i]')].map((b) => b.textContent)")
    assert kinds == ["Armchair (n, n)", "Zigzag (n, 0)", "Chiral (n, m)"]
    js(drv, f"document.querySelector('{DSEL} .sf-field[data-key=\"tube.kind\"] [data-seg-i=\"2\"]').click()")
    H.wait(drv, m_hidden.replace("return ", "return !"), 10)
    js(drv, f"document.querySelector('{DSEL} .sf-field[data-key=\"tube.kind\"] [data-seg-i=\"1\"]').click()")
    H.wait(drv, m_hidden, 10)
    U.no_errors(drv)


def test_a_sections_basic_or_advanced_stays_across_opens(page):
    drv = page
    open_kind(drv, "nano.tube")
    sec = f"document.querySelector('{DSEL} .sf-sec[data-sec=\"structure\"]')"
    assert js(drv, f"return {sec}.dataset.suTier") == "basic"
    assert js(drv, f"return {sec}.querySelector('.sf-field[data-key=\"tube.bond\"]').offsetWidth") == 0
    js(drv, f"{sec}.querySelector('.su-tier [data-su-tier=\"advanced\"]').click()")
    H.wait(drv, f"return {sec}.dataset.suTier === 'advanced'", 10)
    js(drv, f"document.querySelector('{DSEL} [data-act=cancel]').click()")
    H.wait(drv, f"return !document.querySelector('{DSEL}')", 10)
    open_kind(drv, "nano.tube")
    assert js(drv, f"return {sec}.dataset.suTier") == "advanced"
    assert js(drv, f"return {sec}.querySelector('.sf-field[data-key=\"tube.bond\"]').offsetWidth") > 0
    tiers = js(drv, "return window.__mace.profile ? window.__mace.profile.ui('setupTier', {}) : null")
    if tiers is not None:
        assert tiers.get("builder:nano.tube|structure") == "advanced", tiers
    js(drv, f"{sec}.querySelector('.su-tier [data-su-tier=\"basic\"]').click()")
    U.no_errors(drv)
