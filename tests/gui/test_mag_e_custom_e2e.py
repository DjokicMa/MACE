"""Custom's rows, Spin polarized following Magnetic order and a follow-up's Magnetic order, in a browser (Firefox;
Chromium with MACE_GUI_BROWSER=chromium): MAG-SPEC §4.1, §4.4, §4.7.

NiO.cif's cubic cell under Custom: "Per site…" shows "Ni ×4 (4a)"; "Set atoms separately…" shows T-2 and its button
gives four rows; 2, 2, −2, −2 lowers the symmetry to P4/mmm and names AFM-1; −2, −2, 2, 2 says T-21; Write Input
writes the CUSTOM folder; "Make equivalent again" says T-23 and the form's Undo brings the four values back. A
two-Ni cell names the group T-1 lowers to on its button. Spin polarized follows the order in both codes, and a
follow-up of a study's AFM-2 run reads T-29, grays the listed orders with T-18 and says T-30 for Nonmagnetic.
"""
import shutil
import sys
from pathlib import Path

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")
pytest.importorskip("spglib")

HERE = Path(__file__).resolve().parent
NIO_CIF = (HERE / "test_mag_e_custom_api.py").read_text(encoding="utf-8").split('NIO_CIF = """')[1].split('"""')[0]
NIO_TET = (HERE / "test_mag_e_custom_api.py").read_text(encoding="utf-8").split('NIO_TET = """')[1].split('"""')[0]
READY = """const m = window.__mace.setup; const s = m && m.state(); return !!(s && s.result && !s.busy && !s.pendingRun)"""
ROW = '#inspector .sf-field[data-key="{}"]'
CUSTOM = '#inspector .sf-field[data-key="magnetic.moments"] .sf-mag-custom'
NI_SPLIT = CUSTOM + ' [data-mag-row="1,2,3,4"] [data-mag-split]'          # the four Ni of the cubic cell (O has its own)
T2 = ("In Fm-3m (225) the 4 Ni sites are equivalent, so they cannot take different moments. Set them separately? "
      "MACE then writes the input in the highest symmetry that keeps your moments.")
T19 = "Set by Magnetic order: Nonmagnetic"
T18 = "A follow-up keeps its parent's cell and symmetry. To try another ordering, set it up from the structure."
T30 = "Nonmagnetic changes the spin state, so this input cannot restart from the parent's density matrix."


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("mag_e_custom")
    site = tmp / "site.toml"
    site.write_text("")
    a = U.start_app(tmp, width=1400, height=1000, MACE_SITE_CONFIG=str(site))
    root = a[2]
    (root / "NiO.cif").write_text(NIO_CIF)
    (root / "NiO_tet.cif").write_text(NIO_TET)
    sys.path.insert(0, str(H.REPO_ROOT / "tests"))
    sys.path.insert(0, str(HERE))
    from test_mag_e_spin_follow_api import _study_tree
    _study_tree(root / "f")
    try:
        for name in ("NiO.cif", "NiO_tet.cif"):
            H.wait(a[0], "return !!window.MACE.fileByPath(arguments[0])", 30, name)
        yield a
    finally:
        U.stop_app(a)


def _setup(drv, path):
    drv.execute_script("""try { Object.keys(localStorage).filter((k) => k.startsWith('mace.gui.setup.')).forEach((k) => localStorage.removeItem(k)); } catch (e) {}""")
    U.open_doc(drv, path)
    drv.execute_script("if (!document.querySelector('#inspector .setup')) window.__mace.run('calc.setup', {open: true})")
    H.wait(drv, "return !!document.querySelector('#inspector .setup')", 60)
    H.wait(drv, READY, 300)
    H.wait(drv, "return !!document.querySelector(arguments[0])", 60, ROW.format("magnetic.order"))


def _choose(drv, key, value):
    drv.execute_script("""const row = document.querySelector(arguments[0]); const s = row.querySelector('select[data-part]');
        const i = [...s.options].findIndex((o) => o.textContent.replace(/^\\d+ - /, '') === arguments[1]);
        s.value = s.options[i].value; s.dispatchEvent(new Event('change', {bubbles: true}))""", ROW.format(key), value)
    H.wait(drv, READY, 300)


def _custom(drv):
    _choose(drv, "magnetic.order", "Custom")
    return H.wait(drv, "return document.querySelector(arguments[0]) ? true : null", 120, CUSTOM)


def _rows(drv):
    return drv.execute_script("""return [...document.querySelectorAll(arguments[0] + ' .sf-mag-crow')].map((r) =>
        [r.querySelector('.sf-mag-cname').textContent, (r.querySelector('input:not([type=hidden])') || {}).value || ''])""", CUSTOM)


def _click(drv, sel):
    drv.execute_script("document.querySelector(arguments[0]).click()", sel)


def _type(drv, values):
    """Type each atom row's value (Ni1 .. Ni4), one change each, waiting for the pane between them."""
    for k, v in values.items():
        drv.execute_script("""const i = document.querySelector(arguments[0] + ' input[data-el="' + arguments[1] + '"]');
            i.focus(); i.value = arguments[2]; i.dispatchEvent(new Event('change', {bubbles: true}))""", CUSTOM, k, str(v))
        H.wait(drv, READY, 300)


def _lines(drv):
    return H.wait(drv, """const l = document.querySelector(arguments[0] + ' .sf-mag-lines'); return l ? l.textContent : null""", 60, CUSTOM)


def _moments(drv):
    return drv.execute_script("return window.__mace.setup.state().answers['magnetic.moments'] || null")


def test_per_site_shows_the_four_ni_and_set_separately_gives_four_rows(app):
    drv = app[0]
    U.reset(drv)
    _setup(drv, "NiO.cif")
    _custom(drv)
    _click(drv, CUSTOM + " [data-mag-persite]")
    H.wait(drv, "return [...document.querySelectorAll(arguments[0] + ' .sf-mag-cname')].some((n) => n.textContent === 'Ni ×4 (4a)') || null", 60, CUSTOM)
    _click(drv, NI_SPLIT)
    warn = H.wait(drv, "const w = document.querySelector(arguments[0] + ' .sf-mag-warn'); return w ? w.textContent : null", 30, CUSTOM)
    assert T2 in warn
    _click(drv, CUSTOM + " [data-mag-apart]")
    H.wait(drv, READY, 300)
    names = H.wait(drv, "const n = [...document.querySelectorAll(arguments[0] + ' .sf-mag-atom .sf-mag-cname')].map((x) => x.textContent); return n.length === 4 ? n : null", 120, CUSTOM)
    assert names == ["Ni1", "Ni2", "Ni3", "Ni4"]
    titles = drv.execute_script("return [...document.querySelectorAll(arguments[0] + ' .sf-mag-atom')].map((r) => r.title)", CUSTOM)
    assert titles[1] == "0, 0.5, 0.5", titles


def _shown(drv, sel):
    return drv.execute_script("const e = document.querySelector(arguments[0]); return e ? e.getClientRects().length > 0 : null", sel)


def test_custom_shows_its_rows_in_a_basic_section(app):
    """Under Custom, Starting moments is a Basic row: its rows and "Per site…" are shown before a moment is typed,
    while the section stays on Basic; under Ferromagnetic it is an Advanced row again, hidden in Basic."""
    drv = app[0]
    U.reset(drv)
    _setup(drv, "NiO.cif")
    _custom(drv)
    row = ROW.format("magnetic.moments")
    assert drv.execute_script("return document.querySelector(arguments[0]).closest('.sf-sec').dataset.suTier", row) == "basic"
    assert _shown(drv, row) is True
    assert _shown(drv, CUSTOM + " [data-mag-persite]") is True
    _choose(drv, "magnetic.order", "Ferromagnetic")
    assert _shown(drv, row) is False


def test_two_two_minus_two_minus_two_names_afm_1_and_writes_custom(app):
    drv, root = app[0], app[2]
    U.reset(drv)
    shutil.rmtree(root / "setup", ignore_errors=True)
    _setup(drv, "NiO.cif")
    _custom(drv)
    _click(drv, NI_SPLIT)
    _click(drv, CUSTOM + " [data-mag-apart]")
    H.wait(drv, "return document.querySelectorAll(arguments[0] + ' .sf-mag-atom').length === 4 || null", 120, CUSTOM)
    _type(drv, {"3": -2, "4": -2})
    text = H.wait(drv, "const t = document.querySelector(arguments[0] + ' .sf-mag-lines').textContent; return /AFM-1/.test(t) ? t : null", 120, CUSTOM)
    assert "Symmetry with these moments: P4/mmm (123), lowered from Fm-3m (225)." in text
    assert "This is AFM-1 of cells up to 2×: ferromagnetic (001) planes, alternating (type I)." in text
    drv.execute_script("document.querySelector('#inspector [data-act=writeNow]').click()")
    H.wait(drv, "const s = window.__mace.setup.state(); return !!(s.saved && s.saved.written && s.saved.written.length)", 300)
    assert (root / "setup" / "NiO" / "CUSTOM" / "NiO.mcif").is_file()


def test_a_pattern_starting_down_says_it_was_flipped(app):
    drv = app[0]
    U.reset(drv)
    _setup(drv, "NiO.cif")
    _custom(drv)
    _click(drv, NI_SPLIT)
    _click(drv, CUSTOM + " [data-mag-apart]")
    H.wait(drv, "return document.querySelectorAll(arguments[0] + ' .sf-mag-atom').length === 4 || null", 120, CUSTOM)
    _type(drv, {"1": -2, "2": -2})
    text = H.wait(drv, "const t = document.querySelector(arguments[0] + ' .sf-mag-lines').textContent; return /flipped/.test(t) ? t : null", 120, CUSTOM)
    assert "The pattern was flipped as a whole so that the first magnetic atom is up; it is the same state." in text
    # the rows keep the signs typed (the server's answer holds the pattern turned over; the rows read the form's values)
    assert [v for n, v in _rows(drv) if n.startswith("Ni")] == ["-2", "-2", "2", "2"], _rows(drv)


def test_make_equivalent_again_says_t23_and_undo_brings_the_values_back(app):
    drv = app[0]
    U.reset(drv)
    _setup(drv, "NiO.cif")
    _custom(drv)
    _click(drv, NI_SPLIT)
    _click(drv, CUSTOM + " [data-mag-apart]")
    H.wait(drv, "return document.querySelectorAll(arguments[0] + ' .sf-mag-atom').length === 4 || null", 120, CUSTOM)
    _type(drv, {"3": -2, "4": -2})
    four = {"1": 2, "2": 2, "3": -2, "4": -2}
    assert {k: v for k, v in (_moments(drv) or {}).items() if k in four} == four
    _click(drv, CUSTOM + " [data-mag-merge]")
    toast = H.wait(drv, """const t = [...document.querySelectorAll('.toast, [role=status]')].map((x) => x.textContent).find((x) => /made equivalent again/.test(x));
        return t || null""", 60)
    assert "Ni: 4 atoms made equivalent again at 2 μB (was 2, 2, −2, −2)" in toast
    H.wait(drv, READY, 300)
    assert _moments(drv) == {"Ni": 2}
    drv.execute_script("window.__mace.setup.undo()")
    H.wait(drv, READY, 300)
    assert {k: v for k, v in (_moments(drv) or {}).items() if k in four} == four


def test_two_equivalent_ni_name_the_group_on_t1_s_button(app):
    drv = app[0]
    U.reset(drv)
    _setup(drv, "NiO_tet.cif")
    _custom(drv)
    _click(drv, CUSTOM + ' [data-mag-row="1,2"] [data-mag-split]')
    b = H.wait(drv, "const b = document.querySelector(arguments[0] + ' [data-mag-apart]'); return b ? b.textContent : null", 30, CUSTOM)
    assert b == "Reduce symmetry to P4/mmm (123)"
    warn = drv.execute_script("return document.querySelector(arguments[0] + ' .sf-mag-warn').textContent", CUSTOM)
    assert "In Fm-3m (225) both Ni sites are equivalent, so they cannot take opposite moments." in warn


def test_setup_opened_again_on_the_file_draws_one_row_per_element(app):
    """A set split in one Setup session is one row again in the next session on the same file (its form holds no
    value per atom), with its "Set atoms separately…" action."""
    drv = app[0]
    U.reset(drv)
    _setup(drv, "NiO.cif")
    _custom(drv)
    _click(drv, NI_SPLIT)
    _click(drv, CUSTOM + " [data-mag-apart]")
    H.wait(drv, "return document.querySelectorAll(arguments[0] + ' .sf-mag-atom').length === 4 || null", 120, CUSTOM)
    U.reset(drv)
    _setup(drv, "NiO.cif")
    _custom(drv)
    assert [n for n, _ in _rows(drv)] == ["Ni", "O"], _rows(drv)
    assert drv.execute_script("return !!document.querySelector(arguments[0])", NI_SPLIT)


def test_per_site_lasts_while_the_form_stays_on_custom(app):
    """Per site… is the rows' view while the form stays on Custom (a view, not a value: the form's history holds the
    values); another order and back starts again at one row per element, with the values the form still holds."""
    drv = app[0]
    U.reset(drv)
    _setup(drv, "NiO.cif")
    _custom(drv)
    _type(drv, {"Ni": 2})
    _click(drv, CUSTOM + " [data-mag-persite]")
    names = H.wait(drv, "const n = [...document.querySelectorAll(arguments[0] + ' .sf-mag-cname')].map((x) => x.textContent); return n[0] === 'Ni ×4 (4a)' ? n : null", 60, CUSTOM)
    assert names == ["Ni ×4 (4a)", "O ×4 (4b)"]
    _choose(drv, "magnetic.order", "Ferromagnetic")
    _custom(drv)
    assert _rows(drv) == [["Ni", "2"], ["O", ""]], _rows(drv)


def _spin(drv, key="spin"):
    return drv.execute_script("""const r = document.querySelector(arguments[0]); const i = r && r.querySelector('input[type=checkbox]');
        return i ? {checked: i.checked, disabled: i.disabled, line: [...r.querySelectorAll('.sf-meta')].map((p) => p.textContent)} : null""",
                              ROW.format(key))


def test_spin_polarized_follows_magnetic_order(app):
    drv = app[0]
    U.reset(drv)
    _setup(drv, "NiO.cif")
    _choose(drv, "magnetic.order", "Nonmagnetic")
    s = H.wait(drv, "const i = document.querySelector(arguments[0] + ' input[type=checkbox]'); return i && i.disabled ? true : null", 60, ROW.format("spin"))
    s = _spin(drv)
    assert s["checked"] is False and s["disabled"] is True and T19 in s["line"]
    posted = drv.execute_script("const a = window.__mace.setup.state().answers; return {order: a['magnetic.order'], spin: a.spin === undefined ? null : a.spin}")
    assert posted == {"order": "nonmagnetic", "spin": None}
    _choose(drv, "magnetic.order", "Ferromagnetic")
    drv.execute_script("document.querySelector(arguments[0] + ' input[type=checkbox]').click()", ROW.format("spin"))
    H.wait(drv, READY, 300)
    order = drv.execute_script("return window.__mace.setup.state().answers['magnetic.order']")
    assert order == "nonmagnetic" and _spin(drv)["disabled"] is False
    drv.execute_script("document.querySelector(arguments[0] + ' input[type=checkbox]').click()", ROW.format("spin"))
    H.wait(drv, READY, 300)
    assert drv.execute_script("return window.__mace.setup.state().answers['magnetic.order'] || null") is None


def test_a_follow_up_reads_its_parent_and_grays_the_listed_orders(app):
    drv = app[0]
    U.reset(drv)
    H.wait(drv, "return !!window.MACE.fileByPath(arguments[0])", 60, "f/NiO/AFM-2/nio.out")
    _setup(drv, "f/NiO/AFM-2/nio.out")
    lines = drv.execute_script("return [...document.querySelector(arguments[0]).querySelectorAll('.sf-meta')].map((p) => p.textContent)",
                               ROW.format("magnetic.order"))
    assert "Not set: as the parent (AFM-2, antiferromagnetic)" in lines
    opts = drv.execute_script("""return [...document.querySelector(arguments[0] + ' select').options].map((o) => [o.textContent.replace(/^\\d+ - /, ''), o.disabled, o.title])""",
                              ROW.format("magnetic.order"))
    off = {o[0].replace(" (not available)", ""): o for o in opts}
    for name in ("Ferromagnetic", "Antiferromagnetic", "Ferrimagnetic"):
        assert off[name][1] is True and off[name][2] == T18, opts
    _choose(drv, "magnetic.order", "Nonmagnetic")
    H.wait(drv, "return [...document.querySelector(arguments[0]).querySelectorAll('.sf-meta')].some((p) => p.textContent === arguments[1]) || null",
           60, ROW.format("magnetic.order"), T30)
