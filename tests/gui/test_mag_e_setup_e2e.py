"""The Magnetic order rows of Calculation Setup, in a browser (Firefox; Chromium with MACE_GUI_BROWSER=chromium):
MAG-SPEC §4.1 to §4.3.

On NiO.cif (Fm-3m) the row follows Spin polarized with its hint; "This cell" lists AFM-1 alone with the line that
the cells up to 2× hold one more, whose button sets "Search in"; the cells up to 2× list AFM-1 and AFM-2 with their
groups; ticking both and Write Input writes one folder per ordering and the study file (no file name holds an id),
from a command with the order's flags. With the order unset the command holds --magnetic-order not-set alone.
Ferromagnetic with "Also write the nonmagnetic calculation" writes FM/ and NM/; LAMMPS grays the row with its reason.
The order survives a change of calculation type; LAMMPS's form takes no order while CRYSTAL's pane keeps its own;
Quantum ESPRESSO draws the row after Spin polarized and passes the order's flags.
"""
import json
import shutil
from pathlib import Path

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

NIO_CIF = (Path(__file__).resolve().parent / "test_mag_e_form_api.py").read_text().split('NIO_CIF = """')[1].split('"""')[0]
PRIM = """data_NiO_prim
_cell_length_a 2.9486
_cell_length_b 2.9486
_cell_length_c 2.9486
_cell_angle_alpha 60
_cell_angle_beta 60
_cell_angle_gamma 60
_symmetry_space_group_name_H-M 'P 1'
loop_
_symmetry_equiv_pos_as_xyz
x,y,z
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Ni1 Ni 0 0 0
O1 O 0.5 0.5 0.5
"""
READY = """const m = window.__mace.setup; const s = m && m.state(); return !!(s && s.result && !s.busy && !s.pendingRun)"""
ROW = '#inspector .sf-field[data-key="{}"]'
LIST = "#inspector .sf-mag-list"
HINT = ("Not sure whether it is magnetic? Write Ferromagnetic and Nonmagnetic and compare their energies in the "
        "Database.")


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("mag_e")
    site = tmp / "site.toml"
    site.write_text("")
    a = U.start_app(tmp, width=1400, height=1000, MACE_SITE_CONFIG=str(site))
    (a[2] / "NiO.cif").write_text(NIO_CIF)
    (a[2] / "NiO_prim.cif").write_text(PRIM)
    try:
        for name in ("NiO.cif", "NiO_prim.cif"):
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


def _entries(drv):
    return H.wait(drv, """const l = document.querySelector(arguments[0]); if (!l || l.classList.contains('sf-mag-busy')) return null;
        return [...l.querySelectorAll('[role=option]')].map((o) => [o.querySelector('.sf-mag-id').textContent,
          o.querySelector('.sf-mag-meta').textContent, o.getAttribute('aria-selected')])""", 120, LIST)


def _state(drv):
    H.wait(drv, READY, 300)
    return drv.execute_script("const s = window.__mace.setup.state(); return {cmd: s.result.command || '', blocked: s.result.save_blocked || ''}")


def test_the_row_follows_spin_polarized_with_its_hint(app):
    drv = app[0]
    U.reset(drv)
    _setup(drv, "NiO.cif")
    keys = drv.execute_script("return [...document.querySelectorAll('#inspector .sf-sec[data-sec=method] .sf-field')].map((r) => r.dataset.key)")
    assert keys[keys.index("spin") + 1] == "magnetic.order", keys
    texts = drv.execute_script("return [...document.querySelector(arguments[0]).querySelectorAll('.sf-meta')].map((p) => p.textContent)",
                               ROW.format("magnetic.order"))
    assert "Not set: spin-polarized, no starting pattern; the run starts without moments on the atoms" in texts
    assert HINT in texts
    st = _state(drv)
    assert "--magnetic-order not-set" in st["cmd"] and st["cmd"].count("--magnetic") == 1


def test_this_cell_lists_afm_1_and_says_the_2x_cells_hold_one_more(app):
    drv = app[0]
    U.reset(drv)
    _setup(drv, "NiO.cif")
    _choose(drv, "magnetic.order", "Antiferromagnetic")
    rows = _entries(drv)
    assert [r[0] for r in rows] == ["AFM-1"] and rows[0][2] == "true"       # a one-entry list is ticked by itself
    line = H.wait(drv, """const b = [...document.querySelectorAll('#inspector .sf-mag-foot')].find((p) => /hold 1 more/.test(p.textContent));
        return b ? b.textContent : null""", 60)
    assert "Cells up to 2× the primitive cell hold 1 more." in line
    drv.execute_script("[...document.querySelectorAll('#inspector .sf-mag-foot button')].find((b) => b.textContent === 'Show them').click()")
    H.wait(drv, """const s = document.querySelector(arguments[0] + ' select'); return /Cells up to 2×/.test(s.options[s.selectedIndex].textContent)""",
           60, ROW.format("magnetic.cell"))
    rows = H.wait(drv, "const l = document.querySelectorAll(arguments[0] + ' [role=option]'); return l.length === 2 ? true : null", 120, LIST)
    assert rows
    rows = _entries(drv)
    assert [r[0] for r in rows] == ["AFM-1", "AFM-2"]
    assert "P4/mmm (123)" in rows[0][1] and "R-3m (166)" in rows[1][1]
    notes = drv.execute_script("return [...document.querySelectorAll(arguments[0] + ' .sf-mag-note')].map((n) => n.textContent)", LIST)
    assert "lower than Fm-3m (225): the input is written in R-3m" in notes


def test_ticking_both_and_write_input_writes_the_study(app):
    drv, root = app[0], app[2]
    U.reset(drv)
    shutil.rmtree(root / "setup", ignore_errors=True)
    _setup(drv, "NiO.cif")
    _choose(drv, "magnetic.order", "Antiferromagnetic")
    _entries(drv)
    _choose(drv, "magnetic.cell", "Cells up to 2× the primitive cell")
    H.wait(drv, "return document.querySelectorAll(arguments[0] + ' [role=option]').length === 2 || null", 120, LIST)
    st = _state(drv)
    assert st["blocked"] == "Tick at least one ordering."
    assert drv.execute_script("const b = document.querySelector('#inspector [data-act=writeNow]'); return b.disabled && b.title") \
        == "Tick at least one ordering."
    drv.execute_script("document.querySelector(arguments[0] + ' [data-mag-all]').click()", LIST.replace(".sf-mag-list", ".sf-mag-host"))
    H.wait(drv, READY[:-1] + " && /--magnetic-pick AFM-1,AFM-2/.test(s.result.command || ''))", 300)
    st = _state(drv)
    assert "--magnetic-order antiferromagnetic --magnetic-cell 2x --magnetic-pick AFM-1,AFM-2" in st["cmd"]
    drv.execute_script("document.querySelector('#inspector [data-act=writeNow]').click()")
    H.wait(drv, "const s = window.__mace.setup.state(); return !!(s.saved && s.saved.written && s.saved.written.length)", 300)
    folder = root / "setup" / "NiO"
    files = sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())
    for i in ("AFM-1", "AFM-2"):
        assert "%s/NiO.mcif" % i in files
        assert [f for f in files if f.startswith(i + "/") and f.endswith(".d12")], files
    assert not [f for f in files if "AFM" in f.split("/")[-1]], files
    study = json.loads((folder / "magnetic_orderings.json").read_text())
    assert [o["id"] for o in study["orderings"]] == ["AFM-1", "AFM-2"]


def test_the_primitive_cell_shows_t5a_and_its_button(app):
    drv = app[0]
    U.reset(drv)
    _setup(drv, "NiO_prim.cif")
    _choose(drv, "magnetic.order", "Antiferromagnetic")
    text = H.wait(drv, "const p = document.querySelector('#inspector .sf-mag-host .sf-mag-state'); return p && !/Searching/.test(p.textContent) ? p.textContent : null", 120)
    assert text == ("No antiferromagnetic ordering fits this cell: it holds one Ni site, and one site cannot point "
                    "both ways. Search larger cells?")
    drv.execute_script("[...document.querySelectorAll('#inspector .sf-mag-host button')].find((b) => b.textContent === 'Search cells up to 2×').click()")
    H.wait(drv, """const s = document.querySelector(arguments[0] + ' select'); return /Cells up to 2×/.test(s.options[s.selectedIndex].textContent)""",
           60, ROW.format("magnetic.cell"))


def test_the_pattern_is_announced_and_read_back(app):
    drv = app[0]
    U.reset(drv)
    _setup(drv, "NiO.cif")
    drv.execute_script("window.__magSeen = []; window.addEventListener('mace-magnetic-pattern', (e) => window.__magSeen.push(e.detail))")
    _choose(drv, "magnetic.order", "Ferromagnetic")
    seen = H.wait(drv, "const x = (window.__magSeen || []).filter(Boolean); return x.length ? x : null", 120)
    assert seen[-1]["order"] == "ferromagnetic" and seen[-1]["id"] == "FM" and set(seen[-1]["signs"]) == {1}
    _choose(drv, "magnetic.order", "Antiferromagnetic")
    _entries(drv)
    seen = H.wait(drv, "const x = (window.__magSeen || []).filter(Boolean); return x.length && x[x.length - 1].id === 'AFM-1' ? x : null", 120)
    assert seen[-1]["order"] == "antiferromagnetic" and sorted(seen[-1]["signs"]) == [-1, 1]


def test_ferromagnetic_with_the_nonmagnetic_calculation_writes_fm_and_nm(app):
    drv, root = app[0], app[2]
    U.reset(drv)
    shutil.rmtree(root / "setup", ignore_errors=True)
    _setup(drv, "NiO.cif")
    _choose(drv, "magnetic.order", "Ferromagnetic")
    H.wait(drv, "const r = document.querySelector(arguments[0]); return !!r && !r.hidden", 60, ROW.format("magnetic.with_nm"))
    drv.execute_script("document.querySelector(arguments[0] + ' input[type=checkbox]').click()", ROW.format("magnetic.with_nm"))
    H.wait(drv, READY[:-1] + " && /--magnetic-with-nm/.test(s.result.command || ''))", 300)
    st = _state(drv)
    assert "--magnetic-order ferromagnetic" in st["cmd"] and not st["blocked"], st
    drv.execute_script("document.querySelector('#inspector [data-act=writeNow]').click()")
    H.wait(drv, "const s = window.__mace.setup.state(); return !!(s.saved && s.saved.written && s.saved.written.length)", 300)
    folder = root / "setup" / "NiO"
    files = sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())
    for i in ("FM", "NM"):
        assert [f for f in files if f.startswith(i + "/") and f.endswith(".d12")], files
    assert not [f for f in files if f.split("/")[-1].startswith(("FM", "NM"))], files       # no file name holds an id
    study = json.loads((folder / "magnetic_orderings.json").read_text())
    assert sorted(o["id"] for o in study["orderings"]) == ["FM", "NM"]


def test_lammps_grays_the_row_with_its_reason(app):
    drv = app[0]
    U.reset(drv)
    _setup(drv, "NiO.cif")
    if not drv.execute_script("const s = document.querySelector('#inspector #su-code-name'); return !!s && [...s.options].some((o) => o.value === 'lammps')"):
        pytest.skip("this server lists no LAMMPS code")
    drv.execute_script("""const s = document.querySelector('#inspector #su-code-name'); s.value = 'lammps';
        s.dispatchEvent(new Event('change', {bubbles: true}));""")
    got = H.wait(drv, """const r = document.querySelector('#inspector .su-form .sf-field[data-key="magnetic.order"]');
        const c = r && r.querySelector('[data-part]'); if (!c || !c.disabled) return null;
        const d = (c.getAttribute('aria-describedby') || '').split(' ').map((i) => document.getElementById(i)).filter(Boolean);
        return {off: r.classList.contains('sf-off'), said: d.map((x) => x.textContent).join(' '),
                reads: c.options ? c.options[c.selectedIndex].textContent : ''}""", 120)
    assert got["reads"] == "Not applicable", got
    assert got["off"] and ("LAMMPS runs force fields and machine-learned potentials here, which carry no spin, so magnetic "
                           "order does not apply.") in got["said"], got


def _code(drv, name):
    """Pick a code in Setup's Code row; False when this server does not list it."""
    return drv.execute_script("""const s = document.querySelector('#inspector #su-code-name');
        if (!s || ![...s.options].some((o) => o.value === arguments[0])) return false;
        s.value = arguments[0]; s.dispatchEvent(new Event('change', {bubbles: true})); return true""", name)


def _shown(drv, row):
    return drv.execute_script("const s = document.querySelector(arguments[0] + ' select[data-part]'); return s ? s.options[s.selectedIndex].textContent : null", row)


def test_the_order_survives_a_change_of_calculation_type(app):
    drv = app[0]
    U.reset(drv)
    _setup(drv, "NiO.cif")
    _choose(drv, "magnetic.order", "Ferromagnetic")
    H.wait(drv, READY[:-1] + " && /--magnetic-order ferromagnetic/.test(s.result.command || ''))", 300)
    calc = drv.execute_script("return window.__mace.setup.state().calc")
    other = "SP" if calc != "SP" else "OPT"
    drv.execute_script("document.querySelector(arguments[0]).click()", "#inspector .su-calc [data-calc='%s']" % other)
    H.wait(drv, READY[:-1] + " && s.calc === arguments[0])", 300, other)
    st = _state(drv)
    assert "--magnetic-order ferromagnetic" in st["cmd"], (st, U.toasts(drv))
    assert _shown(drv, ROW.format("magnetic.order")).endswith("Ferromagnetic")
    assert not [t for t in U.toasts(drv) if "magnetic" in t.lower()], U.toasts(drv)


def test_lammps_takes_no_order_and_crystal_keeps_its_own(app):
    drv = app[0]
    U.reset(drv)
    _setup(drv, "NiO.cif")
    _choose(drv, "magnetic.order", "Antiferromagnetic")
    _entries(drv)
    H.wait(drv, READY[:-1] + " && /--magnetic-order antiferromagnetic/.test(s.result.command || ''))", 300)
    if not _code(drv, "lammps"):
        pytest.skip("this server lists no LAMMPS code")
    H.wait(drv, """const r = document.querySelector('#inspector .su-form .sf-field[data-key="magnetic.order"]');
        const c = r && r.querySelector('[data-part]'); return !!c && c.disabled""", 120)
    held = drv.execute_script("const c = window.__mace.setup.state().code; return c ? JSON.stringify(c.values || {}) : null")
    assert held is not None and "magnetic" not in held, held             # LAMMPS's form posts no order
    said = U.toasts(drv)
    assert _code(drv, "crystal")
    H.wait(drv, "return !!document.querySelector(arguments[0])", 120,          # CRYSTAL's own pane is back
           '#inspector .su-cry-form .sf-field[data-key="magnetic.order"]')
    st = _state(drv)
    assert "--magnetic-order antiferromagnetic" in st["cmd"], st                # CRYSTAL's pane kept its own order
    assert _shown(drv, ROW.format("magnetic.order")).endswith("Antiferromagnetic")
    assert not [t for t in said if "agnetic order" in t], said                # nothing was cleared, so no toast says so


def test_quantum_espresso_draws_the_row_after_spin_polarized_and_passes_the_flags(app):
    drv = app[0]
    U.reset(drv)
    _setup(drv, "NiO.cif")
    if not _code(drv, "qe"):
        pytest.skip("this server lists no Quantum ESPRESSO code")
    row = '#inspector .su-form .sf-field[data-key="{}"]'
    H.wait(drv, "return !!document.querySelector(arguments[0])", 120, row.format("magnetic.order"))
    before = drv.execute_script("""let p = document.querySelector(arguments[0]).previousElementSibling;
        while (p && !p.classList.contains('sf-field')) p = p.previousElementSibling;
        return p ? [p.dataset.key || '', (p.querySelector('label') || p).textContent] : null""", row.format("magnetic.order"))
    assert before and "Spin" in before[1], before
    for key, value in (("magnetic.order", "Antiferromagnetic"), ("magnetic.cell", "Cells up to 2× the primitive cell")):
        H.wait(drv, "const r = document.querySelector(arguments[0]); return !!r && !r.hidden", 60, row.format(key))
        drv.execute_script("""const s = document.querySelector(arguments[0] + ' select[data-part]');
            const i = [...s.options].findIndex((o) => o.textContent.replace(/^\\d+ - /, '') === arguments[1]);
            s.value = s.options[i].value; s.dispatchEvent(new Event('change', {bubbles: true}))""", row.format(key), value)
    H.wait(drv, "return document.querySelectorAll('#inspector .su-form .sf-mag-list [role=option]').length === 2 || null", 120)
    drv.execute_script("document.querySelector('#inspector .su-form .sf-mag-host [data-mag-all]').click()")
    cmd = H.wait(drv, """const c = window.__mace.setup.state().code; const x = c && c.cmd && c.cmd.command;
        return x && /--magnetic-pick AFM-1,AFM-2/.test(x) ? x : null""", 300)
    assert "--magnetic-order antiferromagnetic --magnetic-cell 2x --magnetic-pick AFM-1,AFM-2" in cmd, cmd


def _footer(drv):
    return H.wait(drv, "const s = window.__mace.setup.state(); const b = document.getElementById('su-state');"
                       " return s && s.result && !s.busy && !s.pendingRun && b ? b.textContent : null", 300)


def test_the_footer_says_what_write_input_waits_for(app):
    """A deck was written but may not be saved yet: the footer says why (not "The CLI wrote no deck")."""
    drv = app[0]
    U.reset(drv)
    _setup(drv, "NiO.cif")
    _choose(drv, "magnetic.order", "Antiferromagnetic")
    _entries(drv)
    _choose(drv, "magnetic.cell", "Cells up to 2× the primitive cell")
    H.wait(drv, "return document.querySelectorAll(arguments[0] + ' [role=option]').length === 2 || null", 120, LIST)
    H.wait(drv, READY[:-1] + " && s.result.save_blocked === 'Tick at least one ordering.')", 300)
    assert _footer(drv) == "Tick at least one ordering."
    U.reset(drv)
    _setup(drv, "NiO_prim.cif")
    _choose(drv, "magnetic.order", "Antiferromagnetic")
    t5a = ("No antiferromagnetic ordering fits this cell: it holds one Ni site, and one site cannot point both ways. "
           "Search larger cells?")
    H.wait(drv, READY[:-1] + " && s.result.save_blocked === arguments[0])", 300, t5a)
    assert _footer(drv) == t5a


def test_a_switch_you_set_says_yours(app):
    """The pane's line of a magnetic switch you turned on: your value and "yours", then the default it replaces."""
    drv = app[0]
    U.reset(drv)
    _setup(drv, "NiO.cif")
    _choose(drv, "magnetic.order", "Ferromagnetic")
    row = ROW.format("magnetic.with_nm")
    H.wait(drv, "const r = document.querySelector(arguments[0]); return !!r && !r.hidden", 60, row)
    drv.execute_script("document.querySelector(arguments[0] + ' input[type=checkbox]').click()", row)
    H.wait(drv, READY[:-1] + " && /--magnetic-with-nm/.test(s.result.command || ''))", 300)
    lines = H.wait(drv, """const r = document.querySelector(arguments[0]); const x = r && [...r.querySelectorAll('.sf-meta')].map((p) => p.textContent);
        return x && x.some((t) => / · yours/.test(t)) ? x : null""", 60, row)
    assert "Yes · yours (default: No)" in lines, lines
