"""Build Crystal… (crystal.build's panel, js/lazy/builder_crystal.js; BUILDER_UX_AUDIT.md §3, §4.0): the space group
grouped by crystal system with each system's plain box, the lattice with the values the system fixes read-only and
their reasons, the atom table with the periodic-table chip, the special positions highlighted in the live preview and
put on an atom by a click, a subgroup or P1 before Create, the hints of an empty dialog, the 1024 × 640 fit and Esc.
Reduce Symmetry… (crystal.reduce's panel, js/lazy/builder_reduce.js) on the suite's diamond: the group found, the list
with P1 preselected and its muted line, This structure as one undo step with the Inspector's declared line, a
subgroup through to the Save dialog's option and a saved symmetrized copy, the cell refreshing the list, New tab with
the declaration, the Inspector's button and the command, and the grayed entry on a slab; a row that changes
the cell, the Repeat field, the Orientation control, and Build Crystal's pick of a subgroup that changes the cell.
Checked through the real ``mace gui`` child process in Firefox and, when a chromedriver is found, in Chromium.

Sources of the expected values (V2): rock salt's 8 atoms and the sites under P4/mmm (6) by hand from the groups'
operations (tests/test_bld_crystal.py writes the calculation out); the orbit sizes the marks show are the positions'
multiplicities in the report the panel reads (4 for 4a: Fm-3m's four lattice points); the texts from their
modules (mace.builder.crystal's constants, the subgroup note); the panel budget is contract BK88's 20 KB.
"""
import gzip
import os
import shutil
from pathlib import Path

import pytest

import guiharness as H
import p4util as U

STATIC = H.REPO_ROOT / "mace" / "gui" / "static"
DLG = "document.getElementById('builder-crystal.build')"
CLEAR = "Object.keys(localStorage).filter((k) => k.startsWith('mace.gui.builder.')).forEach((k) => localStorage.removeItem(k))"

pytestmark = pytest.mark.gui


def _chromium_or_skip():
    driver = os.environ.get("MACE_GUI_CHROMEDRIVER") or shutil.which("chromedriver")
    binary = os.environ.get("MACE_GUI_CHROME") or next((shutil.which(n) for n in H.CHROME_NAMES if shutil.which(n)),
                                                      None)
    if not (driver and binary):
        pytest.skip("[needs Chromium] no chromedriver or no Chromium-family browser found "
                    "(set MACE_GUI_CHROMEDRIVER and MACE_GUI_CHROME)")
    return H.chromium()


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    pytest.importorskip("selenium.webdriver")
    pytest.importorskip("ase")
    pytest.importorskip("spglib")
    tmp = tmp_path_factory.mktemp("bldcrystal")
    root, xdg = H.examples_copy(tmp), tmp / "xdg"
    from ase.build import fcc111                                 # a slab: Reduce Symmetry needs a 3D structure
    import ase.io
    slab = fcc111("Cu", (1, 1, 3), vacuum=6.0)
    slab.info.clear()
    ase.io.write(str(root / "structures" / "cu_slab.xyz"), slab, format="extxyz")
    proc, base, _ = H.start_server(root, xdg, MACE_GUI_NO_WARMUP="1", MACE_GUI_MAX_WORKERS="2",
                                   MACE_SITE_CONFIG=str(tmp / "site.toml"))
    yield {"base": base, "root": root}
    proc.terminate()
    proc.wait(timeout=15)


@pytest.fixture(scope="module", params=["firefox", "chromium"])
def browser(request, served):
    drv = H.firefox() if request.param == "firefox" else _chromium_or_skip()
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
    H.wait(drv, "return window.__mace.commands.some((c) => c.id === 'build.crystal.build')", 60)
    yield drv
    drv.execute_script(f"const d = {DLG}; if (d && d.open) d.querySelector('[data-act=cancel]').click()")


# ---------------------------------------------------------------- helpers

def js(drv, src, *a):
    return drv.execute_script(src, *a)


def open_panel(drv):
    H.wait(drv, "return window.__mace.menuReason('build.crystal.build') === ''", 15)
    js(drv, "window.__mace.run('build.crystal.build')")
    H.wait(drv, f"const d = {DLG}; return d && d.open && d.dataset.panel === 'builder_crystal' && !!d.querySelector('.bc-sg option')", 40)


def choose_group(drv, value):
    js(drv, f"const s = {DLG}.querySelector('.bc-sg'); s.value = arguments[0]; s.dispatchEvent(new Event('change'))", str(value))
    H.wait(drv, f"const d = {DLG}; return d.__builder.state.rep && d.__builder.state.group === arguments[0]", 30,
           1 if str(value).startswith("box:") else int(value))


def type_lattice(drv, key, value):
    js(drv, f"""const i = {DLG}.querySelector('.bc-lat input[data-k="' + arguments[0] + '"]'); i.value = arguments[1];
        i.dispatchEvent(new Event('input', {{bubbles: true}}))""", key, str(value))


def lattice(drv):
    return js(drv, f"""return Object.fromEntries([...{DLG}.querySelectorAll('.bc-lf')].map((l) => [l.dataset.key,
        [l.querySelector('input').readOnly, (l.querySelector('.bc-why') || {{}}).textContent || '']]))""")


def add_atom(drv, symbol, xyz=None):
    js(drv, f"{DLG}.querySelector('.bc-add').click()")
    H.wait(drv, "return !!document.querySelector('.ptable .pt-search')", 15)
    js(drv, """const s = document.querySelector('.ptable .pt-search'); s.value = arguments[0]; s.dispatchEvent(new Event('input'));
        s.dispatchEvent(new KeyboardEvent('keydown', {key: 'Enter', bubbles: true}))""", symbol)
    H.wait(drv, "return !document.querySelector('.ptable')", 10)
    if xyz is not None:
        i = js(drv, f"return {DLG}.__builder.state.rows.length - 1")
        for c, x in enumerate(xyz):
            js(drv, f"""const inp = {DLG}.querySelector('tr[data-i="' + arguments[0] + '"] input[data-c="' + arguments[1] + '"]');
                inp.value = arguments[2]; inp.dispatchEvent(new Event('input', {{bubbles: true}}))""", i, c, str(x))


def wait_fresh(drv, timeout=120):
    H.wait(drv, f"""const d = {DLG}, v = d && d.querySelector('.bp-view');
        return v && v.dataset.state === 'fresh' && !d.querySelector('.bld-go').disabled""", timeout)


def rows(drv):
    return js(drv, f"return {DLG}.__builder.state.rows.map((r) => [r.el, r.f.map((x) => Math.round(x * 1e6) / 1e6)])")


def readout(drv):
    return js(drv, f"return {DLG}.querySelector('.bld-readout').textContent")


def rock_salt(drv):
    open_panel(drv)
    choose_group(drv, 225)
    type_lattice(drv, "crystal.a", 5.64)
    add_atom(drv, "Na", (0, 0, 0))
    add_atom(drv, "Cl", (0.5, 0.5, 0.5))
    wait_fresh(drv)


# ---------------------------------------------------------------- tests

def test_the_panel_is_not_loaded_at_boot(page):
    loaded = js(page, "return performance.getEntriesByType('resource').some((e) => /builder_crystal\\.js/.test(e.name))")
    assert not loaded
    open_panel(page)
    assert js(page, f"return {DLG}.querySelector('h2').textContent") == "Build Crystal"


@pytest.mark.guismoke
def test_rock_salt_in_fm_3m(page):
    rock_salt(page)
    lat = lattice(page)
    assert lat["crystal.b"] == [True, "= a (cubic)"] and lat["crystal.c"] == [True, "= a (cubic)"]
    assert all(lat[k] == [True, "90° (cubic)"] for k in ("crystal.alpha", "crystal.beta", "crystal.gamma"))
    assert lat["crystal.a"][0] is False
    assert js(page, f"return {DLG}.querySelector('.bp-pane').dataset.drawn") == "atoms"
    assert js(page, f"return {DLG}.dataset.previewN") == "8"                  # 4 lattice points × 2 sites
    assert "Fm-3m (No. 225)" in readout(page)
    counts = js(page, f"return [...{DLG}.querySelectorAll('.bc-n')].map((x) => x.textContent)")
    assert counts == ["4", "4"]
    U.no_errors(page)


def test_hovering_a_position_marks_it(page):
    rock_salt(page)
    li = lambda i: f"{DLG}.querySelector('.bc-pos li[data-p=\"' + {i} + '\"]')"   # noqa: E731
    js(page, f"{li(0)}.dispatchEvent(new MouseEvent('mouseover', {{bubbles: true}}))")
    H.wait(page, f"return {DLG}.querySelector('.bp-pane').dataset.marked === '4'", 10)     # 4a: its 4 points
    js(page, f"{DLG}.querySelector('.bc-pos').dispatchEvent(new MouseEvent('mouseleave'))")
    H.wait(page, f"return {DLG}.querySelector('.bp-pane').dataset.marked === '0'", 10)
    line = js(page, f"return [...{DLG}.querySelectorAll('.bc-pos li')].findIndex((x) => x.dataset.dim === '1')")
    js(page, f"{li(line)}.dispatchEvent(new MouseEvent('mouseover', {{bubbles: true}}))")
    H.wait(page, f"return Number({DLG}.querySelector('.bp-pane').dataset.marked) > 0", 10)
    plane = js(page, f"return [...{DLG}.querySelectorAll('.bc-pos li')].findIndex((x) => x.dataset.dim === '2')")
    js(page, f"{li(plane)}.dispatchEvent(new MouseEvent('mouseover', {{bubbles: true}}))")
    H.wait(page, f"return Number({DLG}.querySelector('.bp-pane').dataset.marked) > 0", 10)
    js(page, f"{DLG}.querySelector('.bc-all input').click()")
    U.shot(page, "bld_crystal_marks")


def test_a_click_puts_the_selected_atom_on_a_position(page):
    rock_salt(page)
    js(page, f"{DLG}.querySelector('tr[data-i=\"0\"] input[data-c=\"0\"]').focus()")
    eight = js(page, f"return [...{DLG}.querySelectorAll('.bc-pos li b')].findIndex((b) => b.textContent.startsWith('8'))")
    js(page, f"{DLG}.querySelectorAll('.bc-pos li')[arguments[0]].click()", eight)
    assert rows(page)[0] == ["Na", [0.25, 0.25, 0.25]]
    line = js(page, f"return [...{DLG}.querySelectorAll('.bc-pos li')].findIndex((x) => x.textContent.includes('x, 0, 0'))")
    js(page, f"{DLG}.querySelectorAll('.bc-pos li')[arguments[0]].click()", line)
    ro = js(page, f"return [...{DLG}.querySelectorAll('tr[data-i=\"0\"] .bc-xyz')].map((x) => x.readOnly)")
    assert ro == [False, True, True]                                          # x free, y and z follow


#: regression pin: the groups of Build Crystal's subgroup list for Fm-3m, in order, as the base commit lists them, without
#: the group itself (U-061)
BASE_ROCK_SALT = [216, 209, 202, 224, 221, 196, 69, 215, 207, 205, 201, 200, 138, 134, 129, 127, 125, 123, 68, 65,
                  64, 42, 22, 198, 195, 166, 117, 115, 113, 111, 100, 99, 90, 89, 86, 85, 83, 61, 59, 56, 55, 53, 50, 48,
                  47, 41, 38, 35, 21, 15, 12, 160, 155, 148, 81, 75, 32, 31, 30, 25, 19, 18, 16, 14, 13, 10, 9, 8, 5, 146,
                  7, 6, 3, 2, 1]


def test_a_subgroup_and_p1_before_create(page):
    rock_salt(page)
    js(page, f"{DLG}.querySelector('.bc-sub-btn').click()")
    H.wait(page, f"return {DLG}.querySelectorAll('.bc-sub-list li').length > 10", 30)
    groups = js(page, f"return [...{DLG}.querySelectorAll('.bc-sub-list li')].map((x) => Number(x.dataset.g))")
    assert 123 in groups and 221 in groups
    # the list holds every subgroup: I4/mmm, which needs another cell, is a row with its tag; the rows without a
    # tag are the list as it was (the rows in this cell: BASE_ROCK_SALT below, a regression pin)
    assert 139 in groups
    assert js(page, f"return {DLG}.querySelector('.bc-sub-list li[data-key=\"139\"] .br-tag').textContent") == "new cell"
    plain = js(page, f"""return [...{DLG}.querySelectorAll('.bc-sub-list li')].filter((x) => !x.querySelector('.br-tag'))
        .map((x) => Number(x.dataset.g))""")
    assert plain == BASE_ROCK_SALT and len(groups) > len(plain)
    from mace.builder.crystal import SUBGROUP_NOTE_BUILD
    assert SUBGROUP_NOTE_BUILD == ("Rows marked new cell, new origin or new axes move the structure into the "
                                   "subgroup's standard cell.")
    assert js(page, f"return {DLG}.querySelector('.bc-sub-note').textContent") == SUBGROUP_NOTE_BUILD
    U.shot(page, "bld_crystal_subgroups")
    js(page, f"{DLG}.querySelector('.bc-sub-list li[data-key=\"123\"]').click()")
    H.wait(page, f"return {DLG}.__builder.state.group === 123 && {DLG}.__builder.state.rows.length === 6", 30)
    H.wait(page, f"return {DLG}.querySelector('.bld-readout').textContent.includes('P4/mmm (No. 123)')", 60)
    wait_fresh(page)
    assert js(page, f"return {DLG}.dataset.previewN") == "8"
    js(page, f"{DLG}.querySelector('.bc-undo').click()")
    H.wait(page, f"return {DLG}.__builder.state.group === 225 && {DLG}.__builder.state.rows.length === 2", 30)
    js(page, f"{DLG}.querySelector('.bc-p1').click()")
    H.wait(page, f"return {DLG}.__builder.state.group === 1 && {DLG}.__builder.state.rows.length === 8", 30)
    H.wait(page, f"return {DLG}.querySelector('.bld-readout').textContent.includes('P1 (No. 1)')", 60)
    wait_fresh(page)
    U.shot(page, "bld_crystal_p1")
    n = js(page, "return window.__mace.docs().length")
    js(page, f"{DLG}.querySelector('.bld-go').click()")
    H.wait(page, "return window.__mace.docs().length === arguments[0] + 1", 60, n)
    H.wait(page, "const d = window.__mace.doc(); return d && d.structure && d.structure.numbers.length === 8", 30)
    assert U.doc(page)["sg"] == 225                              # the same crystal: spglib still finds Fm-3m


def test_the_cubic_box(page):
    open_panel(page)
    choose_group(page, "box:Cubic")
    lat = lattice(page)
    assert lat["crystal.a"][0] is False and lat["crystal.b"] == [True, "= a (cubic)"]
    assert lat["crystal.gamma"] == [True, "90° (cubic)"]
    type_lattice(page, "crystal.a", 4.0)
    add_atom(page, "Po", (0, 0, 0))
    wait_fresh(page)
    assert js(page, f"return {DLG}.dataset.previewN") == "1" and "P1 (No. 1)" in readout(page)


def test_an_empty_dialog_says_what_to_do(page):
    open_panel(page)
    from mace.builder.crystal import HINT_ATOMS, HINT_GROUP
    go = js(page, f"const b = {DLG}.querySelector('.bld-go'); return [b.disabled, b.title]")
    assert go == [True, HINT_GROUP]
    assert js(page, f"return {DLG}.querySelector('.bp-hint').textContent") == HINT_GROUP
    choose_group(page, 225)
    type_lattice(page, "crystal.a", 5.0)
    H.wait(page, f"return {DLG}.querySelector('.bp-hint').textContent === arguments[0]", 10, HINT_ATOMS)
    U.shot(page, "bld_crystal_empty")


def test_a_refusal_shows_under_its_field(page):
    open_panel(page)
    choose_group(page, 225)
    type_lattice(page, "crystal.a", 5.64)
    add_atom(page, "Na", (0, 0, 0))
    add_atom(page, "Na", (0, 0.5, 0.5))                          # a lattice translation of the first site
    H.wait(page, f"return !!{DLG}.querySelector('[data-sec=\"atoms\"] .bld-field-refusal')", 60)
    text = js(page, f"return {DLG}.querySelector('[data-sec=\"atoms\"] .bld-field-refusal').textContent")
    assert text == "Sites 1 and 2 generate the same position; remove one of them or move it"
    U.shot(page, "bld_crystal_refusal")


def test_the_filter_takes_a_number_or_a_symbol(page):
    open_panel(page)
    filt = f"{DLG}.querySelector('.bc-filter')"
    js(page, f"{filt}.value = 'p63/mmc'; {filt}.dispatchEvent(new Event('input'))")
    opts = js(page, f"return [...{DLG}.querySelectorAll('.bc-sg option')].map((o) => o.value).filter(Boolean)")
    assert opts == ["194"]
    js(page, f"{filt}.value = '22'; {filt}.dispatchEvent(new Event('input'))")
    opts = js(page, f"return [...{DLG}.querySelectorAll('.bc-sg option')].map((o) => o.value).filter(Boolean)")
    assert "225" in opts and "22" in opts and "194" not in opts


def test_it_fits_and_esc_closes(page):
    U.reset(page, 1024, 640)
    open_panel(page)
    r = js(page, f"const b = {DLG}.getBoundingClientRect(); return [b.left, b.top, b.right, b.bottom, innerWidth, innerHeight]")
    assert r[0] >= 0 and r[1] >= 0 and r[2] <= r[4] and r[3] <= r[5], r
    js(page, f"{DLG}.querySelector('.bc-sg').focus()")
    U.keys(page, "")                                       # Escape
    H.wait(page, f"const d = {DLG}; return !d || !d.open", 10)


def test_the_panel_budget():
    for p in (STATIC / "js" / "lazy" / "builder_crystal.js", STATIC / "js" / "lazy" / "builder_reduce.js",
              STATIC / "css" / "builder_crystal.css"):
        assert len(gzip.compress(p.read_bytes())) <= 20 * 1024, p


# ---------------------------------------------------------------- Reduce Symmetry (part B)
# The suite's diamond (examples/gui/structures/diamond.cif, Fd-3m, 8 atoms in its conventional cell): its subgroups in
# this cell, as crystal.reduce lists them (tests/test_bld_crystal.py checks the rule), include F-43m (216, index 2);
# in the primitive cell only R3m, R3 (setting 2) and P1. Under F-43m diamond's 8 atoms are 2 sites (4a and 4c)
RDLG = "document.querySelector('dialog.builder-dialog.br-dialog[open]')"


def open_reduce(drv, how="window.__mace.run('build.crystal.reduce')"):
    H.wait(drv, "return window.__mace.menuReason('build.crystal.reduce') === ''", 15)
    js(drv, how)
    H.wait(drv, f"const d = {RDLG}; return d && d.dataset.panel === 'builder_reduce' && d.querySelectorAll('.br-list li[data-n]').length > 2", 40)


def diamond(drv):
    U.open_doc(drv, "structures/diamond.cif")
    H.wait(drv, "const e = window.__mace.editor && window.__mace.editor.doc(); return !!e", 20)


def reduce_go(drv):
    H.wait(drv, f"""const d = {RDLG}, v = d && d.querySelector('.bp-view');
        return v && v.dataset.state === 'fresh' && !d.querySelector('.bld-go').disabled""", 120)
    js(drv, f"{RDLG}.querySelector('.bld-go').click()")


def inspector_sym(drv):
    H.wait(drv, "return !!document.querySelector('#inspector .ins-sym')", 20)
    return js(drv, "return document.querySelector('#inspector .ins-sym').textContent")


def declared(drv):
    return js(drv, "const e = window.__mace.editor.doc(); return e && e.srv.structure ? e.srv.structure.declared || null : null")


def show_in_this_cell(drv):
    """Show: In this cell (the kind's own segmented field), and the list redrawn without a tagged row."""
    js(drv, f"{RDLG}.querySelector('.sf-field[data-key=\"reduce.subgroups\"] [data-seg-i=\"1\"]').click()")
    H.wait(drv, f"""const d = {RDLG}; return d.querySelectorAll('.br-list li[data-n]').length > 2
        && !d.querySelector('.br-list .br-tag')""", 60)


def atoms_now(drv):
    return js(drv, "const e = window.__mace.editor.doc(); return e && e.srv.structure ? e.srv.structure.numbers.length : null")


def test_reduce_to_p1_in_place(page):
    diamond(page)
    open_reduce(page)
    from mace.builder.crystal import SUBGROUP_NOTE
    d = RDLG
    assert "Fd-3m" in js(page, f"return {d}.querySelector('.br-found').textContent")
    ns = js(page, f"return [...{d}.querySelectorAll('.br-list li[data-n]')].map((x) => Number(x.dataset.n))")
    assert ns[0] == 227 and ns[-1] == 1 and 216 in ns
    assert js(page, f"return {d}.querySelector('.br-list li[aria-selected=\"true\"]').dataset.n") == "1"   # P1 preselected
    assert js(page, f"return {d}.querySelector('.br-note').textContent") == SUBGROUP_NOTE
    assert js(page, "return window.__mace.builderFrame().result") == "inplace"
    U.shot(page, "bld_reduce_dialog")
    reduce_go(page)
    H.wait(page, "const e = window.__mace.editor.doc(); return e && e.rows.length === 2 && e.pending === 0 && !e.waiting", 30)
    assert U.ed_state(page)["rows"][1] == "Reduce symmetry to P1"
    assert declared(page) == {"number": 1, "setting": 1, "symbol": "P1"}
    text = inspector_sym(page)
    assert "Declared: P1" in text and "Lower than" not in text
    H.wait(page, "const e = window.__mace.editor.doc(); return e.symMode === 'p1' && e.srv.structure.locked === false", 15)
    js(page, "document.activeElement.blur(); window.__mace.run('edit.undo')")
    H.wait(page, "const e = window.__mace.editor.doc(); return e.pending === 0 && !e.waiting && !e.srv.structure.declared", 30)
    assert "Declared" not in inspector_sym(page)
    U.no_errors(page)


def test_a_subgroup_saves_in_it(page, served):
    diamond(page)
    open_reduce(page)
    assert js(page, f"return {RDLG}.__reduce.pick(216)")
    H.wait(page, f"return {RDLG}.querySelector('.br-list li[aria-selected=\"true\"]').dataset.n === '216'", 15)
    H.wait(page, f"return {RDLG}.querySelector('.br-sites').textContent === '1 site → 2 sites, 8 atoms'", 120)
    reduce_go(page)
    H.wait(page, "const e = window.__mace.editor.doc(); return e && e.pending === 0 && !e.waiting && !!e.srv.structure.declared", 30)
    assert declared(page)["number"] == 216
    line = js(page, "return document.querySelector('#inspector .ins-declared').textContent")
    assert line == "Declared: F43m (No. 216), a subgroup of the group found"      # the bar is drawn over the 4
    U.shot(page, "bld_reduce_inspector")
    js(page, "window.__mace.run('file.saveAs')")
    H.wait(page, "const d = document.getElementById('save-as'); return d && d.open", 20)
    opt = js(page, "return document.querySelector('#save-as [data-k=fmt] option[value=\"cif:symmetrized\"]').textContent")
    assert opt == "CIF in F-43m (declared)"
    U.shot(page, "bld_reduce_save")
    js(page, """const d = document.getElementById('save-as'), f = d.querySelector('[data-k=fmt]');
        d.querySelector('[data-k=dir]').value = '';
        f.value = 'cif:symmetrized'; f.dispatchEvent(new Event('change'));
        d.querySelector('[data-k=name]').value = 'diamond_f43m.cif'; d.querySelector('[data-v=save]').click()""")
    out = served["root"] / "diamond_f43m.cif"
    assert H._poll(out.exists, 20), "Save As wrote no diamond_f43m.cif"
    text = out.read_text()
    assert "_symmetry_Int_Tables_number 216" in text
    import ase.io
    assert len(ase.io.read(str(out))) == 8


def test_the_cell_refreshes_the_list(page):
    diamond(page)
    open_reduce(page)
    seg = f"{RDLG}.querySelector('.sf-field[data-key=\"reduce.cell\"] [data-seg-i=\"' + arguments[0] + '\"]')"
    show_in_this_cell(page)                                        # the list as it was: the rows in this cell
    js(page, f"{seg}.click()", 1)                                  # Primitive
    H.wait(page, f"return [...{RDLG}.querySelectorAll('.br-list li[data-n]')].map((x) => x.dataset.n).join() === '160,146,1'", 60)
    assert "setting 2" in js(page, f"return {RDLG}.querySelector('.br-list li[data-n=\"160\"]').textContent")
    js(page, f"{seg}.click()", 2)                                  # Conventional: diamond's own cell again
    H.wait(page, f"return {RDLG}.querySelectorAll('.br-list li[data-n]').length === 24", 60)
    # the twin under the default list (Show: All): the primitive cell also lists Fd-3m itself, in its own cell
    js(page, f"{RDLG}.querySelector('.sf-field[data-key=\"reduce.subgroups\"] [data-seg-i=\"0\"]').click()")
    H.wait(page, f"return {RDLG}.querySelectorAll('.br-list li[data-n]').length > 24", 60)
    js(page, f"{seg}.click()", 1)
    H.wait(page, f"""const li = {RDLG}.querySelector('.br-list li[data-key="227"]');
        return li && li.querySelector('.br-tag') && li.querySelector('.br-tag').textContent === 'new cell'""", 60)
    assert js(page, f"return {RDLG}.querySelectorAll('.br-list li[data-n]').length") > 3


def test_new_tab_carries_the_declaration(page):
    diamond(page)
    open_reduce(page)
    js(page, f"{RDLG}.__reduce.pick(216)")
    js(page, f"{RDLG}.querySelector('[data-r=new]').click()")
    H.wait(page, "const f = window.__mace.builderFrame(); return f && f.result === 'new'", 15)
    n = js(page, "return window.__mace.docs().length")
    reduce_go(page)
    H.wait(page, "return window.__mace.docs().length === arguments[0] + 1", 60, n)
    H.wait(page, "const e = window.__mace.editor.doc(); return e && e.pending === 0 && !e.waiting && !!e.srv.structure.declared", 60)
    assert U.doc(page)["title"].startswith("diamond_reduce")
    assert declared(page)["number"] == 216


def test_the_inspector_and_the_command_open_it(page):
    diamond(page)
    inspector_sym(page)
    js(page, "document.querySelector('#inspector .ins-reduce').click()")
    H.wait(page, "const f = window.__mace.builderFrame(); return f && f.id === 'crystal.reduce'", 40)
    js(page, f"{RDLG}.querySelector('[data-act=cancel]').click()")
    H.wait(page, "return !window.__mace.builderFrame()", 15)
    js(page, "window.__mace.run('build.crystal.reduce')")          # the command (the palette's "Reduce Symmetry…")
    H.wait(page, "const f = window.__mace.builderFrame(); return f && f.id === 'crystal.reduce'", 40)
    U.shot(page, "bld_reduce_command")
    js(page, f"{RDLG}.querySelector('[data-act=cancel]').click()")


def test_a_slab_cannot_reduce(page):
    U.open_doc(page, "structures/cu_slab.xyz")
    H.wait(page, "return window.__mace.menuReason('build.crystal.reduce') === 'Needs a 3D structure'", 30)


# ---------------------------------------------------------------- subgroups that need another cell
# Diamond → I4₁/amd (141): PyXtal 1.1.5's t_subgroup.json lists 141 three times at index 3 under 227 (one class of
# three orientations), each with a transformation of determinant ½: the 8 atoms of the conventional cell become 4
# (tests/test_bld_crystal_subgroups.py cites the file and copies the rows). The 24 rows "in this cell" are the base
# commit's list (a regression pin).

def pick_141(drv):
    diamond(drv)
    open_reduce(drv)
    assert js(drv, f"return {RDLG}.__reduce.pick(141)")
    H.wait(drv, f"return {RDLG}.querySelector('.br-list li[aria-selected=\"true\"]').dataset.n === '141'", 15)
    H.wait(drv, f"return {RDLG}.querySelector('.br-sites').textContent.includes('8 → 4 atoms')", 120)


def test_a_row_that_changes_the_cell(page):
    diamond(page)
    open_reduce(page)
    d = RDLG
    assert js(page, f"return {d}.querySelector('.br-note').textContent") == (
        "Rows marked new cell, new origin or new axes move the structure into the subgroup's standard cell. "
        "Subgroups with a larger cell appear after a repeat.")
    H.wait(page, f"const li = {d}.querySelector('.br-list li[data-n=\"141\"] .br-cell'); return li && li.textContent.includes('atoms')", 60)
    row = js(page, f"""const li = {d}.querySelector('.br-list li[data-n="141"]');
        return [li.dataset.key, li.querySelector('b').textContent, li.querySelector('.bld-term span').textContent,
                li.querySelector('.br-tag').textContent, li.querySelector('.br-cell').textContent, li.textContent]""")
    assert row[0] == "141" and row[1] == "141" and row[2] == "141 I4₁/amd" and row[3] == "new cell"
    assert row[4].startswith("8 → 4 atoms · 3 orientations · a′ = ") and "origin" in row[4]
    assert "index 3" in row[5]
    tags = js(page, f"return [...new Set([...{d}.querySelectorAll('.br-list .br-tag')].map((x) => x.textContent))]")
    assert set(tags) <= {"new cell", "new origin", "new axes"} and "new cell" in tags
    # the rows in this cell keep their one line
    assert js(page, f"return {d}.querySelector('.br-list li[data-n=\"216\"] .br-cell')") is None
    U.shot(page, "bld_reduce_all")
    assert js(page, f"return {d}.__reduce.pick(141)")
    H.wait(page, f"return {d}.querySelector('.br-list li[aria-selected=\"true\"]').dataset.n === '141'", 15)
    H.wait(page, f"return {d}.querySelector('.br-sites').textContent.includes('8 → 4 atoms')", 120)
    assert js(page, f"return {d}.querySelector('.br-sites').textContent") == "1 site → 1 site, 8 → 4 atoms"
    # the orientations are the Orientation control's (S1: 141 three times under 227), the first one chosen
    assert js(page, f"""const o = {d}.querySelector('.br-orient'), s = o.querySelector('select');
        return [o.hidden, s.value, s.options[s.selectedIndex].textContent, s.options.length]""") == [False, "1", "1 of 3", 3]
    change = js(page, f"return {d}.querySelector('.br-change').textContent")
    assert change.startswith("New cell: a′ = ") and "; origin " in change and change == "New cell: " + row[4].split(" · ", 2)[2]
    # This structure stays the result while the row's answer comes in, and it is what Apply does
    H.wait(page, f"const v = {d}.querySelector('.bp-view'); return v && v.dataset.state === 'fresh'", 60)
    assert js(page, f"return {d}.querySelector('.bld-result [data-r=\"inplace\"]').getAttribute('aria-checked')") == "true"
    assert js(page, f"return {d}.querySelector('.bld-go-label').textContent") == "Apply"
    U.shot(page, "bld_reduce_picked")
    reduce_go(page)
    H.wait(page, "const e = window.__mace.editor.doc(); return e && e.rows.length === 2 && e.pending === 0 && !e.waiting", 30)
    assert U.ed_state(page)["rows"][1] == "Reduce symmetry to I4₁/amd"           # one undo step
    assert atoms_now(page) == 4
    assert declared(page) == {"number": 141, "setting": 1, "symbol": "I4₁/amd"}
    line = js(page, "return document.querySelector('#inspector .ins-declared').textContent")
    assert line == "Declared: I4₁/amd (No. 141), a subgroup of the group found"
    U.shot(page, "bld_reduce_inspector_141")
    js(page, "document.activeElement.blur(); window.__mace.run('edit.undo')")
    H.wait(page, "const e = window.__mace.editor.doc(); return e.pending === 0 && !e.waiting && !e.srv.structure.declared", 30)
    assert atoms_now(page) == 8
    U.no_errors(page)


#: regression pin: the groups of diamond's rows in this cell, in order, as the base commit lists them
BASE_DIAMOND = [227, 216, 210, 203, 196, 70, 215, 212, 43, 22, 198, 195, 113, 111, 21, 160, 81, 19, 18, 16, 5, 146, 3, 1]


def test_in_this_cell_is_the_earlier_list(page):
    diamond(page)
    open_reduce(page)
    every = js(page, f"return {RDLG}.querySelectorAll('.br-list li[data-n]').length")
    show_in_this_cell(page)
    ns = js(page, f"return [...{RDLG}.querySelectorAll('.br-list li[data-n]')].map((x) => Number(x.dataset.n))")
    assert ns == BASE_DIAMOND and every > len(ns)
    assert not js(page, f"return {RDLG}.querySelectorAll('.br-list .br-tag, .br-list .br-cell').length")
    assert js(page, f"return {RDLG}.querySelector('.sf-field[data-key=\"reduce.subgroups\"]').textContent").startswith("Show")
    U.shot(page, "bld_reduce_in_this_cell")


def test_new_tab_is_in_the_subgroups_cell(page, served):
    pick_141(page)
    js(page, f"{RDLG}.querySelector('[data-r=new]').click()")
    H.wait(page, "const f = window.__mace.builderFrame(); return f && f.result === 'new'", 15)
    n = js(page, "return window.__mace.docs().length")
    reduce_go(page)
    H.wait(page, "return window.__mace.docs().length === arguments[0] + 1", 60, n)
    H.wait(page, "const e = window.__mace.editor.doc(); return e && e.pending === 0 && !e.waiting && !!e.srv.structure.declared", 60)
    assert U.doc(page)["title"].startswith("diamond_reduce")
    assert atoms_now(page) == 4 and declared(page)["number"] == 141
    js(page, "window.__mace.run('file.saveAs')")
    H.wait(page, "const d = document.getElementById('save-as'); return d && d.open", 20)
    js(page, """const d = document.getElementById('save-as'), f = d.querySelector('[data-k=fmt]');
        d.querySelector('[data-k=dir]').value = '';
        f.value = 'cif:symmetrized'; f.dispatchEvent(new Event('change'));
        d.querySelector('[data-k=name]').value = 'diamond_i41amd.cif'; d.querySelector('[data-v=save]').click()""")
    out = served["root"] / "diamond_i41amd.cif"
    H.wait(page, "return true", 1)
    import ase.io
    for _ in range(100):
        if out.exists() and out.stat().st_size:
            break
        H.wait(page, "return new Promise((r) => setTimeout(() => r(true), 200))", 5)
    assert "_symmetry_Int_Tables_number 141" in out.read_text()
    assert len(ase.io.read(str(out))) == 4
    out.unlink()


def test_reduce_fits_1024_by_640(page):
    U.reset(page, 1024, 640)
    pick_141(page)
    r = js(page, f"const b = {RDLG}.getBoundingClientRect(); return [b.left, b.top, b.right, b.bottom, innerWidth, innerHeight]")
    assert r[0] >= 0 and r[1] >= 0 and r[2] <= r[4] and r[3] <= r[5], r
    # the list does not scroll sideways: a long cell line is cut with an ellipsis and kept whole in its title
    w = js(page, f"const l = {RDLG}.querySelector('.br-list'); return [l.scrollWidth, l.clientWidth]")
    assert w[0] <= w[1], w
    assert js(page, f"const c = {RDLG}.querySelector('.br-list li[data-n=\"141\"] .br-cell'); return c.title === c.textContent")
    js(page, f"{RDLG}.querySelector('[data-act=cancel]').click()")


# ---------------------------------------------------------------- the repeat, the orientations, Build Crystal's pick
# Diamond's cell doubled along a holds 2 · 8 = 16 atoms; I4₁/amd has three orientations in diamond's cell (PyXtal
# 1.1.5's t_subgroup.json: 141 three times under 227) and rock salt's I4/mmm cell is a/√2, a/√2, a with 8 / 2 = 4
# atoms (139 at index 3 under 225, determinant ½); tests/test_bld_crystal_subgroups.py cites the file.

def repeat_inputs(drv):
    return js(drv, f"return [...{RDLG}.querySelectorAll('.br-rep input[data-n]')].map((x) => x.value)")


def type_repeat(drv, values):
    """Type the three multiples (an empty text clears one) and commit, as leaving the field does."""
    js(drv, f"""const ins = [...{RDLG}.querySelectorAll('.br-rep input[data-n]')];
        ins.forEach((x, i) => {{ x.value = arguments[0][i]; x.dispatchEvent(new Event('input', {{bubbles: true}})); }});
        ins[0].dispatchEvent(new Event('change', {{bubbles: true}}));""", [str(v) for v in values])


def repeat_matrix(drv):
    return js(drv, f"""return [...{RDLG}.querySelectorAll('.sf-field[data-key="reduce.repeat"] .sf-grid [data-part]')]
        .map((x) => x.value)""")


def list_length(drv):
    return js(drv, f"return {RDLG}.querySelectorAll('.br-list li[data-n]').length")


def test_the_repeat_lengthens_the_list(page):
    from mace.builder.crystal import SUBGROUP_NOTE
    diamond(page)
    open_reduce(page)
    d = RDLG
    every = list_length(page)
    assert repeat_inputs(page) == ["", "", ""] and repeat_matrix(page) == [""] * 9
    row = f"{d}.querySelector('.sf-field[data-key=\"reduce.repeat\"]')"
    assert js(page, f"return {row}.querySelector('label').textContent") == "Repeat"
    assert js(page, f"return {row}.querySelector('.sf-meta').textContent") == "Not set: no repeat"
    # the kind's own 3 × 3 field is the value and is not shown until Matrix is pressed
    assert js(page, f"return {row}.querySelector('.sf-grid').offsetParent === null")
    type_repeat(page, (2, "", ""))
    H.wait(page, f"return {d}.querySelectorAll('.br-list li[data-n]').length > arguments[0]", 120, every)
    assert repeat_matrix(page) == ["2", "0", "0", "0", "1", "0", "0", "0", "1"]
    assert repeat_inputs(page) == ["2", "1", "1"]
    H.wait(page, f"const v = {d}.querySelector('.bp-view'); return v && v.dataset.state === 'fresh'", 120)
    assert js(page, f"return {d}.querySelector('.br-sites').textContent").endswith(", 16 atoms")   # 2 · 8
    assert js(page, f"return {d}.querySelector('.br-note').textContent") == SUBGROUP_NOTE
    U.shot(page, "bld_reduce_repeat")
    # twice along each edge: 192 · 8 = 1536 operations, above the limit, and the note names the repeat
    type_repeat(page, (2, 2, 2))
    H.wait(page, f"return {d}.querySelector('.br-note').textContent.includes('smaller repeat')", 120)
    assert js(page, f"return {d}.querySelector('.br-note').textContent") == (
        "This cell has 1536 symmetry operations: only subgroups in this cell are listed. Choose Primitive or a "
        "smaller repeat for the others.")
    assert not js(page, f"return {d}.querySelectorAll('.br-list .br-tag').length")
    # Matrix shows the field itself; Diagonal the three multiples again
    js(page, f"{row}.querySelector('.br-rep-mode').click()")
    assert js(page, f"""const r = {row}; return [r.querySelector('.sf-grid').offsetParent !== null,
        r.querySelector('.br-rep').offsetParent === null, r.querySelector('.br-rep-mode').textContent]""") == [True, True, "Diagonal"]
    js(page, f"{row}.querySelector('.br-rep-mode').click()")
    assert js(page, f"return {row}.querySelector('.br-rep-mode').textContent") == "Matrix"
    # a repeat that makes no cell is refused under its field
    type_repeat(page, (2, 2, 0))
    H.wait(page, f"return !!{row}.querySelector('.bld-field-refusal')", 60)
    assert js(page, f"return {row}.querySelector('.bld-field-refusal').textContent") == (
        "The matrix must have a positive determinant")
    # no repeat again: the list it was, and This structure is the result as before
    type_repeat(page, ("", "", ""))
    H.wait(page, f"return {d}.querySelectorAll('.br-list li[data-n]').length === arguments[0]", 120, every)
    assert repeat_matrix(page) == [""] * 9
    H.wait(page, f"const v = {d}.querySelector('.bp-view'); return v && v.dataset.state === 'fresh'", 120)
    H.wait(page, "return window.__mace.builderFrame().result === 'inplace'", 30)
    assert js(page, f"return {d}.querySelector('.bld-go-label').textContent") == "Apply"
    U.no_errors(page)


def test_a_repeat_in_place_is_one_step(page):
    diamond(page)
    open_reduce(page)
    type_repeat(page, (2, 1, 1))
    H.wait(page, f"return {RDLG}.querySelector('.br-sites').textContent.endsWith(', 16 atoms')", 120)
    assert js(page, f"return {RDLG}.querySelector('.br-list li[aria-selected=\"true\"]').dataset.n") == "1"
    reduce_go(page)
    H.wait(page, "const e = window.__mace.editor.doc(); return e && e.rows.length === 2 && e.pending === 0 && !e.waiting", 30)
    assert U.ed_state(page)["rows"][1] == "Reduce symmetry to P1"                 # one undo step
    assert atoms_now(page) == 16
    assert declared(page) == {"number": 1, "setting": 1, "symbol": "P1"}
    js(page, "document.activeElement.blur(); window.__mace.run('edit.undo')")
    H.wait(page, "const e = window.__mace.editor.doc(); return e.pending === 0 && !e.waiting && !e.srv.structure.declared", 30)
    assert atoms_now(page) == 8
    # the dialog does not start from the last repeat
    open_reduce(page)
    assert repeat_inputs(page) == ["", "", ""] and repeat_matrix(page) == [""] * 9
    js(page, f"{RDLG}.querySelector('[data-act=cancel]').click()")
    U.no_errors(page)


def test_the_orientation_control(page):
    pick_141(page)
    d = RDLG
    opts = f"[...{d}.querySelectorAll('.br-orient option')].map((o) => o.textContent)"
    assert js(page, f"return {opts}") == ["1 of 3", "2 of 3", "3 of 3"]
    # the kind's own Orientation field is not shown (this control is its face), and the count beside Basic ·
    # Advanced leaves it out: Tolerance and Setting
    assert js(page, f"return {d}.querySelector('.sf-field[data-key=\"reduce.variant\"]').offsetParent === null")
    assert js(page, f"return {d}.querySelector('.tier-more').textContent") == "2 more in Advanced"
    first = js(page, f"return {d}.querySelector('.br-change').textContent")
    js(page, f"const s = {d}.querySelector('.br-orient select'); s.value = '2'; s.dispatchEvent(new Event('change', {{bubbles: true}}))")
    H.wait(page, f"""const t = {d}.querySelector('.br-change').textContent;
        return t.startsWith('New cell: ') && t !== arguments[0]""", 120, first)
    assert js(page, f"return {d}.querySelector('.br-sites').textContent") == "1 site → 1 site, 8 → 4 atoms"
    assert js(page, f"return {d}.querySelector('.sf-field[data-key=\"reduce.variant\"] [data-part]').value") == "2"
    assert js(page, f"return {d}.querySelector('.br-orient select').value") == "2"
    U.shot(page, "bld_reduce_orientation")
    reduce_go(page)
    H.wait(page, "const e = window.__mace.editor.doc(); return e && e.rows.length === 2 && e.pending === 0 && !e.waiting", 30)
    assert atoms_now(page) == 4 and declared(page)["number"] == 141
    js(page, "document.activeElement.blur(); window.__mace.run('edit.undo')")
    H.wait(page, "const e = window.__mace.editor.doc(); return e.pending === 0 && !e.waiting && !e.srv.structure.declared", 30)
    # another row starts in its first orientation; a row with one orientation has no control
    open_reduce(page)
    assert js(page, f"return {d}.__reduce.pick(141)")
    H.wait(page, f"return {d}.querySelector('.br-sites').textContent.includes('8 → 4 atoms')", 120)
    js(page, f"const s = {d}.querySelector('.br-orient select'); s.value = '3'; s.dispatchEvent(new Event('change', {{bubbles: true}}))")
    assert js(page, f"return {d}.__reduce.pick(216)")
    H.wait(page, f"return {d}.querySelector('.br-sites').textContent === '1 site → 2 sites, 8 atoms'", 120)
    assert js(page, f"return {d}.querySelector('.br-orient').hidden")
    assert js(page, f"return {d}.querySelector('.sf-field[data-key=\"reduce.variant\"] [data-part]').value") == ""
    # a row in this cell with several orientations: another one moves the structure and keeps the atoms
    assert js(page, f"return {d}.__reduce.pick(215)")
    H.wait(page, f"return !{d}.querySelector('.br-orient').hidden && {d}.querySelector('.br-sites').textContent.endsWith(', 8 atoms')", 120)
    k = js(page, f"return {d}.querySelectorAll('.br-orient option').length")
    assert k > 1 and js(page, f"return {d}.querySelector('.br-change').textContent") == ""
    js(page, f"const s = {d}.querySelector('.br-orient select'); s.value = '2'; s.dispatchEvent(new Event('change', {{bubbles: true}}))")
    H.wait(page, f"return {d}.querySelector('.br-sites').textContent.endsWith(', 8 → 8 atoms')", 120)
    assert js(page, f"return {d}.querySelector('.br-change').textContent").startswith(("New origin: ", "New axes: ", "New cell: "))
    js(page, f"{d}.querySelector('[data-act=cancel]').click()")
    U.no_errors(page)


def lattice_values(drv):
    return js(drv, f"""return Object.fromEntries([...{DLG}.querySelectorAll('.bc-lf')].map((l) => [l.dataset.key,
        Number(l.querySelector('input').value)]))""")


def test_build_crystal_takes_a_subgroup_that_changes_the_cell(page):
    U.reset(page, 1024, 640)
    rock_salt(page)
    js(page, f"{DLG}.querySelector('.bc-sub-btn').click()")
    H.wait(page, f"return !!{DLG}.querySelector('.bc-sub-list li[data-key=\"139\"]')", 60)
    row = js(page, f"""const li = {DLG}.querySelector('.bc-sub-list li[data-key="139"]');
        return [li.querySelector('.bld-term span').textContent, li.querySelector('.br-tag').textContent,
                li.querySelector('.br-cell').textContent, li.querySelector('.br-cell').title, li.textContent]""")
    assert row[0] == "139 I4/mmm" and row[1] == "new cell" and "index 3" in row[4]
    assert row[2].startswith("8 → 4 atoms · 3 orientations · a′ = ") and row[3] == row[2]
    w = js(page, f"const l = {DLG}.querySelector('.bc-sub-list'); return [l.scrollWidth, l.clientWidth]")
    assert w[0] <= w[1], w
    U.shot(page, "bld_crystal_subgroups_all")
    js(page, f"{DLG}.querySelector('.bc-sub-list li[data-key=\"139\"]').click()")
    H.wait(page, f"return {DLG}.__builder.state.group === 139 && {DLG}.__builder.state.rows.length === 2", 60)
    H.wait(page, f"return {DLG}.dataset.previewN === '4'", 60)
    wait_fresh(page)
    lat = lattice_values(page)
    root = 5.64 / 2 ** 0.5                                 # 3.988
    assert abs(lat["crystal.a"] - root) < 1e-5 and abs(lat["crystal.b"] - root) < 1e-5 and lat["crystal.c"] == 5.64
    assert lattice(page)["crystal.b"] == [True, "= a (tetragonal)"]
    assert js(page, f"return {DLG}.dataset.previewN") == "4"
    line = js(page, f"return {DLG}.querySelector('.bc-sg-line').textContent")
    assert line.startswith("I4/mmm (No. 139), new cell: a′ = ") and "; origin " in line
    U.shot(page, "bld_crystal_subgroup_picked")
    r = js(page, f"const b = {DLG}.getBoundingClientRect(); return [b.left, b.top, b.right, b.bottom, innerWidth, innerHeight]")
    assert r[0] >= 0 and r[1] >= 0 and r[2] <= r[4] and r[3] <= r[5], r
    # the dialog's Undo restores Fm-3m with its cell and its two sites
    js(page, f"{DLG}.querySelector('.bc-undo').click()")
    H.wait(page, f"return {DLG}.__builder.state.group === 225 && {DLG}.__builder.state.rows.length === 2", 30)
    H.wait(page, f"return {DLG}.dataset.previewN === '8'", 60)
    wait_fresh(page)
    assert lattice_values(page)["crystal.a"] == 5.64
    assert js(page, f"return {DLG}.querySelector('.bc-sg-line').textContent") == "Fm-3m (No. 225)"
    # an orientation the row does not have is refused under Lower symmetry; one it has is taken
    js(page, f"{DLG}.querySelector('.bc-adv').open = true; {DLG}.querySelector('.bc-variant').value = '9'")
    js(page, f"{DLG}.querySelector('.bc-sub-btn').click()")
    H.wait(page, f"return !!{DLG}.querySelector('.bc-sub-list li[data-key=\"139\"]')", 60)
    js(page, f"{DLG}.querySelector('.bc-sub-list li[data-key=\"139\"]').click()")
    H.wait(page, f"return !!{DLG}.querySelector('[data-sec=\"lower\"] .bld-field-refusal')", 60)
    assert js(page, f"return {DLG}.querySelector('[data-sec=\"lower\"] .bld-field-refusal').textContent") == (
        "I4/mmm (No. 139) has 3 orientations here; choose 1 to 3")
    assert js(page, f"return {DLG}.__builder.state.group") == 225
    js(page, f"{DLG}.querySelector('.bc-variant').value = '2'")
    js(page, f"{DLG}.querySelector('.bc-sub-list li[data-key=\"139\"]').click()")
    H.wait(page, f"return {DLG}.__builder.state.group === 139 && {DLG}.__builder.state.rows.length === 2", 60)
    H.wait(page, f"return {DLG}.dataset.previewN === '4'", 60)
    wait_fresh(page)
    assert not js(page, f"return {DLG}.querySelectorAll('.bld-field-refusal').length")
    U.no_errors(page)
