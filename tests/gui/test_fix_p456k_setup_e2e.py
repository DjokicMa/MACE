"""FIX-P456k in Calculation Setup, in a real browser (MACE_GUI_BROWSER=firefox|chromium).

A chain's FREQ follow-up shows the row "Symmetry of the frequency deck" (R456-A-1, question 17 a) and the
converter's frequency line in the row's words (R456-F-6); a molecule written in its point group shows one line
for the CIF's space group and no warning (R456-A-2, R456-F-7); a chain written without symmetry names the row to
set (R456-F-6). The parent is PB-SYM-c2's CRYSTAL23 run of polyacetylene in rod group 14
(``tests/data/lowdim_groups/parents/c2_polyacetylene14_opt``: "POLYMER GROUP N. 14 : P 1 2/M 1", 2 atoms in the
asymmetric unit, 4 in the cell). Captures (MACE_GUI_SHOTS): the Problems list beside the form at 1280x800 and
1920x1080, light and dark.
"""
import shutil
from pathlib import Path

import pytest

import guiharness as H
import p4util as U
import setup_routes as R
from test_setup_e2e import READY, state

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

DATA = Path(__file__).resolve().parents[1] / "data"
PA14 = "c2_polyacetylene14_opt"
ROW = "Symmetry of the frequency deck"


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("k3setup")
    root = R.served_root(tmp)
    d = root / "k3"
    d.mkdir()
    shutil.copy(DATA / "lowdim_groups" / "parents" / f"{PA14}.out.txt", d / "pa14.out")
    shutil.copy(DATA / "lowdim_groups" / "parents" / f"{PA14}.deck", d / "pa14.d12")
    shutil.copy(DATA / "lowdim_groups" / "molecules" / "methane.cif", d)
    shutil.copy(DATA / "whole" / "water_sym.cif", d)
    shutil.copy(DATA / "whole" / "chain_sym.cif", d)
    a = U.start_app(tmp, root=root)
    try:
        yield a
    finally:
        U.stop_app(a)


@pytest.fixture
def fresh(app):
    drv = app[0]
    U.reset(drv)
    drv.execute_script("""try { Object.keys(localStorage).filter((k) => k.startsWith('mace.gui.setup.')).forEach((k) => localStorage.removeItem(k)); } catch (e) {}""")
    if drv.execute_script("return window.__mace.ctx().setupOpen"):
        drv.execute_script("window.__mace.run('calc.setup')")
    return app


def wait_ready(drv, timeout=180):
    H.wait(drv, READY, timeout)


def open_setup(drv, path):
    U.open_doc(drv, path)
    drv.execute_script("window.__mace.run('calc.setup', {open: true})")
    H.wait(drv, "return !!document.querySelector('#inspector .setup')", 30)
    wait_ready(drv)


def pick_calc(drv, calc):
    drv.execute_script("document.querySelector(`#inspector .su-calc [data-calc='${arguments[0]}']`).click()", calc)
    H.wait(drv, "const s = window.__mace.setup.state(); return s.calc === arguments[0] && s.result && !s.busy && !s.pendingRun", 180, calc)


def choose(drv, fid, words):
    """The row's menu set to the choice whose value or text holds ``words``, as a user picks it."""
    H.wait(drv, "return !!document.querySelector(`#inspector .sf-field[data-key='${arguments[0]}'] .sf-ctl select`)", 30, fid)
    got = drv.execute_script("""const s = document.querySelector(`#inspector .sf-field[data-key='${arguments[0]}'] .sf-ctl select`);
        const o = [...s.options].find((x) => (x.value + ' ' + x.textContent).includes(arguments[1])); if (!o) return null;
        s.value = o.value; s.dispatchEvent(new Event('change', {bubbles: true})); return o.value""", fid, words)
    assert got is not None, (fid, words)
    wait_ready(drv)


def problems(drv):
    return drv.execute_script("const s = window.__mace.setup.state(); return (s.result && s.result.problems || []).map((p) => [p.severity, p.message])")


def group(deck, kind):
    lines = deck.splitlines()
    i = lines.index(kind)
    return lines[i + 1], lines[i + (2 if kind == "MOLECULE" else 3)]      # a MOLECULE deck has no lattice line


def shots(drv, name, shown):
    """The Problems list beside the form, at both sizes and themes; ``shown``: a line its rows must show."""
    drv.execute_script("document.querySelector('.bottom-tab[data-bottom=problems]').click()")
    H.wait(drv, "return !!document.querySelector('.problem-filter [data-pview=problems]')", 10)
    drv.execute_script("document.querySelector('.problem-filter [data-pview=problems]').click()")
    H.wait(drv, "return [...document.querySelectorAll('.bottom-pane.problems .p-msg')].some((m) => m.textContent.includes(arguments[0]))",
           20, shown)
    for w, h in ((1280, 800), (1920, 1080)):
        H.set_viewport(drv, w, h)
        for theme in ("light", "dark"):
            drv.execute_script("window.__mace.settings.set('theme', arguments[0])", theme)
            drv.execute_async_script("const done = arguments[arguments.length - 1]; "
                                     "requestAnimationFrame(() => requestAnimationFrame(() => done()))")   # painted
            U.shot(drv, f"k3_{name}_{w}x{h}_{theme}")
    drv.execute_script("window.__mace.settings.set('theme', 'light')")
    H.set_viewport(drv, 1280, 800)


def test_the_chain_follow_up_has_the_row_and_its_line_in_the_row_s_words(fresh):
    drv = fresh[0]
    open_setup(drv, "k3/pa14.out")
    pick_calc(drv, "FREQ")
    label = drv.execute_script("const r = document.querySelector(`#inspector .sf-field[data-key='freq_rod_group']`); return r ? r.textContent : null")
    assert label is not None and ROW in label, label
    assert group(state(drv)["deck"], "POLYMER") == ("1", "4")
    said = problems(drv)
    assert ["info", "Frequencies: written in rod group 1 with every atom (rod group 14's 2 unique atoms expanded by its "
            "operations to 4): CRYSTAL23's frequency calculation in a rod group was found to give wrong modes "
            "(tests/data/lowdim_groups/freq_chains); Symmetry of the frequency deck: KEEP keeps the group"] in said, said
    assert not any("`" in m for _, m in said), said
    shots(drv, "chain_freq_default", "Symmetry of the frequency deck: KEEP keeps the group")
    choose(drv, "freq_rod_group", "KEEP")
    assert group(state(drv)["deck"], "POLYMER") == ("14", "2")
    said = problems(drv)
    assert any(m.startswith("Frequencies: written in rod group 14 (P 1 2/m 1), as Symmetry of the frequency deck: KEEP "
                            "asks") for _, m in said), said
    shots(drv, "chain_freq_keep", "as Symmetry of the frequency deck: KEEP asks")
    U.no_errors(drv)


@pytest.mark.parametrize("name, written, line", [
    ("methane", ("44", "2"), "Point group 44 (T_d) is used for the molecule, not the CIF's space group 1"),
    ("water_sym", ("15", "2"), None)])
def test_a_molecule_in_its_point_group_shows_no_space_group_warning(fresh, name, written, line):
    drv = fresh[0]
    open_setup(drv, f"k3/{name}.cif")
    choose(drv, "dimensionality", ": MOLECULE")
    assert group(state(drv)["deck"], "MOLECULE") == written
    said = problems(drv)
    assert [m for s, m in said if s in ("warning", "error")] == [], said
    assert not any("every atom of the cell is written" in m for _, m in said), said
    if line:
        assert ["info", line] in said, said
    shots(drv, f"{name}_molecule", line or "found: 2 unique atoms of 3")
    U.no_errors(drv)


def test_a_chain_without_symmetry_names_the_row_to_set(fresh):
    """chain_sym.cif (P m, No. 6) as POLYMER at the default: the rod group MACE finds is named with the row to set;
    the deck itself is the 1.1.6 refusal of space group 6's three rod groups (PB-SYM-c2 kept it for NONE)."""
    drv = fresh[0]
    open_setup(drv, "k3/chain_sym.cif")
    choose(drv, "dimensionality", ": POLYMER")
    said = problems(drv)
    assert any(m.endswith("written without symmetry; set Symmetry of the molecule or chain to AUTO to use it")
               for _, m in said), said
    assert not any("`" in m for _, m in said), said
    shots(drv, "chain_sym_polymer", "set Symmetry of the molecule or chain to AUTO")
    U.no_errors(drv)
