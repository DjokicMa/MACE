"""UXR2-r2, U-222 (UXR-G3b G3b-10), in Firefox and Chromium: a symmetry-aware Delete or Add Atom that changes more atoms
than the user picked says how many, with Undo (the History's undo of that step); one atom changed: no toast. The
counts are the server's answer (the atoms before and after the edit)."""
import pytest

import guiharness as H
import test_uxr2_q_guard_e2e as G
from test_uxr2_r2_cells_link_e2e import frames
from test_uxr2_r2_hover_e2e import chip, n_atoms, open_mgo, toasts

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")


@pytest.fixture(scope="module", params=G.BROWSERS)
def app(request, tmp_path_factory):
    a = G.start(tmp_path_factory.mktemp(f"uxr2r2_symedit_{request.param}"), request.param, width=1400, height=900)
    try:
        yield a
    finally:
        G.stop(a)


def test_a_symmetric_delete_says_how_many_atoms_went_and_undoes_them(app):
    drv = app.drv
    open_mgo(drv, "sym")
    assert n_atoms(drv) == 8
    drv.execute_script("window.__mace.editor.select([0], 'replace'); window.__mace.run('edit.delete')")
    H.wait(drv, "const e = window.__mace.editor.doc(); return !e.waiting && e.structure.numbers.length === 4", 20)
    H.wait(drv, "return [...document.querySelectorAll('#toasts > *')].some((t) => /^Deleted/.test(t.textContent))", 10)
    t = [x for x in toasts(drv) if x[0].startswith("Deleted")]
    assert len(t) == 1 and t[0][0].startswith("Deleted Mg1 and its 3 symmetry copies") and t[0][1] == ["Undo"], t
    drv.execute_script("[...document.querySelectorAll('#toasts > *')].find((t) => /^Deleted/.test(t.textContent)).querySelector('button').click()")
    H.wait(drv, "const e = window.__mace.editor.doc(); return !e.waiting && e.structure.numbers.length === 8", 20)


def test_one_atom_deleted_in_p1_says_nothing(app):
    drv = app.drv
    open_mgo(drv, "p1")
    drv.execute_script("window.__mace.editor.select([0], 'replace'); window.__mace.run('edit.delete')")
    H.wait(drv, "const e = window.__mace.editor.doc(); return !e.waiting && e.structure.numbers.length === 7", 20)
    frames(drv, 20)
    assert not [x for x in toasts(drv) if x[0].startswith("Deleted")], toasts(drv)


def test_a_symmetric_add_atom_says_how_many_atoms_it_added(app):
    drv = app.drv
    open_mgo(drv, "sym")
    drv.execute_script("window.__mace.editor.E.tools.setElement('O'); window.__mace.run('tool.add')")
    cv = drv.execute_script("const r = document.querySelector('#viewer-main canvas').getBoundingClientRect(); return [r.left, r.top, r.width, r.height]")
    # a point off every special position of Fm-3m (not on a mirror of the view's middle)
    x, y = cv[0] + cv[2] * 0.43, cv[1] + cv[3] * 0.37
    drv.execute_script("window.__mace.run('viewport.addAtomHere', {x: arguments[0], y: arguments[1]})", x, y)
    H.wait(drv, "const e = window.__mace.editor.doc(); return !e.waiting && e.structure.numbers.length > 8", 30)
    n = n_atoms(drv)
    H.wait(drv, "return [...document.querySelectorAll('#toasts > *')].some((t) => /^Added/.test(t.textContent))", 10)
    t = [x for x in toasts(drv) if x[0].startswith("Added")]
    assert len(t) == 1 and t[0][0].startswith(f"Added {n - 8} O atoms (one orbit)") and t[0][1] == ["Undo"], (t, n)
