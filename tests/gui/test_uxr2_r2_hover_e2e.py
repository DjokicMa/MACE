"""UXR2-r2, U-221 (UXR-G3b G3b-09), in Firefox and Chromium: after an edit the hovered-atom readout in the status bar is
cleared (after Delete it named an atom that was gone). The helpers below open the demo's MgO for the other UXR2-r2
tool files too."""
import pytest

import guiharness as H
import test_uxr2_q_guard_e2e as G
from test_uxr2_r2_cells_link_e2e import frames

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")


@pytest.fixture(scope="module", params=G.BROWSERS)
def app(request, tmp_path_factory):
    a = G.start(tmp_path_factory.mktemp(f"uxr2r2_hover_{request.param}"), request.param, width=1400, height=900)
    try:
        yield a
    finally:
        G.stop(a)


def open_mgo(drv, mode="p1"):
    drv.execute_script("document.querySelectorAll('dialog[open]').forEach((d) => d.close()); window.__mace.closeAll();"
                       "document.querySelectorAll('#toasts > *').forEach((t) => t.remove()); window.__mace.settings.set('reduceMotion', 'on')")
    kind = drv.execute_async_script("const done = arguments[1]; window.__mace.open(arguments[0]).then((d) => done(d && d.kind))",
                                    "structures/MgO.cif")
    assert kind == "structure", kind
    H.wait(drv, "return window.__mace.viewport.displayed() > 0 && !!window.__mace.editor.doc()", 30)
    drv.execute_script("window.__mace.run(arguments[0])", "build.symModeSym" if mode == "sym" else "build.symModeP1")
    H.wait(drv, "const e = window.__mace.editor.doc(); return e && e.symMode === arguments[0] && !e.waiting", 30, mode)
    drv.execute_script("window.__mace.run('tool.select')")
    frames(drv, 6)


def n_atoms(drv):
    return drv.execute_script("const e = window.__mace.editor.doc(); return e.waiting ? -1 : e.structure.numbers.length")


def toasts(drv):
    return drv.execute_script("return [...document.querySelectorAll('#toasts > *')].map((t) => [t.textContent, [...t.querySelectorAll('button')].map((b) => b.textContent.trim()).filter(Boolean)])")


def chip(drv):
    return drv.execute_script("const c = document.querySelector('#viewer-main').closest('.viewer-wrap').querySelector('.vp-chip'); return c && !c.hidden ? c.textContent : ''")


def test_the_hover_readout_goes_with_the_atom_an_edit_removed(app):
    drv = app.drv
    open_mgo(drv)
    p = H.atom_screen(drv, 0)
    H.hover_at(drv, p["x"], p["y"])
    H.wait(drv, "return /^Mg1 ·/.test(document.getElementById('st-cursor').textContent)", 10)
    drv.execute_script("window.__mace.editor.select([0], 'replace'); window.__mace.run('edit.delete')")
    H.wait(drv, "const e = window.__mace.editor.doc(); return !e.waiting && e.structure.numbers.length === 7", 20)
    frames(drv, 6)
    assert drv.execute_script("return document.getElementById('st-cursor').textContent") == ""
