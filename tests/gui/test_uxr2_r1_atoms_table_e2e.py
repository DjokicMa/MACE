"""UXR2-r1 in Firefox and Chromium, the Atoms table: a magnetic CIF's moments in a read-only column "Moment (μB)" after
Label (U-213), none for a file without moments; the coordinate headers name their unit, "x" for a fraction and
"(Å)" for a Cartesian or non-periodic column (U-226); Supercell 2×2×2 of the magnetic CIF in place keeps each Ni's
moment (U-212)."""
import shutil
from pathlib import Path

import pytest

import guiharness as H
import test_uxr2_q_guard_e2e as G
from test_uxr2_r2_cells_link_e2e import frames

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

DATA = Path(__file__).resolve().parents[1] / "data" / "mcif"
MINUS = "−"
PLAIN = ["#", "El", "Label", "x", "y", "z", "Wyckoff", "Occ."]


@pytest.fixture(scope="module", params=G.BROWSERS)
def app(request, tmp_path_factory):
    import ase.io
    from ase import Atoms
    a = G.start(tmp_path_factory.mktemp(f"uxr2r1_atoms_{request.param}"), request.param, width=1400, height=900)
    try:
        shutil.copy(DATA / "NiO_afm_R-3m.mcif", a.root / "structures" / "NiO_afm_R-3m.mcif")
        ase.io.write(str(a.root / "structures" / "water.xyz"),
                     Atoms("OH2", positions=[(0, 0, 0), (0.757, 0.586, 0), (-0.757, 0.586, 0)]), format="xyz")
        a.drv.execute_async_script("window.MACE.loadFiles().then(arguments[0])")
        yield a
    finally:
        G.stop(a)


def open_doc(drv, path, coord="frac"):
    drv.execute_script("document.querySelectorAll('dialog[open]').forEach((d) => d.close()); window.__mace.closeAll();"
                       "document.querySelectorAll('#toasts > *').forEach((t) => t.remove());"
                       "window.__mace.settings.set('coordMode', arguments[0])", coord)
    kind = drv.execute_async_script("const done = arguments[1]; window.__mace.open(arguments[0]).then((d) => done(d && d.kind))",
                                    path)
    assert kind == "structure", kind
    H.wait(drv, "return window.__mace.viewport.displayed() > 0 && !!window.__mace.editor.doc()", 30)
    drv.execute_script("document.querySelector('.bottom-tab[data-bottom=\"atoms\"]').click()")
    H.wait(drv, "return document.querySelectorAll('.atoms-table tbody tr[data-i]').length > 0", 20)
    frames(drv, 4)


def heads(drv):
    return drv.execute_script("return [...document.querySelectorAll('.atoms-table thead th')].map((t) => t.textContent.trim())")


def column(drv, c):
    return drv.execute_script("return [...document.querySelectorAll(`.atoms-table tbody tr[data-i] td[data-c='${arguments[0]}']`)]"
                              ".map((t) => t.textContent)", c)


def test_the_moment_column_reads_the_files_moments(app):
    drv = app.drv
    open_doc(drv, "structures/NiO_afm_R-3m.mcif")
    assert heads(drv) == PLAIN[:3] + ["Moment (μB)"] + PLAIN[3:], heads(drv)
    assert column(drv, 8) == ["1.9"] * 3 + [f"{MINUS}1.9"] * 3 + ["0"] * 6, column(drv, 8)
    # read only: Enter on a moment cell opens no editor
    drv.execute_script("document.querySelector(`.atoms-table td[data-c='8']`).dispatchEvent(new MouseEvent('dblclick', {bubbles: true}))")
    frames(drv, 2)
    assert not drv.execute_script("return !!document.querySelector('.atoms-table input.at-edit')")


def test_no_moment_column_without_moments(app):
    drv = app.drv
    open_doc(drv, "structures/MgO.cif")
    assert heads(drv) == PLAIN, heads(drv)


@pytest.mark.parametrize("path, coord, want", [
    ("structures/MgO.cif", "frac", ["x", "y", "z"]),
    ("structures/MgO.cif", "cart", ["x (Å)", "y (Å)", "z (Å)"]),
    ("outputs/graphene_slab_sp.out", "frac", ["x", "y", "z (Å)"]),
    ("structures/water.xyz", "frac", ["x (Å)", "y (Å)", "z (Å)"]),
])
def test_the_coordinate_headers_name_their_unit(app, path, coord, want):
    drv = app.drv
    open_doc(drv, path, coord)
    assert heads(drv)[3:6] == want, heads(drv)


def test_supercell_in_place_keeps_each_moment(app):
    drv = app.drv
    open_doc(drv, "structures/NiO_afm_R-3m.mcif")
    drv.execute_script("window.__mace.run('build.supercell')")
    H.wait(drv, "return !!document.querySelector('dialog.builder-dialog[data-builder=\"supercell\"][open] .bld-go')", 20)
    H.wait(drv, "const f = window.__mace.builderFrame(); return f && /96 atoms/.test(f.readout || '')", 20)
    drv.execute_script("document.querySelector('.builder-dialog .bld-result [data-r=inplace]').click()")
    drv.execute_script("document.querySelector('.builder-dialog .bld-go').click()")
    H.wait(drv, "const e = window.__mace.editor.doc(); return e && !e.waiting && e.structure.numbers.length === 96", 30)
    m = drv.execute_script("return window.__mace.editor.doc().structure.moments")
    assert m and m.count(1.9) == 24 and m.count(-1.9) == 24 and m.count(0) == 48, m
    frames(drv, 4)
    col = column(drv, 8)
    assert col and set(col) <= {"1.9", f"{MINUS}1.9", "0"}, col
