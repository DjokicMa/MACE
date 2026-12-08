"""UXR2-r2, U-218 (UXR-G3 G3-44, UXR-G3b G3b-27), in Firefox and Chromium: the camera refits

- after Show Polyhedra: the faces round MgO's corner and edge Mg atoms reach past the atoms and were cut by the view's
  lower edge; once the worker's polyhedra are drawn every face corner is inside the view;
- after Orthographic / Perspective: the perspective view was larger than the view; every atom is inside it;
- when a structure with chain and residue names opens (PDB entry 1P9I, tests/data/builder_fetch, in its 18 x 117 x
  22 Å cell): the view frames its atoms (centered, filling most of the limiting side), not the cell."""
import shutil

import pytest

import guiharness as H
import test_uxr2_q_guard_e2e as G
from test_uxr2_r2_cells_link_e2e import frames
from test_uxr2_r2_hover_e2e import open_mgo

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

CIF = H.REPO_ROOT / "tests" / "data" / "builder_fetch" / "rcsb" / "1P9I.cif"
CANVAS = "const r = document.querySelector('#viewer-main canvas').getBoundingClientRect(); return [r.width, r.height]"
ATOMS = """const vp = window.__mace.viewport, d = vp.scene().display, cam = vp.camera(); let b = [1e9, 1e9, -1e9, -1e9];
  for (let k = 0; k < d.n; k++) { const [x, y] = cam.screenOf([d.cart[3 * k], d.cart[3 * k + 1], d.cart[3 * k + 2]]);
    b = [Math.min(b[0], x), Math.min(b[1], y), Math.max(b[2], x), Math.max(b[3], y)]; } return b;"""
# the same with each atom's drawn radius (the calibrated scale at the view's center: a perspective sphere's size)
SPHERES = """const vp = window.__mace.viewport, sc = vp.scene(), d = sc.display, cam = vp.camera(), R = sc.drawnRadii, s = cam.calibrate().s;
  let b = [1e9, 1e9, -1e9, -1e9];
  for (let k = 0; k < d.n; k++) { const [x, y] = cam.screenOf([d.cart[3 * k], d.cart[3 * k + 1], d.cart[3 * k + 2]]), r = (R ? R[k] : 0.5) * s;
    b = [Math.min(b[0], x - r), Math.min(b[1], y - r), Math.max(b[2], x + r), Math.max(b[3], y + r)]; } return b;"""
FACES = """const vp = window.__mace.viewport, g = vp.scene().polyGeometry(), cam = vp.camera(); if (!g) return null; let b = [1e9, 1e9, -1e9, -1e9];
  for (const m of g.meshes) for (let q = 0; q < m.pos.length; q += 3) { const [x, y] = cam.screenOf([m.pos[q], m.pos[q + 1], m.pos[q + 2]]);
    b = [Math.min(b[0], x), Math.min(b[1], y), Math.max(b[2], x), Math.max(b[3], y)]; } return b;"""


def start_with(tmp, browser, files):
    """G.start with more files in the served folder ({relative path: a source Path or the text}), written before the
    server starts (the demo copy is made inside G.start)."""
    copy = H.examples_copy

    def examples_copy(t):
        root = copy(t)
        for rel, src in files.items():
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            if isinstance(src, str):
                (root / rel).write_text(src)
            else:
                shutil.copyfile(src, root / rel)
        return root
    H.examples_copy = examples_copy
    try:
        return G.start(tmp, browser, width=1400, height=900)
    finally:
        H.examples_copy = copy


@pytest.fixture(scope="module", params=G.BROWSERS)
def app(request, tmp_path_factory):
    a = start_with(tmp_path_factory.mktemp(f"uxr2r2_refit_{request.param}"), request.param, {"bio/1P9I.cif": CIF})
    try:
        yield a
    finally:
        G.stop(a)


def inside(box, w, h):
    return box[0] >= 0 and box[1] >= 0 and box[2] <= w and box[3] <= h


def test_show_polyhedra_takes_the_faces_into_the_view(app):
    drv = app.drv
    open_mgo(drv)
    drv.execute_script("window.__mace.display.set(window.__mace.activeDoc(), 'showPolyhedra', true)")
    try:
        H.wait(drv, "const p = window.__mace.viewport.polyhedra(); return p && p.meshes > 0", 30)
        frames(drv, 10)
        w, h = drv.execute_script(CANVAS)
        faces = drv.execute_script(FACES)
        assert faces and inside(faces, w, h), (faces, w, h)
    finally:
        drv.execute_script("window.__mace.display.set(window.__mace.activeDoc(), 'showPolyhedra', false)")


def test_perspective_keeps_the_structure_in_the_view(app):
    drv = app.drv
    H.set_viewport(drv, 1280, 800)
    open_mgo(drv)
    drv.execute_script("window.__mace.run('view.reset')")
    frames(drv, 6)
    drv.execute_script("window.__mace.run('view.projection')")
    try:
        H.wait(drv, "return window.__mace.settings.get('projection') === 'perspective'", 5)
        frames(drv, 10)
        w, h = drv.execute_script(CANVAS)
        atoms = drv.execute_script(SPHERES)
        assert inside(atoms, w, h), (atoms, w, h)
    finally:
        drv.execute_script("window.__mace.settings.set('projection', 'orthographic')")
        frames(drv, 6)
        H.set_viewport(drv, 1400, 900)


def test_a_protein_opens_framed_on_its_atoms(app):
    drv = app.drv
    drv.execute_script("document.querySelectorAll('dialog[open]').forEach((d) => d.close()); window.__mace.closeAll()")
    kind = drv.execute_async_script("const done = arguments[1]; window.__mace.open(arguments[0]).then((d) => done(d && d.kind))", "bio/1P9I.cif")
    assert kind == "structure", kind
    H.wait(drv, "return window.__mace.viewport.displayed() > 200", 30)
    frames(drv, 20)
    w, h = drv.execute_script(CANVAS)
    b = drv.execute_script(ATOMS)
    fill = max((b[2] - b[0]) / w, (b[3] - b[1]) / h)
    center = ((b[0] + b[2]) / 2 - w / 2, (b[1] + b[3]) / 2 - h / 2)
    assert fill > 0.75 and inside(b, w, h), (b, w, h, fill)
    assert abs(center[0]) < 0.06 * w and abs(center[1]) < 0.06 * h, (center, w, h)
