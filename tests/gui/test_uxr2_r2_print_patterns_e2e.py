"""UXR2-r2, U-220 (UXR-G3b G3b-07), in Firefox and Chromium, through the real Export Image dialog: with Print patterns
"Every element" the hatch covers the whole sphere. One large Cs atom (space-filling, no cell, no boundary copies) is
exported at 2x without and with the patterns; the hatch is where the two pictures differ, and in each of eight
sectors round the sphere it reaches within 2 px of the sphere's outline (the base clipped it to 97 % of the radius)."""
import base64
import io
import math

import pytest

import guiharness as H
import test_uxr2_q_guard_e2e as G
from test_uxr2_r2_cells_link_e2e import frames
from test_uxr2_r2_export_triad_e2e import export
from test_uxr2_r2_refit_e2e import start_with

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")
Image = pytest.importorskip("PIL.Image")

ONE = """data_one
_cell_length_a 6
_cell_length_b 6
_cell_length_c 6
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_space_group_name_H-M 'P 1'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Cs1 Cs 0.5 0.5 0.5
"""


@pytest.fixture(scope="module", params=G.BROWSERS)
def app(request, tmp_path_factory):
    a = start_with(tmp_path_factory.mktemp(f"uxr2r2_hatch_{request.param}"), request.param, {"structures/one.cif": ONE})
    try:
        yield a
    finally:
        G.stop(a)


def picture(url):
    return Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).convert("RGB")


def test_every_element_hatches_the_whole_sphere(app):
    drv = app.drv
    drv.execute_script("document.querySelectorAll('dialog[open]').forEach((d) => d.close()); window.__mace.closeAll();"
                       "window.__mace.settings.set('reduceMotion', 'on'); window.__mace.settings.set('showBoundary', false);"
                       "window.__mace.settings.set('showCell', false); window.__mace.settings.set('showAxes', false)")
    try:
        kind = drv.execute_async_script("const done = arguments[1]; window.__mace.open(arguments[0]).then((d) => done(d && d.kind))", "structures/one.cif")
        assert kind == "structure", kind
        drv.execute_script("const e = document.getElementById('opt-style'); e.value = 'spacefill'; e.dispatchEvent(new Event('change', {bubbles: true}))")
        H.wait(drv, "return window.__mace.viewport.displayed() === 1", 20)
        drv.execute_script("window.__mace.run('view.reset')")
        frames(drv, 10)
        off, _ = export(drv, format="png", size="2", triad=False, patterns="off", legend="none")
        on, _ = export(drv, format="png", size="2", triad=False, patterns="all", legend="none")
        drv.execute_script("document.querySelectorAll('dialog[open]').forEach((d) => d.close())")
    finally:
        drv.execute_script("window.__mace.settings.set('showBoundary', true); window.__mace.settings.set('showCell', true); window.__mace.settings.set('showAxes', true);"
                           "const e = document.getElementById('opt-style'); e.value = 'ballstick'; e.dispatchEvent(new Event('change', {bubbles: true}))")
    a, b = picture(off), picture(on)
    W, Hh = a.size
    pa, pb = a.load(), b.load()
    bg = pa[2, 2]
    disc = [(x, y) for y in range(Hh) for x in range(W) if sum(abs(pa[x, y][i] - bg[i]) for i in range(3)) > 30]
    assert disc
    cx, cy = sum(x for x, _ in disc) / len(disc), sum(y for _, y in disc) / len(disc)
    R = math.sqrt(len(disc) / math.pi)
    assert R > 100, (R, W, Hh)
    reach = [0.0] * 8
    for x, y in disc:
        if sum(abs(pa[x, y][i] - pb[x, y][i]) for i in range(3)) > 40:
            s = int(((math.atan2(y - cy, x - cx) + math.pi) / (2 * math.pi)) * 8) % 8
            reach[s] = max(reach[s], math.hypot(x - cx, y - cy))
    assert all(r >= R - 2 for r in reach), ([round(r, 1) for r in reach], round(R, 1))
