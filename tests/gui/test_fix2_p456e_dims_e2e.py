"""FIX2-P456e rows F456-168 and F456-189 in a browser: a plain XYZ molecule (no cell) shows the Inspector's point
group row and the status line of the same molecule in a box (a molecule read by the low-dimensional rule); an extended
XYZ layer with a zero c vector (ase.build.graphene()) is 2D in the viewer, the Inspector (its layer group) and the Build
menu, as the same layer with vacuum is. The files: tests/test_fix2_p456e_dims.py (its sources). Firefox, and Chromium with
MACE_GUI_BROWSER=chromium (CHROMIUM-LANE). MACE_GUI_SHOTS: captures."""
import os

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
BR = "chromium" if os.environ.get("MACE_GUI_BROWSER", "firefox").startswith("chrom") else "firefox"
ADSORBATE = "build.surface.adsorbate"


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    pytest.importorskip("ase")
    from test_fix2_p456e_dims import write_graphene, write_water
    tmp = tmp_path_factory.mktemp("f2e_dims")
    root = tmp / "root"
    root.mkdir()
    write_water(root)
    write_graphene(root)
    a = U.start_app(tmp / "app", width=1280, height=800, root=root)
    try:
        yield a
    finally:
        U.stop_app(a)


def _seen(drv, path):
    U.reset(drv, 1280, 800)
    assert U.open_doc(drv, path) == "structure"
    H.wait(drv, "return !!document.querySelector('#inspector .ins-sym')", 20)
    return drv.execute_script(
        "const s = window.__mace.doc().structure, t = (q) => (document.querySelector(q) || {}).textContent || '';"
        "return {pbc: s.pbc, dim: s.dimensionality, sym: t('#inspector .ins-sym').trim(), status: t('#st-sg').trim()}")


def _reason(drv):
    H.wait(drv, "return typeof window.__mace.menuReason(arguments[0]) === 'string'", 60, ADSORBATE)
    return drv.execute_script("return window.__mace.menuReason(arguments[0])", ADSORBATE)


def test_a_molecule_file_without_a_cell_shows_its_point_group(app):
    drv = app[0]
    ref = _seen(drv, "water_box.extxyz")
    got = _seen(drv, "water.xyz")
    U.shot(drv, f"F168-water-xyz-{BR}-1280-light")
    assert got["pbc"] == [False, False, False] and got["dim"] == "MOLECULE", got
    assert "point group" in ref["sym"].lower(), ref
    # the group's sentence as for the boxed copy (the next one says where the atoms are), the same status line
    assert got["sym"].split(". ")[0] == ref["sym"].split(". ")[0] and got["status"] == ref["status"], (got, ref)
    U.no_errors(drv)


def test_a_layer_with_a_zero_c_vector_is_2d_in_the_viewer_and_the_build_menu(app):
    drv = app[0]
    ref = _seen(drv, "graphene_box.extxyz")
    ref_reason = _reason(drv)
    got = _seen(drv, "graphene_ase.extxyz")
    U.shot(drv, f"F189-graphene-ase-{BR}-1280-light")
    assert got["pbc"] == [True, True, False] and got["dim"] == "SLAB", got
    assert "layer group 80 (p6/mmm)" in got["sym"], got           # graphene's layer group (tests/test_fix2_p456e_dims.py)
    assert _reason(drv) == ref_reason != "Needs a 2D structure", ref_reason
    U.no_errors(drv)
