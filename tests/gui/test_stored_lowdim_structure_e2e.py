"""The Calculation page's Open Structure on a slab and a chain of pw.x, in the browser (Firefox; Chromium with
MACE_GUI_BROWSER=chromium): the page draws the atoms in a finite cell. The example suite's relaxed hBN and
polyacetylene, extracted into one materials.db (tests/test_stored_lowdim_structure.py checks the numbers)."""
import shutil
import sqlite3
import sys
from pathlib import Path

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import test_db_build_failed_runs as B  # noqa: E402
from test_fix_p3d_db_e2e import _calc  # noqa: E402
from test_stored_lowdim_structure import RUNS, unpack  # noqa: E402


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("stored_lowdim_gui")
    runs, root = tmp / "runs", tmp / "root"
    for case in ("slab", "chain"):
        unpack(RUNS[case][0], runs / case)
    B._build(tmp, runs)
    root.mkdir()
    shutil.copyfile(runs / "materials.db", root / "materials.db")          # served without the runs' folders
    with sqlite3.connect(root / "materials.db") as c:
        ids = {("slab" if "hBN" in f else "chain"): i for i, f in c.execute("SELECT calc_id, output_file FROM calculations")}
    a = U.start_app(tmp, width=1280, height=800, root=root)
    try:
        yield a[0], ids
    finally:
        U.stop_app(a)


@pytest.mark.parametrize("case, atoms", [("slab", 2), ("chain", 4)])     # hBN: B, N; polyacetylene: C2H2
def test_open_structure_draws_the_stored_atoms(app, case, atoms):
    drv, ids = app
    U.reset(drv, 1280, 800)
    U.open_doc(drv, "materials.db", wait_atoms=False)
    H.wait(drv, "return document.querySelectorAll('#tab-db .dbv-tr[data-id]').length > 0", 60)
    _calc(drv, ids[case])
    H.wait(drv, "const b = document.querySelector('#tab-db .dbc [data-act=structure]'); return b && !b.disabled", 30)
    drv.execute_script("document.querySelector('#tab-db .dbc [data-act=structure]').click()")
    H.wait(drv, "const d = window.__mace.doc(); return d && d.kind === 'structure'", 60)
    H.wait(drv, "return window.__mace.viewport && window.__mace.viewport.displayed() > 0", 30)
    s = drv.execute_script("const s = window.__mace.doc().structure; return {cell: s.cell, cart: s.cart, pbc: s.pbc}")
    values = [x for r in s["cell"] + s["cart"] for x in r]
    assert len(s["cart"]) == atoms and all(isinstance(x, (int, float)) and abs(x) < 100 for x in values), s
    assert s["pbc"] == list(RUNS[case][2])
    U.shot(drv, f"stored_{case}_{drv.capabilities['browserName']}")
    U.no_errors(drv)
