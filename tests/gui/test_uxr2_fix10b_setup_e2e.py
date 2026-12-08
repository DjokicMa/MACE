"""UXR2-FIX10b row b8, in the browser MACE_GUI_BROWSER names (Firefox, then Chromium): the Quantum ESPRESSO and
LAMMPS panes say the detected dimensionality in CRYSTAL's one wording, the kind's label then "· detected from the
structure" (mace/gui/setup.py's line for CRYSTAL), never "Default 2 - 2D (slab) (detected) · from the structure".
The Dimensionality list itself keeps its "(detected)" entry."""
import pytest

import p4util as U
from test_setup_code_switch import app, code_pane  # noqa: F401 (app: fixture)

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

LINE = "const p = document.querySelector('.su-code-dim .su-code-meta'); return p && p.textContent"
PICKED = "const s = document.getElementById('su-code-dimensionality'); return s && s.selectedOptions[0].textContent"


@pytest.mark.parametrize("code,calc", [("qe", "OPT"), ("lammps", "MD")])
def test_the_panes_say_the_detected_dimensionality_as_crystal_does(app, code, calc):
    drv = app[0]
    U.reset(drv, 1280, 800)
    code_pane(drv, "hBN.cif", code, calc)
    assert drv.execute_script(LINE) == "2D (slab) · detected from the structure"
    assert drv.execute_script(PICKED) == "2 - 2D (slab) (detected)"
    U.no_errors(drv)


def test_a_bulk_cell_in_the_same_wording(app):
    drv = app[0]
    U.reset(drv, 1280, 800)
    code_pane(drv, "diamond_opt.cif", "qe", "OPT")
    assert drv.execute_script(LINE) == "3D (bulk) · detected from the structure"
    U.no_errors(drv)
