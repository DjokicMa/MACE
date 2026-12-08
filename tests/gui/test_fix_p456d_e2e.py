"""FIX-P456d in Firefox and Chromium, through the real ``mace gui`` child process: one formula for ethylene carbonate in
the Materials list and the structure viewer (F456-85), and the Plots tab of a calculation with no plot and of one
whose arrays are not stored (F456-138, R456-F-4's SPOLBP half).

Independent sources (V2): EC's formula is the rule as Marcus gave it (round 140 Q6 = b; Hill order: C3H4O3); the
staged databases are the example suite built through mace_cli (``test_screen_rows.make_oracle``), its pre-screen rows
as ``screen.on_finish`` writes them (``add_screens``), and diamond's BAND run with its stored arrays deleted.
"""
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
import test_screen_rows as T  # noqa: E402
import test_fix_p3d_rows as F  # noqa: E402
from test_fix_p3d_db_e2e import _calc, _cells, _chromium_or_skip, _cli, _open, _text  # noqa: E402

EC_OPT = "suite/5-molecule-0d/EC/OPT/EC_opt.cif"


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    """A (the suite's database), B (A and pre-screen rows), N (A with diamond's BAND arrays deleted)."""
    tmp = tmp_path_factory.mktemp("fix_p456d_gui")
    root = tmp / "root"
    root.mkdir()
    _cli(root, "examples", "copy", "suite")
    _cli(root, "analyze", "--extract-properties", "suite", "--db-path", "suite/materials.db", "--register",
         "--skip-unchanged")
    a, b, n = root / "A", root / "B", root / "N"
    T.make_oracle(root / "suite", a)
    T.copy_folder(a, b)
    T.copy_folder(a, n)
    made = T.add_screens(b)
    band = F.calc_by_type(n / "materials.db", "diamond", "BAND")
    with sqlite3.connect(str(n / "materials.db")) as conn:
        conn.execute("DELETE FROM property_arrays WHERE calc_id = ?", (band,))
        spolbp = conn.execute("SELECT calc_id FROM calculations WHERE calc_type = 'SPOLBP' ORDER BY calc_id "
                              "LIMIT 1").fetchone()[0]
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_TEST_HOOKS="1")
    yield {"base": base, "root": root, "made": made, "band": band, "spolbp": spolbp}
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
    U.reset(browser)
    browser.execute_script("window.__mace.settings.set('theme', 'light')")
    return browser


def test_ec_reads_one_formula_in_the_list_and_the_viewer(page):
    drv = page
    _open(drv, "A/materials.db")
    cells = _cells(drv)
    assert cells["EC"]["Formula"][0] == "C3H4O3" and cells["SOD"]["Formula"][0] == "SiO2", cells
    U.shot(drv, "fix_p456d_ec_materials_list")
    assert U.open_doc(drv, EC_OPT) == "structure"
    label = drv.execute_script("return document.getElementById('viewer-main').closest('.viewer-wrap')"
                               ".getAttribute('aria-label')")
    assert ", C3H4O3," in label and "H4C3O3" not in label, label
    U.shot(drv, "fix_p456d_ec_viewer")
    U.no_errors(drv)


def test_the_plots_tab_of_a_calculation_with_no_plot(page, served):
    drv = page
    _open(drv, "N/materials.db")
    _calc(drv, served["spolbp"], "Plots")
    text = _text(drv, "#tab-db .dbc-body")
    assert text.strip() == "This calculation has no plot. Its values are in the Results tab.", text
    U.shot(drv, "fix_p456d_spolbp_plots")
    _open(drv, "B/materials.db")
    _calc(drv, served["made"][0][0], "Plots")
    text = _text(drv, "#tab-db .dbc-body")
    assert text.strip() == "This calculation has no plot. Its values are in the Results tab.", text
    U.no_errors(drv)


def test_the_plots_tab_of_a_run_whose_arrays_are_not_stored(page, served):
    drv = page
    _open(drv, "N/materials.db")
    _calc(drv, served["band"], "Plots")
    text = _text(drv, "#tab-db .dbc-body")
    assert text.strip() == "Not stored in this database. Extract the output again to store the arrays and draw them " \
                           "here.", text
    assert "1.1.7" not in text
    U.shot(drv, "fix_p456d_band_not_stored")
    U.no_errors(drv)
