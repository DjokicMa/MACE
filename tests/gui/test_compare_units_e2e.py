"""Units on the Database view's Compare and Calculation pages, in Firefox and Chromium.

Compare: a number stored in another unit is converted to its row's; where no conversion exists, each value has its own
unit and the row is not marked as a difference. Calculation: a unit picked in a row changes its number. The rows are
written by hand (``test_compare_units.build``); 1 GPa = 10 kbar and 1 Hartree = 27.211386245988 eV (CODATA 2018).
"""
import pytest

import guiharness as H
import p4util as U
from test_compare_units import build
from test_uxr2_i2_compare_e2e import _calc, _chromium_or_skip, _compare

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")

ROWS = """return Object.fromEntries([...document.querySelectorAll('#tab-db .dbcmp-table tbody tr[data-name]')].map((tr) =>
  [tr.dataset.name, {unit: (tr.querySelector('th .muted') || {textContent: ''}).textContent, differs: tr.classList.contains('differs'),
                     values: [...tr.querySelectorAll('td')].map((c) => c.textContent)}]))"""


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("compare_units")
    root = tmp / "root"
    root.mkdir()
    build(root, a={"bulk_modulus_hill_gpa": (100.0, "GPa"), "shear_modulus_hill_gpa": (50.0, "GPa"),
                   "electronic_energy_kj_mol": (-1500.5, "kJ/mol"), "fermi_energy_au": (-0.25, "Hartree")},
          b={"bulk_modulus_hill_gpa": (1000.0, "kbar"), "shear_modulus_hill_gpa": (600.0, "kbar"),
             "electronic_energy_kj_mol": (-1600.5, "dimensionless")})
    proc, url, _ = H.start_server(root, tmp / "xdg", MACE_GUI_TEST_HOOKS="1")
    yield url
    proc.terminate()
    proc.wait(timeout=15)


@pytest.fixture(scope="module", params=["firefox", "chromium"])
def page(request, base):
    drv = H.firefox() if request.param == "firefox" else _chromium_or_skip()
    try:
        H.load(drv, base)
        U.reset(drv)
        yield drv
    finally:
        drv.quit()


def test_compare_shows_one_unit_or_each_values_own(page):
    drv = page
    _compare(drv, "materials.db", ["a", "b"])
    got = drv.execute_script(ROWS)
    assert got["bulk_modulus_hill_gpa"] == {"unit": "(GPa)", "differs": False, "values": ["100", "100"]}
    assert got["shear_modulus_hill_gpa"] == {"unit": "(GPa)", "differs": True, "values": ["50", "60"]}
    mixed = got["electronic_energy_kj_mol"]
    assert mixed["unit"] == "" and mixed["differs"] is False, mixed
    assert mixed["values"][0].startswith("-1500.5") and mixed["values"][0].endswith(" kJ/mol"), mixed
    assert float(mixed["values"][1]) == -1600.5, mixed
    U.shot(drv, f"compare_units_{drv.capabilities['browserName']}")
    # "Differences only" leaves out the equal row and keeps the one that cannot be compared
    drv.execute_script("document.querySelector('#tab-db .dbcmp [data-act=diff]').click()")
    H.wait(drv, "return !document.querySelector('#tab-db .dbcmp-table tr[data-name=bulk_modulus_hill_gpa]')", 10)
    left = drv.execute_script(ROWS)
    assert "shear_modulus_hill_gpa" in left and "electronic_energy_kj_mol" in left, left
    U.no_errors(drv)


def test_a_unit_picked_on_the_calculation_page_changes_the_number(page):
    drv = page
    _calc(drv, "materials.db", "a", "Results")
    row = "#tab-db .dbc-body tr[data-name=fermi_energy_au]"
    H.wait(drv, "return !!document.querySelector(arguments[0])", 30, row)
    cell = """const t = document.querySelector(arguments[0]);
      return [t.querySelector('.prp-v').textContent, t.querySelector('.prp-usel').selectedOptions[0].textContent]"""
    text, unit = drv.execute_script(cell, row)
    assert (float(text), unit) == (-0.25, "Hartree")
    drv.execute_script("""const u = document.querySelector(arguments[0]).querySelector('.prp-usel');
      u.value = [...u.options].find((o) => o.textContent === 'eV').value; u.dispatchEvent(new Event('change', {bubbles: true}))""", row)
    text, unit = drv.execute_script(cell, row)
    assert (float(text), unit) == (pytest.approx(-0.25 * 27.211386245988, abs=1e-5), "eV")
    U.shot(drv, f"calc_unit_pick_{drv.capabilities['browserName']}")
    U.no_errors(drv)
