"""RF456-R3-N4 in the browser: GUI Setup of the hand-off's antiferromagnetic NiO output (a follow-up, opt2d12; its
parent deck ``nio_afm.d12`` beside it carries ``ATOMSPIN`` 1 1 2 -1) names the parent deck in each unset Starting
spins row; a magnetic CIF's rows (cif2d12) keep "from the structure"."""
import shutil

import pytest

import guiharness as H
import p4util as U

pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

HANDOFF = H.REPO_ROOT / "tests" / "data" / "handoff_structures"
MCIF = H.REPO_ROOT / "tests" / "data" / "mcif" / "NiO_afm_R-3m.mcif"
READY = """const m = window.__mace.setup; const s = m && m.state(); return !!(s && s.result && !s.busy && !s.pendingRun)"""
SEC = '#inspector .sf-sec[data-sec="charged"]'
ROWS = """return [...document.querySelectorAll('#inspector [data-charge-row="atomspin"] select[data-site]')]
    .map((s) => [s.dataset.site, s.closest('tr').querySelector('th').textContent, s.options[0].textContent])"""


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("atomspin_rows")
    site = tmp / "site.toml"
    site.write_text("")
    a = U.start_app(tmp, width=1280, height=800, MACE_SITE_CONFIG=str(site))
    shutil.copyfile(HANDOFF / "nio_afm.d12", a[2] / "nio.d12")
    shutil.copyfile(HANDOFF / "nio_afm_scf_start.out", a[2] / "nio.out")
    shutil.copyfile(MCIF, a[2] / MCIF.name)
    try:
        for name in ("nio.out", MCIF.name):
            H.wait(a[0], "return !!window.MACE.fileByPath(arguments[0])", 30, name)
        yield a
    finally:
        U.stop_app(a)


def _rows(drv, path):
    drv.execute_script("""try { Object.keys(localStorage).filter((k) => k.startsWith('mace.gui.setup.')).forEach((k) => localStorage.removeItem(k)); } catch (e) {}""")
    U.open_doc(drv, path)
    drv.execute_script("if (!document.querySelector('#inspector .setup')) window.__mace.run('calc.setup', {open: true})")
    H.wait(drv, "return !!document.querySelector('#inspector .setup')", 60)
    H.wait(drv, READY, 300)
    if "su-folded" in drv.find_element("css selector", SEC).get_attribute("class"):
        drv.execute_script(f"document.querySelector('{SEC} .su-fold').click()")
    return H.wait(drv, "const r = (() => { " + ROWS + " })(); return r.length ? r : null", 60)


def test_a_follow_ups_rows_name_the_parent_deck(app):
    drv = app[0]
    U.reset(drv)
    rows = _rows(drv, "nio.out")
    assert drv.execute_script("return window.__mace.setup.state().mode") == "opt2d12"
    assert [r[2] for r in rows] == ["Not set: +1 from the parent deck", "Not set: -1 from the parent deck",
                                    "Not set: 0 from the parent deck"], rows
    U.no_errors(drv)


def test_a_magnetic_cifs_rows_still_name_the_structure(app):
    drv = app[0]
    U.reset(drv)
    rows = _rows(drv, MCIF.name)
    assert [r[2] for r in rows] == ["Not set: +1 from the structure", "Not set: -1 from the structure",
                                    "Not set: 0 from the structure"], rows
    U.no_errors(drv)
