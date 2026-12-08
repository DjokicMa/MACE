"""A file the Explorer does not list yet, opened as the first document since the page loaded, loads the structure
editor as a listed file does: the open takes the file's kind from the server's entry when the listing does not hold
it. Before, the kind came from the listing alone, so such a file opened in the classic viewer only: no editor (the
viewport never loaded), Build > Supercell answered "can't access property "cell", s is null", and an output skipped
the opening its kind decides (a FREQ output opened as a structure, not as its modes). The route: a file
written after the page loaded, opened by its path as the links of the Database, Plot and Gallery views and the
Inspector open one. Firefox, and Chromium with MACE_GUI_BROWSER=chromium."""
import shutil

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")

MCIF = H.REPO_ROOT / "tests" / "data" / "mcif"
FREQ_OUT = H.REPO_ROOT / "tests" / "data" / "lowdim_groups" / "freq" / "ammonia29_central_image.out.txt"
EDITABLE = "return !!window.__mace.viewport && !!window.__maceEd && !!window.__maceEd.active()"


def _open(drv, path):
    """The page's open of a path, as a link reaches it; the document kind it opened as."""
    return drv.execute_async_script(
        "const done = arguments[1]; window.__mace.open(arguments[0]).then((d) => done(d ? d.kind : null),"
        " (e) => done('error ' + e))", path)


def _listed(drv, path):
    return drv.execute_script("return !!(window.MACE.state.files || []).find((f) => f.path === arguments[0])", path)


def _supercell_shows_the_cell(drv):
    """Build > Supercell opens on the document's cell: its readout names the atoms and a, b, c; no notice is raised."""
    before = U.toasts(drv)
    drv.execute_script("window.__mace.run('build.supercell')")
    text = H.wait(drv, "const d = document.getElementById('builder-supercell'); return d && d.open &&"
                       " /\\d+ atoms · a \\d+\\.\\d{3} b \\d+\\.\\d{3} c \\d+\\.\\d{3}/.test(d.textContent)"
                       " && d.textContent", 15)
    assert "atoms · a" in text
    assert U.toasts(drv) == before, U.toasts(drv)
    U.no_errors(drv)


@pytest.mark.parametrize("name,src", [("later.mcif", "NiO_afm_R-3m.mcif"), ("later.cif", "NiO_afm.cif")])
def test_a_structure_written_after_the_page_loaded_opens_editable_first(tmp_path, name, src):
    a = U.start_app(tmp_path, width=1400, height=900)
    drv, root = a[0], a[2]
    try:
        H.wait(drv, "return !!(window.MACE.state.files || []).length", 30)
        shutil.copyfile(MCIF / src, root / name)
        assert not _listed(drv, name)
        assert _open(drv, name) == "structure"
        H.wait(drv, EDITABLE, 20)
        if name.endswith(".mcif"):
            # the magnetic CIF's moments reach the Atoms table, as they do for a listed file
            H.wait(drv, "return [...document.querySelectorAll('#tab-atoms th, #bottom th')]"
                        ".some((t) => /Moment/.test(t.textContent))", 15)
        _supercell_shows_the_cell(drv)
    finally:
        U.stop_app(a)


def test_a_freq_output_written_after_the_page_loaded_opens_as_its_modes(tmp_path):
    a = U.start_app(tmp_path, width=1400, height=900)
    drv, root = a[0], a[2]
    try:
        H.wait(drv, "return !!(window.MACE.state.files || []).length", 30)
        shutil.copyfile(FREQ_OUT, root / "later_freq.out")
        assert not _listed(drv, "later_freq.out")
        assert _open(drv, "later_freq.out") == "freq"          # as a listed FREQ output opens (files.openFreqAs)
        U.no_errors(drv)
    finally:
        U.stop_app(a)
