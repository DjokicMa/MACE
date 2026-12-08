"""UXR2-r1 in Firefox and Chromium, U-019's Atoms-table half: the Label column reads the file's site labels where the
payload carries them ("Mg1", "O2" as MgO.cif names its sites), else the element and its number as before; the labels
stay after an edit, and sorting by Label sorts them."""
import pytest

import guiharness as H
import test_uxr2_q_guard_e2e as G
from test_uxr2_r1_atoms_table_e2e import column, open_doc
from test_uxr2_r1_site_labels_api import MGO, UNLABELED
from test_uxr2_r2_cells_link_e2e import frames

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

NUMBERED = [f"Mg{i}" for i in range(1, 5)] + [f"O{i}" for i in range(5, 9)]


@pytest.fixture(scope="module", params=G.BROWSERS)
def app(request, tmp_path_factory):
    a = G.start(tmp_path_factory.mktemp(f"uxr2r1_labels_{request.param}"), request.param, width=1400, height=900)
    try:
        (a.root / "structures" / "MgO_unlabeled.cif").write_text(UNLABELED)
        a.drv.execute_async_script("window.MACE.loadFiles().then(arguments[0])")
        yield a
    finally:
        G.stop(a)


def test_the_label_column_reads_the_files_site_labels(app):
    drv = app.drv
    open_doc(drv, "structures/MgO.cif")
    assert column(drv, 2) == MGO, column(drv, 2)


def test_a_file_without_site_labels_keeps_element_and_number(app):
    drv = app.drv
    open_doc(drv, "structures/MgO_unlabeled.cif")
    assert column(drv, 2) == NUMBERED, column(drv, 2)


def test_the_labels_stay_after_an_edit_and_sort(app):
    drv = app.drv
    open_doc(drv, "structures/MgO.cif")
    drv.execute_script("window.__mace.run('build.symModeP1'); window.__mace.editor.select([7], 'replace')")
    drv.execute_script("window.__mace.run('edit.delete')")
    H.wait(drv, "const e = window.__mace.editor.doc(); return e && !e.waiting && !e.predicted && e.structure.numbers.length === 7", 30)
    frames(drv, 4)
    assert column(drv, 2) == MGO[:7], column(drv, 2)
    drv.execute_script("document.querySelector('.atoms-table thead th[data-k=\"label\"] .at-sort').click()")
    drv.execute_script("document.querySelector('.atoms-table thead th[data-k=\"label\"] .at-sort').click()")
    frames(drv, 2)
    assert column(drv, 2) == sorted(MGO[:7], reverse=True), column(drv, 2)
