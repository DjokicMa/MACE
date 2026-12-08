"""F456-63 (FIX-P456f part f2): the Explorer's file list keeps its row elements across a listing that changed
nothing, and a listing with one new file keeps every other row's element (a keyed update, not a redraw of the whole
list on every listing: ``renderFiles`` in mace/gui/static/app.js). In a browser (Firefox; Chromium with
MACE_GUI_BROWSER=chromium), on the real server; the files are the test's own copies of examples/gui."""
import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")

MARK = """const rows = [...document.querySelectorAll('#file-list .file, #file-list .folder')];
rows.forEach((r, i) => { r.__f2mark = i + 1; }); return rows.length"""
KEPT = """return [...document.querySelectorAll('#file-list .file, #file-list .folder')].map((r) =>
  [r.dataset.path || ('dir:' + r.dataset.dir), r.__f2mark || 0])"""
RELIST = "const d = arguments[0]; window.MACE.loadFiles().then(() => d(true))"


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("listing_nodes")
    a = U.start_app(tmp)
    try:
        yield a
    finally:
        U.stop_app(a)


def test_a_listing_with_no_change_keeps_every_row(app):
    drv = app[0]
    U.reset(drv)
    drv.execute_async_script(RELIST)
    n = drv.execute_script(MARK)
    assert n > 5
    for _ in range(3):
        drv.execute_async_script(RELIST)
    kept = drv.execute_script(KEPT)
    assert len(kept) == n and all(m for _, m in kept), [k for k, m in kept if not m]
    U.no_errors(drv)


def test_a_new_file_keeps_the_other_rows(app):
    drv, root = app[0], app[2]
    U.reset(drv)
    drv.execute_async_script(RELIST)
    n = drv.execute_script(MARK)
    (root / "structures" / "zz_new.cif").write_text((root / "structures" / "MgO.cif").read_text())
    try:
        drv.execute_async_script(RELIST)
        H.wait(drv, "return !!document.querySelector('#file-list .file[data-path=\"structures/zz_new.cif\"]')", 10)
        kept = dict(map(tuple, drv.execute_script(KEPT)))
        assert kept.pop("structures/zz_new.cif") == 0
        assert len(kept) == n and all(kept.values()), [k for k, m in kept.items() if not m]
    finally:
        (root / "structures" / "zz_new.cif").unlink()
    U.no_errors(drv)
