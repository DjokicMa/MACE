"""U-179 (UXR-G3b G3b-12): one side panel at a time, in Firefox and Chromium. Export Image and then Structure Analysis
opened one on top of the other, both live; now opening a side panel (lazy/lazy_util.js panel(), the only maker of
dialog.dlg-panel) closes the one that is open, and the focus stays in the new one. Supercell, then Slab: one panel."""
import pytest

import guiharness as H

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")

OPEN = "return [...document.querySelectorAll('dialog.dlg-panel[open]')].map((d) => d.id)"


@pytest.fixture(scope="module", params=["firefox", "chromium"])
def drv(request, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("o1panel")
    root = H.examples_copy(tmp)
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_TEST_HOOKS="1")
    d = None
    try:
        d = H.browser(request.param, width=1280, height=800)
        d.set_script_timeout(120)
        H.load(d, base)
        d.execute_async_script("const done = arguments[1]; window.__mace.open(arguments[0]).then(() => done(1), () => done(0))", "structures/MgO.cif")
        H.wait(d, "return window.__mace.viewport && window.__mace.viewport.displayed() > 0", 60)
        yield d
    finally:
        if d is not None:
            d.quit()
        proc.terminate()
        proc.wait(timeout=15)


def run_and_wait(drv, cmd, panel_id):
    drv.execute_script("window.__mace.run(arguments[0])", cmd)
    H.wait(drv, "const d = document.getElementById(arguments[0]); return !!(d && d.open)", 60, panel_id)


@pytest.mark.parametrize("first,second", [(("file.exportImage", "export-image"), ("analysis.structure.porosity", "analysis-panel")),
                                          (("analysis.structure.porosity", "analysis-panel"), ("file.exportImage", "export-image"))])
def test_a_second_side_panel_closes_the_first(drv, first, second):
    drv.execute_script("document.querySelectorAll('dialog[open]').forEach((d) => d.close())")
    run_and_wait(drv, *first)
    run_and_wait(drv, *second)
    H.wait(drv, "return document.querySelectorAll('dialog.dlg-panel[open]').length === 1", 10)
    assert drv.execute_script(OPEN) == [second[1]]
    assert drv.execute_script("return !!document.activeElement.closest('#' + arguments[0]) || document.activeElement === document.body", second[1])
    assert not H.errors(drv), H.errors(drv)


def test_supercell_then_slab(drv):
    drv.execute_script("document.querySelectorAll('dialog[open]').forEach((d) => d.close())")
    drv.execute_script("window.__mace.run('build.supercell')")
    H.wait(drv, "return document.querySelectorAll('dialog[open]').length > 0", 60)
    drv.execute_script("window.__mace.run('build.slab')")
    H.wait(drv, "const d = document.getElementById('builder-slab'); return !!(d && d.open)", 60)
    assert len(drv.execute_script(OPEN)) == 1, drv.execute_script(OPEN)
    drv.execute_script("document.querySelectorAll('dialog[open]').forEach((d) => d.close())")
    assert not H.errors(drv), H.errors(drv)
