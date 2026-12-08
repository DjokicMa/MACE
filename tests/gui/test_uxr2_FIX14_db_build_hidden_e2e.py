"""Create or Update Database, in Firefox and in Chromium: "Include hidden folders" is shown cleared; ticking it
refreshes the shown command (it gains --include-hidden) and the count of outputs in the folder, and the build runs
exactly the shown command."""
import shutil

import pytest

import guiharness as H
from mace.gui import dbbuild

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
from test_uxr2_FIX14_open_refusals_e2e import drv  # noqa: E402,F401
OPT = H.REPO_ROOT / "tests" / "data" / "existing_calcs" / "dia_opt.out"
NOTE = "const n = document.querySelector('#db-build .dbb-pnote'); return n && n.textContent === arguments[0]"


def test_the_hidden_tick_is_cleared_refreshes_and_is_what_runs(tmp_path, drv):
    root = tmp_path / "tree"
    for rel in ("a/x.out", ".old/y.out"):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(OPT, root / rel)
    proc, base, _ = H.start_server(root, tmp_path / "xdg", MACE_GUI_TEST_HOOKS="1", MACE_GUI_NO_WARMUP="1")
    try:
        H.load(drv, base)
        drv.execute_script("window.__mace.run('db.build')")
        H.wait(drv, "const d = document.getElementById('db-build'); return d && d.open", 15)
        tick = drv.find_element("css selector", "#db-build .dbb-hidden")
        assert not tick.is_selected()
        assert tick.find_element("xpath", "..").text.strip() == "Include hidden folders"
        H.wait(drv, NOTE, 120, "1 output in the folder.")
        assert "--include-hidden" not in drv.find_element("css selector", "#db-build .dbb-cmd").text
        tick.click()
        H.wait(drv, "return document.querySelector('#db-build .dbb-cmd').textContent.includes('--include-hidden')", 15)
        H.wait(drv, NOTE, 120, "2 outputs in the folder.")
        shown = drv.find_element("css selector", "#db-build .dbb-cmd").text
        H.wait(drv, "return !document.querySelector('#db-build .dbb-go').disabled", 30)
        drv.find_element("css selector", "#db-build .dbb-go").click()
        log = H._poll(lambda: drv.execute_async_script(
            "const done = arguments[0]; fetch('api/test/log', {headers: {'X-Requested-With': 'mace-gui'}})"
            ".then(r => r.json()).then(d => done(d.log.filter(e => e.db_build_argv).map(e => e.db_build_argv)),"
            " () => done([]))"), 30)
        assert log, log
        assert dbbuild.command_text([a for a in log[-1] if a != "--progress-json"]) == shown, (log[-1], shown)
    finally:
        proc.terminate()
        proc.wait(timeout=15)
