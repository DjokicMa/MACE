"""Stored arrays with no view and an XFAC run's pattern, in Firefox and Chromium (FIX-P456c: WO-7, R456-B-8), through
the real `mace gui` child process, with the runs' output folders moved out of the served folder.

The example suite's diamond OPT run: its Results tab lists the five stored arrays with their shapes, "View" shows
one, and "Open Structure" opens the final structure from the database as a document. Its XFAC run: the Plots tab
draws the powder pattern of the stored structure factors under "Structure factors (XFAC)" (no "Also stored" line).
The names and shapes are compared with the stored rows (V2)."""
import lzma
import shutil
import sqlite3
import sys
from pathlib import Path

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import test_db_build_failed_runs as B  # noqa: E402
from test_fix_p3d_db_e2e import _chromium_or_skip, _calc  # noqa: E402

DIAMOND = H.REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond"


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("fix_p456c_arrays_gui")
    root = tmp / "root"
    runs = tmp / "runs"
    for d in ("OPT", "XFAC"):
        (runs / d).mkdir(parents=True)
        for f in (DIAMOND / d).iterdir():
            dest = runs / d / (f.stem if f.suffix == ".xz" else f.name)
            dest.write_bytes(lzma.decompress(f.read_bytes()) if f.suffix == ".xz" else f.read_bytes())
    B._build(tmp, runs)
    root.mkdir()
    shutil.copyfile(runs / "materials.db", root / "materials.db")     # served without the runs' folders
    with sqlite3.connect(root / "materials.db") as c:
        ids = dict(c.execute("SELECT calc_type, calc_id FROM calculations"))
        shapes = dict(c.execute("SELECT property_name, shape FROM property_arrays WHERE calc_id = ?", (ids["OPT"],)))
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_TEST_HOOKS="1")
    yield {"base": base, "ids": ids, "shapes": shapes}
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


def _open_db(drv):
    U.open_doc(drv, "materials.db", wait_atoms=False)
    H.wait(drv, "return window.__mace.activeDoc() && window.__mace.activeDoc().path === 'materials.db'", 30)
    H.wait(drv, "return document.querySelectorAll('#tab-db .dbv-tr[data-id]').length > 0", 60)


def test_the_opt_runs_arrays_view_and_open_structure(browser, served):
    drv = browser
    U.reset(drv, 1280, 800)
    drv.execute_script("window.__mace.settings.set('theme', 'light')")
    _open_db(drv)
    _calc(drv, served["ids"]["OPT"])
    H.wait(drv, "return document.querySelectorAll('#tab-db .dbc-arrays tr[data-array]').length > 0", 30)
    rows = drv.execute_script("return [...document.querySelectorAll('#tab-db .dbc-arrays tr[data-array]')].map((tr) => "
                              "[tr.dataset.array, tr.children[2].innerText.trim()])")
    want = sorted([n, " × ".join(str(x) for x in eval(s))] for n, s in served["shapes"].items())   # "[4, 15]"
    assert sorted(rows) == want and len(rows) == 5, rows
    drv.execute_script("document.querySelector('#tab-db .dbc-array-view[data-array=opt_history]').click()")
    H.wait(drv, "return !!document.querySelector('#tab-db .dbc-json[data-array=opt_history]')", 30)
    U.shot(drv, f"fix_p456c_opt_arrays_1280_light_{drv.capabilities['browserName']}")
    n = drv.execute_script("return window.__mace.docs().length")
    drv.execute_script("document.querySelector('#tab-db .dbc [data-act=structure]').click()")
    H.wait(drv, "return window.__mace.docs().some((d) => d.kind === 'structure' && "
                "d.title.endsWith('final structure, from the database'))", 60)
    opened = drv.execute_script("return window.__mace.docs().find((d) => d.kind === 'structure')")
    assert drv.execute_script("return window.__mace.docs().length") == n + 1
    assert opened["path"] is None and opened["title"] == "OPT · diamond_opt.out · final structure, from the database", opened
    U.shot(drv, f"fix_p456c_opt_open_structure_1280_light_{drv.capabilities['browserName']}")
    U.no_errors(drv)


def test_the_xfac_runs_pattern_from_the_stored_factors(browser, served):
    drv = browser
    U.reset(drv, 1280, 800)
    drv.execute_script("window.__mace.settings.set('theme', 'light')")
    _open_db(drv)
    _calc(drv, served["ids"]["XFAC"], "Plots")
    H.wait(drv, "const s = document.querySelector('#tab-db .dbc-plot[data-hook=xfac]'); return s && "
                "(Number(s.querySelector('.dbc-fig').dataset.traces || 0) > 0 || !!s.querySelector('.muted'))", 60)
    got = drv.execute_script("const s = document.querySelector('#tab-db .dbc-plot[data-hook=xfac]'), f = s.querySelector('.dbc-fig');"
                             "return [s.querySelector('h4').innerText, f.dataset.traces, Number(f.dataset.peaks), f.dataset.source,"
                             " document.querySelector('#tab-db .dbc-body').innerText.includes('Also stored')]")
    U.shot(drv, f"fix_p456c_xfac_plots_1280_light_{drv.capabilities['browserName']}")
    assert got[:2] == ["Structure factors (XFAC)", "2"] and got[2] >= 2 and got[3] == "database" and got[4] is False, got
    # no final structure is stored for an XFAC run: the button says so
    btn = drv.execute_script("const b = document.querySelector('#tab-db .dbc [data-act=structure]'); return [b.disabled, b.title]")
    assert btn == [True, "No final structure is stored for this calculation"], btn
    U.no_errors(drv)


@pytest.mark.parametrize("font", ["default", "dejavu"])
@pytest.mark.parametrize("name", ["firefox", "chromium"])
def test_the_results_tab_and_the_opened_structure_at_the_narrowest_window(tmp_path, monkeypatch, served, name, font):
    """1024 × 640 in the machine's fonts and in DejaVu Sans only (the stand-in of test_fix_p456c_failed_runs_e2e):
    the header's buttons and the arrays table are drawn whole; captures of the Results tab and the opened structure."""
    import os
    from test_fix_p456c_failed_runs_e2e import _dejavu_only
    if font == "dejavu":
        conf = _dejavu_only(tmp_path)
        if conf is None:
            H._unavailable("DejaVu Sans is not installed here (fc-list)")
        monkeypatch.setenv("FONTCONFIG_FILE", str(conf))
    if name == "chromium" and not ((os.environ.get("MACE_GUI_CHROMEDRIVER") or shutil.which("chromedriver"))):
        pytest.skip("[needs Chromium] no chromedriver (set MACE_GUI_CHROMEDRIVER and MACE_GUI_CHROME)")
    drv = H.browser(name, width=1024, height=640)
    try:
        H.load(drv, served["base"])
        _open_db(drv)
        _calc(drv, served["ids"]["OPT"])
        H.wait(drv, "return document.querySelectorAll('#tab-db .dbc-arrays tr[data-array]').length === 5", 30)
        cut = drv.execute_script("""const v = document.querySelector('#tab-db .dbx-view[data-view=calc]');
          return {buttons: [...v.querySelectorAll('.dbm-acts button')].filter((b) => b.scrollWidth > b.clientWidth + 1).map((b) => b.innerText),
            cells: [...v.querySelectorAll('.dbc-arrays td')].filter((td) => td.scrollWidth > td.clientWidth + 1).map((td) => td.innerText),
            page: document.documentElement.scrollWidth - innerWidth}""")
        drv.execute_script("document.querySelector('#tab-db .dbc-arrays').scrollIntoView()")
        U.shot(drv, f"fix_p456c_opt_results_1024_{font}_{name}")
        assert cut == {"buttons": [], "cells": [], "page": 0}, cut
        drv.execute_script("document.querySelector('#tab-db .dbc [data-act=structure]').click()")
        H.wait(drv, "const d = window.__mace.activeDoc(); return !!d && d.kind === 'structure'", 60)
        drv.execute_async_script("const done = arguments[0]; requestAnimationFrame(() => requestAnimationFrame(() => done()))")
        U.shot(drv, f"fix_p456c_opt_structure_1024_{font}_{name}")
        U.no_errors(drv)
    finally:
        drv.quit()
