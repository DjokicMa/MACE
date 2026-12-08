"""A listing cut at 4000 files, in Firefox and in Chromium: the footer says the list shows the first 4000 files and
points below, where "Not listed" names the folders the walk did not reach; a row opens the Open Folder dialog at that
folder, and Open serves it. A path handed out below the listed depth still opens after the cut listing (U-192)."""
import pytest

import guiharness as H
from test_open_folder_api import Srv, home  # noqa: F401  (the fake home fixture)
from test_uxr2_FIX14_unreached_api import CIF, fill

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
from test_uxr2_FIX14_open_refusals_e2e import click_open, drv, wait_listed  # noqa: E402,F401


def test_the_unreached_folders_are_listed_and_open(tmp_path, home, drv):
    big = home / "big"
    fill(big / "a", 4000)
    fill(big / "b", 1)
    deep = big / "c" / "1" / "2" / "3" / "4"
    deep.mkdir(parents=True)
    (deep / "z.cif").write_text(CIF)
    s = Srv(tmp_path, big)
    try:
        H.load(drv, s.base)
        H.wait(drv, "return document.documentElement.dataset.appReady === '1'", 60)
        foot = H.wait(drv, "const t = document.getElementById('side-foot').textContent; return t.includes('first') && t",
                      30)
        assert foot == "Showing the first 4000 files. Open one of the folders below to see the rest.", foot
        rows = H.wait(drv, "const b = document.getElementById('file-unreached'); return b && !b.hidden && "
                           "[...b.querySelectorAll('[data-unreached]')].map(e => e.textContent)", 10)
        assert rows == ["b", "c"], rows
        assert drv.execute_script("return document.querySelector('#file-unreached .section-label').textContent") == "Not listed"
        got = drv.execute_async_script("const done = arguments[1]; window.MACE.ensureFile(arguments[0], true)"
                                       ".then((e) => done(e && e.name), (err) => done('refused: ' + err.message))",
                                       "c/1/2/3/4/z.cif")
        assert got == "z.cif", got
        drv.execute_script("window.__dialogOpened = true")   # Open reloads the page (wait_listed)
        drv.find_element("css selector", '#file-unreached [data-unreached$="/b"]').click()
        H.wait(drv, "const d = document.getElementById('open-folder'); return d && d.open && "
                    "document.querySelector('#of-crumbs .crumb:last-of-type') && "
                    "document.querySelector('#of-crumbs .crumb:last-of-type').textContent === 'b'", 15)
        click_open(drv)
        wait_listed(drv, ["f00000.cif"])
        assert s.req("api/info")[1]["root"] == str((big / "b").resolve())
        assert drv.execute_script("const b = document.getElementById('file-unreached'); return !b || b.hidden")
    finally:
        s.stop()
