"""File > Open Folder: a path typed and listed (Enter) no longer wins over a folder picked afterwards, in Firefox and
in Chromium. The typed path is an alias (a symbolic link) of a folder under Home, so the listing shows the real path
while the box held the alias; picking a subfolder and Open serves that subfolder. Typed text not yet listed still
opens as typed, and text typed while the dialog's first listing is on its way stays."""
import shutil

import pytest

import guiharness as H
from test_open_folder_api import Srv, home  # noqa: F401  (the fake home fixture)

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
from test_uxr2_FIX14_open_refusals_e2e import click_open, dialog, drv, page, wait_listed  # noqa: E402,F401


def test_a_pick_after_a_listed_typed_path_is_what_opens(tmp_path, home, drv):
    real = home / "work"
    for name in ("sub1", "sub2"):
        (real / name).mkdir(parents=True)
    shutil.copy(home / "projA" / "MgO.cif", real / "sub1" / "one.cif")
    shutil.copy(home / "projB" / "diamond.cif", real / "sub2" / "two.cif")
    (home / "alias").symlink_to(real)
    s = Srv(tmp_path, home / "projA")
    try:
        page(drv, s, ["MgO.cif"])
        dialog(drv)
        box = drv.find_element("css selector", "#of-path")
        box.send_keys(str(home / "alias"))
        from selenium.webdriver.common.keys import Keys
        box.send_keys(Keys.ENTER)
        H.wait(drv, "return [...document.querySelectorAll('#of-list li[data-dir]')].some(l => l.dataset.dir === "
                    "'sub1')", 10)
        assert drv.find_element("css selector", "#of-path").get_attribute("value") == ""   # the listing is shown
        [li for li in drv.find_elements("css selector", "#of-list li[data-dir]")
         if li.get_attribute("data-dir") == "sub1"][0].click()
        click_open(drv)
        wait_listed(drv, ["one.cif"])
        assert s.req("api/info")[1]["root"] == str((real / "sub1").resolve())
        # typed and not listed: opens as typed
        dialog(drv)
        drv.execute_script("document.getElementById('of-path').value = arguments[0]", str(home / "alias" / "sub2"))
        click_open(drv)
        wait_listed(drv, ["two.cif"])
        assert s.req("api/info")[1]["root"] == str((real / "sub2").resolve())
    finally:
        s.stop()


SLOW_LIST = """window.__heldLists = 0; const f0 = window.fetch;
window.fetch = function (u, init) {
  if (String(u).includes('api/folders') && window.__heldLists++ === 0)
    return new Promise((r) => setTimeout(r, 2500)).then(() => f0.call(window, u, init));
  return f0.call(window, u, init);
};"""


def test_text_typed_before_the_first_listing_arrives_stays_and_opens(tmp_path, home, drv):
    s = Srv(tmp_path, home / "projA")
    try:
        page(drv, s, ["MgO.cif"])
        drv.execute_script(SLOW_LIST)
        drv.execute_script("window.__dialogOpened = true; window.__mace.run('file.openFolder')")
        box = H.wait(drv, "const d = document.getElementById('open-folder'); return d && d.open && "
                          "document.getElementById('of-path')", 15)
        box.send_keys(str(home / "projB"))
        H.wait(drv, "return document.querySelectorAll('#of-crumbs .crumb').length > 0", 15)   # it arrived
        assert box.get_attribute("value") == str(home / "projB")
        click_open(drv)
        wait_listed(drv, ["diamond.cif"])
        assert s.req("api/info")[1]["root"] == str((home / "projB").resolve())
    finally:
        s.stop()
