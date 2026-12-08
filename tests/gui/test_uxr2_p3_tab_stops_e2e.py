"""U-198, p2's row 4 left over: the activity bar and the explorer's Recent rows are one Tab stop each.

As the toolbar and the file list already are: Tab reaches one button of the activity bar and one Recent row; the
arrow keys (Up and Down), Home and End move inside each, and the one focused last keeps the stop. The real `mace
gui` on a copy of examples/gui; MACE_GUI_BROWSER's browser."""
import pytest

import guiharness as H
import p4util as U

pytest.importorskip("selenium.webdriver")
from selenium.webdriver.common.action_chains import ActionChains  # noqa: E402
from selenium.webdriver.common.keys import Keys  # noqa: E402

OPENED = ("bio/1P9I.pdb", "outputs/Ag2Br3_opt_unfinished.out", "structures/MgO.cif")
WHERE = """const e = document.activeElement; if (!e) return null;
  return {act: !!e.closest('#activity'), recent: !!e.closest('#recent-rows'), tab: !!e.closest('.doc-tab, #doc-tabs, .tabs'),
          cmd: e.dataset.cmd || '', path: e.dataset.recent || ''}"""


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("p3_tabs")
    a = U.start_app(tmp)
    try:
        drv = a[0]
        U.reset(drv)
        for p in OPENED:
            U.open_doc(drv, p, wait_atoms=False)
        H.wait(drv, "return document.querySelectorAll('#recent-rows .recent-row').length >= 2", 20)
        yield a
    finally:
        U.stop_app(a)


def _key(drv, *keys):
    ActionChains(drv).send_keys(*keys).perform()
    return drv.execute_script(WHERE)


def _walk(drv, limit=80):
    drv.execute_script("document.body.focus()")
    seen = []
    for _ in range(limit):
        d = _key(drv, Keys.TAB)
        seen.append(d)
        if d and d["tab"]:
            break
    return seen


def test_one_stop_for_the_activity_bar_and_one_for_recent(app):
    drv = app[0]
    walk = _walk(drv)
    assert walk and walk[-1]["tab"], walk                               # the walk reaches the document tabs
    assert sum(1 for d in walk if d and d["act"]) == 1, walk
    assert sum(1 for d in walk if d and d["recent"]) == 1, walk
    U.no_errors(drv)


def test_the_arrow_keys_move_inside_the_activity_bar(app):
    drv = app[0]
    cmds = drv.execute_script("return [...document.querySelectorAll('#activity button')].filter((b) => b.offsetParent !== null)"
                              ".map((b) => b.dataset.cmd)")
    assert len(cmds) >= 3, cmds
    drv.execute_script("document.querySelector('#activity button[tabindex=\"0\"]').focus()")
    first = drv.execute_script(WHERE)["cmd"]
    i = cmds.index(first)
    assert _key(drv, Keys.ARROW_DOWN)["cmd"] == cmds[(i + 1) % len(cmds)]
    assert _key(drv, Keys.END)["cmd"] == cmds[-1]
    assert _key(drv, Keys.HOME)["cmd"] == cmds[0]
    assert _key(drv, Keys.ARROW_UP)["cmd"] == cmds[-1]
    # the button focused last keeps the stop
    assert drv.execute_script("return [...document.querySelectorAll('#activity button')].filter((b) => b.tabIndex === 0)"
                              ".map((b) => b.dataset.cmd)") == [cmds[-1]]
    U.no_errors(drv)


def test_the_arrow_keys_move_inside_recent(app):
    drv = app[0]
    paths = drv.execute_script("return [...document.querySelectorAll('#recent-rows .recent-row')].map((r) => r.dataset.recent)")
    assert len(paths) >= 2, paths
    drv.execute_script("document.querySelector('#recent-rows .recent-row[tabindex=\"0\"]').focus()")
    at = drv.execute_script(WHERE)["path"]
    i = paths.index(at)
    assert _key(drv, Keys.ARROW_DOWN)["path"] == paths[min(i + 1, len(paths) - 1)]
    assert _key(drv, Keys.END)["path"] == paths[-1]
    assert _key(drv, Keys.HOME)["path"] == paths[0]
    assert drv.execute_script("return [...document.querySelectorAll('#recent-rows .recent-row')].filter((r) => r.tabIndex === 0)"
                              ".map((r) => r.dataset.recent)") == [paths[0]]
    U.no_errors(drv)
