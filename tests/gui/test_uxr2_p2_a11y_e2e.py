"""U-198, the list half (G3-32), and U-202 (G3b-24).

The Explorer's file list is one Tab stop: the rows (files and folders) take the roving tab index, the arrow keys move
inside it as before, and Tab leaves it; the row last focused (or the open file's) is the one Tab comes back to.

Tools › Compare Two Structures… shows its page whatever the Timeline showed before: a heading "Compare two
structures" (the toast names it), the two lists labeled A and B, and a "Back to <file>" button that returns to the
document the command was run from.

The real `mace gui` on a copy of examples/gui; MACE_GUI_BROWSER's browser."""
import pytest

import guiharness as H
import p4util as U

pytest.importorskip("selenium.webdriver")
from selenium.webdriver.common.action_chains import ActionChains  # noqa: E402
from selenium.webdriver.common.keys import Keys  # noqa: E402

RUN = "outputs/Ag2Br3_opt_unfinished.out"
ROWS = "#file-list .file[data-path], #file-list .folder[data-dir]"


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("p2_a11y")
    a = U.start_app(tmp)
    try:
        yield a
    finally:
        U.stop_app(a)


def _press(drv, *keys):
    ac = ActionChains(drv)
    for k in keys:
        ac.send_keys(k)
    ac.perform()


def _focused(drv):
    return drv.execute_script("const e = document.activeElement; return e ? {list: !!e.closest('#file-list'), path: e.dataset.path || e.dataset.dir || null,"
                              " tag: e.tagName, id: e.id, cls: String(e.className), tab: !!e.closest('.doc-tab')} : null")


def test_the_file_list_is_one_tab_stop(app):
    drv = app[0]
    U.reset(drv)
    U.open_doc(drv, "structures/MgO.cif")
    n = drv.execute_script("return document.querySelectorAll(arguments[0]).length", ROWS)
    assert n > 5
    assert drv.execute_script("return [...document.querySelectorAll(arguments[0])].filter((r) => r.tabIndex === 0).map((r) => r.dataset.path || r.dataset.dir)", ROWS) \
        == ["structures/MgO.cif"]
    # Tab from the filter field: the list takes one stop, then the walk goes on outside it
    drv.execute_script("document.getElementById('file-filter').focus()")
    inside = []
    for _ in range(40):
        _press(drv, Keys.TAB)
        f = _focused(drv)
        if f and f["list"]:
            inside.append(f["path"])
        elif inside:
            break
    assert inside == ["structures/MgO.cif"], inside
    # back into the list with Shift+Tab, the arrows move inside it and the stop follows the focus
    ActionChains(drv).key_down(Keys.SHIFT).send_keys(Keys.TAB).key_up(Keys.SHIFT).perform()
    back = _focused(drv)
    assert back["path"] == "structures/MgO.cif", back
    _press(drv, Keys.ARROW_DOWN)
    moved = _focused(drv)["path"]
    assert moved and moved != "structures/MgO.cif"
    assert drv.execute_script("return [...document.querySelectorAll(arguments[0])].filter((r) => r.tabIndex === 0).map((r) => r.dataset.path || r.dataset.dir)", ROWS) \
        == [moved]
    # a new listing keeps one stop
    drv.execute_script("window.MACE.loadFiles()")
    H.wait(drv, "return [...document.querySelectorAll(arguments[0])].filter((r) => r.tabIndex === 0).length === 1", 20, ROWS)
    U.no_errors(drv)


def _page(drv):
    return drv.execute_script("""const p = document.querySelector('#views > .panel.active'), e = document.getElementById('opt-empty'), v = document.getElementById('opt-view');
      const b = document.getElementById('cmp-back'), vis = (x) => !!x && x.offsetParent !== null;
      return {panel: p && p.id, page: vis(e), run: vis(v), heading: (e.querySelector('h2') || {}).textContent,
              lists: [...e.querySelectorAll('select')].map((s) => s.labels && s.labels.length ? s.labels[0].textContent.trim() : s.getAttribute('aria-label')),
              back: vis(b) ? b.textContent : null,
              toasts: [...document.querySelectorAll('#toasts .toast2 .msg')].map((m) => m.textContent)}""")


def test_compare_two_structures_has_its_page_and_a_way_back(app):
    drv = app[0]
    U.reset(drv)
    # a run seen first: the command still shows the page, not that run
    assert U.open_doc(drv, RUN, wait_atoms=False) == "trajectory"
    H.wait(drv, "return !!window.MACE.state.cmp", 30)
    U.open_doc(drv, "structures/MgO.cif")
    drv.execute_script("window.__mace.run('tool.compare')")
    H.wait(drv, "const p = document.querySelector('#views > .panel.active'); return p && p.id === 'tab-opt'", 10)
    g = _page(drv)
    assert g["page"] and not g["run"], g
    assert g["heading"] == "Compare two structures", g
    assert g["lists"] == ["A", "B"], g
    assert g["back"] == "Back to MgO.cif", g
    assert any("“Compare two structures”" in t for t in g["toasts"]), g
    drv.execute_script("document.getElementById('cmp-back').click()")
    H.wait(drv, "const p = document.querySelector('#views > .panel.active'); return p && p.id === 'tab-structure'"
                " && window.__mace.doc().path === 'structures/MgO.cif'", 10)
    # the run's own tab shows the run again
    drv.execute_script("window.__mace.activate(window.__mace.docs().findIndex((d) => d.path === arguments[0]))", RUN)
    H.wait(drv, "const v = document.getElementById('opt-view'); return v.offsetParent !== null"
                " && document.getElementById('o-title').textContent === arguments[0]", 20, RUN.split("/")[-1])
    U.no_errors(drv)


def test_compare_from_no_document_has_no_back_button(app):
    drv = app[0]
    U.reset(drv)
    drv.execute_script("window.__mace.run('tool.compare')")
    H.wait(drv, "const p = document.querySelector('#views > .panel.active'); return p && p.id === 'tab-opt'", 10)
    g = _page(drv)
    assert g["page"] and g["heading"] == "Compare two structures" and g["back"] is None, g
    U.no_errors(drv)
