"""UXR2-FIX8: shell defects of the bottom panel and the status bar, in the browser MACE_GUI_BROWSER names
(Firefox, then Chromium), at 1280x800.

Row 1: View > Tasks and the Tasks activity open the bottom panel on the Tasks tab with no document open (the
Welcome screen kept it hidden: "doc-no-bottom"); the Welcome screen itself still opens without it.
Row 2: a failed task row's buttons are inside the panel at 1280x800, UI scale 100 %, 125 % and 150 %.
Row 4: the task list carries no role axe-core reports as not allowed on it (aria-allowed-role), and is still a list.
Row 5: a status-bar button the bar redraws between press and release still takes the click (the bar's
redraw replaced the pressed button, so the click went nowhere: the flaky step of test_panels_hide_e2e.py).
"""
import re
from pathlib import Path

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
from selenium.webdriver.common.actions.action_builder import ActionBuilder  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
VISIBLE = ("const p = document.querySelector(arguments[0]);"
           " return !!p && p.offsetParent !== null && p.getBoundingClientRect().height > 20")


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("fix8shell")
    a = U.start_app(tmp, MACE_GUI_MAX_WORKERS="2")
    try:
        yield a
    finally:
        U.stop_app(a)


@pytest.fixture
def fresh(app):
    drv = app[0]
    U.reset(drv)
    drv.execute_script("window.__mace.settings.set('uiScale', 100)")
    # back to the Welcome screen as a user gets there: a document opened and closed (the switch hides the panel)
    drv.execute_async_script("const done = arguments[1]; window.__mace.open(arguments[0]).then(() => done(1), () => done(0))",
                             "structures/MgO.cif")
    drv.execute_script("window.__mace.closeAll(true)")
    H.wait(drv, "return !document.querySelector('.doc-tab')", 10)
    for n in ("explorer", "inspector", "bottom"):
        if drv.execute_script("return document.getElementById('shell').classList.contains('no-' + arguments[0])", n):
            drv.execute_script("window.__mace.run('view.' + arguments[0])", n)
    return app


def bottom_shown(drv):
    return drv.execute_script(VISIBLE, "#bottom")


def failed_task(drv, title="Failing task"):
    drv.execute_script("window.__mace.apiTask('test/task', arguments[0]).catch(() => null)",
                       {"title": title, "seconds": 0.3, "steps": 2, "fail": True, "wait": 0})
    H.wait(drv, "return [...document.querySelectorAll('.task-row.s-failed .task-title')].some((t) => t.textContent === arguments[0])",
           15, title)


def test_view_tasks_opens_the_tasks_tab_on_the_welcome_screen(fresh):
    drv = fresh[0]
    H.wait(drv, "return !document.querySelector('.doc-tab')", 10)
    # the Welcome screen shows without the bottom panel, as it did
    assert not bottom_shown(drv)
    drv.execute_script("window.__mace.run('view.tasks')")
    H.wait(drv, VISIBLE, 5, ".bottom-pane.tasks")
    assert drv.execute_script("return document.querySelector('.bottom-tab.active').dataset.bottom") == "tasks"
    assert "No tasks" in drv.execute_script("return document.querySelector('.bottom-pane.tasks').textContent")


def test_the_tasks_activity_shows_a_failed_task_with_no_document_open(fresh):
    drv = fresh[0]
    failed_task(drv, "Failed with no document")
    assert not bottom_shown(drv)
    btn = drv.find_element("css selector", '#activity [data-cmd="view.tasks"]')
    btn.click()
    H.wait(drv, VISIBLE, 5, ".bottom-pane.tasks .task-row.s-failed")
    # a tab that needs a document says so in its place
    drv.execute_script("document.querySelector('.bottom-tab[data-bottom=\"atoms\"]').click()")
    H.wait(drv, VISIBLE, 5, ".bottom-pane.atoms")
    assert drv.execute_script("return document.querySelector('.bottom-pane.atoms').innerText.trim()")


@pytest.mark.parametrize("scale", [100, 125, 150])
def test_a_failed_tasks_buttons_are_inside_the_panel_at_1280(fresh, scale):
    drv = fresh[0]
    drv.execute_async_script("const done = arguments[1]; window.__mace.open(arguments[0]).then(() => done(1), () => done(0))",
                             "structures/MgO.cif")
    failed_task(drv, f"Failing task {scale}")
    drv.execute_script("window.__mace.run('view.tasks')")
    drv.execute_script("window.__mace.settings.set('uiScale', arguments[0])", scale)
    H.wait(drv, "return getComputedStyle(document.documentElement).getPropertyValue('--ui-scale').trim() === String(arguments[0] / 100)",
           10, scale)
    H.wait(drv, VISIBLE, 10, ".bottom-pane.tasks .task-row.s-failed")
    out = drv.execute_script("""const body = document.querySelector('#bottom-body').getBoundingClientRect();
      return [...document.querySelectorAll('.bottom-pane.tasks .task-row.s-failed')].flatMap((r) => [...r.querySelectorAll('button')])
        .filter((b) => { const x = b.getBoundingClientRect(); return x.left < body.left - 0.5 || x.right > body.right + 0.5; })
        .map((b) => b.textContent.trim() || b.getAttribute('aria-label'));""")
    assert out == [], out


def test_the_task_list_role_is_one_axe_allows(fresh):
    drv = fresh[0]
    # a document open: the Tasks tab shows whatever row 1 does
    drv.execute_async_script("const done = arguments[1]; window.__mace.open(arguments[0]).then(() => done(1), () => done(0))",
                             "structures/MgO.cif")
    failed_task(drv, "Failing task for axe")
    drv.execute_script("window.__mace.run('view.tasks')")
    H.wait(drv, VISIBLE, 5, ".bottom-pane.tasks .task-list")
    axe_mod = pytest.importorskip("axe_selenium_python")
    axe = axe_mod.Axe(drv)
    axe.inject()
    drv.set_script_timeout(120)
    res = drv.execute_async_script("const done = arguments[arguments.length - 1];"
                                   "axe.run({include: [['.bottom-pane.tasks']]}, {runOnly: {type: 'rule', values: ['aria-allowed-role']}})"
                                   ".then((r) => done(r), (e) => done({error: String(e)}))")
    assert "error" not in res, res
    assert [n["target"] for v in res["violations"] for n in v["nodes"]] == []
    # still a list of its rows, read the same: the element is a <ul> of <li>
    assert drv.execute_script("const l = document.querySelector('.bottom-pane.tasks .task-list');"
                              " return l.tagName + ':' + [...l.children].every((c) => c.tagName === 'LI')") == "UL:true"


def test_a_status_bar_button_redrawn_while_pressed_takes_the_click(fresh):
    drv = fresh[0]
    hidden = lambda: drv.execute_script("return document.getElementById('shell').classList.contains('no-explorer')")  # noqa: E731
    assert not hidden()
    x, y = drv.execute_script("const r = document.getElementById('st-panel-explorer').getBoundingClientRect();"
                              " return [r.left + r.width / 2, r.top + r.height / 2]")
    ab = ActionBuilder(drv)
    ab.pointer_action.move_to_location(int(x), int(y)).pointer_down()
    ab.perform()
    try:
        drv.execute_script("window.__mace.shellApi().statusChanged()")     # a redraw with nothing changed
    finally:
        ab = ActionBuilder(drv)
        ab.pointer_action.pointer_up()
        ab.perform()
    H.wait(drv, "return document.getElementById('shell').classList.contains('no-explorer')", 5)
    drv.execute_script("window.__mace.run('view.explorer')")


def test_no_color_literal_in_the_lines_this_package_added():
    css = (REPO / "mace/gui/static/css/panels.css").read_text(encoding="utf-8")
    js = (REPO / "mace/gui/static/js/shell.js").read_text(encoding="utf-8")
    blocks = [css[css.find("/* a panel too narrow for one line"):] if "/* a panel too narrow for one line" in css else "",
              js[js.index("function showBottom("):js.index("/* The Coordination tab")],
              js[js.index("function renderStatus() {"):js.index('$("#statusbar").innerHTML')]]
    lit = re.compile(r"#[0-9a-fA-F]{3,8}\b|\brgba?\(|\bhsla?\(")
    assert [m.group(0) for b in blocks for m in lit.finditer(b)] == []
