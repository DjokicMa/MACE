"""U-204, U-451's half (G1-25): the Tasks tab lists what a user started, not the questions the page asks as one types.

Setup's defaults asked again at each edit of the form, and a find in a text file, add no row while they are quick
(the server marks them "listed": false; one that runs 2 s or fails is listed); a task that runs shows
its time counting up between its records. The real `mace gui` on a copy of examples/gui; MACE_GUI_BROWSER's
browser."""
import time

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    a = U.start_app(tmp_path_factory.mktemp("p3tasks"), MACE_GUI_MAX_WORKERS="2")
    try:
        yield a
    finally:
        U.stop_app(a)


def _rows(drv):
    return drv.execute_script("return [...document.querySelectorAll('.bottom-pane.tasks .task-row')].map((r) => ({"
                              "id: r.dataset.task, title: r.querySelector('.task-title').textContent,"
                              " time: r.querySelector('.task-time').textContent}))")


def _ask(drv, route, body):
    return drv.execute_async_script("const done = arguments[arguments.length - 1];"
                                    "window.__mace.apiTask(arguments[0], arguments[1]).then((r) => done({task: r && r.task}),"
                                    " (e) => done({err: e.message, task: e.task}))", route, body)


def test_setup_edits_and_a_find_leave_the_tasks_tab_empty(app):
    drv = app[0]
    U.reset(drv)
    drv.execute_script("window.__mace.run('view.tasks')")
    before = {r["id"] for r in _rows(drv)}
    asked = []
    for k in range(10):
        r = _ask(drv, "setup/defaults", {"source": {"path": "structures/MgO.cif"}, "calc_type": "SP" if k % 2 else "OPT",
                                         "doc": "p3-setup-form"})
        assert r.get("task"), r
        asked.append(r["task"])
    r = _ask(drv, "text/find", {"path": "outputs/Si_sp.out", "query": "TOTAL ENERGY", "doc": "p3-find"})
    assert r.get("task"), r
    asked.append(r["task"])
    drv.execute_async_script("const done = arguments[0]; requestAnimationFrame(() => requestAnimationFrame(() => done()))")
    new = [x for x in _rows(drv) if x["id"] not in before]
    slow = {t["id"] for t in asked if (t.get("elapsed") or 0) >= 2.0}
    assert len(slow) < len(asked), "every question took 2 s or more: nothing to check"
    assert {x["id"] for x in new} == slow, (new, [(t["title"], t["elapsed"]) for t in asked])
    if not slow and not before:
        assert drv.execute_script("return document.getElementById('tasks-note') !== null")


def test_a_running_tasks_time_counts_up(app):
    drv = app[0]
    U.reset(drv)
    drv.execute_script("window.__mace.run('view.tasks')")
    drv.execute_script("window.__p3r = null; window.__mace.apiTask('test/task', arguments[0])"
                       ".then((r) => { window.__p3r = r; }, (e) => { window.__p3r = e.message; });",
                       {"title": "Five second task", "seconds": 5, "steps": 1, "wait": 0})
    row = "[...document.querySelectorAll('.task-row.s-running')].find((r) => r.querySelector('.task-title').textContent === 'Five second task')"
    H.wait(drv, f"return !!{row}", 10)
    t0 = time.time()
    # still running, its time shows 2 s and more (the record that started it said 0.0 s)
    H.wait(drv, f"const r = {row}; return r && parseFloat(r.querySelector('.task-time').textContent) >= 2.0", 4)
    assert time.time() - t0 < 4.5
    H.wait(drv, "return window.__p3r !== null", 20)


def test_which_tasks_are_listed():
    from mace.gui import tasks
    t = tasks.Task("deck", "Calculation Setup", "", {})
    t.supersede_key = ("deck", "doc")
    t.started = time.time()
    assert t.query and not t.listed and t.record()["listed"] is False
    t.started = time.time() - 2.5
    assert t.listed
    t.started, t.state, t.failure = time.time(), "failed", {"message": "x", "hint": "Install it", "kind": "failed"}
    assert t.listed
    t.failure = {"message": "x", "hint": "", "kind": "failed"}
    assert t.listed                    # a failed query is listed with its error, with or without a hint (FIX6a row 5)
    plain = tasks.Task("deck", "Write decks", "", {})
    assert not plain.query and plain.listed
    assert set(tasks.QUERY_KINDS) == {"deck", "builder.preview", "find"}
