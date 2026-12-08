"""A refusal that reaches the page through the run's task lands where the same refusal lands when the server
answers at once: the page's run requests are sent with ``"wait": 0`` (the route answers 202 and the job refuses
in its task). On the Screen panel, Rank on an index of two methods: the reason under "Screen index", the text of
the at-once case, no error line. A pool kind's Work folder refusal through its task goes under the folder's row, as
the at-once one does (the host builder_job.wrap gives a pool kind's dialog and preview). Through the real `mace gui`
child process in Firefox and Chromium.

Sources of the expected values (V2): the at-once texts are tests/gui/test_bld_screen_e2e.py's (``MIXED``, BK68)
and mace/gui/builder_routes.py's folder refusal ("out: <folder> is a file; choose a folder"); the fake MLIP runs
are tests/test_bld_funnel.py's."""
import os
import shutil

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

import test_bld_funnel as F  # noqa: E402  (tests/ is on sys.path)
import test_bld_screen_e2e as SC  # noqa: E402

# every builder/run/ request of the page asks the route not to wait: its refusal comes through the task
NO_WAIT = ("const f0 = window.__noWaitFetch0 = window.__noWaitFetch0 || window.fetch;"
           "window.fetch = (u, o) => { if (String(u).includes('builder/run/') && o && typeof o.body === 'string') {"
           " const b = JSON.parse(o.body); b.wait = 0; o = Object.assign({}, o, {body: JSON.stringify(b)}); }"
           " return f0(u, o); }")
WAIT_AGAIN = "if (window.__noWaitFetch0) { window.fetch = window.__noWaitFetch0; delete window.__noWaitFetch0; }"


def _chromium_or_skip():
    driver = os.environ.get("MACE_GUI_CHROMEDRIVER") or shutil.which("chromedriver")
    binary = os.environ.get("MACE_GUI_CHROME") or next((shutil.which(n) for n in H.CHROME_NAMES if shutil.which(n)), None)
    if not (driver and binary):
        pytest.skip("[needs Chromium] no chromedriver or no Chromium-family browser found "
                    "(set MACE_GUI_CHROMEDRIVER and MACE_GUI_CHROME)")
    return H.chromium()


def _driver(name, base):
    drv = H.firefox() if name == "firefox" else _chromium_or_skip()
    H.load(drv, base)
    return drv


@pytest.fixture(scope="module", params=["firefox", "chromium"])
def screen(request, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("taskrefscr")
    root, xdg = H.examples_copy(tmp), tmp / "xdg"
    two = F.make_job(root, 3, "two")
    mixed = F.fake_mlip(two, fingerprints={1: "another-model", 4: "another-model"})
    proc, base, _ = H.start_server(root, xdg, MACE_GUI_TEST_HOOKS="1", MACE_GUI_NO_WARMUP="1", MACE_GUI_MAX_WORKERS="2")
    drv = None
    try:
        drv = _driver(request.param, base)
        yield drv, mixed.relative_to(root).as_posix()
    finally:
        if drv is not None:
            drv.quit()
        proc.terminate()
        proc.wait(timeout=15)


def test_a_rank_refused_through_its_task_is_placed_under_its_field(screen):
    drv, mixed = screen
    drv.execute_script(SC.CLEAR)
    U.reset(drv)
    H.wait(drv, "return window.__mace.commands.some((c) => c.id === 'build.screen.rank')", 60)
    drv.execute_script(NO_WAIT)
    try:
        drv.execute_script("window.__mace.run('build.screen.rank')")
        SC.opened(drv, "screen.rank")
        SC.set_field(drv, "screen.rank", "rank.screen", mixed)
        SC.js(drv, "screen.rank", "d.querySelector('[data-act=run]').click()")
        H.wait(drv, f"const d = {SC.DLG}; const r = d && d.querySelector('.sf-field[data-key=\"rank.screen\"] .bld-field-refusal');"
               " return !!r && r.textContent.includes(arguments[1])", 90, "builder-screen.rank", SC.MIXED[1:])
    finally:
        drv.execute_script(WAIT_AGAIN)
    got = SC.js(drv, "screen.rank", "const e = d.querySelector('.bld-error');"
                "return {why: d.querySelector('.sf-field[data-key=\"rank.screen\"] .bld-field-refusal').textContent,"
                " error: e.hidden ? '' : e.textContent}")
    assert got == {"why": SC.MIXED[0].upper() + SC.MIXED[1:], "error": ""}, got
    U.shot(drv, f"task_refusal_rank_{drv.name}")


# a pool kind's host (builder_job.wrap) around a stub host whose task wait rejects as a refused task does: the Work
# folder's refusal (axis "out") under its row, the rest of the form's reasons kept, as an at-once 400 is placed
FOLDER = """const done = arguments[arguments.length - 1];
(async () => {
  const J = await import(document.querySelector('script[src*="/js/shell.js"]').src.replace('shell.js', 'lazy/builder_job.js'));
  const refused = () => { const e = new Error('out: jobs is a file; choose a folder'); e.status = 400; e.state = 'failed';
    e.data = {error: e.message, refusals: [{axis: 'out', reason: 'out: jobs is a file; choose a folder'}], task: {}}; return e; };
  const H = Object.assign(Object.create(window.__mace), {shell: () => ({awaitTask: () => Promise.reject(refused())})});
  const h = J.wrap(H, {id: 'stub.pool', pool: true}), said = [];
  h.work = {why: (t) => said.push(t), adv: {open: false}, value: () => 'jobs'};
  let e = null;
  try { await h.shell().awaitTask({id: 'x'}); } catch (x) { e = x; }
  done({said, open: h.work.adv.open, message: e && e.message, left: e && e.data && e.data.refusals});
})().catch((x) => done({error: String(x)}));"""


def test_a_folder_refused_through_its_task_goes_under_the_work_folder_row(screen):
    drv, _ = screen
    got = drv.execute_async_script(FOLDER)
    assert got == {"said": ["out: jobs is a file; choose a folder"], "open": True, "message": "", "left": []}, got
