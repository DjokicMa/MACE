"""Settings › Install and set up in Firefox and Chromium: the nav's group after Advanced, the Builder tools and Python
packages pages, and the Python packages installer.

- The nav lists the five pages last, after Advanced, under the heading "Install and set up" (the group's accessible
  name); each entry is a stop of the keyboard, the heading is not. A page is found by its words in the search.
- Builder tools and Python packages draw every row of GET install/status (mace setup list's), each with its status
  word and its reason as text, never only a tooltip; opening a page asks nothing but install/status; a key's value is
  never in the page.
- Install Missing… shows the plan before Start (Start stays disabled until a plan without problems is shown); the
  fake pip's run streams its log, the row is "found" afterwards with no reload; Cancel removes what the run added and
  says so in the Python page's words. Set Up PORMAKE… reaches the setup's plan dialog with {plan: true} only; EPINET's
  Acknowledge and Download… sends the academic acknowledgment only after the click on its statement.

Through the real ``mace gui`` child process. Nothing is installed or downloaded: the server's pip is the fake of
tests/test_uxr2_SETUP_pyextras.py (MACE_TEST_HOOKS=1, MACE_TEST_SETUP_PIP) and the Builder's setups are driven to their
plan, or to the stand-in hooks of tests/gui/bld_fake_kinds.py (EPINET records the acknowledgment in the test's folder).
"""
import json
import os
import sys
import threading
import time
from pathlib import Path

import pytest

import guiharness as H
import p4util as U
import test_uxr2_q_guard_e2e as G

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")

GUI_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(GUI_DIR.parent))
from test_uxr2_SETUP_pyextras import Fake  # noqa: E402

SENTINEL = "mp-key-sentinel-7f3a9c"
PAUSE = threading.Event()
WORDS = {"found": "found", "missing": "not found", "installing": "installing", "failed": "failed",
         "not_here": "not installable here", "needs_ack": "needs your acknowledgment"}
NAV = ["appearance", "viewport", "units", "plots", "editor", "keyboard", "files", "mace", "server", "cluster", "folder",
       "advanced", "mlip", "builder", "python", "programs", "access"]
#: the page's API requests from here on: method, path (no query) and body
NET = """if (!window.__insNet) { const log = window.__insNet = [], f0 = window.fetch;
  window.fetch = (u, o) => { const s = String(u); if (/(^|\\/)api\\//.test(s)) log.push([(o && o.method) || (o && o.body ? 'POST' : 'GET'),
    s.replace(/^(.*\\/)?api\\//, '').replace(/\\?.*$/, ''), (o && typeof o.body === 'string') ? o.body : '']); return f0(u, o); }; }
  window.__insNet.length = 0;"""
#: each drawn row: id, its status cell's text, the status word, the words outside any title, and its action's names
ROWS = """return [...document.querySelectorAll('#settings .ins-pane tr[data-row-id]')].map((tr) => ({id: tr.dataset.rowId,
  state: tr.dataset.state, word: tr.querySelector('.ins-st').textContent, status: tr.children[2].textContent.replace(/\\s+/g, ' ').trim(),
  names: [...tr.querySelectorAll('.ins-act button')].map((b) => b.getAttribute('aria-label') || b.textContent),
  titled: [...tr.querySelectorAll('[title]')].length}))"""
#: one child of an install at most (MACE_SETUP_TIMEOUT for this module's server: mace/setup/pyextras.py timeout_s)
STEP_S = 120
#: Start to the end of its task on the server, at most: the run route's plan and the task's own plan (pip's dry run,
#: STEP_S, and `quota -w`, 20 s: mace/preopt/mlip_install.py quota_check, each), pip list twice and pip install (STEP_S
#: each), the import of the package (300 s: pyextras._imports) and 60 s for the server's own work between them
SERVER_S = 5 * STEP_S + 2 * 20 + 300 + 60
#: Start to the run route's answer in the page (its task, or its refusal): the route's own plan (STEP_S and 20 s) and
#: 60 s for the rest
ROUTE_S = STEP_S + 20 + 60
#: the task's end to its result in the page: one event from the server and one GET tasks/<id>/result
PAGE_S = 60
#: when the page shows a result (Date.now(), s): set by the dialog's own change, so the harness's polling is not in it
SHOWN = """window.__insShown = null; const r = document.getElementById('ins-result'), d = document.getElementById('install-python-dlg');
  new MutationObserver(() => { if (!window.__insShown && !r.hidden && !d.dataset.task) window.__insShown = Date.now() / 1000; })
    .observe(d, {subtree: true, childList: true, attributes: true, characterData: true});"""


@pytest.fixture(scope="module", params=G.BROWSERS)
def app(request, tmp_path_factory):
    tmp = tmp_path_factory.mktemp(f"setup_pages_{request.param}")
    fake = Fake(tmp)
    keep = ("MACE_TEST_HOOKS", "MACE_TEST_SETUP_PIP", "FAKE_SITE", "FAKE_ONLY", "FAKE_PURELIB", "FAKE_CONDA",
            "PYTHONNOUSERSITE", "HOME", "XDG_DATA_HOME")
    extra = {k: fake.env[k] for k in keep}
    root, xdg = H.examples_copy(tmp), tmp / "xdg"
    proc, base, _ = H.start_server(root, xdg, MACE_GUI_TEST_HOOKS="1", MACE_GUI_NO_WARMUP="1", MACE_GUI_MAX_WORKERS="2",
                                   MACE_GUI_TEST_BUILDER_KINDS="bld_fake_kinds", MP_API_KEY=SENTINEL,
                                   MACE_SETUP_TIMEOUT=str(STEP_S),
                                   PYTHONPATH=os.pathsep.join([fake.env["PYTHONPATH"], str(GUI_DIR)]), **extra)
    try:
        drv = H.browser(request.param, width=1280, height=800)
        drv.set_script_timeout(120)
        H.load(drv, base)
    except BaseException:
        proc.terminate()
        proc.wait(timeout=15)
        raise
    try:
        yield {"drv": drv, "base": base, "fake": fake, "data": Path(extra["XDG_DATA_HOME"]), "browser": request.param}
    finally:
        try:
            drv.quit()
        finally:
            proc.terminate()
            proc.wait(timeout=20)


def status(app, page):
    st, _, r = U.req(app["base"], f"api/install/status?page={page}")
    assert st == 200, r
    return r["rows"]


def show(drv, page):
    """Settings at `page`, its rows drawn; the page's requests logged from before it opened."""
    G.open_settings(drv, "appearance")
    drv.execute_script(NET)
    G.section(drv, page)
    H.wait(drv, f"return !!document.querySelector('#settings .ins-pane[data-page=\"{page}\"] tr[data-row-id]')", 120)


def ended(app, kind, bound):
    """The server's last task of ``kind`` once it has ended (GET api/tasks), within ``bound`` s: read once with the
    server's event stream already open, then again at the stream's event that ends a task of ``kind``."""
    over = ("done", "failed", "canceled", "lost")

    def last():
        st, _, r = U.req(app["base"], "api/tasks")
        assert st == 200, r
        return ([t for t in r["tasks"] if t["kind"] == kind] or [None])[-1]

    sse = H.sse_events(app["base"])
    try:
        sse.wait(lambda e: e[0] == "hello", 30)       # open before the first read: an end after it is an event
        got = last()
        if not (got and got["state"] in over):
            try:
                sse.wait(lambda e: e[0] == "task" and isinstance(e[1], dict) and e[1].get("kind") == kind
                         and e[1].get("state") in over, bound)
            except AssertionError:
                raise AssertionError(f"no {kind} task ended on the server within {bound} s: {last()}") from None
            got = last()
        return got
    finally:
        sse.close()


def net(drv, prefix=("install/", "builder/", "tasks")):
    return [r for r in drv.execute_script("return window.__insNet.slice()") if r[1].startswith(prefix)]


def close(drv):
    drv.execute_script("document.querySelectorAll('dialog[open]').forEach((d) => d.close())")


def test_the_nav_holds_the_group_last_after_advanced(app):
    drv = app["drv"]
    G.open_settings(drv)
    got = drv.execute_script("""const nav = document.querySelector('#settings .set-nav'), g = nav.querySelector('[role=group]');
      return {order: [...nav.querySelectorAll('.set-nav-item')].map((b) => b.dataset.sec),
        group: g ? [...g.querySelectorAll('.set-nav-item')].map((b) => [b.dataset.sec, b.textContent.trim()]) : null,
        name: g ? document.getElementById(g.getAttribute('aria-labelledby')).textContent : null,
        last: nav.lastElementChild === g, stops: [...nav.querySelectorAll('.set-nav-item')].every((b) => b.tabIndex === 0 && !b.disabled),
        heading: g ? g.querySelector('h3').tabIndex : null}""")
    assert got["order"] == NAV, got
    assert got["group"] == [["mlip", "ML potentials"], ["builder", "Builder tools"], ["python", "Python packages"],
                            ["programs", "Programs and codes"], ["access", "Data access and licenses"]], got
    assert got["name"] == "Install and set up" and got["last"] and got["stops"] and got["heading"] == -1, got
    # the keyboard reaches each entry of the group (Tab from the entry before it)
    drv.execute_script("document.querySelector(\"#settings .set-nav-item[data-sec='advanced']\").focus()")
    from selenium.webdriver.common.keys import Keys
    seen = []
    for _ in range(5):
        drv.switch_to.active_element.send_keys(Keys.TAB)
        seen.append(drv.execute_script("return document.activeElement.dataset.sec || document.activeElement.tagName"))
    assert seen == ["mlip", "builder", "python", "programs", "access"], seen
    # the search finds a page by its words
    drv.execute_script("const s = document.getElementById('set-search'); s.value = 'pormake'; s.dispatchEvent(new Event('input'))")
    dim = drv.execute_script("return [...document.querySelectorAll('#settings .set-nav-item')].filter((b) => !b.classList.contains('dim')).map((b) => b.dataset.sec)")
    assert dim == ["builder"], dim
    close(drv)
    U.no_errors(drv)


@pytest.mark.parametrize("page", ["builder", "python"])
def test_every_row_with_its_word_and_reason_in_text(app, page):
    drv = app["drv"]
    show(drv, page)
    assert net(drv) == [["GET", "install/status", ""]], net(drv)        # nothing but the rows before a click
    want = status(app, page)
    got = drv.execute_script(ROWS)
    assert [r["id"] for r in got] == [r["id"] for r in sorted(want, key=lambda r: [g for g in GROUP_ORDER[page]].index(r["group"]))], got
    by = {r["id"]: r for r in want}
    for r in got:
        w = by[r["id"]]
        assert r["state"] == w["state"] and r["word"] == WORDS[w["state"]], (r, w)
        if w["state"] != "found":
            assert w["reason"] and w["reason"] in r["status"], (r, w)       # the reason is text in the row
        assert r["titled"] == 0, r                                          # never only a tooltip
        if w["action"]["kind"] == "install":
            assert r["names"] == [f"Install {w['label']}…"], r
    html = drv.execute_script("return document.getElementById('settings').outerHTML")
    assert SENTINEL not in html
    close(drv)
    U.no_errors(drv)


GROUP_ORDER = {"builder": ["packages", "environments", "downloads", "programs", "access"],
               "python": ["phonons", "export", "isosurfaces", "mcp", "builder"]}


def _plan_dialog(drv):
    H.wait(drv, "return !!document.querySelector('#install-python-dlg[open]')", 20)


def test_install_missing_shows_the_plan_then_runs_and_the_row_is_found(app):
    drv, fake = app["drv"], app["fake"]
    show(drv, "python")
    assert drv.execute_script("return document.querySelector('#settings tr[data-row-id=\"bsym\"]').dataset.state") == "missing"
    # a plan with a problem: Start stays disabled
    fake.conf = fake.load()
    fake.conf.update(no_index=True)
    fake.save()
    drv.execute_script("document.querySelector('#settings tr[data-row-id=\"bsym\"] [data-install]').click()")
    _plan_dialog(drv)
    assert drv.execute_script("return document.getElementById('ins-start').disabled")      # before the plan answers
    H.wait(drv, "return document.getElementById('ins-plan').classList.contains('bad')", 120)
    assert "No package index answers from this machine" in drv.execute_script("return document.getElementById('ins-plan').textContent")
    assert drv.execute_script("return document.getElementById('ins-start').disabled")
    close(drv)
    fake.conf = fake.load()
    fake.conf.pop("no_index")
    fake.save()
    # Install Missing…: the missing rows ticked, the plan, then Start
    drv.execute_script(NET)
    drv.execute_script("document.querySelector('#settings [data-ins=\"missing\"]').click()")
    _plan_dialog(drv)
    assert [r for r in net(drv) if r[1] != "install/python/plan"] == [], net(drv)
    ticked = drv.execute_script("return [...document.querySelectorAll('#install-python-dlg [data-item]:checked')].map((x) => x.dataset.item)")
    want = [r["id"] for r in status(app, "python") if r["action"]["kind"] == "install" and r["state"] in ("missing", "failed")]
    assert ticked == want and "bsym" in ticked, (ticked, want)
    for item in ticked:                                    # only bsym: the fake index has it
        if item != "bsym":
            drv.execute_script("const x = document.querySelector(`#install-python-dlg [data-item='${arguments[0]}']`); x.checked = false;"
                               "x.dispatchEvent(new Event('change', {bubbles: true}))", item)
    H.wait(drv, "const p = document.getElementById('ins-plan'); return p.querySelector('.ins-runs') && !p.classList.contains('bad') && !document.getElementById('ins-start').disabled", 120)
    plan = drv.execute_script("return document.getElementById('ins-plan').textContent")
    assert "MACE runs: " in plan and "bsym<3" in plan and "files once installed." in plan, plan
    drv.execute_script(SHOWN)
    t0 = time.time()
    drv.execute_script("document.getElementById('ins-start').click()")
    # the run route's answer: its task, or a refusal in the dialog (then nothing runs on the server)
    try:
        H.wait(drv, "return !!document.getElementById('install-python-dlg').dataset.task || !document.getElementById('ins-result').hidden", ROUTE_S)
    except AssertionError as exc:
        raise AssertionError(f"{exc}; the page asked: {net(drv)}") from None
    said = drv.execute_script("const r = document.getElementById('ins-result'); return [document.getElementById('install-python-dlg').dataset.task || null, r.hidden ? null : r.textContent]")
    assert said[0] or said[1].startswith("Installed: "), f"the run was refused: {said[1]}; the page asked: {net(drv)}"
    # the server first, within its own limits; then the page, from the task's end
    task = ended(app, "install-python", SERVER_S)
    assert task["state"] == "done", task
    try:
        H.wait(drv, "const r = document.getElementById('ins-result'); return !r.hidden && !document.getElementById('install-python-dlg').dataset.task", PAGE_S)
    finally:
        shown, seen = drv.execute_script("return window.__insShown"), time.time()
        times = (f"Start to the task's start {task['started'] - t0:.1f} s, the task {task['ended'] - task['started']:.1f} s, "
                 f"its end to the page's result {(shown or seen) - task['ended']:.1f} s"
                 f"{'' if shown else ' (not shown)'}, the harness {seen - (shown or seen):.1f} s")
        print("install times:", times)
    assert drv.execute_script("return document.getElementById('ins-result').textContent").startswith("Installed: "), \
        drv.execute_script("return document.getElementById('ins-result').textContent")
    log = drv.execute_script("return document.getElementById('ins-log').textContent")
    assert "== Installing bsym" in log, log
    assert drv.execute_script("return document.getElementById('ins-log').getAttribute('role')") == "log"
    H.wait(drv, "const tr = document.querySelector('#settings tr[data-row-id=\"bsym\"]'); return !!tr && tr.dataset.state === 'found'", 60)
    close(drv)
    U.no_errors(drv)


def test_the_installer_opened_again_follows_only_its_own_plan(app):
    """The installer's dialog element is the same at every opening: a change in the second opening sends one plan
    request, not one more per earlier opening, so Start never follows an earlier opening's plan (a Start click that
    plan had enabled did nothing)."""
    drv = app["drv"]
    show(drv, "python")
    for opener in ("#settings tr[data-row-id] [data-install]", "#settings [data-ins=\"missing\"]"):
        drv.execute_script(NET)
        drv.execute_script("document.querySelector(arguments[0]).click()", opener)
        _plan_dialog(drv)
        H.wait(drv, "return !document.getElementById('ins-plan').textContent.startsWith('Checking')", 120)
        if "missing" not in opener:
            close(drv)
    assert [r[1] for r in net(drv)].count("install/python/plan") == 1, net(drv)
    ticked = drv.execute_script("return [...document.querySelectorAll('#install-python-dlg [data-item]:checked')].map((x) => x.dataset.item)")
    assert len(ticked) >= 2, ticked                      # one stays ticked: the change asks for a plan
    drv.execute_script(NET)
    drv.execute_script("const x = document.querySelector(`#install-python-dlg [data-item='${arguments[0]}']`); x.checked = false;"
                       "x.dispatchEvent(new Event('change', {bubbles: true}))", ticked[0])
    H.wait(drv, "return !document.getElementById('ins-plan').textContent.startsWith('Checking')", 120)
    assert [r[1] for r in net(drv)].count("install/python/plan") == 1, net(drv)
    close(drv)
    U.no_errors(drv)


def test_cancel_says_what_was_removed_in_the_python_pages_words(app):
    drv, fake = app["drv"], app["fake"]
    fake.conf = fake.load()
    fake.conf["installed"].pop("bsym", None)
    fake.conf.update(sleep=30)
    fake.save()
    for p in (Path(fake.conf["site"]) / "bsym", Path(fake.conf["site"]) / "depdist"):
        if p.is_dir():
            import shutil
            shutil.rmtree(p)
    try:
        show(drv, "python")
        drv.execute_script("document.querySelector('#settings [data-ins=\"recheck\"]').click()")
        H.wait(drv, "const tr = document.querySelector('#settings tr[data-row-id=\"bsym\"]'); return !!tr && tr.dataset.state === 'missing'", 60)
        drv.execute_script("document.querySelector('#settings tr[data-row-id=\"bsym\"] [data-install]').click()")
        _plan_dialog(drv)
        H.wait(drv, "return !document.getElementById('ins-start').disabled", 120)
        drv.execute_script("document.getElementById('ins-start').click()")
        H.wait(drv, "return !!document.getElementById('install-python-dlg').dataset.task", 60)
        # the fake pip has installed what it installs (it then waits): Cancel stops it and removes them; its call in
        # the log comes before that, so it is not the sign
        def installed():
            try:
                return fake.load()["installed"]
            except ValueError:              # read while the fake writes it
                return {}
        end = time.time() + 60
        while time.time() < end and "bsym" not in installed():
            PAUSE.wait(0.2)
        assert drv.execute_script("return document.getElementById('ins-cancel').textContent") == "Cancel", \
            drv.execute_script("return [document.getElementById('ins-result').textContent, document.getElementById('ins-log').textContent]")
        drv.execute_script("document.getElementById('ins-cancel').click()")
        H.wait(drv, "const r = document.getElementById('ins-result'); return !r.hidden && !document.getElementById('install-python-dlg').dataset.task", 120)
        said = drv.execute_script("return document.getElementById('ins-result').textContent")
        assert said.startswith("Canceled. MACE removed what this run had added: ") and "bsym" in said, said
        assert "A folder this run created was removed" not in said
    finally:
        fake.conf = fake.load()
        fake.conf.pop("sleep", None)
        fake.save()
    close(drv)
    U.no_errors(drv)


def test_a_running_install_shows_its_last_line_while_the_step_is_silent(app):
    """pip says its lines in a burst and then works without a word: the dialog shows the burst's last line while the
    step runs, not an older one or none (a progress event held back by the 0.25 s limit is sent when it ends)."""
    drv, fake = app["drv"], app["fake"]
    hold = Path(fake.tmp) / "hold-silent"
    hold.write_text("")
    fake.conf = fake.load()
    fake.conf["installed"].pop("bsym", None)
    fake.conf.update(hold=str(hold), say=["Collecting bsym<3", "  Using cached bsym-2.2.0-py3-none-any.whl",
                                          "Installing collected packages: depdist, bsym"])
    fake.save()
    for p in (Path(fake.conf["site"]) / "bsym", Path(fake.conf["site"]) / "depdist"):
        if p.is_dir():
            import shutil
            shutil.rmtree(p)
    try:
        show(drv, "python")
        drv.execute_script("document.querySelector('#settings [data-ins=\"recheck\"]').click()")
        H.wait(drv, "const tr = document.querySelector('#settings tr[data-row-id=\"bsym\"]'); return !!tr && tr.dataset.state === 'missing'", 60)
        drv.execute_script("document.querySelector('#settings tr[data-row-id=\"bsym\"] [data-install]').click()")
        _plan_dialog(drv)
        H.wait(drv, "return !document.getElementById('ins-start').disabled", 120)
        drv.execute_script("document.getElementById('ins-start').click()")
        # the server's task has said the burst's last line and the fake is silent (held)
        end, task = time.time() + SERVER_S, None
        while time.time() < end:
            st, _, r = U.req(app["base"], "api/tasks")
            task = ([t for t in r.get("tasks", []) if t["kind"] == "install-python"] or [None])[-1]
            if task and task["state"] == "running" and "Installing collected packages" in (task["log"] or ""):
                break
            PAUSE.wait(0.2)
        else:
            raise AssertionError(f"the install did not reach its silent step: {task}")
        # within one window and its delivery, with no other line from the server
        H.wait(drv, "const d = document.getElementById('install-python-dlg'); return !!d.dataset.task && "
                    "document.getElementById('ins-log').textContent.includes('Installing collected packages')", PAGE_S)
        drv.execute_script("document.getElementById('ins-cancel').click()")
        H.wait(drv, "const r = document.getElementById('ins-result'); return !r.hidden && !document.getElementById('install-python-dlg').dataset.task", 120)
    finally:
        hold.unlink(missing_ok=True)
        fake.conf = fake.load()
        fake.conf.pop("hold", None)
        fake.conf.pop("say", None)
        fake.save()
    close(drv)
    U.no_errors(drv)


def test_set_up_pormake_reaches_its_plan_and_sends_plan_only(app):
    drv = app["drv"]
    rows = {r["id"]: r for r in status(app, "builder")}
    if rows.get("pormake", {}).get("action", {}).get("kind") != "setup":
        pytest.skip("PORMAKE's environment exists here")
    show(drv, "builder")
    drv.execute_script(NET)
    drv.execute_script("document.querySelector('#settings tr[data-row-id=\"pormake\"] [data-b=\"setup\"]').click()")
    H.wait(drv, "const d = document.getElementById('builder-needs-plan'); return !!d && d.open", 60)
    assert net(drv) == [["POST", "builder/setup/pormake", json.dumps({"plan": True}, separators=(",", ":"))]], net(drv)
    drv.execute_script("document.querySelector('#builder-needs-plan [data-r=\"no\"]').click()")
    H.wait(drv, "return !document.getElementById('builder-needs-plan').open", 10)
    assert net(drv) == [["POST", "builder/setup/pormake", json.dumps({"plan": True}, separators=(",", ":"))]], net(drv)
    assert not [p for p in app["data"].rglob("*") if "pormake" in p.name], "an environment folder was made"
    close(drv)
    U.no_errors(drv)


def test_epinet_sends_the_academic_acknowledgment_only_after_its_click(app):
    drv = app["drv"]
    rows = {r["id"]: r for r in status(app, "builder")}
    if rows.get("epinet", {}).get("action", {}).get("kind") != "acksetup":
        pytest.skip("EPINET is acknowledged here")
    show(drv, "builder")
    drv.execute_script(NET)
    drv.execute_script("document.querySelector('#settings tr[data-row-id=\"epinet\"] [data-b=\"acksetup\"]').click()")
    H.wait(drv, "const d = document.getElementById('builder-needs-plan'); return !!d && d.open", 60)
    assert [json.loads(b) for m, p, b in net(drv)] == [{"plan": True}], net(drv)
    drv.execute_script("document.querySelector('#builder-needs-plan [data-r=\"no\"]').click()")
    H.wait(drv, "return !document.getElementById('builder-needs-plan').open", 10)
    assert [json.loads(b) for m, p, b in net(drv)] == [{"plan": True}], net(drv)
    drv.execute_script("document.querySelector('#settings tr[data-row-id=\"epinet\"] [data-b=\"acksetup\"]').click()")
    H.wait(drv, "const d = document.getElementById('builder-needs-plan'); return !!d && d.open", 60)
    drv.execute_script("document.querySelector('#builder-needs-plan [data-r=\"yes\"]').click()")
    H.wait(drv, "return [...window.__insNet].some((r) => r[1] === 'builder/setup/epinet' && r[2].includes('accept_academic'))", 30)
    sent = [json.loads(b) for m, p, b in net(drv) if p == "builder/setup/epinet"]
    assert sent[:2] == [{"plan": True}, {"plan": True}] and sent[2] == {"accept": True, "accept_academic": True}, sent
    close(drv)
    U.no_errors(drv)


def test_no_page_module_loads_before_its_page(app):
    drv = app["drv"]
    drv.refresh()
    H.wait(drv, "return document.documentElement.dataset.appReady === '1'", 60)
    G.open_settings(drv)
    names = drv.execute_script("return performance.getEntriesByType('resource').map((r) => r.name.split('/').pop())")
    assert not [n for n in names if n.startswith("install_") or n == "task_log.js" or n == "install.css"], names
    close(drv)
