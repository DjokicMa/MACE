"""FIX-P456e (e2): the MLIP pre-screen's GUI route and panel, through the real `mace gui` child process.

- F456-51: a pre-screen with Save survivors No saves nothing, so it does not wait for, check or take the database's
  writer: while another GUI task holds it, the run answers (no 409) with the not-saved note; with Save survivors Yes
  the same request is still refused 409 with ``WriterBusy``'s text (the guard).
- F456-52 (= F456-24): the Screen panel says what the run saved, the line ``mace build run`` prints
  (``mace.builder.cli.finish_line``, the answer's ``on_finish_line``), in Firefox and Chromium.

The stub models of ``tests/test_bld_screen.py`` stand in for an ML environment, as in
``tests/gui/test_fix_p3e_screen_e2e.py``: this module is the server's test kinds module
(``MACE_GUI_TEST_BUILDER_KINDS``, honored with ``MACE_GUI_TEST_HOOKS=1``); it installs the stubs in the server and
each pool worker (``STUBS_ENV``) and adds the hidden kind ``test.fakefinish`` of ``bld_fake_kinds``, whose
``on_finish`` holds the database's writer for ``fakefinish.hold_s`` seconds (the busy writer).

Sources of the expected values (V2): the not-saved note is ``mace.builder.screen.NOT_SAVED`` with the run's own
index path; the saved count is the stub job's candidate set (``test_bld_screen._sets``); the busy text is
``mace.gui.dbwriters.WriterBusy`` with the holder's name ("Builder " + the fake kind's title, BK58); the panel's
line is computed here with ``mace.builder.cli.finish_line`` from the route's own answer.
"""
import os
import shutil
import sys
import threading
from pathlib import Path

GUI_DIR = Path(__file__).resolve().parent
TESTS = GUI_DIR.parent
STUBS_ENV = "MACE_FIX_P456E_STUBS"
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))
if str(GUI_DIR) not in sys.path:
    sys.path.insert(0, str(GUI_DIR))
if os.environ.get(STUBS_ENV) == "1":
    import test_bld_screen as _T
    _T._install_stubs(setattr)

import bld_fake_kinds as FK  # noqa: E402

KINDS = tuple(k for k in FK.KINDS if k.id == "test.fakefinish")     # the busy writer

import pytest  # noqa: E402

import guiharness as H  # noqa: E402
import p4util as U  # noqa: E402

pytestmark = pytest.mark.gui
pytest.importorskip("ase")
MODULE = Path(__file__).stem
OWNER = "Builder " + FK.FINISH_TITLE
DLG = "document.getElementById('builder-screen.mlip')"


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    import test_bld_screen as T
    tmp = tmp_path_factory.mktemp("fixp456e_scr")
    root = H.examples_copy(tmp)
    assert (root / "materials.db").is_file()
    T._job(root, 3)                                   # root/job3: the stub job
    extra = dict(MACE_GUI_TEST_HOOKS="1", MACE_GUI_NO_WARMUP="1", MACE_GUI_MAX_WORKERS="2",
                 MACE_GUI_TEST_BUILDER_KINDS=MODULE, PYTHONPATH=os.pathsep.join([str(GUI_DIR), str(TESTS)]),
                 **{STUBS_ENV: "1"}, MACE_GUI_GPU="none", MACE_MLIP_DIR=str(tmp / "mlip"),
                 XDG_DATA_HOME=str(tmp / "xdgdata"))
    proc, base, _ = H.start_server(root, tmp / "xdg", **extra)
    yield {"base": base, "root": root, "tmp": tmp}
    proc.terminate()
    proc.wait(timeout=15)


def _done(base, st, r, timeout=300):
    if st != 202:
        return {"_status": st, **(r if isinstance(r, dict) else {"_body": r})}
    tid = r["task"]["id"]

    def look():
        st2, _, r2 = U.req(base, f"api/tasks/{tid}/result")
        if st2 == 409 and ((r2 or {}).get("task") or {}).get("state") in ("queued", "running"):
            return None
        return {"_status": st2, **(r2 if isinstance(r2, dict) else {"_body": r2})}
    out = H._poll(look, timeout)
    assert out, tid
    return out


def _screen(base, **params):
    st, _, r = U.post(base, "api/builder/run/screen.mlip", {"params": {"screen.job": "job3/job.json",
                                                                       "screen.step": "SP", **params}})
    return _done(base, st, r)


def _held(base, fn):
    """Run ``fn()`` while ``test.fakefinish``'s on_finish holds materials.db's writer."""
    answer = {}

    def hold():
        answer["r"] = U.post(base, "api/builder/run/test.fakefinish", {"params": {"fakefinish.hold_s": 8},
                                                                       "db": "materials.db"})
    t = threading.Thread(target=hold)
    t.start()
    try:
        assert H._poll(lambda: U.req(base, "api/db/stamp?path=materials.db")[2].get("building") == OWNER, 30)
        return fn()
    finally:
        t.join(60)
        assert answer["r"][0] == 200, answer["r"]


def test_save_survivors_no_runs_while_another_task_writes_the_database(served):
    from mace.builder import screen as S
    out = _held(served["base"], lambda: _screen(served["base"], **{"screen.save": False}))
    assert out["_status"] == 200, out
    fin = out["on_finish"]
    want = S.NOT_SAVED.format(index=Path(out["report"]["run"]) / S.INDEX_FILE)
    assert (fin["db"], fin["saved"], fin["note"], out["on_finish_line"]) == (None, [], want, want), out


def test_save_survivors_yes_is_still_refused_while_the_database_is_busy(served):
    from mace.gui import dbwriters
    out = _held(served["base"], lambda: _screen(served["base"]))
    assert out["_status"] == 409, out
    assert out["error"] == str(dbwriters.WriterBusy(OWNER)), out


def _chromium_or_skip():
    driver = os.environ.get("MACE_GUI_CHROMEDRIVER") or shutil.which("chromedriver")
    binary = os.environ.get("MACE_GUI_CHROME") or next((shutil.which(n) for n in H.CHROME_NAMES if shutil.which(n)),
                                                      None)
    if not (driver and binary):
        pytest.skip("[needs Chromium] no chromedriver or no Chromium-family browser found "
                    "(set MACE_GUI_CHROMEDRIVER and MACE_GUI_CHROME)")
    return H.chromium()


@pytest.fixture(scope="module", params=["firefox", "chromium"])
def browser(request, served):
    pytest.importorskip("selenium.webdriver")
    drv = H.firefox() if request.param == "firefox" else _chromium_or_skip()
    try:
        H.load(drv, served["base"])
        drv.browser_name_for_shots = request.param
        yield drv
    finally:
        drv.quit()


def _panel_run(drv, save):
    drv.execute_script("Object.keys(localStorage).filter((k) => k.startsWith('mace.gui.builder.'))"
                       ".forEach((k) => localStorage.removeItem(k))")
    H.wait(drv, "return window.__mace.commands.some((c) => c.id === 'build.screen.mlip')", 60)
    # the last run's panel goes first: a new one replaces it, and a wait could find the old one's fields
    drv.execute_script(f"const d = {DLG}; if (d) {{ if (d.open) d.close(); d.remove(); }}")
    drv.execute_script("window.__mace.run('build.screen.mlip')")
    H.wait(drv, f"const d = {DLG}; return d && d.open && !!d.querySelector('#sf-screen_save')", 30)
    put = f"""const d = {DLG}, set = (k, v) => {{ const i = d.querySelector(`.sf-field[data-key="${{k}}"] input`);
        if (i.type === 'checkbox') i.checked = v; else i.value = v;
        i.dispatchEvent(new Event('input', {{bubbles: true}})); i.dispatchEvent(new Event('change', {{bubbles: true}})); }};
        set('screen.job', 'job3/job.json'); set('screen.save', arguments[0]);
        return d.querySelector('.sf-field[data-key="screen.save"] input').checked;"""
    # under load a refreshed form may draw again before the values hold: set them until Run is enabled and the
    # switch shows the value asked for
    for _ in range(3):
        drv.execute_script(put, save)
        try:
            H.wait(drv, f"const d = {DLG}, b = d.querySelector('[data-act=run]'), i = d.querySelector('#sf-screen_save');"
                        " return b && !b.disabled && i.checked === arguments[0]", 20, save)
            break
        except AssertionError:
            continue
    try:
        H.wait(drv, f"const b = {DLG}.querySelector('[data-act=run]'); return b && !b.disabled", 120)
    except AssertionError:                                # say why Run stayed disabled (the panel's own text)
        why = drv.execute_script(f"const d = {DLG}, b = d && d.querySelector('[data-act=run]'); "
                                 "return [b ? b.title : 'no Run button', d ? d.dataset.panel || 'generic' : 'no dialog', "
                                 "d ? d.innerText : '', d ? (d.querySelector('.sf-field[data-key=\\x22screen.job\\x22]') || {}).outerHTML : '']")
        raise AssertionError(f"Run stayed disabled: {why[0]!r} ({why[1]}); job row: {str(why[3])[:800]!r}; "
                             f"panel: {why[2][:600]!r}") from None
    drv.execute_script(f"{DLG}.querySelector('[data-act=\"run\"]').click()")
    H.wait(drv, f"const d = {DLG}; return d.querySelector('[data-act=\"cancel\"]').hidden && "
                "d.querySelectorAll('.bsc-table tbody tr').length > 0 && !!d.querySelector('.bsc-note').textContent", 300)
    return drv.execute_script(f"return {DLG}.querySelector('.bsc-note').textContent")


def test_the_panel_says_what_the_run_saved(browser, served):
    import test_bld_screen as T
    from mace.builder import cli
    from mace.builder import screen as S
    drv = browser
    db = served["root"] / "materials.db"
    for theme, (w, h) in (("light", (1280, 800)), ("dark", (1920, 1080))):
        U.reset(drv, w, h)
        drv.execute_script("window.__mace.settings.set('theme', arguments[0])", theme)
        got = _panel_run(drv, True)
        n = len(T._sets()[3])              # every survivor is saved now or was by the earlier run of this module
        lines = {cli.finish_line({"db": str(db), "saved": [{}] * k, "already": [{}] * (n - k)}, db) for k in range(n + 1)}
        assert got in lines, (got, sorted(lines))
        U.shot(drv, f"fix_p456e_screen_saved_{w}x{h}_{theme}_{drv.browser_name_for_shots}")
        got = _panel_run(drv, False)
        assert got.startswith(S.NOT_SAVED.split("{")[0]) and got.endswith(S.INDEX_FILE), got
        U.shot(drv, f"fix_p456e_screen_not_saved_{w}x{h}_{theme}_{drv.browser_name_for_shots}")
        drv.execute_script(f"{DLG}.close()")
    U.no_errors(drv)
