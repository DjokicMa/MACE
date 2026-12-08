"""Every way File > Open Folder stops says why in its dialog (or, after the reload, in the Explorer), in Firefox and
in Chromium, through the real ``mace_cli gui`` on a fake HOME: Open Folder turned off (a warning notice, no dialog);
outside the allowed folders, a hidden folder, not a folder (with the folder of the same name in another letter case),
a folder that cannot be read; running tasks (the server's sentence and a Tasks button, no notice); unsaved changes
kept (Cancel or Esc) and a Save All that did not save; a slow answer (the Open button is busy, a sentence after 3 s,
one request only); Open with no folder list; the first listing after the reload failing (the Explorer says why, with
Retry); a refused session after the reload (its page, not a blank one); a failure of the switch itself. Also: a path
handed to the dialog is checked by the server again; the home opens from the dialog and lists no dot names; Move to
Trash of a top-level folder of a served home asks first (counting, then the count), one-click elsewhere."""
import os
import shutil

import pytest

import guiharness as H
from test_open_folder_api import Srv, home  # noqa: F401  (the fake home fixture)

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
from selenium.webdriver.common.action_chains import ActionChains  # noqa: E402
from selenium.webdriver.common.keys import Keys  # noqa: E402

DONE = "Save or discard them, then Open again."


@pytest.fixture(params=["firefox", "chromium"])
def drv(request):
    try:
        d = H.browser(request.param, width=1280, height=800)
    except Exception as e:                       # noqa: BLE001
        if request.param == "chromium":
            pytest.skip(f"no Chromium: {e}")
        raise
    try:
        yield d
    finally:
        d.quit()


def listed(drv):
    return drv.execute_script("return [...document.querySelectorAll('#file-list .file')].map(e => e.dataset.path)")


def _fresh(drv, ready=True):
    # a page that left (Open reloads it) answers nothing while its document is replaced: wait for the new one
    try:
        return drv.execute_script("return !window.__dialogOpened && document.readyState === 'complete' && "
                                  "(!arguments[0] || document.documentElement.dataset.appReady === '1')", ready) is True
    except Exception:                            # noqa: BLE001
        return False


def wait_listed(drv, names, timeout=30):
    assert H._poll(lambda: _fresh(drv), 60), "the page did not come back after Open"
    H.wait(drv, """const want = arguments[0]; const got = [...document.querySelectorAll('#file-list .file')]
        .map(e => e.dataset.path); return want.every(n => got.includes(n)) && got.length === want.length""",
           timeout, sorted(names))


def page(drv, s, names):
    H.load(drv, s.base)
    wait_listed(drv, names)


def dialog(drv, start=None):
    drv.execute_script("window.__dialogOpened = true")    # gone once Open reloads the page (wait_listed)
    if start is None:
        drv.execute_script("window.__mace.run('file.openFolder')")
    else:
        drv.execute_script("document.dispatchEvent(new CustomEvent('mace-open-folder-at', {detail: arguments[0]}))",
                           start)
    H.wait(drv, "const d = document.getElementById('open-folder'); return d && d.open && (document.querySelectorAll("
                "'#of-roots [data-root]').length > 0 || !document.getElementById('of-error').hidden)", 15)


def pick(drv, name=None, chip="Home"):
    [c for c in drv.find_elements("css selector", "#of-roots [data-root]") if c.text.startswith(chip)][0].click()
    if name:
        li = H.wait(drv, "return [...document.querySelectorAll('#of-list li[data-dir]')].find(l => l.dataset.dir === "
                         "arguments[0])", 10, name)
        li.click()
    else:
        H.wait(drv, "return document.querySelectorAll('#of-crumbs .crumb').length === 1", 10)   # the chip's own listing


def click_open(drv):
    drv.find_element("css selector", "#of-open").click()


def typed_open(drv, path):
    drv.execute_script("document.getElementById('of-path').value = arguments[0]", str(path))
    click_open(drv)


def error(drv, timeout=10):
    return H.wait(drv, "const e = document.getElementById('of-error'); return e && !e.hidden && e.textContent",
                  timeout)


def toasts(drv):
    return drv.execute_script("return [...document.querySelectorAll('#toasts .toast2')].map(t => t.textContent)")


def make_dirty(drv, name="MgO.cif"):
    drv.execute_script("window.__mace.settings.set('autosaveDrafts', 1)")
    drv.execute_async_script("const done = arguments[1]; window.__mace.open(arguments[0]).then(() => done())", name)
    H.wait(drv, "return window.__mace.viewport && window.__mace.viewport.displayed() > 0", 30)
    drv.execute_script("window.__mace.run('build.symModeP1')")
    drv.execute_script("const E = window.__mace.editor.E; E.api.edit(window.__mace.editor.doc(), 'replace', "
                       "{indices: [0], element: 'Si'}, {})")
    H.wait(drv, "const e = window.__mace.editor.doc(); return e && e.dirty && e.pending === 0", 20)


def test_turned_off_is_a_warning_notice_and_no_dialog(tmp_path, home, drv):
    s = Srv(tmp_path, home / "projA", "--root", "none")
    try:
        page(drv, s, ["MgO.cif"])
        drv.execute_script("document.dispatchEvent(new CustomEvent('mace-open-folder-at', {detail: '/'}))")
        H.wait(drv, "return [...document.querySelectorAll('#toasts .toast2')].some((t) => t.textContent.includes("
                    "'Turned off when this server started (--root none)'))", 10)
        assert not drv.execute_script("const d = document.getElementById('open-folder'); return !!d && d.open")
    finally:
        s.stop()


def test_each_refused_folder_says_why_in_the_dialog(tmp_path, home, drv):
    (tmp_path / "elsewhere").mkdir()
    (home / "Calc").mkdir()
    locked = home / "locked"
    locked.mkdir()
    os.chmod(locked, 0)
    s = Srv(tmp_path, home / "projA")
    try:
        page(drv, s, ["MgO.cif"])
        cases = [tmp_path / "elsewhere", home / ".ssh", home / "projA" / "MgO.cif", home / "calc"]
        if not os.access(locked, os.R_OK):          # run as root: a mode-000 folder still reads
            cases.append(locked)
        for path in cases:
            want = s.req("api/open-folder", {"path": str(path)})[1]["error"]
            dialog(drv)
            typed_open(drv, path)
            assert error(drv) == want, (path, want)
            drv.execute_script("document.getElementById('open-folder').close()")
        assert "Did you mean" in s.req("api/open-folder", {"path": str(home / "calc")})[1]["error"]
    finally:
        os.chmod(locked, 0o755)
        s.stop()


def test_running_tasks_are_named_in_the_dialog_with_a_tasks_button(tmp_path, home, drv):
    s = Srv(tmp_path, home / "projA", MACE_GUI_TEST_HOOKS="1")
    try:
        page(drv, s, ["MgO.cif"])
        assert s.req("api/test/task", {"seconds": 30, "job": "sleep", "wait": 0, "title": "Slow test task"})[0] == 202
        dialog(drv)
        pick(drv, "projB")
        click_open(drv)
        assert error(drv) == ("Not opened: 1 task is still running (Slow test task). Cancel it in Tasks, or wait "
                              "for it to end, then Open again.")
        assert drv.execute_script("return !document.getElementById('of-tasks').hidden")
        assert not any("running tasks" in t for t in toasts(drv))
        drv.find_element("css selector", "#of-tasks").click()
        H.wait(drv, "const d = document.getElementById('open-folder'); return !d || !d.open", 10)
        assert s.req("api/info")[1]["root"] == str((home / "projA").resolve())
    finally:
        s.stop()


@H.needs_ase
def test_unsaved_changes_kept_or_not_saved_say_why(tmp_path, home, drv):
    s = Srv(tmp_path, home / "projA")
    a = home / "projA"
    try:
        page(drv, s, ["MgO.cif"])
        make_dirty(drv)
        for way in ("cancel", "esc"):
            dialog(drv)
            pick(drv, "projB")
            click_open(drv)
            H.wait(drv, "const d = document.getElementById('dirty-first'); return d && d.open", 10)
            if way == "cancel":
                drv.find_element("css selector", '#dirty-first [data-r="cancel"]').click()
            else:
                ActionChains(drv).send_keys(Keys.ESCAPE).perform()
            assert error(drv) == "Not opened: this window has unsaved changes. " + DONE, way
            drv.execute_script("document.getElementById('open-folder').close()")
        os.chmod(a, 0o555)                           # the save cannot write: Save All leaves it modified
        if os.access(a, os.W_OK):
            pytest.skip("run as root: a mode-555 folder still writes")
        dialog(drv)
        pick(drv, "projB")
        click_open(drv)
        H.wait(drv, "const d = document.getElementById('dirty-first'); return d && d.open", 10)
        drv.find_element("css selector", '#dirty-first [data-r="save"]').click()
        text = error(drv, 20)
        assert text.startswith("Not opened: the changes could not be saved (") and text.endswith("). " + DONE), text
        assert s.req("api/info")[1]["root"] == str(a.resolve())
    finally:
        os.chmod(a, 0o755)
        s.stop()


HOLD = """window.__ofCalls = 0; const f0 = window.fetch;
window.fetch = function (u, init) {
  if (String(u).includes('api/open-folder')) {
    window.__ofCalls++;
    return new Promise((r) => setTimeout(r, 6000)).then(() => f0.call(window, u, init));
  }
  return f0.call(window, u, init);
};"""


def test_a_slow_answer_shows_busy_says_it_waits_and_sends_once(tmp_path, home, drv):
    s = Srv(tmp_path, home / "projA")
    try:
        page(drv, s, ["MgO.cif"])
        drv.execute_script(HOLD)
        dialog(drv)
        pick(drv, "projB")
        click_open(drv)
        H.wait(drv, "return document.getElementById('of-open').disabled && "
                    "document.getElementById('of-open').getAttribute('aria-busy') === 'true'", 2)
        text = H.wait(drv, "const w = document.getElementById('of-wait'); return w && !w.hidden && w.textContent", 5)
        assert text == (f"Waiting for the server to open {(home / 'projB').resolve()}...; closing this dialog does "
                        "not stop it.")
        drv.execute_script("document.getElementById('of-open').click()")
        assert drv.execute_script("return window.__ofCalls") == 1
        wait_listed(drv, ["diamond.cif"])                # then it opens
    finally:
        s.stop()


FOLDERS_FAIL = """const f0 = window.fetch;
window.fetch = function (u, init) {
  if (String(u).includes('api/folders')) return Promise.resolve(new Response(JSON.stringify({error: 'forced failure'}),
    {status: 500, headers: {'Content-Type': 'application/json'}}));
  return f0.call(window, u, init);
};"""


def test_open_with_no_folder_list_says_why(tmp_path, home, drv):
    s = Srv(tmp_path, home / "projA")
    try:
        page(drv, s, ["MgO.cif"])
        drv.execute_script(FOLDERS_FAIL)
        dialog(drv)
        assert error(drv) == "forced failure"
        click_open(drv)
        H.wait(drv, "return document.getElementById('of-error').textContent === arguments[0]", 5,
               "The folder list did not load (forced failure). Pick a place above or paste a path.")
    finally:
        s.stop()


def test_a_failed_first_listing_says_why_with_retry(tmp_path, home, drv):
    flag = tmp_path / "list-fails"
    s = Srv(tmp_path, home / "projA", MACE_GUI_TEST_HOOKS="1", MACE_GUI_TEST_LIST_FAIL=str(flag))
    try:
        page(drv, s, ["MgO.cif"])
        flag.write_text("x")
        dialog(drv)
        pick(drv, "projB")
        click_open(drv)
        assert H._poll(lambda: _fresh(drv, ready=False), 60), "the page did not come back after Open"
        text = H.wait(drv, "const e = document.querySelector('#file-list .list-failed'); return e && e.textContent", 30)
        assert text.startswith("The files of this folder could not be listed: "), text
        assert "0 files" not in drv.find_element("css selector", "#side-foot").text
        assert drv.execute_script("return !!document.getElementById('file-retry')")
        flag.unlink()
        drv.execute_script("window.__dialogOpened = true")   # Retry reloads the page
        drv.find_element("css selector", "#file-retry").click()
        wait_listed(drv, ["diamond.cif"])
    finally:
        s.stop()


def test_a_refused_session_after_the_reload_shows_its_page(tmp_path, home, drv):
    s = Srv(tmp_path, home / "projA")
    try:
        page(drv, s, ["MgO.cif"])
        assert s.req("api/open-folder", {"path": str(home / "projB")})[0] == 200
        drv.delete_all_cookies()
        drv.refresh()
        H.wait(drv, "return document.readyState === 'complete' && !!document.body && "
                    "document.body.innerText.trim().length > 20", 30)
    finally:
        s.stop()


def test_a_failure_of_the_switch_says_so_in_the_dialog(tmp_path, home, drv):
    s = Srv(tmp_path, home / "projA", MACE_GUI_TEST_HOOKS="1", MACE_GUI_TEST_OPEN_FAIL="1")
    try:
        page(drv, s, ["MgO.cif"])
        dialog(drv)
        pick(drv, "projB")
        click_open(drv)
        text = error(drv)
        assert text.startswith("Not opened: the server failed (") and \
            text.endswith("). Copy Diagnostics has the details."), text
    finally:
        s.stop()


def test_a_handed_path_is_checked_by_the_server(tmp_path, home, drv):
    (tmp_path / "elsewhere").mkdir()
    s = Srv(tmp_path, home / "projA")
    try:
        page(drv, s, ["MgO.cif"])
        want = s.req("api/folders?path=" + str(tmp_path / "elsewhere"))[1]["error"]
        dialog(drv, str(tmp_path / "elsewhere"))
        assert error(drv) == want
        click_open(drv)
        assert error(drv).startswith("The folder list did not load (")
    finally:
        s.stop()


def test_the_home_opens_from_the_dialog_and_lists_no_dot_names(tmp_path, home, drv):
    s = Srv(tmp_path, home / "projA")
    try:
        page(drv, s, ["MgO.cif"])
        dialog(drv)
        pick(drv)                                     # the Home chip, nothing below it picked
        click_open(drv)
        wait_listed(drv, ["projA/MgO.cif", "projB/diamond.cif"])
        assert not [p for p in listed(drv) if any(x.startswith(".") for x in p.split("/"))]
        assert s.req("api/info")[1]["root"] == str(home.resolve())
    finally:
        s.stop()


def focus_delete(drv, rel, folder=True):
    sel = f'#file-list .folder[data-dir="{rel}"]' if folder else f'#file-list .file[data-path="{rel}"]'
    el = H.wait(drv, "return document.querySelector(arguments[0])", 20, sel)
    drv.execute_script("window.MACE.state.selected && window.MACE.state.selected.clear(); arguments[0].focus()", el)
    ActionChains(drv).send_keys(Keys.DELETE).perform()


def moved_toast(drv, name):
    H.wait(drv, "return [...document.querySelectorAll('#toasts .toast2')].some((t) => t.textContent.includes("
                "'Moved ' + arguments[0] + ' to Trash'))", 15, name)


def test_trash_of_a_top_level_folder_of_the_home_asks_first(tmp_path, home, drv):
    shutil.copy(home / "projA" / "MgO.cif", home / "top.cif")
    s = Srv(tmp_path, home)
    try:
        page(drv, s, ["projA/MgO.cif", "projB/diamond.cif", "top.cif"])
        focus_delete(drv, "projB/sub")               # below the top level: at once, as before
        moved_toast(drv, "sub")
        assert not (home / "projB" / "sub").exists()
        focus_delete(drv, "top.cif", folder=False)   # a top-level file: at once, as before
        moved_toast(drv, "top.cif")
        focus_delete(drv, "projB")
        H.wait(drv, "const d = document.getElementById('fo-trash-home'); return d && d.open", 10)
        assert drv.find_element("css selector", "#fo-trash-home h2").text == "Move projB to Trash?"
        H.wait(drv, "return document.querySelector('#fo-trash-home .fo-count').textContent === 'It holds 1 file (1 KB).'", 15)
        assert drv.execute_script("return document.activeElement.dataset.r") == "no"     # Enter is not the move
        assert (home / "projB" / "diamond.cif").is_file()                               # nothing moves before
        drv.find_element("css selector", '#fo-trash-home [data-r="no"]').click()
        assert (home / "projB" / "diamond.cif").is_file()
        focus_delete(drv, "projB")
        H.wait(drv, "const d = document.getElementById('fo-trash-home'); return d && d.open", 10)
        drv.find_element("css selector", '#fo-trash-home [data-r="yes"]').click()
        moved_toast(drv, "projB")
        assert not (home / "projB").exists()
    finally:
        s.stop()


def test_trash_outside_a_home_stays_one_click(tmp_path, home, drv):
    (home / "projA" / "inner").mkdir()
    shutil.copy(home / "projA" / "MgO.cif", home / "projA" / "inner" / "x.cif")
    s = Srv(tmp_path, home / "projA")
    try:
        page(drv, s, ["MgO.cif", "inner/x.cif"])
        focus_delete(drv, "inner")
        moved_toast(drv, "inner")
        assert not drv.execute_script("const d = document.getElementById('fo-trash-home'); return !!d && d.open")
        assert not (home / "projA" / "inner").exists()
    finally:
        s.stop()
