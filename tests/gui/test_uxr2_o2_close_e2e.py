"""U-188 (UXR-G3 G3-49), in Firefox and Chromium: closing an unsaved document asked in the browser's own box
("MgO.cif has unsaved changes. Close it anyway?"), and Close All asked once per document. Now the app's own dialog asks
"Close MgO.cif without saving?" with Save…, Close Without Saving and Cancel (the default, also Esc); Close All, Close
Others and Close to the Right ask once for all the unsaved documents."""
import hashlib

import pytest

import guiharness as H

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
from selenium.common.exceptions import NoAlertPresentException  # noqa: E402
from selenium.webdriver.common.action_chains import ActionChains  # noqa: E402
from selenium.webdriver.common.keys import Keys  # noqa: E402

DLG = """const d = document.querySelector('dialog#close-unsaved[open]'); return d && {title: d.querySelector('h2').textContent,
  text: d.querySelector('.dlg-body').textContent.trim(), buttons: [...d.querySelectorAll('.dlg-foot button')].map((b) => b.textContent.trim()),
  focus: document.activeElement.textContent.trim()}"""
BAND = """const b = document.querySelector('dialog#close-unsaved[open] .dlg-body'), t = b.firstElementChild;
  return Math.round(t.getBoundingClientRect().top - b.getBoundingClientRect().top - parseFloat(getComputedStyle(b).paddingTop))"""
DIRTY = "return window.__mace.docs().map((d) => [d.title, !!d.dirty])"


@pytest.fixture(scope="module", params=["firefox", "chromium"])
def app(request, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("o2close")
    root = H.examples_copy(tmp)
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_TEST_HOOKS="1")
    d = None
    try:
        d = H.browser(request.param, width=1280, height=800)
        d.set_script_timeout(120)
        H.load(d, base)
        yield d, root
    finally:
        if d is not None:
            d.quit()
        proc.terminate()
        proc.wait(timeout=15)


def no_alert(drv):
    try:
        text = drv.switch_to.alert.text
    except NoAlertPresentException:
        return True
    drv.switch_to.alert.dismiss()
    raise AssertionError(f"the browser's own box: {text}")


def dirty_docs(drv, *paths):
    drv.execute_script("window.__mace.closeAll()")
    for p in paths:
        drv.execute_async_script("const done = arguments[1]; window.__mace.open(arguments[0]).then(() => done(1), () => done(0))", p)
        H.wait(drv, "return window.__mace.viewport && window.__mace.viewport.displayed() > 0", 60)
        drv.execute_script("window.__mace.editor.select([0]); window.__mace.run('edit.delete')")
        H.wait(drv, "const d = window.__mace.doc(); return d && d.dirty", 20)


def ask(drv, cmd):
    drv.execute_script("setTimeout(() => window.__mace.run(arguments[0]), 0)", cmd)
    got = H.wait(drv, DLG, 10)
    assert no_alert(drv)
    return got


def test_close_asks_in_the_apps_dialog(app):
    drv, _ = app
    dirty_docs(drv, "structures/MgO.cif")
    got = ask(drv, "file.closeTab")
    assert got == {"title": "Close MgO.cif without saving?", "text": "MgO.cif has unsaved changes.",
                   "buttons": ["Save…", "Close Without Saving", "Cancel"], "focus": "Cancel"}, got
    assert drv.execute_script(BAND) == 0        # the line starts at the body's padding (no paragraph band above it)
    drv.execute_script("document.querySelector('#close-unsaved [data-r=cancel]').click()")
    H.wait(drv, "return !document.querySelector('dialog#close-unsaved[open]')", 10)
    assert drv.execute_script(DIRTY) == [["MgO.cif", True]]
    ask(drv, "file.closeTab")
    ActionChains(drv).send_keys(Keys.ESCAPE).perform()
    H.wait(drv, "return !document.querySelector('dialog#close-unsaved[open]')", 10)
    assert drv.execute_script(DIRTY) == [["MgO.cif", True]]
    ask(drv, "file.closeTab")
    drv.execute_script("document.querySelector('#close-unsaved [data-r=close]').click()")
    H.wait(drv, "return window.__mace.docs().length === 0", 10)
    assert not H.errors(drv), H.errors(drv)


def test_save_then_close(app):
    drv, root = app
    before = hashlib.md5((root / "structures" / "NaCl.cif").read_bytes()).hexdigest()
    drv.execute_script("window.__mace.settings.set('confirmOverwrite', false)")
    dirty_docs(drv, "structures/NaCl.cif")
    ask(drv, "file.closeTab")
    drv.execute_script("document.querySelector('#close-unsaved [data-r=save]').click()")
    H.wait(drv, "return window.__mace.docs().length === 0", 30)
    assert hashlib.md5((root / "structures" / "NaCl.cif").read_bytes()).hexdigest() != before
    drv.execute_script("window.__mace.settings.set('confirmOverwrite', true)")
    assert not H.errors(drv), H.errors(drv)


@pytest.mark.parametrize("cmd", ["file.closeAll", "tab.closeOthers", "tab.closeRight"])
def test_closing_several_asks_once(app, cmd):
    drv, _ = app
    dirty_docs(drv, "structures/MgO.cif", "structures/Si.cif", "structures/LiF.cif", "structures/diamond.cif")
    args = None
    if cmd != "file.closeAll":
        drv.execute_script("window.__mace.activate(0)")           # the first tab: the other three are to its right
        H.wait(drv, "return window.__mace.doc().title === 'MgO.cif'", 10)
    drv.execute_script("setTimeout(() => window.__mace.run(arguments[0], arguments[1]), 0)", cmd, args)
    got = H.wait(drv, DLG, 10)
    assert no_alert(drv)
    n = 4 if cmd == "file.closeAll" else 3
    names = ["MgO.cif", "Si.cif", "LiF.cif", "diamond.cif"][4 - n:]
    assert got["title"] == f"Close {n} documents without saving?", got
    assert got["text"] == f"{n} documents have unsaved changes: {', '.join(names)}.", got
    assert got["buttons"] == ["Close Without Saving", "Cancel"] and got["focus"] == "Cancel", got
    drv.execute_script("document.querySelector('#close-unsaved [data-r=cancel]').click()")
    H.wait(drv, "return !document.querySelector('dialog#close-unsaved[open]')", 10)
    assert len(drv.execute_script(DIRTY)) == 4
    drv.execute_script("setTimeout(() => window.__mace.run(arguments[0], arguments[1]), 0)", cmd, args)
    H.wait(drv, DLG, 10)
    drv.execute_script("document.querySelector('#close-unsaved [data-r=close]').click()")
    left = H._poll(lambda: len(drv.execute_script(DIRTY)) == 4 - n, 10)
    assert left, (drv.execute_script(DIRTY), drv.execute_script("return window.__mace.doc() && window.__mace.doc().title"))
    H.wait(drv, "return !document.querySelector('dialog[open]')", 5)
    assert not H.errors(drv), H.errors(drv)
