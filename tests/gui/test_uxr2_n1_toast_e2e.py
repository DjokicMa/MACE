"""The refusal toast (p1's grant (c), UXR2-p2 row 7), in Firefox and Chromium: an error toast stays until it is
closed (MACE 1.1.6's rule; an info toast closes after the action's own ``ms`` when one is given); an action without a label is only timing and gets no button,
so axe finds no unnamed button; a labeled action stays in reach of the keyboard and the toast does not close while
the action has the focus; the action's label (a file name) is whole at UI scale 100 and 125 %.

Expected values: the 8 s and the toast's texts are the grant's; the refused open is a file kind MACE does not open."""
import time

import pytest

import guiharness as H
import test_uxr2_n1_toolbar_e2e as T

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

UI = "import(document.querySelector('script[src*=\"/js/shell.js\"]').src.replace('shell.js', 'ui.js'))"
TOASTS = ("return [...document.querySelectorAll('#toasts .toast2')].map((t) => ({msg: t.querySelector('.msg').textContent,"
          " kind: [...t.classList].find((c) => c !== 'toast2' && c !== 'has-action'),"
          " buttons: [...t.querySelectorAll('button')].map((b) => [b.textContent, b.getAttribute('aria-label')])}))")
LONG = "Open hBN_phonon_band.f25"


@pytest.fixture(scope="module", params=T.G.BROWSERS)
def app(request, tmp_path_factory):
    tmp = tmp_path_factory.mktemp(f"uxr2n1_toast_{request.param}")
    a = T.start(tmp, request.param)
    try:
        (a.root / "notes.unknownkind").write_text("not a structure\n")
        a.drv.execute_script("window.MACE.refreshFiles && window.MACE.refreshFiles()")
        yield a
    finally:
        T.stop(a)


def _clear(drv):
    drv.execute_script("document.querySelectorAll('#toasts > *').forEach((t) => t.remove())")


def _away(drv):
    """The pointer off the toasts and no focus in them: nothing pauses a toast's close."""
    from selenium.webdriver.common.action_chains import ActionChains
    drv.execute_script("document.body.focus(); document.activeElement && document.activeElement.blur && document.activeElement.blur()")
    ActionChains(drv).move_to_element_with_offset(drv.find_element("id", "menubar"), 0, 0).perform()


def test_a_refused_open_says_why_and_stays_until_closed(app):
    from test_a11y_e2e import _axe
    drv = app.drv
    _clear(drv)
    _away(drv)
    drv.execute_async_script("const done = arguments[1]; window.__mace.open(arguments[0]).then(() => done(1), () => done(0))",
                             "notes.unknownkind")
    H.wait(drv, "return document.querySelectorAll('#toasts .toast2.error').length === 1", 15)
    t0 = time.monotonic()
    shown = drv.execute_script(TOASTS)
    assert all(b[0] or b[1] for t in shown for b in t["buttons"]), shown          # every button is named
    found = _axe(drv, "refusal toast", include=[["#toasts"]])
    assert not found, found
    with pytest.raises(AssertionError):                 # an error toast stays until it is closed (MACE 1.1.6's rule)
        H.wait(drv, "return document.querySelectorAll('#toasts .toast2.error').length === 0", 12)
    assert time.monotonic() - t0 >= 12.0
    # closed by its x from script: a pointer click would leave the pointer where the next toast appears (it pauses)
    drv.execute_script("document.querySelector('#toasts .toast2.error .toast-close').click()")
    H.wait(drv, "return document.querySelectorAll('#toasts .toast2.error').length === 0", 3)
    assert not H.errors(drv), H.errors(drv)


def test_an_action_without_a_label_is_only_timing(app):
    drv = app.drv
    _clear(drv)
    _away(drv)
    drv.execute_async_script(f"const done = arguments[0]; {UI}.then((u) => {{ u.toast('A notice with its own time.', 'info', {{ms: 3000}}); done(1); }})")
    shown = drv.execute_script(TOASTS)
    assert shown == [{"msg": "A notice with its own time.", "kind": "info", "buttons": [["", "Dismiss"]]}], shown
    t0 = time.monotonic()
    H.wait(drv, "return document.querySelectorAll('#toasts .toast2').length === 0", 10)
    assert 2.0 <= time.monotonic() - t0 <= 6.0


@pytest.mark.parametrize("s", [100, 125])
def test_a_labeled_action_is_whole_and_waits_for_the_keyboard(app, s):
    drv = app.drv
    _clear(drv)
    _away(drv)
    T.scale(drv, s)
    try:
        drv.execute_async_script(f"const done = arguments[0]; {UI}.then((u) => {{ window.__n1ran = 0;"
                                 f" u.toast('hBN_phonon_band.PHONBANDS.DAT: MACE plots a phonon run from its .f25.', 'error',"
                                 f" {{label: '{LONG}', run: () => {{ window.__n1ran += 1; }}}}); done(1); }})")
        whole = drv.execute_script("const t = document.querySelector('#toasts .toast2'), b = [...t.querySelectorAll('button')]"
                                   ".find((x) => x.textContent === arguments[0]), r = b.getBoundingClientRect(), q = t.getBoundingClientRect();"
                                   " return [b.scrollWidth <= b.clientWidth + 1, r.left >= q.left - 0.5 && r.right <= q.right + 0.5, r.right <= innerWidth]", LONG)
        assert whole == [True, True, True], whole
        # Tab reaches the action; while it has the focus the toast stays past its 8 s
        drv.execute_script("[...document.querySelectorAll('#toasts .toast2 button')].find((x) => x.textContent === arguments[0]).focus()", LONG)
        t0 = time.monotonic()
        with pytest.raises(AssertionError):
            H.wait(drv, "return document.querySelectorAll('#toasts .toast2').length === 0", 9.5)
        assert time.monotonic() - t0 >= 9.0
        from selenium.webdriver.common.action_chains import ActionChains
        from selenium.webdriver.common.keys import Keys
        ActionChains(drv).send_keys(Keys.ENTER).perform()
        H.wait(drv, "return window.__n1ran === 1 && document.querySelectorAll('#toasts .toast2').length === 0", 10)
    finally:
        _clear(drv)
        T.scale(drv, 100)
