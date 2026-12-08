"""Toast timing as in MACE 1.1.6 (U6-EH-3; WCAG 2.2.1, Timing Adjustable), in Firefox and Chromium. An error toast
(and a warning) stays until the user closes it or uses its action; information and success toasts close by themselves
after Settings › Info notices stay, or after their action's own time when they carry one (Undo, Show), paused while
pointed at or focused. Before, every error toast closed after a fixed 8 s, also one whose button was the only way to
the action (a refused open of a phonon run's PHONBANDS.DAT and its "Open <run>.f25"). axe finds nothing serious in
the toasts in any theme.

Expected values: the waits are longer than the old 8 s; 1.1.6's rule (``git show b2eb67b9e:mace/gui/static/js/ui.js``
``:116``: only info and success armed); the refusal and its button are the product's (``app.js`` ``phononRefusal``),
the themes are the a11y suite's list."""
import shutil
import time

import pytest

import guiharness as H
import test_uxr2_n1_toolbar_e2e as T

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

UI = "import(document.querySelector('script[src*=\"/js/shell.js\"]').src.replace('shell.js', 'ui.js'))"
SHOWN = ("return [...document.querySelectorAll('#toasts .toast2')].map((t) => [t.querySelector('.msg').textContent,"
         " [...t.querySelectorAll('.acts button')].map((b) => b.textContent).filter(Boolean)])")
PHONON = H.REPO_ROOT / "examples" / "suite" / "3-slab-2d" / "hBN" / "PHONON_BAND"
DAT, F25 = "hBN_phonon_band.PHONBANDS.DAT", "hBN_phonon_band.f25"
HERE = "fix6b"
OLD_MS = 8.0          # the fixed time an error toast had


@pytest.fixture(scope="module", params=T.G.BROWSERS)
def app(request, tmp_path_factory):
    a = T.start(tmp_path_factory.mktemp(f"fix6b_toast_{request.param}"), request.param)
    try:
        (a.root / HERE).mkdir()
        for name in (DAT, F25):
            shutil.copyfile(PHONON / name, a.root / HERE / name)
        (a.root / HERE / "notes.unknownkind").write_text("not a structure\n")
        a.drv.execute_async_script("const done = arguments[0]; window.MACE.loadFiles().then(() => done(1), () => done(0))")
        a.drv.execute_script("window.__mace.settings.set('notifications.infoSeconds', 2)")
        yield a
    finally:
        T.stop(a)


def _clear(drv):
    drv.execute_script("document.querySelectorAll('#toasts > *').forEach((t) => t.remove())")


def _away(drv):
    """The pointer off the toasts and no focus in them: nothing pauses a toast's close."""
    from selenium.webdriver.common.action_chains import ActionChains
    drv.execute_script("document.activeElement && document.activeElement.blur && document.activeElement.blur(); document.body.focus()")
    ActionChains(drv).move_to_element_with_offset(drv.find_element("id", "menubar"), 0, 0).perform()


def _still_there(drv, seconds, n):
    """Nothing closes in ``seconds``: ``n`` toasts are shown all that time."""
    t0 = time.monotonic()
    with pytest.raises(AssertionError):
        H.wait(drv, f"return document.querySelectorAll('#toasts .toast2').length !== {n}", seconds)
    assert time.monotonic() - t0 >= seconds - 0.5


def _open(drv, path):
    drv.execute_async_script("const done = arguments[1]; window.__mace.open(arguments[0]).then(() => done(1), () => done(0))", path)


def test_a_refused_open_with_its_action_stays_until_the_action_is_used(app):
    drv = app.drv
    _clear(drv)
    _away(drv)
    _open(drv, f"{HERE}/{DAT}")
    H.wait(drv, "return document.querySelectorAll('#toasts .toast2.error').length === 1", 15)
    shown = drv.execute_script(SHOWN)
    assert len(shown) == 1 and shown[0][1] == [f"Open {F25}"], shown
    _still_there(drv, OLD_MS + 4, 1)
    assert drv.execute_script(SHOWN) == shown
    button = drv.execute_script("return [...document.querySelectorAll('#toasts .toast2 .acts button')].find((b) => b.textContent === arguments[0])",
                                f"Open {F25}")
    button.click()
    H.wait(drv, "return document.querySelectorAll('#toasts .toast2').length === 0", 5)
    H.wait(drv, "const d = window.__mace.doc(); return !!d && String(d.path || '').endsWith(arguments[0])", 30, F25)


def test_an_error_without_an_action_stays_until_closed(app):
    drv = app.drv
    _clear(drv)
    _away(drv)
    _open(drv, f"{HERE}/notes.unknownkind")
    H.wait(drv, "return document.querySelectorAll('#toasts .toast2.error').length === 1", 15)
    # an error whose action is only timing stays too (an error is never closed for the user, as in 1.1.6)
    drv.execute_async_script(f"const done = arguments[0]; {UI}.then((u) => {{ u.toast('A refusal with its own time.', 'error', {{ms: 3000}}); done(1); }})")
    _still_there(drv, OLD_MS + 4, 2)
    for _ in range(2):
        drv.find_element("css selector", "#toasts .toast2.error .toast-close").click()
    H.wait(drv, "return document.querySelectorAll('#toasts .toast2').length === 0", 5)


def test_info_and_success_close_by_their_time_also_with_an_action(app):
    """As in 1.1.6: Undo and Show do not hold an information or success toast; it closes after the action's own
    time (12 s here, longer than Info notices stay at any value this suite sets: 2 s, or the default 6 s that the
    module this file imports keeps in Firefox), the plain ones after Info notices stay; an error with an action
    shown beside them stays."""
    drv = app.drv
    _clear(drv)
    _away(drv)
    drv.execute_async_script(f"const done = arguments[0]; {UI}.then((u) => {{"
                             " u.toast('Cleared 2 recent files', 'info', {label: 'Undo', ms: 12000, run: () => {}});"
                             " u.toast('Moved a.cif to Trash', 'success', {label: 'Undo', ms: 12000, run: () => {},"
                             " extra: {label: 'Trash…', run: () => {}}});"
                             " u.toast('Plain information', 'info'); u.toast('Plain success', 'success');"
                             f" u.toast('{DAT}: MACE plots a phonon run from its .f25.', 'error', {{label: 'Open {F25}', run: () => {{}}}});"
                             " done(1); })")
    t0 = time.monotonic()
    H.wait(drv, "return document.querySelectorAll('#toasts .toast2').length === 3", 10)
    assert time.monotonic() - t0 < 9.0                                  # the plain ones after Info notices stay
    H.wait(drv, "return document.querySelectorAll('#toasts .toast2').length === 1", 15)
    assert 10.5 <= time.monotonic() - t0 <= 16.0, time.monotonic() - t0  # the Undo ones after their 12 s
    assert [m for m, _ in drv.execute_script(SHOWN)] == [f"{DAT}: MACE plots a phonon run from its .f25."]
    _still_there(drv, 4, 1)
    _clear(drv)


THEMES = ["light", "dark", "hc-light", "hc-dark", "cvd", "sepia", "black",
          "catppuccin-mocha", "catppuccin-latte", "dracula", "gruvbox-dark", "nord", "one-dark",
          "solarized-dark", "solarized-light", "tokyo-night", "tokyo-night-storm"]


def test_axe_finds_nothing_serious_in_the_toasts_in_any_theme(app):
    from test_a11y_e2e import THEMES as SUITE, _axe
    assert THEMES == SUITE
    drv = app.drv
    _clear(drv)
    _away(drv)
    drv.execute_async_script(f"const done = arguments[0]; {UI}.then((u) => {{"
                             " u.toast('hBN_phonon_band.PHONBANDS.DAT: MACE plots a phonon run from its .f25.', 'error',"
                             f" {{label: 'Open {F25}', run: () => {{}}}});"
                             # an info toast's Undo closes after its own time: one long enough for the 17 themes
                             " u.toast('Cleared 2 recent files', 'info', {label: 'Undo', ms: 600000, run: () => {}}); done(1); })")
    found = []
    try:
        for theme in THEMES:
            drv.execute_script("window.__mace.settings.set('theme', arguments[0])", theme)
            H.wait(drv, "return document.documentElement.getAttribute('data-theme') === arguments[0]", 10, theme)
            assert len(drv.execute_script(SHOWN)) == 2, theme
            found += _axe(drv, f"toasts {theme}", include=[["#toasts"]])
    finally:
        drv.execute_script("window.__mace.settings.set('theme', 'light')")
        _clear(drv)
    assert not found, found
