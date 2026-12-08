"""Settings > Keyboard shows and checks a key's own context, in the browser MACE_GUI_BROWSER names (Firefox, then
Chromium), at 1280x800.

The 3D view's turns, zoom and styles run from the palette and the menus with a structure open, but their keys act only
with the 3D view focused (their keyWhen). The When column names the keys' context, as 1.1.6 did ("..., viewport
focused"), and a key held elsewhere only while the 3D view is not focused is no clash: recording it, and a Reset to
the default key, ask nothing.
"""
import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
from selenium.webdriver.common.keys import Keys  # noqa: E402

KEY_WHEN = ["view.rotate15Left", "view.rotate15Right", "view.rotate15Up", "view.rotate15Down", "view.zoomIn3D",
            "view.zoomOut3D", "view.style.ballstick", "view.style.spacefill", "view.style.stick", "view.style.wireframe"]
# 1.1.6's When cell for these commands (read at b2eb67b9e in both browsers)
SHOWN = "structure or trajectory or freq or volume open, viewport focused"
# a command whose keys act only while the 3D view is NOT focused: its "+" and Ctrl+Shift+F9 never meet the keys above
STUB = """const done = arguments[arguments.length - 1];
// commands.js at the URL the page loaded it from: in Chromium the shell's own module and registry; Firefox gives a
// script of the test driver a module of its own, and the page's policy (script-src 'self') lets no inline script in
import(arguments[0]).then((C) => { try {
  const own = !!C.command('view.zoomIn3D');
  if (own && !C.command('test.keyContextStub')) C.register({id: 'test.keyContextStub', title: 'Key Context Stub', category: 'Test',
    keys: ['Ctrl+Shift+F9', '+'], when: 'docKind == structure|trajectory|freq|volume && !viewportFocus', palette: false, run: () => {}});
  // the shell's own registry holds it, and it shares a context with the command's (not the key's) context
  done({own, shell: window.__mace.commands.some((c) => c.id === 'test.keyContextStub'),
        wide: own ? C.conflicts('Ctrl+Shift+F9', C.command('view.zoomIn3D').when, 'view.zoomIn3D') : null});
} catch (e) { done(String(e)); } }, (e) => done(String(e)));"""
ROW = """const r = document.querySelector(`#settings .km-row[data-id='${arguments[0]}']`);
return r && {when: r.querySelector('.km-when').textContent, title: r.querySelector('.km-when').title,
  keys: r.querySelector('.km-keys').textContent, src: r.querySelector('.km-src').textContent};"""
MSG = "const m = document.querySelector('#settings .km-rec:not([hidden]) .km-msg'); return m ? m.textContent : ''"


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    a = U.start_app(tmp_path_factory.mktemp("keymap_key_context"), MACE_GUI_MAX_WORKERS="2")
    try:
        # commands.js as the page loaded it, read before any reset clears the resource timings
        url = H.wait(a[0], "return performance.getEntriesByType('resource').map((e) => e.name).find((n) => /\\/js\\/commands\\.js$/.test(n))", 20)
        yield a + (url,)
    finally:
        U.stop_app(a)


def keyboard(drv):
    U.reset(drv)
    U.open_doc(drv, "structures/MgO.cif")
    drv.execute_script("window.__mace.run('file.settings')")
    H.wait(drv, "return !!document.querySelector('dialog#settings[open]')", 20)
    drv.execute_script("document.querySelector(\"#settings .set-nav-item[data-sec='keyboard']\").click()")
    H.wait(drv, "return document.querySelectorAll('#settings .km-row').length > 0", 20)


def show(drv, cid):
    """Filter the list to the command's title; its row."""
    title = drv.execute_script("return window.__mace.commands.find((c) => c.id === arguments[0]).title", cid)
    drv.execute_script("const f = document.querySelector('#settings .km-filter'); f.value = arguments[0]; f.dispatchEvent(new Event('input'))", title)
    return H.wait(drv, ROW, 10, cid)


def test_the_when_column_names_the_keys_context(app):
    drv = app[0]
    keyboard(drv)
    try:
        got = {cid: show(drv, cid) for cid in KEY_WHEN}
        bad = {cid: r["when"] for cid, r in got.items() if r["when"] != SHOWN or r["title"] != SHOWN}
        assert not bad, bad
    finally:
        drv.execute_script("document.querySelectorAll('dialog[open]').forEach((d) => d.close())")
    U.no_errors(drv)


def test_a_key_held_only_outside_the_3d_view_is_no_clash(app):
    drv = app[0]
    keyboard(drv)
    try:
        got = drv.execute_async_script(STUB, app[-1])
        if isinstance(got, dict) and not got["own"] and drv.capabilities.get("browserName") == "firefox":
            pytest.skip("Firefox: no way into the shell's command registry from the test driver (the When case covers it)")
        assert got == {"own": True, "shell": True, "wide": ["test.keyContextStub"]}, got
        show(drv, "view.zoomIn3D")
        # record Ctrl+Shift+F9 for Zoom In: bound at once, no question
        drv.find_element("css selector", "#settings .km-keys[data-id='view.zoomIn3D']").click()
        H.wait(drv, "return !!document.querySelector('#settings .km-rec:not([hidden])')", 10)
        drv.execute_script("document.querySelector('#settings .km-rec').focus()")
        U.keys(drv, Keys.CONTROL, Keys.SHIFT, Keys.F9)
        # bound (the recorder closes) or asked (its message)
        H.wait(drv, "const r = document.querySelector('#settings .km-rec'), m = r.querySelector('.km-msg');"
               " return r.hidden || !!(m && m.textContent)", 10)
        msg = drv.execute_script(MSG)
        row = drv.execute_script(ROW, "view.zoomIn3D")
        assert not msg and row["keys"] == "Ctrl+Shift+F9" and row["src"] == "User", (msg, row)
        # Reset to its default "+": the stub's "+" acts elsewhere, so nothing is asked
        drv.find_element("css selector", "#settings .km-row[data-id='view.zoomIn3D'] .km-reset").click()
        H.wait(drv, "const r = document.querySelector(\"#settings .km-row[data-id='view.zoomIn3D']\"); "
               "return (r && r.querySelector('.km-src').textContent === 'Default') || !!document.querySelector('#settings .km-rec:not([hidden]) .km-msg')", 10)
        msg = drv.execute_script(MSG)
        row = drv.execute_script(ROW, "view.zoomIn3D")
        assert not msg and row["keys"] == "+" and row["src"] == "Default", (msg, row)
    finally:
        drv.execute_script("document.querySelectorAll('dialog[open]').forEach((d) => d.close()); window.__mace.settings.reset('keymap')")
    U.no_errors(drv)
