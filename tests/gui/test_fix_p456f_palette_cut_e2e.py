"""F456-142 (FIX-P456f part f3; FIX-P3R EFG-14, CRT-FIX-P456-fghi m6), in a browser (Firefox; Chromium with
MACE_GUI_BROWSER=chromium), on the real server: a command palette row is judged at the focus its command runs in.

The palette ranked its rows with the page's context while its own search box had focus, so every command that a
focused text field turns off (``!inputFocus``: Cut, Copy, Paste, Undo, Redo) read "Not available here" in the
palette and Enter ran nothing, although the run itself (after the palette closes and focus goes back to where it
was) would act. The cases:

- the palette cuts the selected atom (Enter on Edit: Cut), and its Copy and Paste rows are enabled;
- Mod+X in a text field still cuts the field's text and leaves the atoms alone (the key case);
- the palette opened from a text field: Cut, Copy and Paste are refused in the row and in the run alike;
- an opener that is gone before Enter judges as no focus and does not throw;
- Undo and Redo from the palette act on the document the palette was opened on;
- every palette row's enabled state equals the run's own verdict (``__mace.menuReason``, the check ``run()`` makes),
  swept over the whole command table with a structure open and an atom selected.

Expected values are the test's own: the atom count is the open file's (read before the edit), the field's text is
the text the test typed."""

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

from selenium.webdriver.common.action_chains import ActionChains  # noqa: E402
from selenium.webdriver.common.keys import Keys  # noqa: E402

N = "return window.__mace.editor.doc().n"
ROW = """const r = window.__mace.palette.results(arguments[0]).find((x) => x.id === arguments[1]);
  return r ? r.why : 'no row'"""
# every palette row (the empty query lists them all) and the run's verdict for each id, judged after the palette
# closed: [id, row's reason, run's reason] where one is empty and the other is not
SWEEP_ROWS = "return window.__mace.palette.results('').filter((r) => r.id).map((r) => [r.id, r.why || ''])"
SWEEP_RUN = "return arguments[0].map(([id, why]) => [id, why, window.__mace.menuReason(id) || ''])"


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("f3_palette")
    a = U.start_app(tmp)
    try:
        yield a
    finally:
        U.stop_app(a)


@pytest.fixture
def fresh(app):
    drv = app[0]
    U.reset(drv)
    drv.execute_script("window.__mace.closeAll(); window.__mace.run('tool.select'); window.__maceErrors.length = 0;"
                       "document.querySelectorAll('#f3-field').forEach((e) => e.remove())")
    return app


def _structure(drv, path="structures/MgO.cif"):
    U.open_doc(drv, path)
    drv.execute_script("window.__mace.run('build.symModeP1')")
    drv.execute_script("window.__mace.editor.select([0], 'replace')")
    H.wait(drv, "return window.__mace.editor.doc().n > 1 && window.__mace.ctx().hasSelection", 20)
    return drv.execute_script(N)


def _focus_viewer(drv):
    drv.execute_script("const v = document.querySelector('.viewer-wrap'); v.tabIndex = v.tabIndex < 0 ? -1 : v.tabIndex; v.focus()")


def _palette(drv, query):
    drv.execute_script("window.__mace.palette.open('')")
    box = drv.find_element("css selector", "#palette input")
    box.send_keys(query)
    H.wait(drv, "return document.querySelector('#palette input').value === arguments[0]", 10, query)
    return box


def _close(drv):
    drv.execute_script("window.__mace.palette.close()")
    H.wait(drv, "return !document.querySelector('#palette').open", 10)


def _field(drv, text="MgO"):
    """A text field of the page's own (the Explorer's filter), holding `text`, with focus."""
    f = drv.find_element("css selector", "#file-filter")
    drv.execute_script("arguments[0].value = ''; arguments[0].focus()", f)
    f.send_keys(text)
    return f


def test_the_palette_cuts_the_selected_atom(fresh):
    drv = fresh[0]
    n0 = _structure(drv)
    _focus_viewer(drv)
    box = _palette(drv, "cut")
    assert drv.execute_script(ROW, "cut", "edit.cut") == ""
    assert drv.execute_script(ROW, "copy", "edit.copy") == ""
    assert drv.execute_script(ROW, "paste", "edit.paste") == ""
    box.send_keys(Keys.ENTER)
    H.wait(drv, "return window.__mace.editor.doc().n === arguments[0]", 20, n0 - 1)
    assert not drv.execute_script("return document.querySelector('#palette').open")
    assert H.errors(drv) == []


def test_mod_x_in_a_text_field_still_cuts_its_text(fresh):
    drv = fresh[0]
    n0 = _structure(drv)
    f = _field(drv, "MgO")
    f.send_keys(Keys.CONTROL, "a")
    ActionChains(drv).key_down(Keys.CONTROL).send_keys("x").key_up(Keys.CONTROL).perform()
    H.wait(drv, "return document.getElementById('file-filter').value === ''", 10)
    assert drv.execute_script(N) == n0
    assert H.errors(drv) == []


def test_the_palette_opened_from_a_text_field_refuses_as_the_run_does(fresh):
    drv = fresh[0]
    n0 = _structure(drv)
    _field(drv, "MgO")
    box = _palette(drv, "cut")
    rows = {q: drv.execute_script(ROW, q, i) for q, i in (("cut", "edit.cut"), ("copy", "edit.copy"), ("paste", "edit.paste"))}
    assert all(rows.values()), rows                     # each refused in the row
    box.send_keys(Keys.ENTER)
    hint = H.wait(drv, "const h = document.querySelector('#palette .pal-hint'); return h && !h.hidden && h.textContent", 10)
    assert hint.startswith("Cut: "), hint
    assert drv.execute_script(N) == n0                  # and Enter ran nothing
    _close(drv)
    assert drv.execute_script("return document.activeElement.id") == "file-filter"
    runs = {i: drv.execute_script("return window.__mace.menuReason(arguments[0])", i) for i in ("edit.cut", "edit.copy", "edit.paste")}
    assert all(runs.values()), runs                     # the run refuses them as well
    assert drv.execute_script(N) == n0
    assert drv.find_element("css selector", "#file-filter").get_attribute("value") == "MgO"


def test_an_opener_gone_before_enter_judges_as_no_focus(fresh):
    drv = fresh[0]
    n0 = _structure(drv)
    drv.execute_script("const i = document.createElement('input'); i.id = 'f3-field'; i.value = 'x';"
                       "document.querySelector('#inspector, body').appendChild(i); i.focus()")
    box = _palette(drv, "cut")
    assert drv.execute_script(ROW, "cut", "edit.cut")   # opened from a field: refused
    drv.execute_script("document.getElementById('f3-field').remove()")
    box.send_keys(Keys.BACKSPACE)
    box.send_keys("t")
    H.wait(drv, "return document.querySelector('#palette input').value === 'cut'", 10)
    assert drv.execute_script(ROW, "cut", "edit.cut") == ""
    box.send_keys(Keys.ENTER)
    H.wait(drv, "return window.__mace.editor.doc().n === arguments[0]", 20, n0 - 1)
    assert H.errors(drv) == []


def test_undo_and_redo_from_the_palette_act_on_the_document_it_was_opened_on(fresh):
    drv = fresh[0]
    U.open_doc(drv, "structures/MgO.cif")
    other = drv.execute_script("return window.__mace.activeDoc().id")
    n_other = drv.execute_script(N)
    U.open_doc(drv, "structures/NaCl.cif")
    mine = drv.execute_script("return window.__mace.activeDoc().id")
    assert mine != other
    drv.execute_script("window.__mace.run('build.symModeP1'); window.__mace.editor.select([0], 'replace')")
    n0 = drv.execute_script(N)
    _focus_viewer(drv)
    _palette(drv, "cut").send_keys(Keys.ENTER)
    H.wait(drv, "return window.__mace.editor.doc().n === arguments[0]", 20, n0 - 1)
    _focus_viewer(drv)
    box = _palette(drv, "undo")
    assert drv.execute_script(ROW, "undo", "edit.undo") == ""
    box.send_keys(Keys.ENTER)
    H.wait(drv, "return window.__mace.editor.doc().n === arguments[0]", 20, n0)
    _focus_viewer(drv)
    box = _palette(drv, "redo")
    assert drv.execute_script(ROW, "redo", "edit.redo") == ""
    box.send_keys(Keys.ENTER)
    H.wait(drv, "return window.__mace.editor.doc().n === arguments[0]", 20, n0 - 1)
    assert drv.execute_script("return window.__mace.activeDoc().id") == mine
    drv.execute_script("window.__mace.run('file.prevTab')")
    H.wait(drv, "return window.__mace.activeDoc().id === arguments[0]", 20, other)
    assert drv.execute_script(N) == n_other               # the other document was not touched
    assert H.errors(drv) == []


@pytest.mark.parametrize("opener", ["viewer", "body"])
def test_every_palette_row_is_enabled_exactly_when_its_run_is(fresh, opener):
    drv = fresh[0]
    _structure(drv)
    if opener == "viewer":
        _focus_viewer(drv)
    else:
        drv.execute_script("document.activeElement && document.activeElement.blur(); document.body.focus()")
    drv.execute_script("window.__mace.palette.open('')")
    H.wait(drv, "return document.querySelector('#palette').open", 10)
    rows = drv.execute_script(SWEEP_ROWS)
    _close(drv)
    judged = drv.execute_script(SWEEP_RUN, rows)
    assert len(judged) > 100, len(judged)
    differ = [j for j in judged if bool(j[1]) != bool(j[2])]
    assert differ == [], differ
