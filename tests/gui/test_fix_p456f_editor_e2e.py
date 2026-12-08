"""F456-78 (FIX-P456f part f2; the PX-DRAW critic's two preview defects, PX-DRAW-SPEC.md:1070, :572), in a browser
(Firefox; Chromium with MACE_GUI_BROWSER=chromium), on the real server:

- a bond the Bond tool added or removed stays on its two atoms when an edit renumbers the atoms (delete an atom
  before them), and Undo puts it back where it was (the History row keeps it, as it keeps the selection);
- a document's own view options (its per-document display values, ``gui-docprefs.json``) go with the file when it
  is renamed or moved in the Explorer, also inside a renamed folder: the page and the server's copy (which a new
  port and a fresh browser read).

Expected values are the test's own: the bond's atoms are the two the clicks picked (read back from the drawn
scene), the atom scale is the value the test sets."""
import json
import time
import urllib.parse
import urllib.request

import pytest

import guiharness as H
import p4util as U
from test_editor_e2e import edit, open_doc, set_view, wait_idle
from test_explorer_file_ops_e2e import dialog_open, listed, put

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

from selenium.webdriver.common.keys import Keys  # noqa: E402

BONDS = "return [...window.__mace.editor.doc().bondOverrides.entries()]"


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("f2_editor")
    root = H.examples_copy(tmp)
    (root / "work" / "sub").mkdir(parents=True)
    site = tmp / "site.toml"
    site.write_text(f'[gui]\ntrash_dir = "{tmp / "trash"}"\n')
    a = U.start_app(tmp, root=root, MACE_SITE_CONFIG=str(site), XDG_DATA_HOME=str(tmp / "data"), SCRATCH="")
    try:
        yield a
    finally:
        U.stop_app(a)


@pytest.fixture
def fresh(app):
    drv = app[0]
    U.reset(drv)
    drv.execute_script("window.__mace.closeAll(); window.__mace.run('tool.select'); window.__maceErrors.length = 0")
    return app


def test_a_bond_edit_stays_on_its_atoms_through_a_delete_and_its_undo(fresh):
    drv = fresh[0]
    open_doc(drv, "structures/MgO.cif")
    drv.execute_script("window.__mace.run('build.symModeP1')")
    set_view(drv)
    drv.execute_script("window.__mace.run('tool.bond')")
    H.click_atom(drv, 2)
    H.click_atom(drv, 5)
    before = drv.execute_script(BONDS)
    assert len(before) == 1, before
    (key, how), = before
    pair, off = key.split(":")
    i, j = map(int, pair.split("-"))
    assert (i, j) == (2, 5) and how in ("add", "remove"), before
    syms = drv.execute_script("return window.__mace.editor.doc().structure.symbols")
    # delete atom 0: every later atom moves down by one; the bond goes with atoms 2 and 5 (now 1 and 4)
    drv.execute_script("window.__mace.run('tool.select')")
    edit(drv, "delete", {"indices": [0]})
    wait_idle(drv)
    after = drv.execute_script(BONDS)
    assert after == [[f"{i - 1}-{j - 1}:{off}", how]], (before, after)
    now = drv.execute_script("return window.__mace.editor.doc().structure.symbols")
    assert [now[i - 1], now[j - 1]] == [syms[i], syms[j]]
    # Undo: the atoms are back at 2 and 5, and so is the bond
    drv.execute_script("window.__mace.run('edit.undo')")
    wait_idle(drv)
    assert drv.execute_script(BONDS) == before
    # a delete of one of its atoms drops it
    edit(drv, "delete", {"indices": [j]})
    wait_idle(drv)
    assert drv.execute_script(BONDS) == []
    U.no_errors(drv)


def _server_values(base, rel):
    u = base + "api/docprefs?" + urllib.parse.urlencode({"kind": "display", "path": rel})
    req = urllib.request.Request(u, headers={"X-Mace-Token": H.TOKEN})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())["values"]


def _active_scale(drv):
    return drv.execute_script("const d = window.__mace.activeDoc(); return [d.path, window.__mace.display.value(d, 'atomScale')]")


def _rename(drv, path, name):
    drv.execute_script("window.__mace.run('explorer.rename', {path: arguments[0]})", path)
    dialog_open(drv, "fo-rename")
    box = drv.find_element("css selector", "#fo-rename-name")
    box.clear()
    box.send_keys(name, Keys.ENTER)
    H.wait(drv, "const d = document.getElementById('fo-rename'); return !d.open", 10)


def test_view_options_go_with_a_renamed_or_moved_file(fresh):
    drv, base, root = fresh[0], fresh[1], fresh[2]
    put(root, "work/vo.cif", (H.EXAMPLES / "structures" / "Si.cif").read_text())
    listed(drv, "work/vo.cif")
    open_doc(drv, "work/vo.cif")
    drv.execute_script("window.__mace.display.set(window.__mace.activeDoc(), 'atomScale', 0.37)")
    drv.execute_async_script("const d = arguments[0]; window.__mace.docprefs.flush().then(() => d(1))")
    assert _server_values(base, "work/vo.cif") == {"atomScale": 0.37}
    # Rename: the open document follows (its path) and keeps its options; the server's copy moved with it
    _rename(drv, "work/vo.cif", "vo2.cif")
    H._poll(lambda: (root / "work" / "vo2.cif").is_file(), 10)
    H.wait(drv, "return window.__mace.activeDoc().path === 'work/vo2.cif'", 10)
    assert _active_scale(drv) == ["work/vo2.cif", 0.37]
    assert _server_values(base, "work/vo2.cif") == {"atomScale": 0.37}
    assert _server_values(base, "work/vo.cif") == {}
    # Move to…: the same
    listed(drv, "work/vo2.cif")
    drv.execute_script("window.__mace.run('explorer.moveTo', {path: 'work/vo2.cif'})")
    dialog_open(drv, "fo-move")
    drv.execute_script("document.querySelector('#fo-move .fo-dir[data-dir=\"work/sub\"] input').click();"
                       "document.querySelector('#fo-move [data-r=yes]').click()")
    H._poll(lambda: (root / "work" / "sub" / "vo2.cif").is_file(), 15)
    H.wait(drv, "return window.__mace.activeDoc().path === 'work/sub/vo2.cif'", 10)
    assert _active_scale(drv) == ["work/sub/vo2.cif", 0.37]
    assert _server_values(base, "work/sub/vo2.cif") == {"atomScale": 0.37}
    # a renamed folder takes the options of the files inside it
    listed(drv, "work/sub/vo2.cif")
    _rename(drv, "work/sub", "sub2")
    H._poll(lambda: (root / "work" / "sub2" / "vo2.cif").is_file(), 10)
    assert _server_values(base, "work/sub2/vo2.cif") == {"atomScale": 0.37}
    assert _server_values(base, "work/sub/vo2.cif") == {}
    # a fresh page with an empty browser cache opens the moved file with its options
    drv.execute_script("window.__mace.closeAll(); localStorage.clear()")
    H.load(drv, base)
    open_doc(drv, "work/sub2/vo2.cif")
    H.wait(drv, "const d = window.__mace.activeDoc(); return window.__mace.display.value(d, 'atomScale') === 0.37", 10)
    (root / "work" / "sub2").rename(root / "work" / "sub")
    U.no_errors(drv)
