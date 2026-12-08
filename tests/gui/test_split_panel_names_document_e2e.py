"""With the editor split, each group's bottom panel speaks of its own document, and its empty line says which: two
structures side by side read "No build record: MgO.cif is a structure." and "No build record: NaCl.cif is a
structure.", not the same sentence twice (the panel's own label is cut behind its tab strip at 1280 wide). With one
group the line keeps its short form, "No build record: this is a structure.", however many documents are open.
Through the real `mace gui` child process in Firefox and Chromium at 1280x800.

Sources of the expected values (V2): the panel's thing ("build record") and the document's kind word ("a
structure") are the panel context's own (shell.js registers the Build tab; panelctx.js nounOf); the names are the
two example files the test opens."""
import pytest

import guiharness as H

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")

LEFT, RIGHT = "structures/MgO.cif", "structures/NaCl.cif"
SIDE = "document.querySelector('#group-side iframe').contentWindow"
# the active bottom pane's empty line in this page (null: the pane is not empty)
HEAD = ("const p = arguments[0] ? %s.document : document; const e = p.querySelector('#bottom .bottom-pane.active.pc-empty .pc-ph-t');"
        " return e ? e.textContent : null" % SIDE)
BUILD = "const p = arguments[0] ? %s.document : document; p.querySelector('.bottom-tab[data-bottom=\"build\"]').click()" % SIDE


@pytest.fixture(params=["firefox", "chromium"])
def drv(request, tmp_path):
    root = H.examples_copy(tmp_path)
    proc, base, _ = H.start_server(root, tmp_path / "xdg", MACE_GUI_TEST_HOOKS="1", MACE_GUI_NO_WARMUP="1")
    d = None
    try:
        d = H.firefox(1280, 800) if request.param == "firefox" else H.chromium(1280, 800)
        H.load(d, base)
        yield d
    finally:
        if d is not None:
            d.quit()
        proc.terminate()
        proc.wait(timeout=15)


def _open(drv, path):
    drv.execute_async_script("const done = arguments[1]; window.__mace.open(arguments[0]).then(() => done())", path)
    H.wait(drv, "const d = window.__mace.activeDoc(); return !!d && d.path === arguments[0]", 60, path)


def _head(drv, side=False):
    return H.wait(drv, HEAD, 30, side)


def test_each_groups_empty_panel_names_its_document(drv):
    _open(drv, LEFT)
    _open(drv, RIGHT)
    drv.execute_script(BUILD, False)
    # one group, two documents: the short form
    assert _head(drv) == "No build record: this is a structure."
    drv.execute_script("window.__mace.run('view.splitRight')")
    H.wait(drv, f"const w = {SIDE}; return !!(w && w.__macePane && w.__macePane.docs().some((d) => d.path === arguments[0]))",
           60, RIGHT)
    H.wait(drv, f"const w = {SIDE}; return !!w.document.querySelector('.bottom-tab[data-bottom=\"build\"]')", 30)
    drv.execute_script(BUILD, True)
    H.wait(drv, "const d = window.__mace.activeDoc(); return !!d && d.path === arguments[0]", 30, LEFT)
    want = {"left": "No build record: MgO.cif is a structure.", "right": "No build record: NaCl.cif is a structure."}
    try:  # each page applies its panels on its own frame: both lines settled, or the assertion below says what is there
        H.wait(drv, f"const f = new Function({HEAD!r}); return f(false) === arguments[0] && f(true) === arguments[1]",
               30, want["left"], want["right"])
    except Exception:
        pass
    got = {"left": _head(drv), "right": _head(drv, True)}
    assert got == want, got
    assert not H.errors(drv), H.errors(drv)
