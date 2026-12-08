"""U-187 (UXR-G3 G3-45), in Firefox and Chromium: an input file's Structure / Text switch left a second tab
("Si_sp.d12 · text") after Structure → Text → Structure. Now Text shows the text in the structure's place in the strip
and Structure closes it again: one tab per file. A text the user opened himself (the Explorer's Open as Text) stays,
marked "· text" while both are open (LIV-SPEC D8)."""
import pytest

import guiharness as H

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")

DECK = "outputs/Si_sp.d12"
TABS = "return [...document.querySelectorAll('#doc-tabs .doc-tab .t')].map((t) => t.textContent.trim())"
DOCS = "return window.__mace.docs().filter((d) => d.title === arguments[0].split('/').pop()).map((d) => d.kind)"


@pytest.fixture(scope="module", params=["firefox", "chromium"])
def drv(request, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("o2switch")
    root = H.examples_copy(tmp)
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_TEST_HOOKS="1")
    d = None
    try:
        d = H.browser(request.param, width=1280, height=800)
        d.set_script_timeout(120)
        H.load(d, base)
        yield d
    finally:
        if d is not None:
            d.quit()
        proc.terminate()
        proc.wait(timeout=15)


def start(drv):
    drv.execute_script("window.__mace.closeAll()")
    drv.execute_async_script("const done = arguments[2]; window.__mace.open(arguments[0]).then(() => window.__mace.open(arguments[1])).then(() => done(1), () => done(0))",
                             "structures/MgO.cif", DECK)
    H.wait(drv, "const d = window.__mace.doc(); return d && d.kind === 'structure' && d.path === arguments[0] && !!document.querySelector('#tab-structure .doc-as:not([hidden])')", 60, DECK)


def test_structure_text_structure_leaves_one_tab(drv):
    start(drv)
    assert drv.execute_script(TABS) == ["MgO.cif", "Si_sp.d12"]
    drv.execute_script("document.querySelector('#tab-structure .doc-as [data-as=text]').click()")
    H.wait(drv, "const d = window.__mace.doc(); return d && d.kind === 'text' && d.srcPath === arguments[0]", 30, DECK)
    # the text in the structure's place: right after MgO.cif, the structure behind it
    assert drv.execute_script(TABS) == ["MgO.cif", "Si_sp.d12 · text", "Si_sp.d12"], drv.execute_script(TABS)
    drv.execute_script("document.querySelector('#tab-text .doc-as [data-as=structure]').click()")
    H.wait(drv, "const d = window.__mace.doc(); return d && d.kind === 'structure' && d.path === arguments[0]", 30, DECK)
    H.wait(drv, f"return ({DOCS[7:]}).length === 1", 10, DECK)
    assert drv.execute_script(DOCS, DECK) == ["structure"]
    assert drv.execute_script(TABS) == ["MgO.cif", "Si_sp.d12"], drv.execute_script(TABS)
    assert not H.errors(drv), H.errors(drv)


def test_a_text_opened_from_the_explorer_stays(drv):
    start(drv)
    drv.execute_script("window.__mace.openAsText(arguments[0])", DECK)
    H.wait(drv, "const d = window.__mace.doc(); return d && d.kind === 'text' && d.srcPath === arguments[0]", 30, DECK)
    drv.execute_script("document.querySelector('#tab-text .doc-as [data-as=structure]').click()")
    H.wait(drv, "const d = window.__mace.doc(); return d && d.kind === 'structure' && d.path === arguments[0]", 30, DECK)
    assert sorted(drv.execute_script(DOCS, DECK)) == ["structure", "text"]
    assert "Si_sp.d12 · text" in drv.execute_script(TABS)
    assert not H.errors(drv), H.errors(drv)
