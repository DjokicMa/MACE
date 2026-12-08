"""Row 2 of UXR2-SF2b (U-010, G1-03): the preview tab's header and Setup's footer say the same thing about one deck.
CRYSTAL's previewed deck reads current after Preview and after Write Input (its header said "Out of date" always:
CRYSTAL's result carries the command's ``argv`` too, and the header read it as another code's command); after a
changed row (Live off) the header and the footer both say it is out of date; another code's input (a ``.pwi``
preview) reads "Out of date" once the pane is back on CRYSTAL; and the old deck beside a refused preview (MgO.cif,
Dimensionality SLAB: the CLI writes no deck) reads "Out of date". Run in Firefox and Chromium (``MACE_GUI_BROWSER``)."""
import pytest

import guiharness as H
import p4util as U
import setup_dom as D
from test_setup_code_switch import CMD, code_pane, open_setup

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

MGO = "structures/MgO.cif"
IDLE = """const s = window.__mace.setup.state(); return !!s && !!s.result && !s.busy && !s.pendingRun"""
# the deck document of the open structure: its title and the preview tab's header (shown when it is the active tab)
HEADER = """const n = document.getElementById('text-note'), t = document.getElementById('tab-text');
    return {note: n ? n.textContent : null, stale: !!t && t.classList.contains('stale'), title: (window.__mace.activeDoc() || {}).title}"""


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("sf2_preview_state")
    site = tmp / "site.toml"
    site.write_text("")
    (tmp / "pseudo").mkdir()
    a = U.start_app(tmp, width=1280, height=800, MACE_SITE_CONFIG=str(site), MACE_QE_PSEUDO_ROOT=str(tmp / "pseudo"))
    try:
        yield a
    finally:
        U.stop_app(a)


def _tab(drv, title):
    """Make the document tab titled ``title`` the active one (a click on it)."""
    H.wait(drv, """return [...document.querySelectorAll('#doc-tabs .doc-tab')].some((t) => (t.querySelector('.t') || t).textContent.trim() === arguments[0])""", 30, title)
    drv.execute_script("""[...document.querySelectorAll('#doc-tabs .doc-tab')].find((t) => (t.querySelector('.t') || t).textContent.trim() === arguments[0]).click()""", title)
    H.wait(drv, "return (window.__mace.activeDoc() || {}).title === arguments[0]", 30, title)


def _deck(drv, deck):
    """The header of the deck document titled ``deck`` (made active), then the structure active again."""
    name = drv.execute_script("const d = window.__mace.activeDoc(); return d.title")
    _tab(drv, deck)
    got = drv.execute_script(HEADER)
    _tab(drv, name)
    return got


def _preview(drv):
    """Preview (explicit: the deck document opens), its title."""
    drv.execute_script("window.__mace.run('calc.preview')")
    return H.wait(drv, "const d = window.__mace.activeDoc(); return !!d && !!d.deck && d.title", 120)


def _live(drv, on):
    drv.execute_script("""const b = document.getElementById('su-auto'); if (b && b.checked !== arguments[0]) b.click();""", on)


def _crystal(drv, calc="OPT"):
    U.reset(drv, 1280, 800)
    open_setup(drv, MGO)
    drv.execute_script("""const s = document.querySelector('#su-code-name');
        if (s && s.value !== s.options[0].value) { s.value = s.options[0].value; s.dispatchEvent(new Event('change', {bubbles: true})); }""")
    H.wait(drv, "return !!document.querySelector('#inspector .su-foot')", 120)
    H.wait(drv, IDLE, 120)
    if drv.execute_script("return window.__mace.setup.state().calc") != calc:
        drv.execute_script("document.querySelector(`#inspector .su-calc [data-calc='${arguments[0]}']`).click()", calc)
        H.wait(drv, IDLE + " && s.calc === arguments[0]", 120, calc)


def test_crystal_s_deck_reads_current_after_preview_and_write_input(app):
    drv = app[0]
    _crystal(drv)
    _live(drv, True)
    deck = _preview(drv)
    got = drv.execute_script(HEADER)
    assert got["title"] == deck and got["note"] and "Out of date" not in got["note"] and not got["stale"], got
    # Write Input: the deck written is the one previewed
    U.open_doc(drv, MGO)
    H.wait(drv, IDLE, 120)
    drv.execute_script("document.querySelector('#inspector [data-act=writeNow]').click()")
    H.wait(drv, "const s = window.__mace.setup.state(); return !!s.saved && !s.busy", 180)
    got = _deck(drv, deck)
    assert "Out of date" not in got["note"] and not got["stale"], got
    assert "Deck matches these settings" in drv.find_element("id", "su-state").text
    U.no_errors(drv)


def test_a_changed_row_reads_out_of_date_in_the_header_and_the_footer(app):
    drv = app[0]
    _crystal(drv)
    _live(drv, True)
    deck = _preview(drv)
    U.open_doc(drv, MGO)
    H.wait(drv, IDLE, 120)
    _live(drv, False)
    try:
        drv.execute_script(D.SET, "functional", "PBE0")
        H.wait(drv, IDLE + " && s.answers && s.answers.functional === 'PBE0'", 120)
        assert "Preview is out of date" in drv.find_element("id", "su-state").text
        got = _deck(drv, deck)
        assert got["note"].startswith("Out of date") and got["stale"], got
    finally:
        _live(drv, True)
    U.no_errors(drv)


def test_another_code_s_input_reads_out_of_date_back_on_crystal(app):
    drv = app[0]
    _crystal(drv, "SP")
    _live(drv, False)
    try:
        code_pane(drv, MGO, code="lammps", calc_type="SP")
        H.wait(drv, CMD, 120)
        drv.execute_script("document.querySelector('#inspector [data-cs=preview]').click()")
        H.wait(drv, "const s = document.getElementById('su-code-status'); return s && s.textContent.startsWith('Preview of ')", 300)
        name = drv.execute_script("const d = window.__mace.activeDoc(); return d && d.deck ? d.title : null")
        assert name and not name.endswith(".d12"), name
        U.open_doc(drv, MGO)
        drv.execute_script("""const s = document.querySelector('#su-code-name'); s.value = s.options[0].value;
            s.dispatchEvent(new Event('change', {bubbles: true}));""")
        H.wait(drv, "return !!document.querySelector('#inspector .su-foot')", 120)
        _tab(drv, name)
        got = drv.execute_script(HEADER)
        assert got["note"].startswith("Out of date") and got["stale"], got
    finally:
        U.open_doc(drv, MGO)
        _live(drv, True)
    U.no_errors(drv)


def test_the_old_deck_beside_a_refused_preview_reads_out_of_date(app):
    drv = app[0]
    _crystal(drv)
    _live(drv, True)
    deck = _preview(drv)
    U.open_doc(drv, MGO)
    H.wait(drv, IDLE, 120)
    drv.execute_script(D.SET, "dimensionality", "SLAB")
    H.wait(drv, IDLE + " && s.answers && s.answers.dimensionality === 'SLAB' && !s.stale && !s.result.deck", 180)
    assert "The CLI wrote no deck" in drv.find_element("id", "su-state").text
    got = _deck(drv, deck)
    assert got["note"].startswith("Out of date") and got["stale"], got
    U.no_errors(drv)
