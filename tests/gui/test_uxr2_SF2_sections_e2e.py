"""Row 3 of UXR2-SF2b (U-011, G1-05): Expand All Sections and Collapse All Sections act on every section of the
Setup pane: the form's sections (Charged system among them) and "Options file (JSON)", which was left out on purpose
(it now opens with its file and shuts with the others), on CRYSTAL's pane and on the Quantum ESPRESSO pane. Run in
Firefox and Chromium (``MACE_GUI_BROWSER``)."""
import pytest

import guiharness as H
import p4util as U
from test_setup_code_switch import code_pane, open_setup

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

MGO = "structures/MgO.cif"
# every section head of the pane: [its name, aria-expanded]
HEADS = """return [...document.querySelectorAll('#inspector .su-sec, #inspector .sf-sec')].map((s) => {
    const h = s.matches('.su-sec') ? s.querySelector(':scope > .su-sec-h') : s.querySelector(':scope > .sf-sec-h .su-fold');
    return h ? [s.dataset.sec, h.getAttribute('aria-expanded')] : null; }).filter(Boolean)"""


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("sf2_sections")
    site = tmp / "site.toml"
    site.write_text("")
    (tmp / "pseudo").mkdir()
    a = U.start_app(tmp, width=1280, height=800, MACE_SITE_CONFIG=str(site), MACE_QE_PSEUDO_ROOT=str(tmp / "pseudo"))
    try:
        yield a
    finally:
        U.stop_app(a)


def _all(drv, act, options):
    drv.execute_script("document.querySelector(`#inspector .su-head [data-act='${arguments[0]}']`).click()", act)
    # the command acts at once: the heads and the file's rows are read right after it
    heads = drv.execute_script(HEADS)
    # the file's rows are drawn while the section is open
    shown = drv.execute_script("return !!document.querySelector(arguments[0])", options)
    return heads, shown


def test_crystal_expands_and_collapses_every_section(app):
    drv = app[0]
    U.reset(drv, 1280, 800)
    open_setup(drv, MGO)
    drv.execute_script("""const s = document.querySelector('#su-code-name');
        if (s && s.value !== s.options[0].value) { s.value = s.options[0].value; s.dispatchEvent(new Event('change', {bubbles: true})); }""")
    H.wait(drv, "return !!document.querySelector('#inspector .su-head [data-act=expandAll]') && !!document.querySelector('#inspector .su-foot')", 120)
    heads, shown = _all(drv, "expandAll", "#su-json")
    names = [h[0] for h in heads]
    assert "Advanced" in names and "charged" in names, heads
    assert all(h[1] == "true" for h in heads) and shown, (heads, shown)
    heads, shown = _all(drv, "collapseAll", "#su-json")
    assert all(h[1] == "false" for h in heads) and not shown, (heads, shown)
    _all(drv, "expandAll", "#su-json")
    U.no_errors(drv)


def test_the_quantum_espresso_pane_expands_and_collapses_every_section(app):
    drv = app[0]
    U.reset(drv, 1280, 800)
    code_pane(drv, MGO, code="qe", calc_type="SP")
    H.wait(drv, "return !!document.querySelector('#inspector .su-head [data-act=expandAll]')", 60)
    heads, shown = _all(drv, "expandAll", "#su-code-json")
    assert "Options file (JSON)" in [h[0] for h in heads] and len(heads) >= 3, heads
    assert all(h[1] == "true" for h in heads) and shown, (heads, shown)
    heads, shown = _all(drv, "collapseAll", "#su-code-json")
    assert all(h[1] == "false" for h in heads) and not shown, (heads, shown)
    _all(drv, "expandAll", "#su-code-json")
    U.no_errors(drv)
