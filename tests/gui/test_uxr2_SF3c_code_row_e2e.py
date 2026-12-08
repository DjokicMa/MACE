"""UXR2-SF3c row 8 (round 229 item 9): the Code row of the Calculation Setup pane is a stable hook. It is one element
with the id ``su-code-row`` that holds, after the code menu, an empty ``<span class="code-row-extra"></span>`` (a
later package fills it), on CRYSTAL's pane and on another code's pane alike. Run in Firefox and Chromium
(``MACE_GUI_BROWSER``)."""
import pytest

import guiharness as H
import p4util as U
from test_setup_code_switch import open_setup, pick

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

MGO = "structures/MgO.cif"
HOOK = """const r = document.getElementById('su-code-row'); if (!r) return null;
  const s = r.querySelector(':scope > select#su-code-name'), x = r.querySelector(':scope > span.code-row-extra');
  if (x && !x.childNodes.length) return null;     // UXR2-CF2 fills the hook: What This Build Runs… (code_switch.js)
  return {rows: document.querySelectorAll('#su-code-row').length, menu: !!s, extra: !!x,
          hook: x ? [...x.childNodes].map((c) => c.textContent).join('|') : null,
          after: !!(s && x && (s.compareDocumentPosition(x) & Node.DOCUMENT_POSITION_FOLLOWING))}"""


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("sf3c_code_row")
    site = tmp / "site.toml"
    site.write_text("")
    (tmp / "pseudo").mkdir()
    a = U.start_app(tmp, width=1280, height=800, MACE_SITE_CONFIG=str(site), MACE_QE_PSEUDO_ROOT=str(tmp / "pseudo"))
    try:
        yield a
    finally:
        U.stop_app(a)


def test_the_code_row_is_one_element_with_an_empty_hook(app):
    drv = app[0]
    U.reset(drv, 1280, 800)
    open_setup(drv, MGO)
    want = {"rows": 1, "menu": True, "extra": True, "hook": "What This Build Runs…", "after": True}
    assert H.wait(drv, HOOK, 60) == want
    # another code's pane keeps the same row
    pick(drv, "#su-code-name", "qe")
    H.wait(drv, "return !!document.querySelector('#inspector .su-code-foot')", 120)
    assert H.wait(drv, HOOK, 60) == want
