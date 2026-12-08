"""FR-D-6 in a browser (Firefox; Chromium with MACE_GUI_BROWSER=chromium), on the example suite's database as
test_uxr2_h2_material_e2e builds it, at 1280 x 800: the Database view's grayed Back, Forward and Compare give their
reason as their tooltip and their accessible description (words rule 9); the final review's grayed audit finds
nothing on the table or the Material page.
"""
import sys
from pathlib import Path

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_uxr2_h1_explorer_e2e import _open  # noqa: E402
from test_uxr2_h2_material_e2e import DB, _material, app  # noqa: E402,F401

# the final review's grayed audit (FR-D's method, common section 7 rule 9): a grayed control without its reason as
# both its tooltip and its description
GRAYED = """const out = []; const root = document.querySelector(arguments[0]); if (!root) return out;
  const said = (c) => { const ids = (c.getAttribute('aria-describedby') || '').split(/\\s+/).filter(Boolean);
    return ids.map((i) => document.getElementById(i)).filter(Boolean).map((x) => x.textContent.trim()).join(' '); };
  for (const c of root.querySelectorAll('button, select, input, textarea, [role=button], [role=radio], [role=option], [role=checkbox]')) {
    if (c.offsetParent === null) continue;
    const off = c.disabled || c.getAttribute('aria-disabled') === 'true'; if (!off) continue;
    const t = (c.title || '').trim(), d = said(c);
    const lab = (c.getAttribute('aria-label') || c.textContent || c.name || c.id || '').trim().slice(0, 60);
    if (!t || !d) out.push([lab, t, d]);
  }
  return out;"""


def test_grayed_back_forward_and_compare_say_why(app):  # noqa: F811
    drv = app[0]
    _open(drv)
    found = drv.execute_script(GRAYED, "#tab-db")
    assert not found, found                                  # the table: Back and Forward grayed
    _material(drv)
    found = drv.execute_script(GRAYED, "#tab-db")
    assert not found, found                                  # the Material page: Forward and Compare grayed
    nav = drv.execute_script("""const f = document.querySelector('#tab-db .dbx-fwd'), b = document.querySelector('#tab-db .dbx-back');
      return {fwd: [f.disabled, f.title], back: [b.disabled, b.title, b.getAttribute('aria-describedby')]}""")
    assert nav["fwd"] == [True, "There is no later view to go forward to."], nav
    assert nav["back"] == [False, "Back (Alt+Left)", None], nav
    drv.execute_script("window.__mace.dbView.back()")
    H.wait(drv, "return !document.querySelector('#tab-db .dbx-fwd').disabled", 10)
    nav = drv.execute_script("""const f = document.querySelector('#tab-db .dbx-fwd'), b = document.querySelector('#tab-db .dbx-back');
      return {fwd: [f.disabled, f.title, f.getAttribute('aria-describedby')], back: [b.disabled, b.title]}""")
    assert nav["fwd"] == [False, "Forward (Alt+Right)", None], nav
    assert nav["back"] == [True, "There is no earlier view to go back to."], nav
    U.no_errors(drv)
