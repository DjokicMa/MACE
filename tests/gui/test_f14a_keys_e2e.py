"""FR-D-3 in a browser (Firefox; Chromium with MACE_GUI_BROWSER=chromium), on the example suite's database as
test_uxr2_h2_material_e2e builds it, at 1280 x 800: a material run in two codes (NiO, CrI3) keeps the calculation
type and the method of "Other methods" apart (app.css's kv cells had no side padding), each value on one line, and
the table inside its card. With MACE_GUI_TABLE_OUT set, the Key results card is captured in Light, Dark and
Catppuccin Latte.
"""
import os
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

def _two_code_material(root):
    from mace.gui import db as gdb
    from mace.properties import rows as R
    for mid in ("NiO", "CrI3"):
        try:
            keys = gdb.read(root / DB, lambda conn: R.key_results(conn, mid))
        except Exception:  # boundary: a material the suite does not hold
            continue
        if any(not r["primary"] for r in keys["rows"]):
            return mid
    return None


def test_other_methods_keep_their_columns_apart_inside_the_card(app):  # noqa: F811
    drv, root = app[0], app[2]
    mid = _two_code_material(root)
    if mid is None:
        pytest.skip("the example suite holds no material run in two codes")
    _open(drv)
    _material(drv, mid)
    drv.execute_script("const d = document.querySelector('#tab-db .dbm-other'); d.open = true; d.scrollIntoView({block: 'center'})")
    got = drv.execute_script("""const card = document.querySelector('#tab-db .dbm-card').getBoundingClientRect();
      // one line: the text's boxes start within half a line of each other (a smaller note has its own top)
      const lines = (el) => { const g = document.createRange(); g.selectNodeContents(el);
        const tops = [...g.getClientRects()].map((x) => x.top), lh = parseFloat(getComputedStyle(el).fontSize) || 14;
        return Math.max(...tops) - Math.min(...tops) < lh * 0.6 ? 1 : 2; };
      return [...document.querySelectorAll('#tab-db .dbm-keys-other tr')].map((tr) => {
        const b = tr.querySelector('.dbm-kt button').getBoundingClientRect(), s = tr.querySelector('.dbm-src');
        const g = document.createRange(); g.selectNodeContents(s); const first = [...g.getClientRects()][0];
        return {gap: Math.round(first.left - b.right), value: lines(tr.querySelector('td.num')),
          right: Math.round(tr.closest('table').getBoundingClientRect().right - card.right), text: tr.innerText};
      })""")
    assert got, "no other-method rows"
    for r in got:
        assert r["gap"] >= 6, r
        assert r["value"] == 1, r
        assert r["right"] <= 1, r
    out = os.environ.get("MACE_GUI_TABLE_OUT")
    if out:
        for t in ("light", "dark", "catppuccin-latte"):
            drv.execute_script("window.__mace.settings.set('theme', arguments[0])", t)
            H.wait(drv, "return (document.documentElement.dataset.theme || 'light') === arguments[0]", 10, t)
            drv.execute_script("return new Promise((ok) => requestAnimationFrame(() => requestAnimationFrame(ok)))")
            drv.find_element("css selector", "#tab-db .dbm-card").screenshot(str(Path(out) / f"keys-{t}-{drv.name}.png"))
        drv.execute_script("window.__mace.settings.set('theme', 'light')")
    U.no_errors(drv)
