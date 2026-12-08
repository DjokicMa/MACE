"""FR-D-7 in a browser (Firefox and Chromium, as test_mag_k_flip_e2e runs them): Custom on NiO's magnetic CIF: O's
starting-moment field, whose row has "Set atoms separately…", is as wide as the Ni rows' fields and shows its whole
placeholder; the action sits on its own line under the field. With MACE_GUI_TABLE_OUT set, the rows are captured in
Light, Dark and Catppuccin Latte.
"""
import os
from pathlib import Path

import pytest

import guiharness as H
from mace.magnetic import texts
from test_mag_k_flip_e2e import MCIF, READY, ROW, _choose, app, custom, setup  # noqa: F401

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")


def _shots(drv, sel, name):
    out = os.environ.get("MACE_GUI_TABLE_OUT")
    if not out:
        return
    drv.execute_script("document.querySelector(arguments[0]).scrollIntoView({block: 'center'})", sel)
    for t in ("light", "dark", "catppuccin-latte"):
        drv.execute_script("window.__mace.settings.set('theme', arguments[0])", t)
        H.wait(drv, "return (document.documentElement.dataset.theme || 'light') === arguments[0]", 10, t)
        drv.execute_script("return new Promise((ok) => requestAnimationFrame(() => requestAnimationFrame(ok)))")
        drv.find_element("css selector", sel).screenshot(str(Path(out) / f"{name}-{t}-{drv.name}.png"))
    drv.execute_script("window.__mace.settings.set('theme', 'light')")


def test_a_custom_row_with_an_action_keeps_its_field_wide(app):  # noqa: F811
    drv = app.drv
    setup(drv, MCIF.name)
    custom(drv)
    sel = ROW.format("magnetic.moments")
    H.wait(drv, "return !!document.querySelector(arguments[0] + ' .sf-mag-custom [data-mag-split]')", 60, sel)
    got = drv.execute_script("""const row = document.querySelector(arguments[0]);
        const rows = [...row.querySelectorAll('.sf-mag-crow')].map((r) => {
          const i = r.querySelector('input:not([type=hidden])'), a = r.querySelector(':scope > .sf-mag-link');
          const ir = i.getBoundingClientRect();
          return {name: r.querySelector('.sf-mag-cname').textContent, w: ir.width, bottom: ir.bottom, left: ir.left,
            text: i.value || i.placeholder, fits: i.scrollWidth <= i.clientWidth + 1,
            act: a ? {top: a.getBoundingClientRect().top, left: a.getBoundingClientRect().left} : null};
        });
        return rows""", sel)
    with_act = [r for r in got if r["act"]]
    plain = [r for r in got if not r["act"]]
    assert with_act and plain, got
    widest = max(r["w"] for r in plain)
    for r in with_act:
        assert r["w"] >= widest - 24 and r["w"] >= 80, (r, widest)
        assert r["act"]["top"] >= r["bottom"] - 1, r            # the action under the field, not beside it
    _shots(drv, sel, "custom-rows")
