"""FR-D-5 in a browser (Firefox and Chromium, as test_mag_k_flip_e2e runs them): Spin polarized, read-only while
Magnetic order is Nonmagnetic, has its reason (T-19) as its own tooltip and as its accessible description (words rule
9). With MACE_GUI_TABLE_OUT set, the row is captured in Light, Dark and Catppuccin Latte.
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


def test_spin_polarized_set_by_nonmagnetic_says_why_as_its_tooltip_and_description(app):  # noqa: F811
    drv = app.drv
    setup(drv, "NiO.cif")
    _choose(drv, "magnetic.order", "Nonmagnetic")
    H.wait(drv, READY, 300)
    got = H.wait(drv, """const row = document.querySelector('#inspector .sf-field[data-key="spin"]');
        const c = row && row.querySelector('input[role=switch]'); if (!c || !c.disabled) return null;
        const d = (c.getAttribute('aria-describedby') || '').split(/\\s+/).filter(Boolean)
          .map((i) => document.getElementById(i)).filter(Boolean).map((x) => x.textContent.trim()).join(' ');
        return {title: c.title, said: d}""", 60)
    assert got["title"] == texts.T19, got
    assert texts.T19 in got["said"], got
    _shots(drv, '#inspector .sf-field[data-key="spin"]', "spin-locked")
