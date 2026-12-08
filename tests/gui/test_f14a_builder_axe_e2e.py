"""FR-D-8 in a browser (Firefox; Chromium with MACE_GUI_BROWSER=chromium): the Build menu's dialogs on MgO.cif, as
the final review's delta pass opened them. The refusals' list stays a list inside its alert box (axe
aria-allowed-role, listitem), the form's headings follow the dialog's h2 (heading-order), Build Crystal's "Show all
positions" switch says its state (aria-required-attr), Point Defect's supercell radios name one group (radiogroup):
axe with wcag2a, wcag2aa and best-practice finds none of these in the dialog. With MACE_GUI_TABLE_OUT set, each
dialog is captured in Light, Dark and Catppuccin Latte.
"""
import json
import os
from pathlib import Path

import pytest

import guiharness as H
import p4util as U
from test_a11y_e2e import _close_dialogs, _theme, app, fresh  # noqa: F401

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")

RULES = {"aria-allowed-role", "heading-order", "listitem", "aria-required-attr", "radiogroup", "list"}
DIALOGS = [
    ("crystal", "build.crystal.build"),          # Build Crystal (builder_crystal.js)
    ("vacancy", "build.defect.vacancy"),         # Point Defect (builder_util.js frame)
    ("antisite", "build.defect.antisite"),
    ("slab", "build.slab"),                      # one result: New tab
    ("tube", "build.nano.tube"),                 # a generic form dialog (builder_dialog.js)
    ("chain", "build.polymer.chain"),
    ("secondary", "build.bio.secondary"),
    ("mlip", "build.screen.mlip"),               # a run dialog (builder_screen.js): Copy, Save as…
    ("rank", "build.screen.rank"),
]


def _axe(drv, sel):
    axe_mod = pytest.importorskip("axe_selenium_python")
    axe_mod.Axe(drv).inject()
    prev = drv.timeouts.script
    drv.set_script_timeout(120)
    try:
        res = drv.execute_async_script(
            "const done = arguments[arguments.length - 1];"
            f"axe.run({{include: [[{json.dumps(sel)}]]}}, {{runOnly: {{type: 'tag', values: ['wcag2a', 'wcag2aa', 'best-practice']}}}})"
            ".then((r) => done(r), (e) => done({error: String(e)}))")
    finally:
        drv.set_script_timeout(prev)
    assert "error" not in res, res
    return [(v["id"], v["impact"], [n["target"] for n in v["nodes"]][:4]) for v in res["violations"] if v["id"] in RULES]


def open_dialog(drv, command):
    """The dialog of ``command`` opened on MgO.cif and settled: its CSS selector (a grayed command skips)."""
    _close_dialogs(drv)
    _theme(drv, "light")
    U.open_doc(drv, "structures/MgO.cif")
    reason = drv.execute_script("return window.__mace.menuReason ? window.__mace.menuReason(arguments[0]) : ''", command)
    if reason:
        pytest.skip(f"{command} is grayed here: {reason}")
    drv.execute_script("window.__mace.run(arguments[0])", command)
    H.wait(drv, "return !!document.querySelector('dialog.builder-dialog[open], dialog.dlg-panel[open]')", 60)
    # settled: the dialog's markup the same on three polls in a row (its form, first preview and refusals drawn)
    drv.execute_script("window.__l188 = {n: 0, h: ''}")
    H.wait(drv, """const d = [...document.querySelectorAll('dialog[open]')].pop(), h = d ? d.innerHTML : '';
        const s = window.__l188; s.n = h === s.h ? s.n + 1 : 0; s.h = h; return s.n >= 3""", 60)
    return drv.execute_script("const d = [...document.querySelectorAll('dialog[open]')].pop(); return '#' + CSS.escape(d.id)")


def shots(drv, sel, label):
    out = os.environ.get("MACE_GUI_TABLE_OUT")
    if not out:
        return
    for t in ("light", "dark", "catppuccin-latte"):
        _theme(drv, t)
        drv.execute_script("return new Promise((ok) => requestAnimationFrame(() => requestAnimationFrame(ok)))")
        drv.find_element("css selector", sel).screenshot(str(Path(out) / f"bld-{label}-{t}-{drv.name}.png"))
    _theme(drv, "light")


@pytest.mark.parametrize("label,command", DIALOGS, ids=[d[0] for d in DIALOGS])
def test_a_builder_dialog_passes_axe(fresh, label, command):  # noqa: F811
    drv = fresh[0]
    try:
        sel = open_dialog(drv, command)
        found = _axe(drv, sel)
        shots(drv, sel, label)
    finally:
        _close_dialogs(drv)
    assert not found, found
