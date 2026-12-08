"""FR-D-9 in a browser (Firefox; Chromium with MACE_GUI_BROWSER=chromium): the Build menu's dialogs on MgO.cif. Every
grayed control of the dialog gives its reason as its tooltip and its accessible description (the final review's
grayed audit: Create, Run, Copy, Save as…, New tab, This structure, Point Defect's multipliers and empty lists, Build
Crystal's Add Atom, Expand to P1, Use a Subgroup… and its empty list), and no list is under 48 px wide (Antisite's
element list).
"""
import pytest

import guiharness as H
import p4util as U
from test_a11y_e2e import _close_dialogs, app, fresh  # noqa: F401
from test_f14a_builder_axe_e2e import DIALOGS, open_dialog

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")

GRAYED = """const out = []; const root = document.querySelector(arguments[0]); if (!root) return out;
  const said = (c) => { const ids = (c.getAttribute('aria-describedby') || '').split(/\\s+/).filter(Boolean);
    return ids.map((i) => document.getElementById(i)).filter(Boolean).map((x) => x.textContent.trim()).join(' '); };
  for (const c of root.querySelectorAll('button, select, input, textarea, [role=button], [role=radio], [role=option], [role=checkbox]')) {
    if (c.offsetParent === null) continue;
    const off = c.disabled || c.getAttribute('aria-disabled') === 'true'; if (!off) continue;
    const t = (c.title || '').trim(), d = said(c);
    const lab = (c.getAttribute('aria-label') || c.textContent || c.name || c.id || '').trim().slice(0, 60);
    if (!t || !d) out.push([lab, t ? 'title only' : d ? 'description only' : 'no title, no description']);
  }
  return out;"""


@pytest.mark.parametrize("label,command", DIALOGS, ids=[d[0] for d in DIALOGS])
def test_a_builder_dialog_says_why_each_control_is_grayed(fresh, label, command):  # noqa: F811
    drv = fresh[0]
    try:
        sel = open_dialog(drv, command)
        grayed = drv.execute_script(GRAYED, sel)
        narrow = drv.execute_script("""return [...document.querySelectorAll(arguments[0] + ' select')].filter((s) => s.offsetParent !== null
            && s.getBoundingClientRect().width < 48).map((s) => [s.getAttribute('aria-label') || s.name, Math.round(s.getBoundingClientRect().width)])""", sel)
    finally:
        _close_dialogs(drv)
    assert not grayed, grayed
    assert not narrow, narrow


def test_antisite_s_element_list_is_wide_enough(fresh):  # noqa: F811
    """Antisite's "Element on the site" list, shown once the structure has two elements: 48 px at least."""
    drv = fresh[0]
    _close_dialogs(drv)
    U.open_doc(drv, "structures/MgO.cif")
    try:
        drv.execute_script("window.__mace.run('build.defect.antisite')")
        w = H.wait(drv, """const s = document.querySelector('dialog.builder-dialog[open] select[data-k=anti]');
            return s && !s.hidden && s.offsetParent !== null ? s.getBoundingClientRect().width : null""", 60)
    finally:
        _close_dialogs(drv)
    assert w >= 48, w
