"""UXR2-FIX10b row b1, in the browser MACE_GUI_BROWSER names (Firefox, then Chromium), at 1280x800: the workflow
view (UXR2-f's fixture: perovskites with a failed and a not-submitted step, Clone grayed with its reason) has no
aria-describedby that names a missing element, its details are description lists of a term and its value (axe-core's
dlitem), and its list of workflows carries no role axe reports as not allowed (aria-allowed-role), in Light and Dark.
The grayed button's reason stays its tooltip."""
import os

import pytest

import test_uxr2_f_view_e2e as F

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")

BROWSER = "chromium" if os.environ.get("MACE_GUI_BROWSER", "firefox").startswith("chrom") else "firefox"
RULES = ("dlitem", "aria-valid-attr-value", "aria-allowed-role")
MISSING = """return [...document.querySelectorAll('#workflow-host [aria-describedby]')].filter((e) =>
  e.getAttribute('aria-describedby').split(/\\s+/).some((id) => !document.getElementById(id))).map((e) => e.outerHTML.slice(0, 120))"""


@pytest.fixture
def app(tmp_path):
    a = F._start(tmp_path, BROWSER)
    try:
        yield a
    finally:
        F._stop(a)


def test_the_workflow_view_passes_axe_in_both_themes(app):
    drv = app["drv"]
    F._open(drv, f"perov::{F.WID}")
    clone = drv.execute_script("const b = document.querySelector('button[data-wact=clone]'); return b && [b.disabled, b.title]")
    assert clone and clone[0] and clone[1], clone
    assert drv.execute_script(MISSING) == []
    for t in ("light", "dark"):
        F._theme(drv, t)
        found = F._axe(drv, "#workflow-host", all_impacts=True)
        assert [f for f in found if f[0] in RULES] == [], (t, found)
        assert drv.execute_script(F.CONTRAST, "#workflow-host") == [], t
    F._theme(drv, "light")
    # the details: one term and its value in each list; the list of workflows still a <ul> of <li>
    pairs = drv.execute_script("return [...document.querySelectorAll('.wfv-meta dl')].map((d) => [...d.children].map((c) => c.tagName).join(','))")
    assert len(pairs) >= 5 and set(pairs) == {"DT,DD"}, pairs
    assert drv.execute_script("const l = document.querySelector('.wfv-list ul');"
                              " return [l.hasAttribute('role'), [...l.children].every((c) => c.tagName === 'LI')]") == [False, True]
    assert not drv.execute_script("return window.__maceErrors || []")
