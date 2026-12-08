"""UXR2-SF3b row 3: the first step form drawn in New Workflow loads Setup's form code (schema_form.js) and then draws
only its own host: the section around it is not drawn again, so a control of the step that is already in use (the
TRANSPORT step's relaxation-time list, the TAU test's `select[data-relax='mode']`) is never replaced under the user.
A deck start (SP -> BAND -> DOSS -> TRANSPORT), TRANSPORT (step 4) the first form opened after the SP deck's."""
import pytest

import guiharness as H
from test_workflow_builder_tau_e2e import _click, _seq, _set, app  # noqa: F401  (the fixture)

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")

# from the click on: every replacement of an element holding the relaxation-time list, and the list's first element
WATCH = r"""
const d = Object.getOwnPropertyDescriptor(Element.prototype, 'innerHTML');
const w = window.__relaxWatch = {t0: performance.now(), first: null, el: null, replaced: 0};
Object.defineProperty(Element.prototype, 'innerHTML', {configurable: true, get() { return d.get.call(this); },
  set(v) { if (this.querySelector && this.querySelector("select[data-relax='mode']")) w.replaced += 1; return d.set.call(this, v); }});
new MutationObserver(() => {
  const e = document.querySelector("select[data-relax='mode']");
  if (w.el === null && e) { w.el = e; w.first = performance.now(); }
}).observe(document.body, {childList: true, subtree: true});
return true;"""


def test_the_first_form_drawn_replaces_no_control_of_its_step(app):
    drv = app
    drv.execute_script("window.__mace.run('explorer.workflow', {dir: 'decks'})")
    H.wait(drv, "const s = window.__maceWfBuilder && window.__maceWfBuilder.state(); return s && s.inputs && s.inputs.files.length === 1", 60)
    _click(drv, "[data-act='next']")
    H.wait(drv, "return window.__maceWfBuilder.state().sec === 1")
    for t in ("BAND", "DOSS", "TRANSPORT"):
        _set(drv, "#wfb-add", t)
        H.wait(drv, f"return window.__maceWfBuilder.state().draft.sequence.includes({t!r})")
    assert _seq(drv) == ["SP", "BAND", "DOSS", "TRANSPORT"]
    _click(drv, "[data-act='next']")
    H.wait(drv, "return window.__maceWfBuilder.state().sec === 2")
    assert not drv.execute_script("return document.querySelector('.sf-form')"), "a form was drawn before TRANSPORT's"
    drv.execute_script(WATCH)
    _click(drv, "[data-form='TRANSPORT_4']")
    H.wait(drv, "const s = window.__maceWfBuilder.state(); return !s.formBusy.TRANSPORT_4 && window.__relaxWatch.el "
                "&& document.querySelector(\".wfb-form[data-step='TRANSPORT_4'] .sf-form\")", 180)
    # the form code is loaded and drawn; a later redraw of the section would come at once (a promise callback)
    H.wait(drv, "return performance.now() - window.__relaxWatch.first > 3000", 30)
    got = drv.execute_script("const w = window.__relaxWatch; return {replaced: w.replaced, attached: w.el.isConnected}")
    assert got == {"replaced": 0, "attached": True}, got
