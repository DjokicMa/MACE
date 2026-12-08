"""A later step's Spin polarized row in the New Workflow dialog (1.1.6): inherited from the step before with
its spin treatment shown, switched off for the SP step only (the row says it starts from a fresh guess), Reset
goes back, and the projected SP deck in the review has no SPIN and says so in its title."""
import pytest

import guiharness as H
import setup_dom as D
from test_workflow_builder_step_options_e2e import _click, _line, app  # noqa: F401  (the fixture)

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")

SWITCH = D.wfb_control("SP_2", "spin")
NOTE = f"{D.wfb_field('SP_2', 'spin')} [data-part='field-note']"


def test_sp_spin_overrides_the_parents(app):
    drv = app["drv"]
    drv.execute_script("window.__mace.run('explorer.workflow', {dir: 'cifs'})")
    H.wait(drv, "const s = window.__maceWfBuilder && window.__maceWfBuilder.state(); return s && s.inputs && s.inputs.files.length === 2", 60)
    _click(drv, "[data-act='next']")
    _click(drv, "[data-template='opt_sp']")
    H.wait(drv, "return document.querySelectorAll('.wfb-chain .wfb-node').length === 2")
    _click(drv, "[data-act='next']")
    _click(drv, "[data-form='SP_2']")
    H.wait(drv, f"return document.querySelector({SWITCH!r})", 120)
    # inherited, shown as the spin treatment, and not locked
    assert drv.execute_script(f"const e = document.querySelector({SWITCH!r}); return !e.disabled && e.checked")
    assert _line(drv, "SP_2", "spin") == "spin-polarized · inherited from OPT (step 1)", _line(drv, "SP_2", "spin")
    _click(drv, SWITCH)
    H.wait(drv, "const s = window.__maceWfBuilder.state(); return !s.formBusy.SP_2 && s.draft.steps.SP_2 && s.draft.steps.SP_2.answers.spin === 'No'", 120)
    H.wait(drv, f"return document.querySelector({NOTE!r})", 120)
    assert _line(drv, "SP_2", "spin").startswith("No · yours (default: spin-polarized · inherited from OPT (step 1))"), _line(drv, "SP_2", "spin")
    assert drv.execute_script(f"return document.querySelector({NOTE!r}).textContent") == "starts from a fresh guess: the parent's wavefunction is spin-polarized"
    # Reset goes back to the inherited value
    _click(drv, f"{D.wfb_field('SP_2', 'spin')} .sf-reset")
    H.wait(drv, "const s = window.__maceWfBuilder.state(); return !s.formBusy.SP_2 && !('spin' in s.draft.steps.SP_2.answers)", 120)
    H.wait(drv, f"const e = document.querySelector({SWITCH!r}); return e && e.checked", 60)
    assert _line(drv, "SP_2", "spin") == "spin-polarized · inherited from OPT (step 1)"
    _click(drv, SWITCH)
    H.wait(drv, "const s = window.__maceWfBuilder.state(); return !s.formBusy.SP_2 && s.draft.steps.SP_2.answers.spin === 'No'", 120)
    _click(drv, "[data-act='next']")
    H.wait(drv, "return window.__maceWfBuilder.state().sec === 3")
    H.wait(drv, "const s = window.__maceWfBuilder.state(); return s.defaults && !s.defaultsBusy", 120)
    _click(drv, "[data-act='next']")
    H.wait(drv, "const s = window.__maceWfBuilder.state(); return s.preview && !s.previewing", 300)
    p = drv.execute_script("return window.__maceWfBuilder.state().preview")
    assert p["code"] == 0, p.get("cli_log")
    sp = {s["step"]: s for s in p["projected"]}["SP_2"]["deck_text"]
    assert "SPIN" not in [line.strip() for line in sp.splitlines()]
    assert sp.splitlines()[0].endswith(" - SPIN off (spin-polarized parent), fresh SCF guess")
    assert not H.errors(drv), H.errors(drv)
