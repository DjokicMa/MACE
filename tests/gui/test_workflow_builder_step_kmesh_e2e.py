"""A later step's k-point mesh row in the New Workflow dialog (1.1.6): inherited from the step before with its
SHRINK record shown, changed for the SP step only, Reset goes back, "auto" is offered beside the inherited
mesh, and the projected SP deck in the review has the step's own SHRINK."""
import pytest

import guiharness as H
import setup_dom as D
from test_workflow_builder_step_options_e2e import _click, _line, _put, app  # noqa: F401  (the fixture)

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")

KEY = "k_points_for_all_files"
FIELD = D.wfb_control("SP_2", KEY)
NOTE = f"{D.wfb_field('SP_2', KEY)} [data-part='field-note']"


def _shrink(deck):
    lines = [line.strip() for line in deck.splitlines()]
    return lines[lines.index("SHRINK") + 1]


def test_sp_kmesh_overrides_the_parents(app):
    drv = app["drv"]
    drv.execute_script("window.__mace.run('explorer.workflow', {dir: 'cifs'})")
    H.wait(drv, "const s = window.__maceWfBuilder && window.__maceWfBuilder.state(); return s && s.inputs && s.inputs.files.length === 2", 60)
    _click(drv, "[data-act='next']")
    _click(drv, "[data-template='opt_sp']")
    H.wait(drv, "return document.querySelectorAll('.wfb-chain .wfb-node').length === 2")
    _click(drv, "[data-act='next']")
    _click(drv, "[data-form='SP_2']")
    H.wait(drv, f"return document.querySelector({FIELD!r})", 120)
    # inherited, in the deck's own words, and not locked: the input shows the mesh, auto offered beside it
    assert drv.execute_script(f"const e = document.querySelector({FIELD!r}); return !e.disabled && e.value") == "12 24"
    assert _line(drv, "SP_2", KEY) == "SHRINK 12 24 · inherited from OPT (step 1)", _line(drv, "SP_2", KEY)
    assert drv.execute_script(f"const e = document.querySelector({FIELD!r}); "
                              "return [...e.list.options].map((o) => o.value)") == ["auto", "12 24"]
    assert not drv.execute_script(f"return document.querySelector({D.wfb_field('SP_2', KEY) + '.sf-off'!r})")
    _put(drv, "SP_2", KEY, "9 18")
    H.wait(drv, "const s = window.__maceWfBuilder.state(); return !s.formBusy.SP_2 && s.draft.steps.SP_2 && "
                "s.draft.steps.SP_2.answers.k_points_for_all_files === '9 18'", 120)
    H.wait(drv, f"return document.querySelector({D.wfb_field('SP_2', KEY) + '.changed'!r})", 120)
    assert _line(drv, "SP_2", KEY) == "9 18 · yours (default: SHRINK 12 24 · inherited from OPT (step 1))", _line(drv, "SP_2", KEY)
    deck = drv.execute_script("return window.__maceWfBuilder.state().forms.SP_2.deck")
    assert _shrink(deck) == "9 18"
    # Reset goes back to the inherited mesh; an emptied field does too
    _click(drv, f"{D.wfb_field('SP_2', KEY)} .sf-reset")
    H.wait(drv, "const s = window.__maceWfBuilder.state(); return !s.formBusy.SP_2 && !('k_points_for_all_files' in s.draft.steps.SP_2.answers)", 120)
    H.wait(drv, f"const e = document.querySelector({FIELD!r}); return e && e.value === '12 24'", 60)
    assert _line(drv, "SP_2", KEY) == "SHRINK 12 24 · inherited from OPT (step 1)"
    _put(drv, "SP_2", KEY, "auto")
    H.wait(drv, "const s = window.__maceWfBuilder.state(); return !s.formBusy.SP_2 && s.draft.steps.SP_2.answers.k_points_for_all_files === 'auto'", 120)
    H.wait(drv, f"return document.querySelector({NOTE!r})", 120)
    assert drv.execute_script(f"return document.querySelector({NOTE!r}).textContent").startswith("auto: SHRINK ")
    _put(drv, "SP_2", KEY, "")
    H.wait(drv, "const s = window.__maceWfBuilder.state(); return !s.formBusy.SP_2 && !('k_points_for_all_files' in s.draft.steps.SP_2.answers)", 120)
    _put(drv, "SP_2", KEY, "9 18")
    H.wait(drv, "const s = window.__maceWfBuilder.state(); return !s.formBusy.SP_2 && s.draft.steps.SP_2.answers.k_points_for_all_files === '9 18'", 120)
    _click(drv, "[data-act='next']")
    H.wait(drv, "return window.__maceWfBuilder.state().sec === 3")
    H.wait(drv, "const s = window.__maceWfBuilder.state(); return s.defaults && !s.defaultsBusy", 120)
    _click(drv, "[data-act='next']")
    H.wait(drv, "const s = window.__maceWfBuilder.state(); return s.preview && !s.previewing", 300)
    p = drv.execute_script("return window.__maceWfBuilder.state().preview")
    assert p["code"] == 0, p.get("cli_log")
    assert _shrink({s["step"]: s for s in p["projected"]}["SP_2"]["deck_text"]) == "9 18"
    assert _shrink(p["first_step"][0]["deck_text"]) == "12 24"
    assert not H.errors(drv), H.errors(drv)
