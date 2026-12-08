"""R456-F-13 (FIX-P456h h2): the workflow builder's "This chain cannot run" line said the spec's keys and the CLI's code
name ("steps.BAND_2: <reason>. Fix: add SP@crystal before BAND_2"); it names the step as its card does and the fix in
words with Setup's code label ("BAND (step 2): ... Fix: add a CRYSTAL23 SP before it."). The CLI keeps the spec keys.
Headless Firefox and Chromium (the module's `app` fixture); the expected texts are read at test time (V2)."""
import pytest

from test_workflow_builder_codes_e2e import NODE_CODE, _chain, _edge, _open, _select, app  # noqa: F401

pytestmark = pytest.mark.gui


def test_the_chain_error_names_the_step_and_the_fix_in_words(app):  # noqa: F811
    import guiharness as H
    import p4util as U
    from mace.codes import handoff
    drv, srv = app
    codes = {c["name"]: c for c in srv.req("api/workflow/templates")[2]["codes"]}
    _open(drv)
    _chain(drv, ["OPT", "BAND"])
    _select(drv, NODE_CODE.format("OPT_1"), "qe")
    reason = handoff.RESTART_NEEDS_SAME_CODE.format(kind="BAND", child=codes["crystal"]["short"],
                                                    parent=codes["qe"]["short"])
    assert reason in _edge(drv, "BAND_2")
    fix = (drv.execute_script("return window.__maceWfBuilder.state().verdicts.BAND_2.refusals[0].fix") or "")
    assert fix == "SP@crystal", fix
    text = H.wait(drv, "const p = document.querySelector('#wfb-dialog [data-part=chain-error]'); "
                       "return p ? p.textContent : null", 120)
    stop = "" if reason.rstrip()[-1:] in ".!?" else "."
    assert text == (f"This chain cannot run: BAND (step 2): {reason}{stop} Fix: add a {codes['crystal']['label']} SP "
                    f"before it."), text
    assert "steps." not in text and "@" not in text
    U.no_errors(drv)
