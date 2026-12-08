"""F456-122 (a): GUI Setup's code pane and the Workflow dialog's code step draw a code's form through one function,
``formPart`` in ``setup/code_switch.js`` (the Workflow dialog's ``codeFormOf`` was a copy of Setup's ``formPart``).

A guard, not a red: at the base the copy drew the same form (read side by side: the same steps; the copy's method
section rule ``id !== "structure" && label !== "Structure"`` is ``structureSection``'s). The browser half runs the
one function on a QE form of the served suite (``setup/form`` for diamond.cif): the whole form is the Structure part's
sections followed by the Settings part's, so the dialog's form is Setup's two parts together."""
import re

import pytest

import guiharness as H

JS = H.REPO_ROOT / "mace" / "gui" / "static" / "js"


def test_one_form_function():
    sw = (JS / "setup" / "code_switch.js").read_text(encoding="utf-8")
    panel = (JS / "setup" / "panel.js").read_text(encoding="utf-8")
    wf = (JS / "lazy" / "workflow_dialog.js").read_text(encoding="utf-8")
    assert re.search(r"^export function formPart\(form, part\)", sw, re.M)
    assert not re.search(r"function (formPart|codeFormOf)\b", panel + wf)
    assert 'import { formPart, codeRowExtra } from "../setup/code_switch.js";' in wf and "formPart(r.form)" in wf
    assert "CS.formPart(c.form, part)" in panel


@pytest.mark.gui
def test_the_dialog_s_form_is_setup_s_two_parts(tmp_path):
    pytest.importorskip("selenium.webdriver")
    pytest.importorskip("ase")
    import p4util as U
    a = U.start_app(tmp_path, width=1280, height=800, MACE_SITE_CONFIG="none")
    drv = a[0]
    try:
        drv.set_script_timeout(120)
        got = drv.execute_async_script("""const done = arguments[arguments.length - 1];
            (async () => {
              const shell = document.querySelector('script[type=module][src$="js/shell.js"]').src;
              const m = await import(shell.replace(/shell\\.js$/, 'setup/code_switch.js'));
              const f = await window.MACE.api('setup/form', {body: {selection: {code: 'qe', calc_type: 'SP'}, values: {},
                host: 'setup', path: 'structures/diamond.cif'}});
              const ids = (x) => x ? (x.layout.sections || []).map((s) => s.id) : null;
              const whole = m.formPart(f), st = m.formPart(f, 'structure'), se = m.formPart(f, 'settings');
              const rows = (x) => (x && x.axis_rows || []).map((r) => r.axis);
              return {whole: ids(whole), parts: [...(ids(st) || []), ...ids(se)], merged: JSON.stringify(whole.layout.merged)
                === JSON.stringify(se.layout.merged), rows: rows(whole), partRows: [...rows(st), ...rows(se)],
                sel: JSON.stringify(whole.selection) === JSON.stringify(se.selection)};
            })().then(done, (e) => done({error: String(e)}));""")
    finally:
        U.stop_app(a)
    assert "error" not in got, got
    assert got["whole"] and sorted(got["whole"]) == sorted(got["parts"]), got
    assert got["merged"] and got["sel"] and sorted(got["rows"]) == sorted(got["partRows"]), got
