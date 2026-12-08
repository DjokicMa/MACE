"""Open Workflow Spec… in headless Firefox and Chromium with the logging fake SLURM (round 99 item 7 "7 b", round 100
"q7 b", Marcus Djokic, 2026-11-14: "(b) Add 'Open Workflow Spec…' to the GUI's workflow builder in 1.1.7"):

15. the head's Open Workflow Spec… lists the folder's JSON files; picking a version 2 spec draws it: its structures,
    its steps with their codes and its edge's answer, its settings and resources; Review's preview gives the CLI's
    commands (nothing submitted); with a draft changed here the replace confirm comes first, and Cancel keeps the
    draft;
16. a spec the CLI refuses: its reason, in the CLI's words, is the chooser's error line and nothing else changes;
    the button is reached by Tab, labeled, and draws a focus ring.

The reasons are `mace workflow --spec`'s own (V2: the CLI is run on the same file)."""
import json
import os
import shutil
import subprocess
import sys

import pytest

import guiharness as H
import p4util as U
import submit_util as SU

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")
from selenium.webdriver.common.keys import Keys  # noqa: E402

MGO = H.REPO_ROOT / "examples" / "gui" / "structures" / "MgO.cif"
BROWSERS = ["firefox", "chromium"]
V2 = {"version": 2, "label": "mixed-run", "description": "CRYSTAL OPT, then a QE single point",
      "inputs": {"type": "cif", "files": ["MgO.cif"]}, "sequence": ["OPT", "SP"],
      "steps": {"OPT_1": {"resources": {"ntasks": 8}},
                "SP_2": {"code": "qe", "options": {"method.dispersion": "D3BJ"}, "handoff": {"dispersion_drop": "drop"}}}}
BAD = {"version": 1, "inputs": {"type": "cif", "files": ["MgO.cif"]}, "sequence": ["OPT", "WIBBLE"]}


@pytest.fixture(scope="module", params=BROWSERS)
def app(request, tmp_path_factory):
    s = SU.Served(tmp_path_factory.mktemp(f"wfspec_{request.param}"), MACE_SITE_CONFIG="none")
    d = s.root / "specs"
    d.mkdir()
    shutil.copyfile(MGO, d / "MgO.cif")
    (d / "mixed.json").write_text(json.dumps(V2, indent=2))
    (d / "bad.json").write_text(json.dumps(BAD))
    (s.root / "cifs").mkdir()
    shutil.copyfile(MGO, s.root / "cifs" / "MgO.cif")
    drv = None
    try:
        drv = H.firefox(1440, 900) if request.param == "firefox" else H.chromium(1440, 900)
        H.load(drv, s.base)
        H.wait(drv, "return !!window.MACE.fileByPath('specs/mixed.json')", 60)
        yield drv, s
    finally:
        if drv is not None:
            drv.quit()
        s.stop()
        from test_workflow_builder_codes import _writable
        _writable(s.tmp)


def _open(drv, args):
    drv.execute_script("const d = document.getElementById('wfb-dialog'); if (d) d.close();")
    H.wait(drv, "return !document.getElementById('wfb-dialog') && !window.__maceWfBuilder", 30)
    drv.execute_script("window.__mace.run('explorer.workflow', arguments[0])", args)
    H.wait(drv, "return window.__maceWfBuilder && window.__maceWfBuilder.state().inputs", 120)


def _click(drv, css):
    """A real click; the builder redraws a section when a CLI answer arrives, so an element found a moment before
    may be replaced: it is found again (as test_workflow_builder_e2e's _click does)."""
    from selenium.common.exceptions import StaleElementReferenceException
    for _ in range(10):
        el = H.wait(drv, f"const e = document.querySelector({css!r}); return e && !e.disabled ? e : null", 60)
        try:
            drv.execute_script("arguments[0].scrollIntoView({block: 'center'})", el)
            el.click()
            return
        except StaleElementReferenceException:
            continue
    raise AssertionError(f"{css} kept being replaced")


def _choose(drv, path):
    _click(drv, "#wfb-dialog [data-act='open-spec']")
    from selenium.webdriver.support.ui import Select
    Select(H.wait(drv, "return document.querySelector('#wfb-spec-folder')", 30)).select_by_value("specs")
    _click(drv, f"#wfb-dialog [data-spec-file='{path}']")


def _cli_reason(srv, name):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update(MACE_SITE_CONFIG="none", HOME=str(srv.tmp / "home"))
    p = subprocess.run([sys.executable, str(SU.MACE_CLI), "--no-banner", "workflow", "--spec", name],
                       cwd=str(srv.root / "specs"), env=env, capture_output=True, text=True, timeout=600)
    assert p.returncode == 2, p.stdout + p.stderr
    return p.stderr.strip().splitlines()[-1][len("Error: "):]


def test_open_a_spec_and_review_it(app):
    """(15)"""
    drv, srv = app
    _open(drv, {"dir": "cifs"})
    # a change made here: the replace confirm comes first, and Cancel keeps the draft
    drv.execute_script("window.__maceWfBuilder.go(1)")
    H.wait(drv, "return document.querySelector('#wfb-label')", 30)
    drv.execute_script("""const i = document.querySelector('#wfb-label'); i.value = 'mine';
        i.dispatchEvent(new Event('change', {bubbles: true}))""")
    H.wait(drv, "return window.__maceWfBuilder.state().draft.label === 'mine'", 30)
    _choose(drv, "specs/mixed.json")
    H.wait(drv, "return document.querySelector('#wfb-spec-confirm[open]')", 60)
    body = drv.execute_script("return document.querySelector('#wfb-spec-confirm').innerText")
    assert "Replace the workflow you are building with specs/mixed.json?" in body, body
    drv.execute_script("document.querySelector('#wfb-spec-confirm [data-v=cancel]').click()")
    H.wait(drv, "return !document.querySelector('#wfb-spec-confirm[open]')", 30)
    st = drv.execute_script("return window.__maceWfBuilder.state()")
    assert st["draft"]["label"] == "mine" and st["inputs"]["files"] == ["cifs/MgO.cif"] and not st["clone"]
    # again, Replace: the spec drawn
    _click(drv, "#wfb-dialog [data-spec-file='specs/mixed.json']")
    H.wait(drv, "return document.querySelector('#wfb-spec-confirm[open]')", 60)
    drv.execute_script("document.querySelector('#wfb-spec-confirm [data-v=replace]').click()")
    H.wait(drv, "const s = window.__maceWfBuilder.state(); return s.clone && s.clone.source === 'file' && s.inputs", 120)
    assert drv.execute_script("return document.querySelector('#wfb-title').textContent") == "New Workflow (from a spec)"
    note = drv.execute_script("return document.querySelector('#wfb-dialog [data-part=clone-note]').innerText")
    assert "Opened from specs/mixed.json" in note and "mace workflow --spec" in note, note
    text = drv.execute_script("return document.querySelector('#wfb-dialog .wfb-sec').innerText")
    assert "1 CIF file picked" in text
    d = drv.execute_script("return window.__maceWfBuilder.draft()")
    assert d["label"] == "mixed-run" and d["description"] == V2["description"] and d["version"] == 2
    assert d["steps"]["SP_2"] == V2["steps"]["SP_2"] and d["steps"]["OPT_1"]["resources"] == {"ntasks": 8}
    # Steps: the codes on the nodes, and the edge's verdict
    _click(drv, "#wfb-dialog .wfb-tab[data-sec='1']")
    assert drv.execute_script("return document.querySelector(\"#wfb-dialog select[data-code-step='SP_2']\").value") == "qe"
    H.wait(drv, "return document.querySelector(\"#wfb-dialog .wfb-edge[data-edge='SP_2']\")", 300)
    # Settings: QE's own form for SP_2, with the option the spec set
    _click(drv, "#wfb-dialog .wfb-tab[data-sec='2']")
    _click(drv, "#wfb-dialog [data-form='SP_2']")
    H.wait(drv, "return document.querySelector('#wfb-dialog .wfb-codeform .sf-field[data-key]')", 240)
    # Resources: the spec's cores on OPT_1, "set here"
    _click(drv, "#wfb-dialog .wfb-tab[data-sec='3']")
    cores = H.wait(drv, "return document.querySelector(\"#wfb-dialog tr[data-step='OPT_1'] [data-res='ntasks']\")", 120)
    assert cores.get_attribute("value") == "8"
    # Review: the CLI's commands in the staged copy, the spec it writes is the opened one
    _click(drv, "#wfb-dialog .wfb-tab[data-sec='4']")
    p = H.wait(drv, "const s = window.__maceWfBuilder.state(); return !s.previewing && (s.preview || s.previewError) ? (s.preview || {error: s.previewError}) : null", 600)
    assert not p.get("error") and not p.get("code") and p["commands"], p
    written = json.loads(p["spec"]["text"])
    assert written["steps"]["SP_2"] == V2["steps"]["SP_2"] and written["description"] == V2["description"]
    U.no_errors(drv)


def test_a_refused_spec_changes_nothing_and_says_why(app):
    """(16)"""
    drv, srv = app
    _open(drv, {"dir": "cifs"})
    before = drv.execute_script("return JSON.stringify(window.__maceWfBuilder.draft())")
    _choose(drv, "specs/bad.json")
    err = H.wait(drv, "const e = document.querySelector('#wfb-dialog [data-part=spec-error]'); return e ? e.textContent : null", 60)
    assert err == _cli_reason(srv, "bad.json"), err
    assert drv.execute_script("return document.activeElement.dataset.specFile") == "specs/bad.json"
    assert drv.execute_script("return JSON.stringify(window.__maceWfBuilder.draft())") == before
    assert drv.execute_script("return window.__maceWfBuilder.state().clone") is None
    from test_setup_code_switch import LOOK
    btn = drv.execute_script("return document.querySelector(\"#wfb-dialog [data-act='open-spec']\")")
    assert btn.text == "Open Workflow Spec…" and btn.get_attribute("aria-expanded") == "true"
    # reached by Shift+Tab from the Close button after it: its :focus-visible ring, gone when it loses the focus
    drv.execute_script("document.querySelector('#wfb-dialog .dlg-head [data-close]').focus()")
    U.keys(drv, Keys.SHIFT, Keys.TAB)
    assert drv.execute_script("return document.activeElement === arguments[0]", btn)
    on = drv.execute_script(LOOK, btn)
    drv.execute_script("arguments[0].blur()", btn)
    assert on != drv.execute_script(LOOK, btn), on
    # Tab from the title's neighbor reaches the button
    drv.execute_script("document.querySelector('#wfb-dialog .wfb-tab[data-sec=\"0\"]').focus()")
    for _ in range(12):
        if drv.execute_script("return document.activeElement.dataset.act") == "open-spec":
            break
        U.keys(drv, Keys.SHIFT, Keys.TAB)
    assert drv.execute_script("return document.activeElement.dataset.act") == "open-spec"
    U.no_errors(drv)
