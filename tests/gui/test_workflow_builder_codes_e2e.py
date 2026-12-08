"""New Workflow… with a code per step, by clicks, in headless Firefox and Chromium with the logging fake SLURM
(decision 30; MIXED §7; round 62 inspection, round 78 UX):

7. a LAMMPS MD → QE OPT → CRYSTAL SP chain built from a CIF by clicks: the codes picked on the nodes, the link's
   questions answered (the MD supercell, the frame), Review lists each step's code and each link's verdict, and the
   preview runs the CLI's commands in the staged copy (nothing submitted);
8. a refused link turns Submit off with its reason; another step there turns it on again;
9. the link into a FREQ after a QE OPT offers "Insert OPT (CRYSTAL)": one click puts it in, with its code, and the
   chain and its keys move up (rechain);
10. the Code selects, the link chips and the link lines are reached by Tab, are labeled, and draw a focus ring; the
   reasons are text, not only a title.

Every expected text is read at test time (V2): the questions and reasons from mace.codes.handoff, the codes'
names from workflow/templates."""
import json
import shutil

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
NODE_CODE = "#wfb-dialog select[data-code-step='{}']"


@pytest.fixture(scope="module", params=BROWSERS)
def app(request, tmp_path_factory):
    s = SU.Served(tmp_path_factory.mktemp(f"wfce2e_{request.param}"), MACE_SITE_CONFIG="none")
    (s.root / "cifs").mkdir()
    shutil.copyfile(MGO, s.root / "cifs" / "MgO.cif")
    drv = None
    try:
        drv = H.firefox(1440, 900) if request.param == "firefox" else H.chromium(1440, 900)
        H.load(drv, s.base)
        yield drv, s
    finally:
        if drv is not None:
            drv.quit()
        s.stop()
        from test_workflow_builder_codes import _writable
        _writable(s.tmp)


def _open(drv):
    drv.execute_script("const d = document.getElementById('wfb-dialog'); if (d) d.close();")
    H.wait(drv, "return !document.getElementById('wfb-dialog') && !window.__maceWfBuilder", 30)
    drv.execute_script("window.__mace.run('explorer.workflow', {dir: 'cifs'})")
    H.wait(drv, "return window.__maceWfBuilder && window.__maceWfBuilder.state().inputs", 120)
    _click(drv, "#wfb-dialog .wfb-tab[data-sec='1']")
    H.wait(drv, "return document.querySelector('#wfb-dialog .wfb-chain')", 30)


def _click(drv, css):
    """A real click, found again when a redraw (a CLI answer arriving) replaced the element."""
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


def _select(drv, css, value):
    """A real pick in a select: focus it, choose the option, as a keyboard user would (a change event)."""
    from selenium.webdriver.support.ui import Select
    el = H.wait(drv, f"return document.querySelector({css!r})", 60)
    drv.execute_script("arguments[0].scrollIntoView({block: 'center'})", el)
    Select(el).select_by_value(value)


def _seq(drv):
    return drv.execute_script("return window.__maceWfBuilder.state().draft.sequence")


def _add(drv, kind):
    n = len(_seq(drv))
    _select(drv, "#wfb-add", kind)
    H.wait(drv, f"return window.__maceWfBuilder.state().draft.sequence.length === {n + 1}", 30)


def _remove(drv, i):
    n = len(_seq(drv))
    _click(drv, f"#wfb-dialog [data-remove='{i}']")
    H.wait(drv, f"return window.__maceWfBuilder.state().draft.sequence.length === {n - 1}", 30)


def _chain(drv, kinds):
    """The chain ``kinds`` by clicks: the steps after the first removed (×), the first replaced when it is another
    kind (Add a step, then × on the old first), then each kind added with Add a step."""
    while len(_seq(drv)) > 1:
        _remove(drv, len(_seq(drv)) - 1)
    if _seq(drv)[0] != kinds[0]:
        _add(drv, kinds[0])
        _remove(drv, 0)
    for k in kinds[1:]:
        _add(drv, k)
    want = json.dumps(json.dumps(kinds, separators=(",", ":")))
    H.wait(drv, f"return JSON.stringify(window.__maceWfBuilder.state().draft.sequence) === {want}", 30)


def _edge(drv, key, timeout=300):
    return H.wait(drv, f"""const r = document.querySelector("#wfb-dialog .wfb-edge-row[data-edge-row='{key}']");
        return r && !window.__maceWfBuilder.state().defaultsBusy ? r.innerText : null""", timeout)


def _review(drv):
    _click(drv, "#wfb-dialog .wfb-tab[data-sec='4']")
    return H.wait(drv, """const s = window.__maceWfBuilder.state(); return !s.previewing && (s.preview || s.previewError) ?
        {preview: s.preview, error: s.previewError, text: document.querySelector('#wfb-dialog .wfb-sec').innerText} : null""", 600)


def test_a_three_code_chain_by_clicks(app):
    """(7) LAMMPS MD → QE OPT → CRYSTAL SP from MgO.cif."""
    from mace.codes import handoff
    drv, srv = app
    codes = {c["name"]: c for c in srv.req("api/workflow/templates")[2]["codes"]}
    _open(drv)
    _chain(drv, ["MD", "OPT", "SP"])
    assert drv.execute_script("return window.__maceWfBuilder.state().draft.steps.MD_1.code") == "lammps"
    _select(drv, NODE_CODE.format("OPT_2"), "qe")
    row = _edge(drv, "OPT_2")
    q = handoff.MD_SUPERCELL_QUESTION_PLAN.format(parent=codes["lammps"]["short"], child=codes["qe"]["short"])
    assert q in row and "Question" in row, row
    _select(drv, "#wfb-dialog select[data-handoff='md_supercell'][data-step='OPT_2']", "use")
    H.wait(drv, "return (window.__maceWfBuilder.state().draft.steps.OPT_2.handoff || {}).md_supercell === 'use'", 30)
    frame = H.wait(drv, "return document.querySelector(\"#wfb-dialog input[data-handoff='frame'][data-step='OPT_2']\")", 120)
    frame.send_keys("last")
    frame.send_keys(Keys.TAB)
    H.wait(drv, "return (window.__maceWfBuilder.state().draft.steps.OPT_2.handoff || {}).frame === 'last'", 30)
    d = drv.execute_script("return window.__maceWfBuilder.draft()")
    assert d["steps"]["MD_1"]["code"] == "lammps" and d["steps"]["OPT_2"] == {"code": "qe", "handoff": {"md_supercell": "use", "frame": "last"}}
    assert "SP_3" not in d["steps"] or "code" not in d["steps"]["SP_3"]
    r = _review(drv)
    assert not r["error"] and not r["preview"].get("code"), r
    text = r["text"]
    for k, code in (("MD (step 1)", "lammps"), ("OPT (step 2)", "qe"), ("SP (step 3)", "crystal")):
        assert f"{k} in {codes[code]['label']}" in text, text
    cmds = r["preview"]["commands"]                      # the CLI's own two commands (docs/gui.md "How it runs")
    assert len(cmds) == 2 and " && mace workflow --spec " in cmds[0] and cmds[0].endswith(" --write-plan"), cmds
    assert cmds[1].startswith("mace workflow --execute workflow_configs/workflow_plan_"), cmds
    assert json.loads(r["preview"]["spec"]["text"])["steps"]["OPT_2"]["handoff"] == {"md_supercell": "use", "frame": "last"}
    U.no_errors(drv)


def test_a_refused_link_turns_submit_off_with_its_reason(app):
    """(8) QE OPT → CRYSTAL BAND: Submit off, the CLI's reason; an SP there instead: Submit on."""
    from mace.codes import handoff
    drv, srv = app
    _open(drv)
    _chain(drv, ["OPT", "BAND"])
    _select(drv, NODE_CODE.format("OPT_1"), "qe")
    reason = handoff.RESTART_NEEDS_SAME_CODE.format(kind="BAND", child="CRYSTAL", parent="QE")
    assert reason in _edge(drv, "BAND_2")
    r = _review(drv)
    assert reason in r["text"], r["text"]
    assert drv.execute_script("return document.querySelector('#wfb-dialog [data-act=submit]').disabled")
    _click(drv, "#wfb-dialog .wfb-tab[data-sec='1']")
    _chain(drv, ["OPT", "SP"])
    assert drv.execute_script("return window.__maceWfBuilder.state().draft.steps.OPT_1.code") == "qe"
    r = _review(drv)
    assert not r["error"] and not r["preview"].get("code"), r
    H.wait(drv, "return !document.querySelector('#wfb-dialog [data-act=submit]').disabled", 60)


@pytest.mark.guismoke
def test_insert_puts_the_step_a_link_asks_for(app):
    """(9) QE OPT → CRYSTAL FREQ: Insert OPT (CRYSTAL) puts OPT2 in before the FREQ; FREQ_2 becomes FREQ_3."""
    from mace.codes import handoff
    drv, srv = app
    _open(drv)
    _chain(drv, ["OPT", "FREQ"])
    _select(drv, NODE_CODE.format("OPT_1"), "qe")
    row = _edge(drv, "FREQ_2")
    assert handoff.FREQ_QUESTION.format(child="CRYSTAL", source="a QE run") in row, row
    _click(drv, "#wfb-dialog [data-insert='FREQ_2'][data-what='OPT@crystal']")
    H.wait(drv, "return JSON.stringify(window.__maceWfBuilder.state().draft.sequence) === '[\"OPT\",\"OPT2\",\"FREQ\"]'", 30)
    steps = drv.execute_script("return window.__maceWfBuilder.state().draft.steps")
    assert steps["OPT_1"]["code"] == "qe" and "code" not in (steps.get("OPT2_2") or {}) and "FREQ_2" not in steps, steps
    nodes = drv.execute_script("return [...document.querySelectorAll('#wfb-dialog .wfb-node')].map((n) => n.dataset.node)")
    assert nodes == ["OPT_1", "OPT2_2", "FREQ_3"]
    U.no_errors(drv)


def test_the_code_selects_and_link_chips_are_keyboard_controls(app):
    """(10) Tab reaches every Code select and link chip; each is labeled and draws a focus ring; the link's reason is
    text on the page (not only a title)."""
    from mace.codes import handoff
    from test_setup_code_switch import _has_ring
    drv, srv = app
    _open(drv)
    _chain(drv, ["OPT", "BAND"])
    _select(drv, NODE_CODE.format("OPT_1"), "qe")
    reason = handoff.RESTART_NEEDS_SAME_CODE.format(kind="BAND", child="CRYSTAL", parent="QE")
    assert reason in _edge(drv, "BAND_2")
    controls = drv.execute_script("""return [...document.querySelectorAll('#wfb-dialog select.wfb-code, #wfb-dialog .wfb-edge-chip:not(.static)')]""")
    assert len(controls) == 3
    for c in controls:
        assert drv.execute_script("return arguments[0].tabIndex >= 0 && !!(arguments[0].getAttribute('aria-label') || (arguments[0].labels || []).length)", c)
        # reached by Tab (the :focus-visible look), as test_setup_code_switch measures a ring
        assert _has_ring(drv, c, True), drv.execute_script("return arguments[0].outerHTML.slice(0, 120)", c)
    # Tab from the first Code select reaches the link chip, then the next Code select
    drv.execute_script("arguments[0].focus()", controls[0])
    seen = []
    for _ in range(4):
        U.keys(drv, Keys.TAB)
        seen.append(drv.execute_script("const a = document.activeElement; return a.dataset.codeStep || a.dataset.edgeGo || a.dataset.remove || a.tagName"))
    assert "BAND_2" in seen, seen
    # the chip opens its line: focus moves to it, and the reason is its text
    drv.execute_script("document.querySelector(\"#wfb-dialog [data-edge-go='BAND_2']\").click()")
    assert drv.execute_script("return document.activeElement.dataset.edgeRow") == "BAND_2"
    assert reason in drv.execute_script("return document.activeElement.innerText")
    assert not drv.execute_script("return [...document.querySelectorAll('#wfb-dialog .wfb-edge-row [title]')].length")
    U.no_errors(drv)
