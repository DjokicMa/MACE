"""UXR2-SF3b row 3 (U-022, PX-F2): the builder's Settings draw each CRYSTAL step's form document (Setup's), and the
plan a workflow writes stays what the same choices wrote before (the step's stored keys do not change).

On the suite's diamond, in Firefox: each ready-made chain as it is; SP (step 2) of the full electronic chain with its
functional, its k-point mesh or its spin changed in its form; a module step (ELASTIC after OPT) with NUMDERIV set; an
SP step with spin-orbit coupling switched on. Each case's Review gives the plan; the test checks the keys the step
stores. With MACE_SF3B_PLANS=<folder> each case's plan, spec and stored steps are written there (<case>.json); with
MACE_SF3B_PLANS_BASE=<folder> (a run of this file on the product before the change) each plan must be the same bytes
once the three values a run stamps into it are replaced (test_uxr2_SF3b_plans_norm.py: its time, its workflow id and
its spec folder's time-and-hex part, each checked for its own form first); both sides are recorded that way.
The case sets a row through whichever control the page draws (the form document's row, or the builder's own row
before the change), so the same file records both sides."""
import json
import os
import shutil
from pathlib import Path

import pytest

import guiharness as H
import submit_util as SU
import test_workflow_builder_codes_e2e as C
from test_uxr2_SF3b_plans_norm import normalized_plan

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

DIAMOND = H.REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.cif"



@pytest.fixture(scope="module")
def app(tmp_path_factory):
    s = SU.Served(tmp_path_factory.mktemp("sf3b_plans"), MACE_SITE_CONFIG="none")
    (s.root / "cifs").mkdir()
    shutil.copyfile(DIAMOND, s.root / "cifs" / "diamond.cif")
    drv = None
    try:
        drv = H.firefox(1440, 900)
        H.load(drv, s.base)
        yield drv, s
    finally:
        if drv is not None:
            drv.quit()
        s.stop()
        from test_workflow_builder_codes import _writable
        _writable(s.tmp)


# set the row arguments[1] of step arguments[0] to arguments[2] and fire its change: the form document's row
# (.sf-field, a choice by its entry's value) or, before the change, the builder's own row; null while neither is drawn
SET_ANY = """const step = arguments[0], key = arguments[1], value = arguments[2];
const st = window.__maceWfBuilder.state();
const form = document.querySelector(`#wfb-dialog .wfb-form[data-step="${CSS.escape(step)}"]`);
if (!form || st.formBusy[step] || !st.forms[step]) return null;
const row = form.querySelector(`.sf-field[data-key="${CSS.escape(key)}"]`);
let c;
if (row) {
  const doc = st.forms[step].optionform, f = doc.fields.find((x) => x.key === key);
  c = row.querySelector('.sf-ctl [data-part]');
  if (f.type === 'bool') c.checked = value === true || value === 'Yes';
  else if (f.type === 'choice') c.value = String(f.choices.findIndex((x) => x.value === value));
  else c.value = String(value);
} else {
  c = form.querySelector(`[data-field="${CSS.escape(key)}"]`) || form.querySelector(`[data-modf="${CSS.escape(key)}"]`)
    || (key === 'soc' ? form.querySelector("[data-soc='soc']") : null);
  if (!c) return null;
  if (c.type === 'checkbox') c.checked = value === true || value === 'Yes'; else c.value = String(value);
}
c.dispatchEvent(new Event('change', {bubbles: true}));
return row ? 'form' : 'own';"""


def _start(drv, template=None, chain=None):
    C._open(drv)
    if template:
        C._click(drv, f"#wfb-dialog .wfb-chip[data-template='{template}']")
        H.wait(drv, f"return window.__maceWfBuilder.state().draft.template === {template!r}", 30)
    else:
        C._chain(drv, chain)


def _edit(drv, step, key, value):
    C._click(drv, "#wfb-dialog .wfb-tab[data-sec='2']")
    C._click(drv, f"#wfb-dialog [data-form='{step}']")
    js = SET_ANY.replace("arguments[0]", json.dumps(step)).replace("arguments[1]", json.dumps(key))         .replace("arguments[2]", json.dumps(value))
    H.wait(drv, "return (() => {" + js + "})()", 600)
    H.wait(drv, f"const s = window.__maceWfBuilder.state(); return !s.formBusy[{step!r}] && s.forms[{step!r}]", 600)


def _record(drv, srv, case):
    r = C._review(drv)
    assert r["preview"], r["error"]
    p = r["preview"]
    raw = (p.get("plan") or {}).get("text")
    got = {"plan": normalized_plan(raw, srv.root) if raw else raw, "plan_raw": raw, "spec": (p.get("spec") or {}).get("text"),
           "steps": drv.execute_script("return window.__maceWfBuilder.draft().steps"), "code": p.get("code")}
    out = os.environ.get("MACE_SF3B_PLANS")
    if out:
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / f"{case}.json").write_text(json.dumps(got, indent=1, sort_keys=True), encoding="utf-8")
    base = os.environ.get("MACE_SF3B_PLANS_BASE")
    if base:
        was = json.loads((Path(base) / f"{case}.json").read_text(encoding="utf-8"))
        assert got["plan"] == was["plan"], (case, [(a, b) for a, b in zip((got["plan"] or "").splitlines(), (was["plan"] or "").splitlines()) if a != b][:20])
        assert got["steps"] == was["steps"], (case, got["steps"], was["steps"])
    return got


def test_each_ready_made_chains_plan(app):
    """Every ready-made chain as it is, one after the other (the server's list)."""
    drv, srv = app
    names = [t["name"] for t in srv.req("api/workflow/templates")[2]["templates"]]
    assert len(names) >= 9, names
    for name in names:
        _start(drv, template=name)
        got = _record(drv, srv, f"chain-{name}")
        assert got["plan"], (name, got)


@pytest.mark.parametrize("case,key,value,want", [
    ("sp-functional", "functional", "PBE0", {"functional": "PBE0"}),
    ("sp-kmesh", "k_points_for_all_files", "9 18", {"k_points_for_all_files": "9 18"}),
    ("sp-spin", "spin", False, {"spin": "No"}),
])
def test_a_later_steps_edit_writes_the_same_plan(app, case, key, value, want):
    drv, srv = app
    _start(drv, template="full_electronic")
    _edit(drv, "SP_2", key, value)
    got = _record(drv, srv, case)
    assert got["plan"] and got["steps"]["SP_2"]["answers"] == want, got["steps"]


# the value a later step's k-point mesh box holds and the mesh it inherits (the builder's row of run_setup's form)
KBOX = """const f = document.querySelector("#wfb-dialog .wfb-form[data-step='SP_2']");
const e = f && (f.querySelector(".sf-field[data-key='k_points_for_all_files'] .sf-ctl [data-part]")
  || f.querySelector("[data-field='k_points_for_all_files']"));
const row = (window.__maceWfBuilder.state().forms.SP_2.form || []).find((x) => x.id === 'k_points_for_all_files');
return e && row ? [e.value, String(row.default)] : null;"""


def test_a_later_step_opened_and_left_as_it_is_writes_the_same_plan(app):
    """SP (step 2) opened in Settings and nothing changed: its k-point mesh box holds the inherited mesh (as the
    builder's own row did), and that held value is no override: the plan is the chain's."""
    drv, srv = app
    _start(drv, template="full_electronic")
    C._click(drv, "#wfb-dialog .wfb-tab[data-sec='2']")
    C._click(drv, "#wfb-dialog [data-form='SP_2']")
    H.wait(drv, "const s = window.__maceWfBuilder.state(); return !s.formBusy.SP_2 && s.forms.SP_2", 600)
    held, inherited = H.wait(drv, KBOX, 120)
    assert held == inherited and inherited not in ("", "None"), (held, inherited)
    got = _record(drv, srv, "sp-untouched")
    assert got["plan"] and not (got["steps"].get("SP_2") or {}).get("answers"), got["steps"]


def test_a_later_steps_mesh_cleared_back_writes_the_same_plan(app):
    """SP (step 2)'s k-point mesh set to 9 18, then the box emptied: the step takes the parent's mesh again (no
    answer) and the box holds it again."""
    drv, srv = app
    _start(drv, template="full_electronic")
    _edit(drv, "SP_2", "k_points_for_all_files", "9 18")
    _edit(drv, "SP_2", "k_points_for_all_files", "")
    held, inherited = H.wait(drv, KBOX, 120)
    assert held == inherited, (held, inherited)
    got = _record(drv, srv, "sp-kmesh-cleared")
    assert got["plan"] and "k_points_for_all_files" not in ((got["steps"].get("SP_2") or {}).get("answers") or {}), got["steps"]


FULL = ("OPT_1", "SP_2", "BAND_3", "DOSS_4")


@pytest.mark.parametrize("case,step,key,value", [
    ("opt1-functional", "OPT_1", "functional", "PBE0"),
    ("band-npoints", "BAND_3", "n_points", "2000"),
    ("doss-npol", "DOSS_4", "npol", "16"),
    ("all-open-sp-functional", "SP_2", "functional", "PBE0"),
])
def test_an_edit_beside_held_values_writes_the_same_plan(app, case, step, key, value):
    """Every step of the full electronic chain opened first (each box holds its value), then one row changed on one
    step: the plan is the same as for that edit before the change, and no other step has an answer (a value a box
    holds is never an override)."""
    drv, srv = app
    _start(drv, template="full_electronic")
    C._click(drv, "#wfb-dialog .wfb-tab[data-sec='2']")
    for k in FULL:
        C._click(drv, f"#wfb-dialog [data-form='{k}']")
        H.wait(drv, f"const s = window.__maceWfBuilder.state(); return !s.formBusy[{k!r}] && s.forms[{k!r}]", 600)
    _edit(drv, step, key, value)
    got = _record(drv, srv, case)
    others = {k: (got["steps"].get(k) or {}).get("answers") for k in FULL if k != step}
    assert got["plan"] and not any(others.values()), got["steps"]


def test_a_module_steps_edit_writes_the_same_plan(app):
    drv, srv = app
    _start(drv, chain=["OPT", "ELASTIC"])
    _edit(drv, "ELASTIC_2", "numderiv", "5")
    got = _record(drv, srv, "module-elastic")
    assert got["plan"] and got["steps"]["ELASTIC_2"]["module"]["numderiv"] == 5, got["steps"]


def test_a_soc_steps_edit_writes_the_same_plan(app):
    drv, srv = app
    _start(drv, template="opt_sp")
    _edit(drv, "SP_2", "soc", True)
    got = _record(drv, srv, "soc-sp")
    assert got["steps"]["SP_2"]["soc"]["soc"] is True, got["steps"]
