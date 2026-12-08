"""The workflow builder with a magnetic order rule in a real browser (MACE_GUI_BROWSER picks it; Firefox by default),
on NiO.cif of MAG-SPEC §11.2's sample folder.

* The first step's settings draw the Magnetic order rows after Spin polarized, the list in its batch mode.
* With no choice asked, the first step shows the "Continue with" row and no "Every ordering runs through every step."
  line; the spec the review shows has the rule as ``inputs.magnetic`` and ``{"rule": "lowest"}`` on the first step; the
  review says the job count.
* With the choice shown (the page's answer from the server set to built), "Continue with" lists the lowest, within
  N meV and every ordering, and the draft keeps the one picked.
* Custom and "A supercell…" are grayed in those rows as every entry a step form does not offer: "(not available)" in
  the entry's text, the reason "For one structure: use Calculation Setup." as its title and as the row's "Grayed:" line.
* A TAU step and TRANSPORT's "From deformation potentials" are grayed with the spec check's reason while several
  orderings are asked for; a relaxation time the user gives stays available.
"""
import json
import shutil

import pytest

import guiharness as H
import p4util as U
from test_mag_b_cli_block import folder  # noqa: F401  (NiO.cif of SPEC §11.2's sample folder)

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")
pytest.importorskip("spglib")

RULE = {"order": "antiferromagnetic", "cell": "2x", "pick": "first:3", "with_fm": True}
GRAYED = "For one structure: use Calculation Setup."


@pytest.fixture(scope="module")
def app(tmp_path_factory, folder):  # noqa: F811
    tmp = tmp_path_factory.mktemp("magj_wf_e2e")
    root = H.examples_copy(tmp)
    (root / "wf").mkdir()
    shutil.copy2(folder[0] / "NiO.cif", root / "wf" / "NiO.cif")
    a = U.start_app(tmp, root=root)
    try:
        yield a, root
    finally:
        U.stop_app(a)


def js(drv, code, *a):
    return drv.execute_script(code, *a)


ST = "window.__maceWfBuilder.state()"


def go(drv, sec):
    """Next or Back, one section at a time, as a user clicks, until section ``sec`` is shown."""
    now = js(drv, f"return {ST}.sec")
    for n in range(now, sec, 1 if sec > now else -1):
        js(drv, f"document.querySelector('#wfb-dialog [data-act=\"{'next' if sec > now else 'back'}\"]').click()")
        H.wait(drv, f"return {ST}.sec === {n + (1 if sec > now else -1)}", 120)


def form(drv, cond="true"):
    return H.wait(drv, f"const s = {ST}, k = s.formStep, r = s.forms[k]; return k && !s.formBusy[k] && r && ({cond}) ? r : null", 600)


def field(key):
    return f"document.querySelector('#wfb-dialog [data-cry-form] .sf-field[data-key=\"{key}\"]')"


def choose(drv, key, pattern):
    got = js(drv, f"""const r = {field(key)}, s = r && r.querySelector('select'); if (!s) return null;
        const o = [...s.options].find((x) => new RegExp(arguments[0]).test(x.textContent) && !x.disabled);
        if (!o) return null; s.value = o.value; s.dispatchEvent(new Event('change', {{bubbles: true}})); return o.textContent""", pattern)
    assert got, f"no entry {pattern} in {key}"


def open_builder(drv):
    U.reset(drv)
    js(drv, "window.__mace.run('explorer.workflow', {dir: 'wf'})")
    H.wait(drv, f"const s = window.__maceWfBuilder && {ST}; return s && s.inputs && s.inputs.files.length === 1", 120)


def first_answers(drv):
    return js(drv, f"const s = {ST}; return (s.draft.steps[s.draft.sequence[0] + '_1'] || {{}}).answers || {{}}")


def set_rule(drv):
    go(drv, 2)
    form(drv, "r.mode === 'cif2d12' && r.optionform")
    keys = js(drv, "return [...document.querySelectorAll('#wfb-dialog [data-cry-form] .sf-field')].map((f) => f.dataset.key)")
    at = keys.index("spin") + 1
    assert keys[at:at + 2] == ["magnetic.order", "magnetic.cell"], keys
    choose(drv, "magnetic.order", "^(\\d+ - )?Antiferromagnetic$")
    form(drv, "r.magnetic && r.magnetic.rule")
    choose(drv, "magnetic.cell", "up to 2")
    form(drv, "r.magnetic.rule.cell === '2x'")
    js(drv, """const b = document.querySelector('#wfb-dialog .sf-mag-batch'); b.querySelector('.sf-mag-n').value = '3';
        const r = b.querySelector('input[value=first]'); r.checked = true; r.dispatchEvent(new Event('change', {bubbles: true}))""")
    form(drv, "r.magnetic.rule.pick === 'first:3'")
    js(drv, f"{field('magnetic.with_fm')}.querySelector('input[type=checkbox]').click()")
    form(drv, "r.magnetic.rule.with_fm === true")
    assert {k[len("magnetic."):]: v for k, v in first_answers(drv).items() if k.startswith("magnetic.")} == RULE


def test_the_rule_s_grayed_entries_say_why_in_their_rows(app):
    drv = app[0][0]
    open_builder(drv)
    go(drv, 2)
    form(drv, "r.mode === 'cif2d12' && r.optionform")
    H.wait(drv, "return !!document.querySelector('#wfb-dialog [data-cry-form] .sf-mag-batch')", 60)
    got = js(drv, f"""return ['magnetic.order', 'magnetic.cell'].map((k) => {{ const r = document.querySelector(
        '#wfb-dialog [data-cry-form] .sf-field[data-key="' + k + '"]');
      return [k, [...r.querySelectorAll('option[disabled]')].map((o) => [o.textContent.endsWith(' (not available)'), o.title]),
        [...r.querySelectorAll('.sf-grayed')].map((g) => g.textContent)]; }})""")
    assert got == [[k, [[True, GRAYED]], ["Grayed: " + GRAYED]] for k in ("magnetic.order", "magnetic.cell")], got
    U.no_errors(drv)


def test_with_no_choice_asked_the_lowest_continues(app):
    drv = app[0][0]
    open_builder(drv)
    set_rule(drv)
    H.wait(drv, "return !!document.querySelector('#wfb-dialog select[data-mag-choice=rule]')", 60)
    assert js(drv, "return document.querySelector('#wfb-dialog [data-part=magnetic-every]')") is None
    go(drv, 4)
    p = H.wait(drv, f"const p = {ST}.preview; return p && !{ST}.previewing ? p : null", 1200)
    spec = json.loads(p["spec"]["text"])
    assert spec["inputs"]["magnetic"] == RULE and spec["version"] == 2, spec
    # the first step's key (a ready-made chain is written as its template, not as a sequence)
    assert [v["magnetic_choice"] for v in spec["steps"].values() if "magnetic_choice" in v] == [{"rule": "lowest"}], spec
    line = js(drv, "return document.querySelector('#wfb-dialog [data-part=magnetic-jobs]')?.textContent")
    assert line == p["magnetic_jobs"] and line.startswith("Jobs: "), (line, p.get("magnetic_jobs"))
    U.no_errors(drv)


def test_continue_with_when_the_choice_is_built(app):
    drv = app[0][0]
    open_builder(drv)
    set_rule(drv)
    # the server's answer as a version with the choice built gives it
    js(drv, f"const s = {ST}; s.forms[s.formStep].magnetic.choice_available = true; s.sec = 2;"
            "document.querySelector('#wfb-dialog [data-form]').click()")
    H.wait(drv, "return !!document.querySelector('#wfb-dialog select[data-mag-choice=rule]')", 60)
    labels = js(drv, "return [...document.querySelectorAll('#wfb-dialog select[data-mag-choice=rule] option')].map((o) => o.textContent)")
    assert labels == ["The lowest ordering", "Every ordering within 5 meV of the lowest", "Every ordering"], labels
    js(drv, """const s = document.querySelector('#wfb-dialog select[data-mag-choice=rule]'); s.value = 'within';
        s.dispatchEvent(new Event('change', {bubbles: true}))""")
    H.wait(drv, f"const s = {ST}; return (s.draft.steps[s.formStep].magnetic_choice || {{}}).rule === 'within'", 60)
    assert js(drv, f"const s = {ST}; return s.draft.steps[s.formStep].magnetic_choice") == {"rule": "within", "within_mev": 5}
    U.no_errors(drv)


def test_a_fitted_relaxation_time_is_grayed_and_a_given_one_is_not(app):
    from mace.magnetic import workflow as mag_wf
    drv = app[0][0]
    open_builder(drv)
    set_rule(drv)
    go(drv, 1)
    for t in ("BAND", "DOSS", "TRANSPORT"):
        js(drv, "const e = document.querySelector('#wfb-add'); e.value = arguments[0]; e.dispatchEvent(new Event('change', {bubbles: true}))", t)
        H.wait(drv, f"return {ST}.draft.sequence.includes({t!r})", 60)
    tau = js(drv, "return [...document.querySelectorAll('#wfb-add option')].filter((o) => /^TAU/.test(o.value)).map((o) => [o.disabled, o.title])")
    assert tau and all(t == [True, mag_wf.TAU_REFUSED] for t in tau), tau
    go(drv, 2)
    k = js(drv, f"return {ST}.draft.sequence.map((t, i) => t + '_' + (i + 1)).find((x) => x.startsWith('TRANSPORT'))")
    js(drv, f"document.querySelector('#wfb-dialog [data-form=\"{k}\"]').click()")
    form(drv, "r.relaxation")
    opts = js(drv, "return [...document.querySelectorAll('#wfb-dialog select[data-relax=mode] option')].map((o) => [o.value, o.disabled, o.title])")
    assert ["auto", True, mag_wf.TAU_REFUSED] in opts and ["fixed", False, ""] in opts, opts
    U.no_errors(drv)
