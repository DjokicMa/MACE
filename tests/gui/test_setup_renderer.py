"""The generic Setup renderer (schema_form.js, CODES contract section 11) in the browser.

Without the development fakes the Setup pane is CRYSTAL's own and nothing of the renderer shows: no
Code row, no generic form, the same pane as before the renderer (compared with a capture of the W12
base when MACE_TEST_SETUP_PANE names one). With them, a Code row lists the fakes, and another code
draws its setup/form answer: fields appear and hide by their visible_when, a calculation the code
does not run with the chosen method is grayed with the reason, and picking CRYSTAL again shows its
pane unchanged. The JS When evaluator agrees with tests/data/when_cases.json case by case.

MACE_TEST_SETUP_PANE=<file> compares the CRYSTAL pane with that capture; with
MACE_TEST_SETUP_PANE_WRITE=1 the capture is written instead (run once on the base tree)."""
import json
import os
import re
import sys
from pathlib import Path

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")
sys.path.insert(0, str(H.REPO_ROOT))

CIF = "structures/MgO.cif"
WHEN_CASES = H.REPO_ROOT / "tests" / "data" / "when_cases.json"
CAPTURE = os.environ.get("MACE_TEST_SETUP_PANE")
SF = "const SF = await import(document.querySelector('script[src*=\"/js/shell.js\"]').src.replace('shell.js', 'setup/schema_form.js'));"

READY = """const m = window.__mace.setup, a = window.__mace.activeDoc(); if (!m || !a) return false;
    const subj = m.subject(); if (!subj || subj.id !== (a.setupFor || a.id)) return false;
    const s = m.state(); return s && s.result && !s.busy && !s.pendingRun"""

# the pane as HTML: ids masked (they name the document), the footer's live state line emptied, and
# with arguments[0] the Code row left out
PANE = """const p = document.querySelector('#inspector .setup'); if (!p) return null;
    const c = p.cloneNode(true); if (arguments[0]) c.querySelectorAll('.su-code').forEach((x) => x.remove());
    c.querySelectorAll('#su-state').forEach((x) => { x.textContent = ''; }); return c.outerHTML;"""

# the pane (as PANE reads it) unchanged for half a second
SETTLED = """const p = document.querySelector('#inspector .setup'); if (!p) return false;
    const c = p.cloneNode(true); c.querySelectorAll('#su-state').forEach((x) => { x.textContent = ''; });
    const h = c.outerHTML, t = Date.now(), s = window.__suSettled;
    if (!s || s.h !== h) { window.__suSettled = {h: h, t: t}; return false; }
    return t - s.t >= 500;"""


def pane(drv, without_code_row=False):
    html = drv.execute_script(PANE, without_code_row)
    html = re.sub(r'\s(id|for|aria-labelledby|aria-describedby|aria-controls)="[^"]*"', r' \1="#"', html)
    return _static(re.sub(r"\b[0-9a-f]{12,64}\b", "#hash", html))         # cli_hash and sha256 texts


def settle(drv):
    """Wait until the Setup pane has not changed for half a second."""
    drv.execute_script("window.__suSettled = null")
    H.wait(drv, SETTLED, 30)


def _static(html):
    """The static files' version in their URLs: a hash of the checkout's files, so it differs per tree."""
    return re.sub(r"static/v-[0-9A-Za-z]+/", "static/v-#/", html)


def open_setup(drv):
    drv.execute_script("""try { Object.keys(localStorage).filter((k) => k.startsWith('mace.gui.setup.')).forEach((k) => localStorage.removeItem(k)); } catch (e) {}""")
    U.open_doc(drv, CIF)
    drv.execute_script("window.__mace.run('calc.setup', {open: true})")
    H.wait(drv, "return !!document.querySelector('#inspector .setup')", 30)
    H.wait(drv, READY, 120)
    settle(drv)


def pick(drv, sel, value):
    drv.execute_script("""const s = document.querySelector(arguments[0]); s.value = arguments[1];
        s.dispatchEvent(new Event('change', {bubbles: true}));""", sel, value)


def row(drv, key):
    """{shown, text} of the generic form's row for ``key``; None when the form has no such row."""
    return drv.execute_script("""const r = document.querySelector(`#inspector .su-form .sf-field[data-key="${arguments[0]}"]`);
        return r ? {shown: !r.hidden && r.offsetParent !== null, text: r.textContent} : null;""", key)


def options(drv, sel):
    return drv.execute_script("""const s = document.querySelector(arguments[0]); if (!s) return null;
        return [...s.options].map((o) => ({value: o.value, text: o.textContent, disabled: o.disabled}));""", sel)


def _compare_with_capture(html, write=False):
    if not CAPTURE:
        return
    path = Path(CAPTURE)
    if os.environ.get("MACE_TEST_SETUP_PANE_WRITE") == "1":
        if write:
            path.write_text(html)
        return
    assert _static(path.read_text()) == html, "the CRYSTAL Setup pane differs from the base capture"


@pytest.fixture(scope="module")
def plain(tmp_path_factory):
    a = U.start_app(tmp_path_factory.mktemp("renderer_plain"))
    try:
        yield a
    finally:
        U.stop_app(a)


@pytest.fixture(scope="module")
def fakes(tmp_path_factory):
    a = U.start_app(tmp_path_factory.mktemp("renderer_fakes"), MACE_DEV_FAKE_CODES="1")
    try:
        yield a
    finally:
        U.stop_app(a)


# ------------------------------------------------------------ without the switch: CRYSTAL's pane, unchanged
@pytest.mark.guismoke
def test_crystal_pane_is_unchanged_without_the_fakes(plain):
    drv, base = plain[0], plain[1]
    U.reset(drv)
    open_setup(drv)
    html = pane(drv, True)              # the Code row (CRYSTAL, QE, LAMMPS) left out: the rest is CRYSTAL's pane
    # CRYSTAL's rows are drawn by the form renderer since UXR2-SF2 (its own host, su-cry-form), without the Code row
    assert 'class="su-form su-cry-form' in html and "su-code" not in html and "sf-field" in html and "su-code" in pane(drv)
    assert drv.execute_script("return !!document.querySelector('#inspector .su-step[aria-label=Structure]')")
    _compare_with_capture(html, write=True)
    st, _, codes = U.req(base, "api/setup/codes")
    assert st == 200 and len(codes["codes"]) == 3, codes
    if not H.remote():
        from mace.gui import server
        st, _, got = U.req(base, "api/setup/schema")
        assert st == 200 and json.dumps(got) == json.dumps(server._setup_schema())
    U.no_errors(drv)


@pytest.mark.guismoke
def test_when_in_js_agrees_with_every_case(plain):
    drv = plain[0]
    cases = json.loads(WHEN_CASES.read_text())
    bad = drv.execute_async_script("const done = arguments[arguments.length - 1]; (async () => {" + SF + """
        return arguments[0].filter((c) => SF.evalWhen(c.when, c.mapping) !== c.expect).map((c) => c.id); })()
        .then(done, (e) => done(['error: ' + e.message]));""", cases)
    assert len(cases) == 70 and bad == [], bad


def test_another_schema_version_is_refused_with_no_fields(plain):
    drv = plain[0]
    got = drv.execute_async_script("const done = arguments[arguments.length - 1]; (async () => {" + SF + """
        const host = document.createElement('div'); document.body.appendChild(host);
        const field = {key: 'x.n', type: 'int', label: 'n', section: '', scope: 'code', default: {value: 1, origin: 'manual', note: ''}};
        SF.render(host, {schema: 'mace.optionform/2', host: 'setup', selection: {}, sections: [], fields: [field], refusals: [],
                         substitutions: [], values: {}}, {}, () => {});
        const out = {text: host.textContent.trim(), fields: host.querySelectorAll('.sf-field, input, select').length};
        host.remove(); return out; })().then(done, (e) => done({error: e.message}));""")
    assert got == {"text": "this form needs a newer MACE: schema mace.optionform/2 is not supported", "fields": 0}, got


# ------------------------------------------------------------ with the switch: the Code row and the generic form
@pytest.mark.guismoke
def test_the_fakes_draw_the_generic_form(fakes):
    drv = fakes[0]
    U.reset(drv)
    open_setup(drv)
    H.wait(drv, "const s = document.querySelector('#inspector #su-code-name'); return !!s && [...s.options].some((o) => o.value === 'fake_mc')", 30)
    names = [o["value"] for o in options(drv, "#su-code-name")]
    default = names[0]
    assert names[1:] == ["qe", "lammps", "fake", "fake_md", "fake_mc"], names
    crystal = pane(drv)
    assert drv.execute_script("return !!document.querySelector('#inspector .su-step[aria-label=Structure]')")
    _compare_with_capture(pane(drv, without_code_row=True))

    # FAKE: its first calculation is taken and its default method shown (UX-4b §1.1: none is posted); the SCF fields
    # show in CRYSTAL23's frame (1 Structure, 2 Settings, 3 Save), without CRYSTAL's footer
    pick(drv, "#su-code-name", "fake")
    H.wait(drv, """const r = document.querySelector('#inspector .su-form .sf-field[data-key="scf.energy_tol"]');
        return !!r && !r.hidden && window.__mace.setup.state().code.calc_type === 'OPT'""", 30)
    assert row(drv, "fake.cutoff") is not None
    assert drv.execute_script("""return !!document.querySelector('#inspector .su-code-s1[aria-label=Structure]')
        && !document.querySelector('#inspector .su-foot')""")

    # FAKEMD does not run FAKE's dft method: it takes its own default (setup/form's subject.default_method; Marcus,
    # round 52: a Code pick never carries a method the new code does not offer), with no refusal
    dft = drv.execute_script("return window.__mace.setup.state().code.form.subject.default_method")
    pick(drv, "#su-code-name", "fake_md")
    H.wait(drv, """const c = window.__mace.setup.state().code; return !!c && c.name === 'fake_md' && !!c.form && !c.method
        && !!c.form.subject.default_method && !document.querySelector('#inspector .su-form .sf-refusals')""", 30)
    assert drv.execute_script("return window.__mace.setup.state().code.form.subject.default_method") != dft

    # with its own method MD is offered in the grid, the SCF fields are gone and the forcefield ones show
    assert drv.execute_script("""const b = document.querySelector('#inspector [data-cs-calc="MD"]');
        return !!b && b.getAttribute('aria-disabled') !== 'true'""")
    assert row(drv, "scf.energy_tol") is None
    H.wait(drv, """const r = document.querySelector('#inspector .su-form .sf-field[data-key="min.force_tol"]');
        return !!r && !r.hidden""", 30)

    # a bad value comes back as the server's refusal, above the fields (a number input keeps only numbers)
    drv.execute_script("""const i = document.querySelector('#inspector .su-form .sf-field[data-key="min.max_steps"] input');
        i.value = '2.5'; i.dispatchEvent(new Event('change', {bubbles: true}));""")
    H.wait(drv, """const r = document.querySelector('#inspector .su-form .sf-refusals');
        return !!r && r.textContent.includes("'min.max_steps' must be an integer")""", 30)

    # CRYSTAL again: its pane as it was
    pick(drv, "#su-code-name", default)
    H.wait(drv, "return !!document.querySelector('#inspector .su-step[aria-label=Structure]')", 30)
    settle(drv)
    assert pane(drv) == crystal
    U.no_errors(drv)
