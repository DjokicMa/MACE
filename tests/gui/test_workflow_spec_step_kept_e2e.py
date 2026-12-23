"""A spec opened in New Workflow, in Firefox and Chromium, part 2 (part 1: test_workflow_spec_step_e2e.py): a value typed
over and back stays the spec's, a setting changed just before Review is in what is written, a step given another code
starts again, and the names and the Magnetic order of the spec stay."""
import json
import shutil

import pytest

import guiharness as H
import p4util as U
import submit_util as SU
from test_workflow_spec_step_e2e import _badge, _open, _records, _set, _shown, _step, _written

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

EX = H.REPO_ROOT / "examples" / "gui" / "structures"
NIO = H.REPO_ROOT / "tests" / "data" / "mcif" / "NiO_afm.cif"
# the values the step before has (30, 800, HSE06), named by the spec all the same: they are the step's own
SAME = {"scf_modifications": {"FMIXING": 30, "MAXCYCLE": 800},
        "method_modifications": {"new_functional": "HSE06", "use_dispersion": True}}
FIRST = {"tolerances": {"TOLINTEG": "9 9 9 9 20", "TOLDEE": 10}, "fmixing": 41}
SPECS = {
    "same": {"version": 1, "label": "same", "inputs": {"type": "cif", "files": [{"file": "MgO.cif", "name": "Rocksalt"}]},
             "sequence": ["OPT", "SP"], "steps": {"OPT_1": {"overrides": FIRST}, "SP_2": {"overrides": SAME}}},
    "order": {"version": 2, "label": "order", "inputs": {"type": "cif", "files": ["NiO.cif"],
                                                         "magnetic": {"order": "ferromagnetic"}},
              "sequence": ["OPT", "SP"]},
    "first": {"version": 1, "label": "first", "inputs": {"type": "cif", "files": ["MgO.cif"]}, "sequence": ["OPT", "SP", "DOSS"],
              "steps": {"SP_2": {"overrides": {
                  "method_modifications": {"new_functional": "PBE0", "use_dispersion": True},
                  "kpoint_modifications": {"new_k_points": "6 12"},
                  "tolerance_modifications": {"custom_tolerances": {"TOLINTEG": "9 9 9 9 20", "TOLDEE": 10}}}}}}}
# the step's form answers late, and the order of what the page asks is kept
HOLD = """const real = window.__maceRealFetch || (window.__maceRealFetch = window.fetch); window.__maceOrder = [];
window.fetch = async (...a) => {
  const url = String((a[0] && a[0].url) || a[0]), form = url.includes('workflow/step-form');
  if (url.includes('workflow/preview')) window.__maceOrder.push('preview asked');
  if (form) await new Promise((ok) => setTimeout(ok, 2500));
  const r = await real(...a);
  if (form) window.__maceOrder.push('form answered');
  return r;
};"""


@pytest.fixture(scope="module", params=["firefox", "chromium"])
def app(request, tmp_path_factory):
    s = SU.Served(tmp_path_factory.mktemp(f"wfkept_{request.param}"), MACE_SITE_CONFIG="none")
    d = s.root / "c"
    d.mkdir()
    shutil.copyfile(EX / "MgO.cif", d / "MgO.cif")
    shutil.copyfile(NIO, d / "NiO.cif")
    for name, spec in SPECS.items():
        (d / f"{name}.json").write_text(json.dumps(spec))
    drv = None
    try:
        drv = H.firefox(1440, 900) if request.param == "firefox" else H.chromium(1440, 900)
        H.load(drv, s.base)
        yield drv
    finally:
        if drv is not None:
            drv.quit()
        s.stop()


def _spec_text(drv):
    return json.loads(drv.execute_script("return window.__maceWfBuilder.state().preview.spec.text"))


def test_a_value_typed_over_and_back_is_the_specs(app):
    drv = app
    _open(drv, "same")
    _step(drv, "SP_2")
    for key, other, own in (("fmixing", "44", "30"), ("maxcycle", "222", "800"), ("functional", "PBE0", "HSE06")):
        _set(drv, "SP_2", key, other)
        assert _badge(drv, "SP_2") == "changed", key
        _set(drv, "SP_2", key, own)
        assert _badge(drv, "SP_2") == "from the spec", key
        assert "from the spec" in _shown(drv, "SP_2", key)[1], key
    _step(drv, "OPT_1")
    _set(drv, "OPT_1", "tolerance", "Standard")
    assert _badge(drv, "OPT_1") == "changed" and _shown(drv, "OPT_1", "tolerance")[0] == "Standard"
    assert _shown(drv, "OPT_1", "tolerance")[1].endswith("yours (default: TOLINTEG: 9 9 9 9 20, TOLDEE: 10 · from the spec)")
    _set(drv, "OPT_1", "tolerance", "From the spec")
    assert _badge(drv, "OPT_1") == "from the spec"
    # the step before changes: the values the spec names do not follow it
    _set(drv, "OPT_1", "fmixing", "50")
    steps, decks = _written(drv)
    assert steps["SP_2"] == {"overrides": SAME}
    assert steps["OPT_1"]["overrides"] == {**FIRST, "fmixing": 50, "scf_settings": {"fmixing": 50}}
    deck = _records(decks["SP_2"])
    assert deck[deck.index("FMIXING") + 1] == "30"
    assert [f["name"] for f in _spec_text(drv)["inputs"]["files"]] == ["Rocksalt"]
    U.no_errors(drv)


def test_a_setting_changed_just_before_review_is_written(app):
    drv = app
    _open(drv, "same")
    _step(drv, "SP_2")
    drv.execute_script(HOLD)
    try:
        from setup_dom import WFB_SET
        drv.execute_script(WFB_SET, "SP_2", "functional", "PBE0")
        assert drv.execute_script("return window.__maceWfBuilder.state().formBusy.SP_2") is True
        steps, decks = _written(drv)                         # Review at once: the form has not answered
        order = drv.execute_script("return window.__maceOrder")
    finally:
        drv.execute_script("window.fetch = window.__maceRealFetch")
    assert order.index("form answered") < order.index("preview asked"), order
    assert steps["SP_2"]["overrides"]["method_modifications"] == {"new_functional": "PBE0", "use_dispersion": True}
    assert "PBE0-D3" in _records(decks["SP_2"])
    U.no_errors(drv)


def test_a_step_given_another_code_starts_again(app):
    drv = app
    _open(drv, "same")
    _step(drv, "SP_2")
    codes = drv.execute_script("window.__maceWfBuilder.go(1);"
                               " return [...document.querySelectorAll(\"[data-code-step='SP_2'] option\")].map((o) => [o.value, o.disabled])")
    assert ["qe", False] in codes, codes
    for code in ("qe", "crystal"):
        drv.execute_script("window.__maceWfBuilder.go(1); const s = document.querySelector(\"[data-code-step='SP_2']\");"
                           " s.value = arguments[0]; s.dispatchEvent(new Event('change', {bubbles: true}));", code)
        H.wait(drv, "return (window.__maceWfBuilder.state().draft.steps.SP_2.code || 'crystal') === arguments[0]", 60, code)
    assert drv.execute_script("return window.__maceWfBuilder.state().draft.steps.SP_2.kept === undefined")
    _step(drv, "SP_2")
    assert _badge(drv, "SP_2") == "inherited"
    assert not drv.execute_script("return !!document.querySelector(\".wfb-form[data-step='SP_2'] [data-part=kept]\")")
    assert "SP_2" not in _written(drv)[0]
    U.no_errors(drv)


def test_the_specs_magnetic_order_is_the_specs_until_changed(app):
    drv = app
    _open(drv, "order")
    _step(drv, "OPT_1")
    assert _badge(drv, "OPT_1") == "from the spec"
    value, line = _shown(drv, "OPT_1", "magnetic.order")
    assert value == "ferromagnetic" and "from the spec" in line, line
    _set(drv, "OPT_1", "magnetic.order", "nonmagnetic")
    assert _badge(drv, "OPT_1") == "changed" and "from the spec" not in _shown(drv, "OPT_1", "magnetic.order")[1]
    _set(drv, "OPT_1", "magnetic.order", "ferromagnetic")
    assert _badge(drv, "OPT_1") == "from the spec"
    _written(drv)
    assert _spec_text(drv)["inputs"]["magnetic"] == {"order": "ferromagnetic"}
    U.no_errors(drv)


def test_a_step_that_becomes_the_first_one(app):
    """The step before it removed: what its form shows is what is written, and nothing of the spec stops Review."""
    drv = app
    _open(drv, "first")
    _step(drv, "SP_2")
    drv.execute_script("window.__maceWfBuilder.go(1); document.querySelector(\"[data-remove='0']\").click();")
    H.wait(drv, "return window.__maceWfBuilder.state().draft.sequence.join() === 'SP,DOSS'", 30)
    note = "const n = document.querySelector('#wfb-dialog [data-part=first-note]'); return n && n.innerText"
    said = H.wait(drv, note, 10)
    assert "SP (step 1) now starts from your structures" in said and "Not taken along: SCF tolerances, k-point mesh." in said, said
    _step(drv, "SP_1")
    assert _shown(drv, "SP_1", "functional")[0] == "PBE0" and _shown(drv, "SP_1", "tolerance")[0] == "Standard"
    form = drv.execute_script("return window.__maceWfBuilder.state().forms.SP_1.deck")
    steps, _ = _written(drv)
    assert steps["SP_1"]["overrides"]["functional"] == "PBE0-D3" and "method_modifications" not in steps["SP_1"]["overrides"]
    deck = drv.execute_script("return window.__maceWfBuilder.state().preview.first_step[0].deck_text")
    assert _records(form) == _records(deck) and "PBE0-D3" in _records(deck)
    U.no_errors(drv)
