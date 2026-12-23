"""A spec opened in New Workflow, in Firefox and Chromium: each step's form holds the spec's settings and says so, the
untouched workflow writes the spec's steps back, a setting changed on the page leaves the others the spec's, and the two
buttons of the note at the top of a step bring the spec's settings back or leave them out."""
import json
import shutil

import pytest

import guiharness as H
import p4util as U
import setup_dom as D
import submit_util as SU

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")
from test_setup_soc_api import PBTE_CIF  # noqa: E402
from test_workflow_builder_step_options_e2e import _click  # noqa: E402

MGO = H.REPO_ROOT / "examples" / "gui" / "structures" / "MgO.cif"
TOL = {"custom_tolerances": {"TOLINTEG": "9 9 9 9 20", "TOLDEE": 10}}
SOC = {"soc": True, "soc_basis": "pob-tzvp-rev2-soc", "smear": 0.003, "tolerance_modifications": TOL,
       "basis_modifications": {"new_basis": "full.basis.triplezeta", "basis_set_type": "EXTERNAL"}}
SOC_SPEC = {"version": 1, "label": "soc", "inputs": {"type": "cif", "files": ["PbTe.cif"]}, "sequence": ["OPT", "SP"],
            "steps": {"SP_2": {"overrides": SOC, "note": "two-component"}}}
FREQ = {"mode": "GAMMA", "numderiv": 2, "intensities": True}
MANY = {"version": 1, "label": "many", "inputs": {"type": "cif", "files": ["MgO.cif"]},
        "sequence": ["OPT", "SP", "DOSS", "FREQ", "ELASTIC"],
        "steps": {"OPT_1": {"overrides": {"functional": "PBE0", "dft_functional": "PBE0"}},
                  "SP_2": {"overrides": {"method_modifications": {"new_functional": "PBE0", "use_dispersion": False},
                                         "kpoint_modifications": {"new_k_points": "6 12"},
                                         "scf_modifications": {"FMIXING": 55, "PPAN": False}},
                           "resources": {"ntasks": 7}},
                  "DOSS_3": {"settings_file": "doss_in.json"},
                  "FREQ_4": {"overrides": {"frequency_settings": FREQ}},
                  "ELASTIC_5": {"overrides": {"elastic_settings": {"mode": "ELASTCON", "numderiv": 5}}}}}
DOSS = {"version": "1.0", "type": "d3_configuration", "calculation_type": "DOSS",
        "configuration": {"projection_type": 3, "project_orbital_types": True, "element_only": False,
                          "include_element_totals": True, "energy_resolution": "standard", "n_points": "auto",
                          "output_format": 2, "npol": 9, "print_integrated": False, "calculation_type": "DOSS"}}


@pytest.fixture(scope="module", params=["firefox", "chromium"])
def app(request, tmp_path_factory):
    s = SU.Served(tmp_path_factory.mktemp(f"wfstep_{request.param}"), MACE_SITE_CONFIG="none")
    d = s.root / "c"
    d.mkdir()
    shutil.copyfile(MGO, d / "MgO.cif")
    (d / "PbTe.cif").write_text(PBTE_CIF)
    (d / "doss_in.json").write_text(json.dumps(DOSS))
    for spec in (SOC_SPEC, MANY):
        (d / f"{spec['label']}.json").write_text(json.dumps(spec))
    drv = None
    try:
        drv = H.firefox(1440, 900) if request.param == "firefox" else H.chromium(1440, 900)
        H.load(drv, s.base)
        yield drv
    finally:
        if drv is not None:
            drv.quit()
        s.stop()


def _open(drv, name):
    drv.execute_script("const d = document.getElementById('wfb-dialog'); if (d) d.close();")
    H.wait(drv, "return !document.getElementById('wfb-dialog') && !window.__maceWfBuilder", 30)
    drv.execute_script("window.__mace.run('explorer.workflow', {dir: 'c'})")
    H.wait(drv, "return window.__maceWfBuilder", 120)
    H.wait(drv, "const s = window.__maceWfBuilder.state(); return s.inputs || s.inputsError", 120)
    drv.execute_script("window.__maceWfBuilder.state().edited = false; window.__maceWfBuilder.openSpec(arguments[0])", f"c/{name}.json")
    H.wait(drv, "const s = window.__maceWfBuilder.state(); return s.clone && s.inputs && s.inputs.files.length === 1", 120)


def _step(drv, step):
    drv.execute_script("window.__maceWfBuilder.go(2)")
    _click(drv, f"[data-form='{step}']")
    _settled(drv, step)


def _settled(drv, step):
    H.wait(drv, f"const s = window.__maceWfBuilder.state(); return !s.formBusy['{step}'] && (s.forms['{step}'] || s.formError['{step}'])", 180)
    assert not drv.execute_script(f"return window.__maceWfBuilder.state().formError['{step}']")
    if drv.execute_script(f"return !!window.__maceWfBuilder.state().forms['{step}'].optionform"):
        H.wait(drv, f"return document.querySelector(\".wfb-form[data-step='{step}'] .sf-field[data-key]\")", 60)


def _set(drv, step, key, value):
    drv.execute_script(D.WFB_SET, step, key, value)
    _settled(drv, step)


def _shown(drv, step, key):
    return drv.execute_script(D.WFB_VALUE, step, key), drv.execute_script(D.WFB_LINE, step, key)


def _badge(drv, step):
    return drv.execute_script("return document.querySelector(arguments[0]).textContent", f"[data-form='{step}'] .su-badge")


def _press(drv, act, step):
    _click(drv, f".wfb-form[data-step='{step}'] [data-{act}]")
    _settled(drv, step)


def _written(drv):
    drv.execute_script("const b = window.__maceWfBuilder; b.state().preview = null; b.go(4); b.preview();")
    p = H.wait(drv, "const s = window.__maceWfBuilder.state(); return !s.previewing && (s.preview || s.previewError) ? (s.preview || {error: s.previewError}) : null", 600)
    assert not p.get("error") and p["code"] == 0, p.get("error") or p.get("refused")
    return json.loads(p["spec"]["text"]).get("steps", {}), {x["step"]: x["deck_text"] for x in p["projected"]}


def _records(deck):
    return [ln.rstrip() for ln in deck.splitlines()[1:] if ln.strip()]


def test_a_spin_orbit_step_reopened(app):
    drv = app
    _open(drv, "soc")
    _step(drv, "SP_2")
    assert _badge(drv, "SP_2") == "from the spec"
    assert _shown(drv, "SP_2", "soc")[0] is True and "from the spec" in _shown(drv, "SP_2", "soc")[1]
    assert _shown(drv, "SP_2", "basis_set")[0] == "TZVP-REV2" and "from the spec" in _shown(drv, "SP_2", "basis_set")[1]
    value, line = _shown(drv, "SP_2", "tolerance")
    assert value == "From the spec" and "TOLINTEG: 9 9 9 9 20" in line and "from the spec" in line, line
    note = drv.execute_script("const f = document.querySelector(\".wfb-form[data-step='SP_2']\"), n = f.querySelector('[data-part=kept]');"
                              " return f.firstElementChild === n ? n.innerText : null")
    assert note and "Spin-orbit coupling" in note and "SCF tolerances" in note and "Basis set" in note, note
    form_deck = drv.execute_script("return window.__maceWfBuilder.state().forms.SP_2.deck")
    steps, decks = _written(drv)
    assert steps == SOC_SPEC["steps"]
    assert _records(form_deck) == _records(decks["SP_2"]) and "TWOCOMPON" in form_deck
    # one setting changed: every other one stays
    _step(drv, "SP_2")
    _set(drv, "SP_2", "maxcycle", "222")
    assert _badge(drv, "SP_2") == "changed"
    steps, _ = _written(drv)
    assert steps["SP_2"] == {"overrides": {**SOC, "scf_modifications": {"MAXCYCLE": 222}}, "note": "two-component"}
    # back to the spec's
    _step(drv, "SP_2")
    _press(drv, "spec-back", "SP_2")
    assert _badge(drv, "SP_2") == "from the spec"
    assert _written(drv)[0] == SOC_SPEC["steps"]
    # spin-orbit off: its keys and the basis set it needs go, the tolerances stay
    _step(drv, "SP_2")
    _click(drv, D.wfb_control("SP_2", "soc"))
    _settled(drv, "SP_2")
    steps, decks = _written(drv)
    assert steps["SP_2"] == {"overrides": {"tolerance_modifications": TOL}, "note": "two-component"}
    assert "TWOCOMPON" not in decks["SP_2"] and "9 9 9 9 20" in decks["SP_2"]
    # none of the spec's settings
    _step(drv, "SP_2")
    _press(drv, "spec-drop", "SP_2")
    assert _badge(drv, "SP_2") == "inherited" and _shown(drv, "SP_2", "tolerance")[0] != "From the spec"
    assert "SP_2" not in _written(drv)[0]
    U.no_errors(drv)


def test_every_kind_of_step_reopened(app):
    drv = app
    _open(drv, "many")
    _step(drv, "OPT_1")
    assert "Set by the spec: Functional." in drv.execute_script(
        "return document.querySelector(\".wfb-form[data-step='OPT_1'] [data-part=kept]\").innerText")
    assert _shown(drv, "OPT_1", "functional") == ("PBE0", "PBE0 · from the spec")
    _step(drv, "SP_2")
    for key, value in (("functional", "PBE0"), ("dispersion", False), ("k_points_for_all_files", "6 12"),
                       ("fmixing", "55"), ("ppan", False)):
        assert _shown(drv, "SP_2", key)[0] == value and "from the spec" in _shown(drv, "SP_2", key)[1], key
    _step(drv, "DOSS_3")
    assert _shown(drv, "DOSS_3", "npol") == ("9", "9 · from the spec")
    _step(drv, "FREQ_4")
    assert _shown(drv, "FREQ_4", "ir")[0] is True
    value, line = _shown(drv, "FREQ_4", "freq_template")
    assert value == "From the spec" and "mode GAMMA" in line
    _step(drv, "ELASTIC_5")
    value, line = _shown(drv, "ELASTIC_5", "numderiv")
    assert value == "5" and "5 · from the spec" in line, line
    decks0 = {k: drv.execute_script(f"return window.__maceWfBuilder.state().forms['{k}'].deck") for k in ("SP_2", "FREQ_4")}
    drv.execute_script("window.__maceWfBuilder.go(3)")
    cores = H.wait(drv, "return document.querySelector(\"#wfb-dialog tr[data-step='SP_2'] [data-res='ntasks']\")", 120)
    assert cores.get_attribute("value") == "7"
    steps, decks = _written(drv)
    assert steps == MANY["steps"]                          # every form looked at, nothing changed
    for k, deck in decks0.items():
        assert _records(deck) == _records(decks[k]), k
    # one change on each: the rest of each step stays the spec's
    _step(drv, "OPT_1")
    _set(drv, "OPT_1", "fmixing", "41")
    _step(drv, "SP_2")
    _set(drv, "SP_2", "fmixing", "44")
    _step(drv, "DOSS_3")
    _set(drv, "DOSS_3", "npol", "11")
    _step(drv, "FREQ_4")
    _set(drv, "FREQ_4", "ir", False)
    freq = drv.execute_script("return window.__maceWfBuilder.state().forms.FREQ_4.deck")
    _step(drv, "ELASTIC_5")
    _set(drv, "ELASTIC_5", "stepsize", "0.02")
    _step(drv, "DOSS_3")
    drv.execute_script(D.WFB_SET, "DOSS_3", "npol", "10")      # the review is opened before the form has answered
    steps, decks = _written(drv)
    first = steps["OPT_1"]["overrides"]
    assert first["functional"] == first["dft_functional"] == "PBE0" and first["fmixing"] == 41
    want = json.loads(json.dumps(MANY["steps"]["SP_2"]))
    want["overrides"]["scf_modifications"]["FMIXING"] = 44
    assert steps["SP_2"] == want
    assert steps["DOSS_3"] == {"settings_file": "DOSS_3_settings.json"}
    text = drv.execute_script("return window.__maceWfBuilder.draft().steps.DOSS_3.settings_text")
    assert json.loads(text) == {**DOSS, "configuration": {**DOSS["configuration"], "npol": 10}}
    # IR off is MACE's own default: its key goes, and the input has no intensities, as the form showed
    assert steps["FREQ_4"]["overrides"] == {"frequency_settings": {k: v for k, v in FREQ.items() if k != "intensities"}}
    assert "INTENS" in _records(decks0["FREQ_4"]) and "NOINTENS" in _records(decks["FREQ_4"])
    assert _records(freq) == _records(decks["FREQ_4"])
    assert steps["ELASTIC_5"]["overrides"]["elastic_settings"] == {"mode": "ELASTCON", "numderiv": 5, "stepsize": 0.02}
    U.no_errors(drv)
