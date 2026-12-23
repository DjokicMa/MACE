"""Switching a later SP step to spin-orbit coupling in the New Workflow dialog (1.1.6): the step's inherited
internal basis set becomes the matching external library, the heavy atoms take the official SOC basis set,
the group says why, the internal sets and the functionals without a two-component form are grayed out, and
the projected deck in the review is a SOC deck."""
import shutil

import pytest

import guiharness as H
import setup_dom as D
import submit_util as SU
from test_setup_soc_api import PBTE_CIF
from test_workflow_builder_step_options_e2e import _click

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")

FORM = ".wfb-form[data-step='SP_2']"
SOC = D.wfb_control("SP_2", "soc")


@pytest.fixture
def app(tmp_path):
    if not (H.REPO_ROOT / "test" / "CIFs").exists():
        pytest.skip("test/ data corpus not present")
    from fake_slurm import FakeSlurm
    root = tmp_path / "proj"
    (root / "cifs").mkdir(parents=True)
    for n in ("A", "B"):
        (root / "cifs" / f"{n}.cif").write_text(PBTE_CIF)
    fake = FakeSlurm(tmp_path / "fs")
    env = SU.fake_env(fake, tmp_path)
    env.pop("XDG_CACHE_HOME")
    env.update(MACE_GUI_TEST_HOOKS="1", MACE_GUI_NO_WARMUP="1", MACE_SITE_CONFIG="none")
    proc, base, _ = H.start_server(root, tmp_path / "xdg", **env)
    drv = H.browser(width=1440, height=900)     # Firefox unless MACE_GUI_BROWSER names Chromium
    try:
        H.load(drv, base)
        yield {"drv": drv}
    finally:
        drv.quit()
        proc.terminate()
        proc.wait(timeout=15)


def test_soc_on_picks_a_basis_the_soc_deck_can_take(app):
    drv = app["drv"]
    drv.execute_script("window.__mace.run('explorer.workflow', {dir: 'cifs'})")
    H.wait(drv, "const s = window.__maceWfBuilder && window.__maceWfBuilder.state(); return s && s.inputs && s.inputs.files.length === 2", 60)
    _click(drv, "[data-act='next']")
    _click(drv, "[data-template='opt_sp']")
    H.wait(drv, "return document.querySelectorAll('.wfb-chain .wfb-node').length === 2")
    _click(drv, "[data-act='next']")
    _click(drv, "[data-form='SP_2']")
    H.wait(drv, f"return document.querySelector({SOC!r})", 120)
    _click(drv, SOC)
    H.wait(drv, "const s = window.__maceWfBuilder.state(); const x = s.draft.steps.SP_2; return !s.formBusy.SP_2 && x.soc && x.soc.soc_basis === 'pob-tzvp-rev2-soc' && x.answers.basis_set === 'TZVP-REV2'", 120)
    H.wait(drv, f"return document.querySelector({D.wfb_control('SP_2', 'basis_set')!r})", 60)
    note = drv.execute_script(f"const e = document.querySelector(\"{FORM} [data-part='soc-basis']\"); return e && e.textContent")
    assert note and "TZVP-REV2" in note and "pob-TZVP-rev2-SOC" in note, note
    off = [v for v, _, _, dis in drv.execute_script(D.WFB_OPTIONS, "SP_2", "basis_set") if dis]
    assert "POB-TZVP-REV2" in off and "TZVP-REV2" not in off, off
    fn_off = [v for v, _, _, dis in drv.execute_script(D.WFB_OPTIONS, "SP_2", "functional") if dis]
    # the inherited HSE06 stays selectable (the SOC deck takes PBE0-D3 for it, and says so)
    assert "M06" in fn_off and "PBE0" not in fn_off and "HSE06" not in fn_off, fn_off
    errors = drv.execute_script(f"return [...document.querySelectorAll(\"{FORM} [data-part='soc-error']\")].map((e) => e.textContent)")
    assert not errors, errors
    notes = drv.execute_script(f"return [...document.querySelectorAll(\"{FORM} [data-part='soc-warning']\")].map((e) => e.textContent)")
    assert any("so this spin-orbit step uses PBE0-D3" in n for n in notes), notes
    # switched off again: the basis set goes back to the parent's
    _click(drv, SOC)
    H.wait(drv, "const s = window.__maceWfBuilder.state(); const x = s.draft.steps.SP_2; return !s.formBusy.SP_2 && !x.soc && !('basis_set' in (x.answers || {}))", 120)
    _click(drv, SOC)
    H.wait(drv, "const s = window.__maceWfBuilder.state(); const x = s.draft.steps.SP_2; return !s.formBusy.SP_2 && x.soc && x.answers.basis_set === 'TZVP-REV2'", 120)
    _click(drv, "[data-act='next']")
    H.wait(drv, "return window.__maceWfBuilder.state().sec === 3")
    H.wait(drv, "const s = window.__maceWfBuilder.state(); return s.defaults && !s.defaultsBusy", 120)
    _click(drv, "[data-act='next']")
    H.wait(drv, "const s = window.__maceWfBuilder.state(); return (s.preview && !s.previewing) || s.previewError", 300)
    p = drv.execute_script("return window.__maceWfBuilder.state().preview")
    assert p and p["code"] == 0, drv.execute_script("return window.__maceWfBuilder.state().previewError")
    sp = {s["step"]: s for s in p["projected"]}["SP_2"]["deck_text"]
    assert "TWOCOMPON" in sp and "STUTSC" in sp
    assert not H.errors(drv), H.errors(drv)


# a basis the step offers besides the one SOC picks (the form's "External sets (MACE's bundled libraries)" group:
# DZVP-REV2, TZVP-REV2, ...; read from setup_dom.WFB_OPTIONS at the base, G0-B hand-off step 3)
OTHER = "DZVP-REV2"
SP2 = "const s = window.__maceWfBuilder.state(); const x = s.draft.steps.SP_2;"


def _sp2_form(drv):
    """The New Workflow dialog's OPT -> SP chain on the two PbTe structures, at SP (step 2)'s Settings."""
    drv.execute_script("window.__mace.run('explorer.workflow', {dir: 'cifs'})")
    H.wait(drv, "const s = window.__maceWfBuilder && window.__maceWfBuilder.state(); return s && s.inputs && s.inputs.files.length === 2", 60)
    _click(drv, "[data-act='next']")
    _click(drv, "[data-template='opt_sp']")
    H.wait(drv, "return document.querySelectorAll('.wfb-chain .wfb-node').length === 2")
    _click(drv, "[data-act='next']")
    _click(drv, "[data-form='SP_2']")
    H.wait(drv, f"return document.querySelector({SOC!r})", 120)


def _pick_basis(drv, value):
    """Pick ``value`` in SP_2's Basis set menu as a user does (Selenium's Select on the row's own select)."""
    from selenium.webdriver.common.by import By
    from selenium.webdriver.support.ui import Select
    offered = {v: dis for v, _, _, dis in drv.execute_script(D.WFB_OPTIONS, "SP_2", "basis_set")}
    assert offered.get(value) is False, offered            # offered and not grayed out
    i = drv.execute_script(D._WFB_ROW + "return String(f.choices.findIndex((c) => c.value === arguments[2]));", "SP_2", "basis_set", value)
    Select(drv.find_element(By.CSS_SELECTOR, f"{D.wfb_field('SP_2', 'basis_set')} .sf-ctl select")).select_by_value(i)
    H.wait(drv, f"{SP2} return !s.formBusy.SP_2 && (x.answers || {{}}).basis_set === {value!r}", 120)


def test_a_basis_set_by_hand_before_soc_comes_back_after_soc_off(app):
    drv = app["drv"]
    _sp2_form(drv)
    _pick_basis(drv, OTHER)
    _click(drv, SOC)
    # On keeps a basis the step already has (the SOC deck takes an external set: this one is)
    H.wait(drv, f"{SP2} return !s.formBusy.SP_2 && x.soc && x.soc.soc === true", 120)
    assert drv.execute_script(f"{SP2} return x.answers.basis_set") == OTHER
    _click(drv, SOC)
    H.wait(drv, f"{SP2} return !s.formBusy.SP_2 && !x.soc", 120)
    assert drv.execute_script(f"{SP2} return x.answers.basis_set") == OTHER
    assert drv.execute_script(D.WFB_VALUE, "SP_2", "basis_set") == OTHER
    assert not H.errors(drv), H.errors(drv)


def test_a_basis_picked_after_soc_on_stays_after_soc_off(app):
    drv = app["drv"]
    _sp2_form(drv)
    _click(drv, SOC)
    # On writes the SOC deck's basis (TZVP-REV2 for the inherited internal POB-TZVP-REV2, as the case above)
    H.wait(drv, f"{SP2} return !s.formBusy.SP_2 && x.soc && x.answers.basis_set === 'TZVP-REV2'", 120)
    _pick_basis(drv, OTHER)
    _click(drv, SOC)
    H.wait(drv, f"{SP2} return !s.formBusy.SP_2 && !x.soc", 120)
    # the user's pick is theirs: Off takes back only the basis SOC wrote
    assert drv.execute_script(f"{SP2} return x.answers.basis_set") == OTHER
    assert drv.execute_script(D.WFB_VALUE, "SP_2", "basis_set") == OTHER
    assert not H.errors(drv), H.errors(drv)
