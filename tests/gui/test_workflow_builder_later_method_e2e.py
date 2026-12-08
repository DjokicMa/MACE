"""A later SCF step's method rows in the New Workflow dialog, on Firefox and Chromium.

Round 67 ("…even withing gui and cli, arent there different routes like in the workflow mode vs individual setups"),
round 68 ("a": a difference is a defect), round 59 (the Hartree-Fock methods with the composites as a group beneath
them) and round 74 H1 ("H1 a": UHF when spin is on). The SP step of OPT → SP lists Calculation Setup's follow-up rows:
Method type (Hartree-Fock, DFT), the D3 form and gCP, and the GUESSP restart, which is one value for the workflow (the
spec's execution.guessp_restart) and reaches the spec the preview writes. The first step's k-point mesh is a numbered
list. Every row is keyboard reachable and the dialog has no horizontal scroll at 1280 × 800.
"""
import json
import shutil

import pytest

import guiharness as H
import setup_dom as D
import submit_util as SU
from test_workflow_builder_step_options_e2e import _click

pytestmark = [pytest.mark.gui, pytest.mark.guismoke]
pytest.importorskip("selenium.webdriver")

TEST_DATA = H.REPO_ROOT / "test"


@pytest.fixture(params=["firefox", "chromium"])
def app(request, tmp_path):
    cif = TEST_DATA / "CIFs" / "1_dia_opt_rev1.cif"
    if not cif.exists():
        pytest.skip("test/ data corpus not present")
    from fake_slurm import FakeSlurm
    root = tmp_path / "proj"
    (root / "cifs").mkdir(parents=True)
    for n in ("A", "B"):
        shutil.copy(cif, root / "cifs" / f"{n}.cif")
    fake = FakeSlurm(tmp_path / "fs")
    env = SU.fake_env(fake, tmp_path)
    env.pop("XDG_CACHE_HOME")
    env.update(MACE_GUI_TEST_HOOKS="1", MACE_GUI_NO_WARMUP="1", MACE_SITE_CONFIG="none")
    proc, base, _ = H.start_server(root, tmp_path / "xdg", **env)
    drv = H.browser(request.param, width=1280, height=800)
    try:
        H.load(drv, base)
        yield {"drv": drv, "base": base, "root": root}
    finally:
        drv.quit()
        proc.terminate()
        proc.wait(timeout=15)


def _ids(drv):
    return drv.execute_script(D.WFB_KEYS, "SP_2")


def _opts(drv, fid):
    return [[g, v] for v, _, g, _ in drv.execute_script(D.WFB_OPTIONS, "SP_2", fid)]


def _settled(drv, k="SP_2"):
    H.wait(drv, f"const s = window.__maceWfBuilder.state(); return !s.formBusy.{k} && s.forms.{k}", 180)


def _no_hscroll(drv):
    return drv.execute_script("const d = document.querySelector('.wfb-form') || document.documentElement; "
                              "return document.documentElement.scrollWidth <= document.documentElement.clientWidth "
                              "&& d.scrollWidth <= d.clientWidth + 1")


def _focusable(drv, css):
    return drv.execute_script(f"const e = document.querySelector({css!r}); if (!e) return false; e.focus(); "
                              "return document.activeElement === e && e.tabIndex >= 0")


def test_later_sp_lists_the_method_rows_and_the_workflows_guessp(app):
    drv = app["drv"]
    drv.execute_script("window.__mace.run('explorer.workflow', {dir: 'cifs'})")
    H.wait(drv, "const s = window.__maceWfBuilder && window.__maceWfBuilder.state(); return s && s.inputs && s.inputs.files.length === 2", 60)
    _click(drv, "[data-act='next']")
    _click(drv, "[data-template='opt_sp']")
    H.wait(drv, "return document.querySelectorAll('.wfb-chain .wfb-node').length === 2")
    _click(drv, "[data-act='next']")
    # the first step's k-point mesh: Setup's box, the mesh the structure gives as its placeholder, the chain's value
    # named on its line
    box = H.wait(drv, f"const e = document.querySelector({D.wfb_control('OPT_1', 'k_mesh')!r}); return e && e.placeholder ? e : null", 180)
    assert box.get_attribute("placeholder").strip(), box.get_attribute("placeholder")
    assert drv.execute_script(D.WFB_LINE, "OPT_1", "k_mesh").endswith(" · workflow default")
    _click(drv, "[data-form='SP_2']")
    H.wait(drv, f"return document.querySelector({D.wfb_control('SP_2', 'method')!r})", 180)
    _settled(drv)
    ids = _ids(drv)
    # Calculation Setup's follow-up order: Method type first, then the functional, its dispersion, the D3 form and gCP
    assert ids.index("method") < ids.index("functional") < ids.index("dispersion") < ids.index("dispersion_form") \
        < ids.index("gcp"), ids
    assert "guessp_restart" in ids and "scf_direct" in ids, ids
    assert [v for _, v in _opts(drv, "method")] == ["Hartree-Fock (HF)", "Density Functional Theory (DFT)", "Post-HF"]
    for css in (D.wfb_control("SP_2", "method"), D.wfb_control("SP_2", "dispersion_form"),
                D.wfb_control("SP_2", "guessp_restart")):
        assert _focusable(drv, css), css
    assert _no_hscroll(drv)
    # Hartree-Fock: its methods with the composites as a group beneath them, UHF (spin on) by default
    H.wait(drv, f"return document.querySelector({D.wfb_control('SP_2', 'method')!r})", 300)
    drv.execute_script(D.WFB_SET, "SP_2", "method", "Hartree-Fock (HF)")
    H.wait(drv, "const s = window.__maceWfBuilder.state(); return !s.formBusy.SP_2 && s.forms.SP_2 && "
                "(s.forms.SP_2.form || []).some((f) => f.id === 'functional' && f.value === 'UHF')", 180)
    H.wait(drv, f"return [...document.querySelectorAll({D.wfb_control('SP_2', 'functional')!r} + ' option')].length && "
                "window.__maceWfBuilder.state().forms.SP_2.optionform.fields.find((f) => f.key === 'functional')"
                ".choices.some((c) => c.value === 'HF3C')", 60)
    groups = _opts(drv, "functional")
    assert [v for _, v in groups] == ["RHF", "UHF", "HF3C", "HFSOL3C"], groups
    assert groups[0][0] == groups[1][0] and groups[2][0] == groups[3][0] and groups[0][0] != groups[2][0], groups
    assert drv.execute_script(D.WFB_VALUE, "SP_2", "functional") == "UHF"
    ids = _ids(drv)
    assert "dispersion_form" not in ids and "gcp" not in ids, ids            # a Hartree-Fock deck has no D3
    # GUESSP: one value for the workflow, stored in its execution block
    _click(drv, D.wfb_control("SP_2", "guessp_restart"))
    H.wait(drv, "return window.__maceWfBuilder.state().draft.execution.guessp_restart === true", 30)
    H.wait(drv, f"const e = document.querySelector({D.wfb_control('SP_2', 'guessp_restart')!r}); return e && e.checked", 30)
    _click(drv, "[data-act='next']")
    H.wait(drv, "return window.__maceWfBuilder.state().sec === 3")
    H.wait(drv, "const s = window.__maceWfBuilder.state(); return s.defaults && !s.defaultsBusy", 180)
    _click(drv, "[data-act='next']")
    H.wait(drv, "const s = window.__maceWfBuilder.state(); return s.preview && !s.previewing", 300)
    p = drv.execute_script("return window.__maceWfBuilder.state().preview")
    assert p["code"] == 0, p.get("cli_log")
    spec = json.loads(p["spec"]["text"])
    assert spec["execution"] == {"guessp_restart": True}
    assert spec["steps"]["SP_2"]["overrides"]["method_modifications"] == {"new_functional": "UHF"}
    sp = {s["step"]: s for s in p["projected"]}["SP_2"]["deck_text"]
    assert "UHF" in [ln.strip() for ln in sp.splitlines()]
    assert not H.errors(drv), H.errors(drv)


def test_later_sp_sets_its_scf_history_and_the_projected_deck_has_it(app):
    """Decision 58 ("Yes they should be adjustable like everything else"): the SCF history length of a later step is a
    row of its own (inherited from OPT until changed), and the projected SP deck writes it."""
    drv = app["drv"]
    drv.execute_script("window.__mace.run('explorer.workflow', {dir: 'cifs'})")
    H.wait(drv, "const s = window.__maceWfBuilder && window.__maceWfBuilder.state(); return s && s.inputs && s.inputs.files.length === 2", 60)
    _click(drv, "[data-act='next']")
    _click(drv, "[data-template='opt_sp']")
    H.wait(drv, "return document.querySelectorAll('.wfb-chain .wfb-node').length === 2")
    _click(drv, "[data-act='next']")
    _click(drv, "[data-form='SP_2']")
    H.wait(drv, f"const e = document.querySelector({D.wfb_control('SP_2', 'histdiis_size')!r}); return e && !e.disabled", 180)
    assert not drv.execute_script(f"return document.querySelector({D.wfb_field('SP_2', 'histdiis_size') + '.sf-off'!r})")
    drv.execute_script(D.WFB_SET, "SP_2", "histdiis_size", "60")
    H.wait(drv, "const s = window.__maceWfBuilder.state(); return !s.formBusy.SP_2 && s.draft.steps.SP_2 && "
                "s.draft.steps.SP_2.answers.histdiis_size === '60'", 180)
    _click(drv, "[data-act='next']")
    H.wait(drv, "return window.__maceWfBuilder.state().sec === 3")
    H.wait(drv, "const s = window.__maceWfBuilder.state(); return s.defaults && !s.defaultsBusy", 180)
    _click(drv, "[data-act='next']")
    H.wait(drv, "const s = window.__maceWfBuilder.state(); return s.preview && !s.previewing", 300)
    p = drv.execute_script("return window.__maceWfBuilder.state().preview")
    assert p["code"] == 0, p.get("cli_log")
    assert json.loads(p["spec"]["text"])["steps"]["SP_2"]["overrides"]["scf_modifications"] == {"HISTDIIS": 60}
    lines = [ln.strip() for ln in {s["step"]: s for s in p["projected"]}["SP_2"]["deck_text"].splitlines()]
    assert lines[lines.index("HISTDIIS") + 1] == "60"
    first = [ln.strip() for ln in p["first_step"][0]["deck_text"].splitlines()]
    assert first[first.index("HISTDIIS") + 1] == "100"                    # the parent keeps its own
    assert not H.errors(drv), H.errors(drv)
