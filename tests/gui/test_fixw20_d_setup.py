"""FIX-W20 group D: CRYSTAL's Setup pane by rounds 69 and 70, and the Code select's dimensionality check.

- ``setup/codes`` with the document's path runs each other code's dimensionality check on its structure: on
  EC_opt.cif (0D) every code is offered, QE included ("we should support whatever QE actually supports", Marcus
  Djokic, 2026-11-14). Without a path nothing is asked (test_setup_form_api).
- The Code select draws QE enabled on the molecule, with no caption (b8 draws a refused code disabled).
- The tiers (T1): a setting the CRYSTAL CLI asks in its main flow is Basic (SCF max cycles, Fermi smearing, the
  DFT grid); one it asks past its advanced gate is Advanced (FMIXING, PPAN, the SCF records, which mace convert
  names too, T4); Symmetry handling gives 1 Structure its switch (round 70 Q2); Charged system's Site states,
  CHEMOD, Fragment bond scale and SPINLOCK cycles are Advanced. Layout only: the deck is the CLI's.
"""
import shutil

import pytest

import guiharness as H
import p4util as U
import setup_dom as D
from test_setup_renderer import READY, open_setup, settle

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

EC = H.REPO_ROOT / "examples" / "suite" / "5-molecule-0d" / "EC" / "OPT" / "EC_opt.cif"
ROWS = """return [...document.querySelectorAll('#inspector .sf-field[data-key]')].map((r) =>
    [r.dataset.key, r.dataset.sfTier === 'advanced' ? 'advanced' : 'basic', r.offsetParent !== null])"""
# the Charged system section shown with its switches (Charged system on: nothing is posted until a switch is given)
CHARGED = """const s = document.querySelector(arguments[0]);
    if (s.classList.contains('su-folded')) s.querySelector('.su-fold').click();"""
SWITCHES = """return [...document.querySelectorAll(arguments[0] + ' .sf-field[data-key^="charge."]')].filter((r) => r.offsetParent !== null)
    .map((r) => r.dataset.key.slice('charge.'.length))"""


def _charged_on(drv):
    drv.execute_script(CHARGED, D.section("charged"))
    if not drv.execute_script(D.VALUE, "charged"):
        drv.execute_script(D.SET, "charged", True)
    H.wait(drv, "return !!document.querySelector(arguments[0] + ' .sf-field[data-key^=\"charge.\"]:not([hidden])')", 30, D.section("charged"))


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("fixw20d")
    root = H.examples_copy(tmp)
    shutil.copy(EC, root / "structures" / "EC_opt.cif")
    a = U.start_app(tmp, root=root)
    try:
        yield a
    finally:
        U.stop_app(a)


def _tier(drv, sec, tier):
    drv.execute_script("""const s = [...document.querySelectorAll('#inspector [data-su-tier-sec]')]
        .find((x) => x.dataset.suTierSec === arguments[0]); s.querySelector(`[data-su-tier="${arguments[1]}"]`).click();""",
                       sec, tier)
    settle(drv)


def test_setup_codes_offers_every_code_on_a_molecule(app):
    base = app[1]
    st, _, r = U.req(base, "api/setup/codes?path=structures/EC_opt.cif")
    assert st == 200, r
    rows = {c["name"]: c for c in r["codes"]}
    assert rows["qe"]["offered"] is True and not rows["qe"].get("short") and not rows["qe"]["reason"], rows
    assert rows[r["default"]]["offered"] and rows["lammps"]["offered"], rows
    st, _, r3 = U.req(base, "api/setup/codes?path=structures/MgO.cif")
    assert st == 200 and all(c["offered"] for c in r3["codes"]), r3


def test_the_code_select_offers_qe_on_ec_opt(app):
    drv = app[0]
    U.reset(drv)
    U.open_doc(drv, "structures/EC_opt.cif")
    drv.execute_script("window.__mace.run('calc.setup', {open: true})")
    H.wait(drv, "return !!document.querySelector('#inspector .setup')", 30)
    H.wait(drv, "return !!document.querySelector('#su-code-name option[value=qe]')", 60)
    o = drv.execute_script("const o = document.querySelector('#su-code-name option[value=qe]'); "
                           "return [o.textContent, o.title, o.disabled]")
    assert o[0] == "Quantum ESPRESSO" and not o[2], o
    assert not drv.execute_script("return document.querySelector('#su-code-name option[value=crystal]').disabled")
    U.no_errors(drv)


def test_crystal_tiers_follow_the_cli_flow(app):
    drv = app[0]
    U.reset(drv)
    drv.execute_script("window.__mace.profile && window.__mace.profile.setUi && window.__mace.profile.setUi('setupTier', {})")
    open_setup(drv)
    rows = {f: (t, shown) for f, t, shown in drv.execute_script(ROWS)}
    for f in ("dft_grid", "tolerance", "maxcycle", "smearing", "spin", "functional"):
        if f in rows:
            assert rows[f] == ("basic", True), (f, rows)
    for f in ("fmixing", "ppan", "scf_method", "levshift"):
        assert f in rows and rows[f] == ("advanced", False), (f, rows)        # mace convert names them too (T4)
    assert rows["symmetry"] == ("advanced", False), rows                       # Basic: out of sight
    assert drv.execute_script("return !!document.querySelector('#inspector .su-form-structure [data-su-more]')")
    _tier(drv, "structure", "advanced")
    rows = {f: (t, shown) for f, t, shown in drv.execute_script(ROWS)}
    assert rows["symmetry"] == ("advanced", True), rows
    _tier(drv, "structure", "basic")
    # Charged system: Find ions and Net charge in Basic, the rest in Advanced
    _charged_on(drv)
    charge = lambda: drv.execute_script(SWITCHES, D.section("charged"))
    basic = charge()
    assert {"ion_charges", "net_charge"} <= set(basic) and not {"site_states", "chemod", "fragment_bond_scale",
                                                               "spinlock_cycles"} & set(basic), basic
    _tier(drv, "charged", "advanced")
    assert {"site_states", "chemod", "fragment_bond_scale", "spinlock_cycles"} <= set(charge())
    _tier(drv, "charged", "basic")
    H.wait(drv, READY, 60)
    U.no_errors(drv)


def test_crystal_launch_row_is_every_code_s_row(app):
    """Round 70 Q3 a: Preview, Write Input, Run on This Node…, Submit… (QE's and LAMMPS's texts and order), then
    CRYSTAL's Batch Prepare + Submit… and Live; step 3 reads "3 Save" (REV-b nit 40)."""
    drv = app[0]
    U.reset(drv)
    open_setup(drv)
    texts = drv.execute_script("""return [...document.querySelectorAll('#inspector .su-foot button, #inspector .su-foot .su-live')]
        .map((b) => (b.querySelector('span') || b).textContent.trim())""")
    assert texts == ["Preview", "Write Input", "Run on This Node…", "Submit…", "Batch Prepare + Submit…", "Live"], texts
    assert drv.execute_script("return document.querySelector('#su-s3').textContent.trim()") == "3Save"
    U.no_errors(drv)


def test_crystal_texts_follow_the_contract(app):
    """T3 (contract R2, R4; audit C2, C5, P12): labels without the keyword (it is in the help line), the DFT grid's
    keyword-less choice named, and the charged-system switches' "Not set: <what the CLI does>". Display only: the
    answers stay the CLI's (DEFAULT, the switch's value)."""
    drv = app[0]
    U.reset(drv)
    open_setup(drv)
    _tier(drv, "kscf", "advanced")
    grid = drv.execute_script("""const f = window.__mace.setup.state().result.optionform.fields.find((x) => x.key === 'dft_grid');
        const i = f.choices.findIndex((c) => c.value === 'DEFAULT');
        const o = [...document.querySelectorAll(arguments[0] + ' option')].find((x) => x.value === String(i)); return o && o.textContent""",
                              D.field("dft_grid"))
    assert grid == "2 - CRYSTAL's choice", grid                                # its detail: the help line
    rows = drv.execute_script("""return Object.fromEntries([...document.querySelectorAll('#inspector .sf-field[data-key]')]
        .filter((r) => r.offsetParent !== null).map((r) => { const h = r.querySelector(':scope > .sf-help');
          return [r.dataset.key, [r.querySelector(':scope > .sf-meta').textContent, h ? h.textContent : '',
            !h || h.getBoundingClientRect().width >= r.querySelector('.sf-ctl').getBoundingClientRect().width - 1]]; }))""")
    # contract R4: the default line names the value and its source; the help line is the control's full width
    assert rows["maxcycle"][0] == "Default 800 · MACE (CRYSTAL: 50)", rows["maxcycle"]
    assert rows["fmixing"][0] == "Default 30 % · MACE (CRYSTAL: 0)" and rows["fmixing"][1].endswith("· CRYSTAL: FMIXING"), rows["fmixing"]
    assert rows["dft_grid"][0].startswith("Default ") and "XXXLGRID for mGGA" in rows["dft_grid"][1], rows["dft_grid"]
    assert rows["tolerance"][1].startswith("Standard: TOLINTEG"), rows["tolerance"]
    assert all(w for _, h, w in rows.values() if h), rows
    rows = drv.execute_script("""return Object.fromEntries([...document.querySelectorAll('#inspector .sf-field[data-key]')]
        .map((r) => [r.dataset.key, [r.querySelector(':scope > label').textContent, (r.querySelector(':scope > .sf-help') || {}).textContent || '']]))""")
    assert rows["ppan"][0] == "Mulliken populations" and rows["ppan"][1].endswith("· CRYSTAL: PPAN"), rows["ppan"]
    assert rows["levshift"][0] == "Level shifting" and "CRYSTAL: LEVSHIFT" in rows["levshift"][1], rows["levshift"]
    _tier(drv, "kscf", "basic")
    _charged_on(drv)
    _tier(drv, "charged", "advanced")
    # each switch not given: its default line says what the CLI does (the form's "Not set: <what the code does>")
    unset = [drv.execute_script("return document.querySelector(arguments[0]).textContent", D.meta("charge." + k))
             for k in ("net_charge", "chemod", "spinlock_cycles")]
    assert unset == ["Not set: the ions' sum, else 0", "Not set: auto", "Not set: 50"], unset
    _tier(drv, "charged", "basic")
    H.wait(drv, READY, 60)
    U.no_errors(drv)
