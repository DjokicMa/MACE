"""The unit after the field in the Quantum ESPRESSO and LAMMPS Setup panes, the label without it, as CRYSTAL's rows.

Marcus, 2026-11-12, choosing "each code keeps its own unit (GPa for CRYSTAL, kbar for QE), shown the same way in both
panes: the unit after the field, the label without it". For every row of a code's form whose field declares a unit
(the form JSON's ``units``, read at test time): the label reads the field's label alone, the unit is the control
column's element right after the field (before its Reset; a merged question's Custom… rows too), on the field's line and to its right, drawn as CRYSTAL's
``.su-unit`` (the same color and size), and the field names it in its description. A Builder form keeps its unit in
its label (``tests/data/ux/dom_bld_tube.json``). Each code keeps its own unit: QE's Target pressure is in kbar
(INPUT_PW, ``press``: "Target pressure [KBar] in a variable-cell md or relaxation run"), its wavefunction cutoff in
Ry (INPUT_PW, ``ecutwfc``: "kinetic energy cutoff (Ry) for wavefunctions"); LAMMPS's lengths in Å and temperatures
in K (https://docs.lammps.org/units.html, units metal: "distance = Angstroms", "temperature = Kelvin")."""
import shutil

import pytest

import guiharness as H
import p4util as U
from test_setup_renderer import settle
from test_ux_layout import _open

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

SUITE = H.REPO_ROOT / "examples" / "suite"
DIAMOND = SUITE / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.cif"
HBN = SUITE / "3-slab-2d" / "hBN" / "structure" / "hBN.cif"

# every row of the code's form with a unit: its label, the unit element after the field, and where they are drawn
ROWS = """const form = window.__mace.setup.state().code.form, byKey = {};
  for (const f of form.fields || []) byKey[f.key] = f;
  const pane = document.querySelector('#inspector .setup');
  const box = (e) => { const r = e.getBoundingClientRect(); return [r.left, r.right, r.top, r.bottom]; };
  const rows = [...pane.querySelectorAll('.sf-field[data-key]')].filter((r) => byKey[r.dataset.key] && byKey[r.dataset.key].units)
    .map((r) => { const f = byKey[r.dataset.key], ctl = r.querySelector(':scope > .sf-ctl'), lab = r.querySelector(':scope > label');
      const unit = ctl && ctl.querySelector(':scope > .sf-units');
      const field = ctl && ctl.querySelector(':scope > input:not([type=hidden]), :scope > select, :scope > textarea, :scope > table, :scope > code');
      const reset = ctl && ctl.querySelector(':scope > .sf-reset');
      const cs = unit ? getComputedStyle(unit) : null;
      return {key: f.key, units: f.units, label: f.label || f.key, labelText: lab ? lab.textContent.trim() : null,
        labelUnit: !!(lab && lab.querySelector('.sf-units')), unit: unit ? unit.textContent : null,
        afterField: !!(unit && field && unit.previousElementSibling === field),
        beforeReset: !reset || !!(unit && unit.nextElementSibling === reset),
        described: !!(unit && field && ((xs) => xs.length > 0 && xs.every((x) => (x.getAttribute('aria-describedby') || '').split(' ').includes(unit.id)))(field.matches('table') ? [...field.querySelectorAll('input')] : [field])),
        shown: r.offsetParent !== null && !!unit && unit.offsetParent !== null,
        fieldBox: field ? box(field) : null, unitBox: unit ? box(unit) : null,
        color: cs ? cs.color : null, size: cs ? cs.fontSize : null}; });
  return {code: form.subject.code, rows, labelUnits: pane.querySelectorAll('label .sf-units').length};"""

# CRYSTAL's unit element (its Target pressure "GPa", drawn by schema_form.js since UXR2-SF2), as drawn
CRYSTAL_UNIT = """const u = document.querySelector('#inspector .sf-field .su-unit'); if (!u) return null;
  const cs = getComputedStyle(u); return {text: u.textContent, color: cs.color, size: cs.fontSize};"""


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("units_after_field")
    site = tmp / "site.toml"
    site.write_text("")
    pseudo = tmp / "pseudo"
    pseudo.mkdir()
    a = U.start_app(tmp, width=1400, height=1000, MACE_SITE_CONFIG=str(site), MACE_QE_PSEUDO_ROOT=str(pseudo))
    for src in (DIAMOND, HBN):
        shutil.copyfile(src, a[2] / src.name)
    try:
        for src in (DIAMOND, HBN):
            H.wait(a[0], "return !!window.MACE.fileByPath(arguments[0])", 30, src.name)
        yield a
    finally:
        U.stop_app(a)


# a merged question's Custom… entry: its field rows under the menu (here the wavefunction cutoff's)
CUSTOM = """const q = (window.__mace.setup.state().code.form.layout.merged || []).find((x) => x.keys.includes(arguments[0]));
  const i = q.choices.findIndex((c) => c.custom), s = document.querySelector(`#inspector .sf-merged[data-merged="${q.id}"] select`);
  s.value = String(i); s.dispatchEvent(new Event('change', {bubbles: true})); return true;"""
ADVANCED = """document.querySelectorAll("#inspector .sf-sec .su-tier [data-su-tier='advanced']")
  .forEach((b) => { if (b.getAttribute('aria-checked') !== 'true') b.click(); });"""
CUSTOM_ROW ="return !!document.querySelector(`#inspector .sf-custom > .sf-field[data-key=\"${arguments[0]}\"]`)"


@pytest.mark.parametrize("path, code, calc, custom, known", [
    ("diamond_opt.cif", "qe", "OPT", "qe.ecutwfc", {"qe.press": "kbar", "qe.ecutrho": "Ry", "qe.ecutwfc": "Ry"}),
    ("hBN.cif", "qe", "SP", None, {"qe.ecutrho": "Ry"}),
    ("hBN.cif", "lammps", "MD", None, {"lammps.box_margin": "Å", "md.temperature": "K"}),
    ("diamond_opt.cif", "lammps", "OPT", None, {"lammps.vdw_cutoff": "Å"}),
])
def test_every_unit_is_after_its_field_and_none_in_its_label(app, path, code, calc, custom, known):
    drv = app[0]
    U.reset(drv)
    _open(drv, "diamond_opt.cif", "crystal", "OPT")
    crystal = drv.execute_script(CRYSTAL_UNIT)
    assert crystal is not None, "CRYSTAL's pane draws no unit after a field"
    _open(drv, path, code, calc)
    if custom:
        assert drv.execute_script(CUSTOM, custom)
        H.wait(drv, CUSTOM_ROW, 60, custom)
        settle(drv)
    got = drv.execute_script(ROWS)
    assert got["code"] == code
    rows = {r["key"]: r for r in got["rows"]}
    # each code keeps its own unit, read from the form and checked against the code's manual for the known keys
    assert {k: rows[k]["units"] for k in known if k in rows} == known
    if custom:
        assert rows[custom]["shown"], rows[custom]
    assert got["labelUnits"] == 0, "a unit is still drawn inside a label"
    for r in got["rows"]:
        assert r["labelText"] == r["label"] and not r["labelUnit"], r
        assert r["unit"] == r["units"], r
        assert r["afterField"] and r["beforeReset"] and r["described"], r
        assert (r["color"], r["size"]) == (crystal["color"], crystal["size"]), (r, crystal)
    # drawn: every section in Advanced (all its rows shown), then back to Basic for the next pane
    drv.execute_script(ADVANCED)
    settle(drv)
    shown = [r for r in drv.execute_script(ROWS)["rows"] if r["shown"]]
    drv.execute_script("try { window.__mace.profile.setUi('setupTier', {}); } catch (e) {}")
    assert shown, "no unit row is shown in this pane"
    for r in shown:
        fl, fr, ft, fb = r["fieldBox"]
        ul, ur, ut, ub = r["unitBox"]
        # to the field's right, on its line (the unit's middle inside the field's height)
        assert ul >= fr - 0.5 and ft <= (ut + ub) / 2 <= fb, r
    U.no_errors(drv)
