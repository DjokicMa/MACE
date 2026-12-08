"""The deviation table (`mace/calculations/deviations.py`) and the generic option lists of the
eight calculation modules, against `tests/data/defaults_deviations.md` (a committed copy of
sections 1, 3, 4 and 10 of `.planning/1.1.7/DEFAULTS_DEVIATIONS.md`, which git ignores).
"""
import importlib
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from mace.calculations import deviations
from mace.calculations.deviations import CALC_KIND_EXTRAS, DEVIATIONS, SETTINGS, deviation_for
from mace.core.calc_types import KINDS
from mace.core.options import DefaultRule
from mace.core.units import INTERNAL_UNITS, SERIES_UNITS

REPO_ROOT = Path(__file__).resolve().parent.parent
COPY = REPO_ROOT / "tests" / "data" / "defaults_deviations.md"
MODULES = ("sp", "opt", "freq", "elastic", "eos", "qha", "md", "mc")
MARK = re.compile(r" ?\[confirm[^\]]*\]")
TIERS = ("*", "Loose", "Standard", "Tight", "VeryTight")
NUMBER = r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?"


def load(modname):
    return importlib.import_module("mace.calculations." + modname)


def section(text, n):
    m = re.search(r"^## %d\. .*?(?=^## \d+\. |\Z)" % n, text, re.S | re.M)
    assert m, f"section {n} not found"
    return m.group(0).rstrip()


def table_rows(sec):
    rows = [ln for ln in sec.split("\n") if ln.startswith("|")][2:]
    return [[c.strip() for c in ln.strip().strip("|").split(" | ")] for ln in rows]


def decode(cell):
    """The value encoding of the Markdown `value` cell (module docstring of deviations.py)."""
    cell = cell.strip()
    if cell == "":
        return None
    if cell in ("true", "false"):
        return cell == "true"
    if re.fullmatch(r"[+-]?\d+", cell):
        return int(cell)
    if re.fullmatch(NUMBER, cell):
        return float(cell)
    if re.fullmatch(NUMBER + "( " + NUMBER + ")+", cell):
        return tuple(decode(x) for x in cell.split())
    if cell.startswith("{"):
        return {k: float(v) for k, v in re.findall(r"(\d+): (" + NUMBER + ")", cell)}
    return cell


def thaw(v):
    if isinstance(v, dict) or hasattr(v, "items"):
        return {k: thaw(x) for k, x in v.items()}
    return v


@pytest.fixture(scope="module")
def copy_text():
    return COPY.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def copy_rows(copy_text):
    return table_rows(section(copy_text, 3)), table_rows(section(copy_text, 4))


# 1. the table equals the copy ------------------------------------------------------------------

def test_deviations_equal_copy(copy_rows):
    rows, _ = copy_rows
    # 126 + PL-A's two X19 rows + PL-B's box-relax tolerance + FIX-W17b's US/PAW ecutrho dual (REV-W17 finding 9)
    # + CRY-PROP-a's coop.interactions (3b39438d0) + FIX-P456l's nine XFAC, SPOLBP, POTM and COOP rows (R456-B-10)
    assert len(rows) == len(DEVIATIONS) == 140
    for cells, dev in zip(rows, DEVIATIONS):
        setting, calc_kind, tier, kind, value, factor, _, _, reason, source = cells
        assert (dev.setting, dev.calc_kind, dev.tier, dev.kind) == (setting, calc_kind, tier, kind), cells
        assert thaw(dev.value) == decode(value), cells
        assert dev.factor == (float(factor) if factor else None), cells
        assert dev.reason == reason, cells
        assert dev.source == source, cells
        assert "[confirm" not in dev.reason + dev.source


def test_code_deviations_equal_copy(copy_text):
    """Section 10's rows equal ``CODE_DEVIATIONS`` (UX-2 §2), with the value and factor cells decoded as section 3's."""
    rows = table_rows(section(copy_text, 10))
    devs = [(code, dev) for code, own in deviations.CODE_DEVIATIONS.items() for dev in own]
    assert len(rows) == len(devs) == 6          # + FIX-W20B (round 71 item 3); + LMP-SET1: LAMMPS OPT force tiers (round 70 Q6a)
    for cells, (code, dev) in zip(rows, devs):
        code_cell, setting, calc_kind, tier, kind, value, factor, _, _, reason, source = cells
        assert (code, dev.setting, dev.calc_kind, dev.tier, dev.kind) == (code_cell, setting, calc_kind, tier, kind)
        assert thaw(dev.value) == decode(value), cells
        assert dev.factor == (float(factor) if factor else None), cells
        assert dev.reason == reason, cells
        assert dev.source == source, cells
        assert dev.setting in SETTINGS and (dev.tier == "*" or SETTINGS[dev.setting].tiered), cells


def test_settings_equal_copy(copy_rows):
    _, rows = copy_rows
    assert list(SETTINGS) == [r[0].strip("`") for r in rows]
    for (key, unit, meaning, tiered) in rows:
        s = SETTINGS[key.strip("`")]
        assert (s.unit, s.meaning, s.tiered) == (unit, meaning, tiered == "yes")


def test_copy_has_no_confirm_marks(copy_text):
    assert "[confirm" not in copy_text


# 2. drift guard against the planning file ------------------------------------------------------

def _planning_file():
    env = os.environ.get("MACE_PLANNING_DIR")
    if env:
        return Path(env) / "DEFAULTS_DEVIATIONS.md"
    try:
        proc = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "--path-format=absolute",
                               "--git-common-dir"], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError) as exc:
        pytest.skip(f"git is not usable ({exc}); no planning file to compare")
    if proc.returncode != 0:
        pytest.skip(f"git rev-parse --git-common-dir failed ({proc.stderr.strip()}); no planning file")
    return Path(proc.stdout.strip()).parent / ".planning" / "1.1.7" / "DEFAULTS_DEVIATIONS.md"


def test_copy_matches_planning_file(copy_text):
    path = _planning_file()
    if not path.is_file():
        pytest.skip(f"planning file not found at {path} (a CI clone has no .planning/)")
    planning = path.read_text(encoding="utf-8")
    for n in (1, 3, 4, 10):
        want = MARK.sub("", section(planning, n))
        assert section(copy_text, n) == want, f"section {n} of the copy differs from {path}"


# 3. table integrity ----------------------------------------------------------------------------

def test_table_integrity():
    keys = [(d.setting, d.calc_kind, d.tier) for d in DEVIATIONS]
    assert len(keys) == len(set(keys))
    assert {d.setting for d in DEVIATIONS} == set(SETTINGS)
    allowed = set(KINDS) | {"*"} | set(CALC_KIND_EXTRAS)
    for d in DEVIATIONS:
        assert d.calc_kind in allowed, d
        assert d.tier in TIERS, d
        if d.tier != "*":
            assert SETTINGS[d.setting].tiered, d


# 4. the lookup ---------------------------------------------------------------------------------

def test_deviation_for():
    row = deviation_for("scf.integral_tol", "FREQ", "Standard")
    assert (row.calc_kind, row.tier) == ("FREQ", "*") and tuple(row.value) == (9, 9, 9, 11, 38)
    row = deviation_for("scf.integral_tol", "SP", "Tight")
    assert (row.calc_kind, row.tier) == ("*", "Tight")
    row = deviation_for("scf.energy_tol", "OPT", "Tight")
    assert (row.calc_kind, row.tier, row.factor) == ("OPT", "Tight", 0.01)
    assert deviation_for("scf.energy_tol", "SP") is None
    row = deviation_for("scf.max_cycles", "SP")
    assert (row.calc_kind, row.tier, row.factor) == ("*", "*", 16.0)
    assert deviation_for("scf.energy_tol", "BAND", "Standard") is None
    assert deviation_for("scf.max_cycles", "MD", "Tight").tier == "*"


# 5. the modules --------------------------------------------------------------------------------

def rule(key, unit_cell):
    """(units, type) a field of setting `key` gets from its section-4 unit cell, or None for no field."""
    head = unit_cell.split(" (")[0]
    known = set(INTERNAL_UNITS.values()) | set(SERIES_UNITS.values())
    units = head if head in known else None
    if head == "bool":
        return units, "bool"
    if head == "count":
        return units, "int"
    if head in ("fraction", "ratio", "fraction per valence electron") or head.startswith("dimensionless"):
        return units, "float"
    if head in ("eV", "eV/Å", "Å", "K", "fs", "1/fs"):
        return units, "float"
    if head in ("name", "keyword"):
        return units, "choice" if key in ("min.force_norm", "scf.tier", "opt.tier", "md.thermostat", "md.velocity_init",
                                          "min.algorithm") else "str"
    if head == "policy" and key == "md.seed":
        return units, "seed"
    return None


FIELDS = {
    "sp": ["scf.tier", "scf.energy_tol", "scf.max_cycles", "scf.mixing_fraction",
           "scf.mixing_method", "scf.level_shift", "scf.smearing", "scf.smearing_width",
           "scf.initial_guess", "spin.polarized", "spin.lock", "spin.initial_moment", "kmesh.grid",
           "kmesh.spacing"],
    "opt": ["opt.tier", "opt.grad_rms_tol", "opt.disp_rms_tol", "opt.energy_tol", "opt.max_steps",
            "opt.cell_relax", "opt.trust_radius_max", "min.force_tol", "min.force_norm",
            "min.max_steps", "min.energy_tol", "min.algorithm"],
    "freq": ["scf.max_cycles_floor", "freq.numderiv", "freq.step", "freq.intensities"],
    "elastic": ["scf.max_cycles_floor", "elastic.numderiv", "elastic.strain_step"],
    "eos": ["scf.max_cycles_floor"],
    "qha": ["scf.max_cycles_floor"],
    "md": ["md.temperature", "md.timestep", "md.steps", "md.thermostat", "md.friction", "md.seed",
           "md.velocity_init", "md.frame_stride", "md.analysis.mser_batch",
           "md.analysis.mser_min_batches"],
}
SCF_MODULES = ("opt", "freq", "elastic", "eos", "qha")
# The k-mesh override pair (no section-4 row of their own): key -> (units, type, DefaultRule.setting or None).
P2F_FIELDS = {"kmesh.grid": (None, "triple_i", "kmesh.density"), "kmesh.spacing": ("1/Å", "float", None)}
# Settings that get no generic field although the type rule covers their unit cell.
NOT_GENERIC = {"scf.diis_history", "scf.direct", "spin.float_smearing", "kmesh.gilat_ratio",
               "basis.set", "dft.grid", "output.mulliken", "method.functional", "method.dispersion",
               "opt.stress_tol", "box.vacuum", "structure.periodicity", "opt.cell_dofree",
               "ff.vdw_cutoff", "ff.vdw_switch_width",       # LAMMPS-only: its lammps.* specs (LAMMPS.md X19)
               "basis.pw_density_dual"}                      # QE-only: the writer's qe.ecutrho (REV-W17 finding 9)
NO_MODULE_PREFIXES = ("phonopy.", "band.", "doss.", "transport.", "charge.", "potential.", "orbitals.", "potm.")


def own_fields(modname):
    mod = load(modname)
    specs = mod.option_specs()
    if modname in SCF_MODULES:
        scf = load("sp").SCF_FIELDS
        return tuple(x for x in specs if not any(x is y for y in scf))     # the floor is not placed last
    return specs


@pytest.mark.parametrize("modname", MODULES)
def test_module_api(modname):
    mod = load(modname)
    assert mod.CALC_KIND == ("MC" if modname == "mc" else modname.upper())
    assert mod.option_specs() is mod.option_specs()
    keys = [s.key for s in mod.option_specs()]
    assert len(keys) == len(set(keys))                                             # S1
    if modname != "mc":
        assert mod.CALC_KIND in KINDS


@pytest.mark.parametrize("modname", [m for m in MODULES if m != "mc"])
def test_module_fields(modname, copy_rows):
    _, rows = copy_rows
    cells = {r[0].strip("`"): r[1] for r in rows}
    own = [s.key for s in own_fields(modname)]
    assert own == FIELDS[modname]
    if modname in SCF_MODULES:
        assert [s.key for s in load(modname).option_specs() if s.key != "scf.max_cycles_floor"
                ][:len(load("sp").SCF_FIELDS)] == FIELDS["sp"]
    for spec in load(modname).option_specs():
        if spec.key in P2F_FIELDS:
            units, typ, setting = P2F_FIELDS[spec.key]
            assert (spec.units, spec.type, spec.scope, spec.record) == (units, typ, "generic", True), spec.key
            assert (isinstance(spec.default, DefaultRule) and spec.default.setting == setting and setting in SETTINGS
                    ) or spec.default is None, spec.key
            continue
        units, typ = rule(spec.key, cells[spec.key])
        assert spec.scope == "generic" and spec.record is True
        assert (spec.units, spec.type) == (units, typ), spec.key
        assert isinstance(spec.default, DefaultRule)                               # S4
        assert spec.default.setting == spec.key and spec.default.setting in SETTINGS
        assert spec.default.tiered is SETTINGS[spec.key].tiered
        if spec.type == "choice":     # a row exists; a none row (min.force_norm, B5 "c") takes each code's own
            rows_ = [d for d in DEVIATIONS if d.setting == spec.key]
            assert rows_ and all(d.value in spec.choices for d in rows_ if d.kind in ("switch", "mace_choice"))


def test_floor_only_on_follow_ups():
    sp, opt = load("sp"), load("opt")
    key = "scf.max_cycles_floor"
    assert key not in [s.key for s in sp.SCF_FIELDS] and key not in [s.key for s in opt.option_specs()]
    assert [s.key for s in sp.FOLLOW_UP_SCF_FIELDS] == [key]
    for modname in MODULES:
        if modname == "mc":
            continue
        mod = load(modname)
        listed = key in [s.key for s in mod.option_specs()]
        assert listed == (modname in ("freq", "elastic", "eos", "qha")), modname
        assert (deviation_for(key, mod.CALC_KIND) is not None) == listed, modname
    i = [s.key for s in sp.SCF_FIELDS].index("scf.max_cycles")
    for modname in ("freq", "elastic", "eos", "qha"):
        specs = load(modname).option_specs()
        assert specs[i + 1] is sp.FOLLOW_UP_SCF_FIELDS[0], modname
        rest = specs[:i + 1] + specs[i + 2:]
        assert all(a is b for a, b in zip(rest, sp.SCF_FIELDS)), modname


def test_every_typed_setting_is_placed(copy_rows):
    _, rows = copy_rows
    placed = {k for ks in FIELDS.values() for k in ks}
    for key, unit, _, _ in rows:
        key = key.strip("`")
        if rule(key, unit) is None or key.startswith(NO_MODULE_PREFIXES) or key in NOT_GENERIC:
            assert key not in placed, key
        else:
            assert key in placed, key


def _refs(when):
    if when is None:
        return []
    return [when.ref] if when.ref else [r for p in when.parts for r in _refs(p)]


@pytest.mark.parametrize("modname", [m for m in MODULES if m != "mc"])
def test_visibility_refs(modname):
    seen = set()
    for spec in load(modname).option_specs():
        for ref in _refs(spec.visible_when):
            assert ref.startswith("axis:") or (ref.startswith("field:") and ref[6:] in seen), (spec.key, ref)
        assert all(d in seen for d in spec.depends_on), spec.key
        seen.add(spec.key)


def test_gates():
    sp, opt = load("sp"), load("opt")
    scf = [s for s in opt.option_specs() if s.key.startswith(("scf.", "spin."))]
    optf = [s for s in opt.option_specs() if s.key.startswith("opt.")]
    minf = [s for s in opt.option_specs() if s.key.startswith("min.")]
    assert len(scf) == len([s for s in load("sp").SCF_FIELDS if s.key.startswith(("scf.", "spin."))]) and optf and minf
    for mclass in ("forcefield", "mlip"):
        env = {"axis:method_class": mclass}
        assert not any(s.visible_when(env) for s in scf + optf)
        assert all(s.visible_when(env) for s in minf)
    for mclass in ("dft", "semiempirical", None):
        env = {"axis:method_class": mclass}
        assert all(s.visible_when(env) for s in scf + optf)
        assert not any(s.visible_when(env) for s in minf)
    assert all(s.visible_when is not None for s in sp.SCF_FIELDS)
    for name in ("opt", "freq", "elastic", "eos", "qha"):
        got = [x for x in load(name).option_specs() if x.key != "scf.max_cycles_floor"]
        assert all(a is b for a, b in zip(got, sp.SCF_FIELDS))


def test_scf_fields_shared_objects():
    sp = load("sp")
    assert load("opt").option_specs()[:len(load("sp").SCF_FIELDS)] == sp.SCF_FIELDS
    for a, b in zip(load("opt").option_specs(), sp.SCF_FIELDS):
        assert a is b
    assert load("md").option_specs() and not any(
        s.key.startswith(("scf.", "spin.")) for s in load("md").option_specs())


def test_mc_fields():
    specs = {s.key: s for s in load("mc").option_specs()}
    assert {k: (s.type, s.units) for k, s in specs.items()} == {
        "mc.ensemble": ("str", None), "mc.temperature": ("float", "K"), "mc.pressure": ("float", "GPa"),
        "mc.steps": ("int", None), "mc.reservoirs": ("element_map", "eV")}
    assert all(s.scope == "generic" and s.default is None and s.record is True for s in specs.values())


# 6. import set ---------------------------------------------------------------------------------

def _imported(code):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = str(REPO_ROOT)
    # Only names left in sys.modules count: copy.py's failed `from org.python.core import ...`
    # probe shows up in -X importtime but never in sys.modules.
    proc = subprocess.run([sys.executable, "-c", code + "\nimport sys\nprint('\\n'.join(sys.modules))"],
                          capture_output=True, text=True, timeout=120, env=env)
    assert proc.returncode == 0, proc.stderr[-2000:]
    return set(proc.stdout.split())


@pytest.mark.parametrize("modname", MODULES + ("deviations",))
def test_import_set(modname):
    base = _imported("pass")
    stdlib = set(sys.stdlib_module_names)
    extra = _imported(f"import mace.calculations.{modname}") - base
    bad = sorted(n for n in extra
                 if n.split(".")[0] not in stdlib
                 and n not in ("mace", "mace.core", "mace.calculations", "mace.constants")
                 and not n.startswith(("mace.core.", "mace.calculations.")))
    assert not bad, bad


# 7. no CRYSTAL keyword in the generic modules --------------------------------------------------

def test_no_crystal_keyword():
    pat = re.compile(r"TOLDEE|TOLINTEG|SHRINK|FMIXING|GUESSP|\.d12|\.f9")
    for name in MODULES:
        text = (REPO_ROOT / "mace" / "calculations" / f"{name}.py").read_text(encoding="utf-8")
        assert not pat.search(text), name


# 8. product data carries no assistant-internal references ---------------------------------------

def test_reasons_and_fixture_are_plain_user_text(copy_text):
    for d in DEVIATIONS:
        for text in (d.reason, d.source):
            assert not any(w in text for w in ("memory ", "feedback_", "Marcus")), (d.setting, text)
    assert not any(w in copy_text for w in ("~/", "scratch", "memory ", "feedback_", "Marcus"))
