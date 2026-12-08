"""The option-schema generators (`mace/codes/schema.py`; CODES §8-§11): the cross-spec checks, the
default resolution order, the value codec on every surface, the TUI, argparse, MCP and GUI form
outputs, refusal parity (R30) and the legacy-schema guard.

The fake codes live in a stub module (`_mace_test_fakes`) registered by the `fake_codes` fixture,
which `tests/test_defaults_overridable.py` uses too.
"""
import argparse
import importlib.util
import json
import re
import subprocess
import sys
import types
from pathlib import Path

import pytest

from helpers import minimal_env
from mace import codes
from mace.calculations import deviations
from mace.codes import base, schema
from mace.codes.schema import LegacySchemaError
from mace.core import kmesh as core_kmesh
from mace.core.calculation import CalculationSpec
from mace.core.dynamics import MDIntent
from mace.core.handoff import IntentMapping
from mace.core.intent import Intent
from mace.core.kmesh import KMesh, grid_from_spacing, reciprocal_lengths
from mace.core.methods import MethodDescriptor, Substitution
from mace.core.options import (NO_MANUAL_DEFAULT, TYPES, Constraints, DefaultRule, Deviation, ManualDefault,
                               OptionSpec, ResolvedDefault, When, axis, field)
from mace.core.selection import OfferContext, PartialSelection
from mace.core.structure import Structure
from mace.core.units import RY_TO_EV
from mace.mcp_server.registry import ArgumentError, check

REPO_ROOT = Path(__file__).resolve().parent.parent
STUB = "_mace_test_fakes"
MODULES = ("sp", "opt", "freq", "elastic", "eos", "qha", "md", "mc")
from test_startup_imports import DENY  # noqa: E402  (the startup guard's one deny list)


# --- the fake codes ------------------------------------------------------------------------------

class _Policy:
    def __init__(self, kind):
        self.kind = kind

    def describe(self, calc):
        return {"kind": self.kind}

    def refusals(self, structure, calc):
        return []

    def licenses(self):
        return []

    def choices(self, sel, ctx):
        return []


def _caps(kind, schema_kind="optionspec"):
    if kind == "dft":
        return base.CodeCapabilities(
            domain=frozenset({"electronic"}), facets=frozenset({"electronic"}), drive="batch", model_kind="fakepw",
            schema=schema_kind, periodicities={3: ("supported", ""), 0: ("supported", "")},
            calc_kinds={"SP": ("supported", ""), "OPT": ("supported", "")},
            method_classes={"dft": ("supported", "")}, models={"dft": base.ModelSupport(("PBE",), "native")},
            functionals={"PBE": (True, "")}, spin_modes=frozenset({"closed", "collinear"}))
    return base.CodeCapabilities(
        domain=frozenset({"classical"}), facets=frozenset({"dynamics", "forcefield"}), drive="batch",
        model_kind="forcefield", periodicities={3: ("supported", ""), 0: ("supported", "")},
        calc_kinds={"OPT": ("supported", ""), "MD": ("experimental", "MD in FAKEFF is experimental")},
        method_classes={"forcefield": ("supported", "")}, models={"forcefield": base.ModelSupport(("UFF",), "native")},
        ensembles={"nvt": ("supported", "")}, thermostats={"langevin": ("supported", "")})


class _FakeBase:
    """Every ``CodeBackend`` member; ``MANUAL`` (setting -> ManualDefault) and ``SPECS`` per subclass."""
    NAME = LABEL = KIND = ""
    SCHEMA = "optionspec"
    MANUAL = {}
    SPECS = ()

    def __init__(self):
        self.name, self.label = self.NAME, self.LABEL
        self.capabilities = _caps(self.KIND, self.SCHEMA)
        self.model = _Policy(self.capabilities.model_kind)

    def claims_output(self, path, head):
        return False

    def claims_input(self, path, text):
        return False

    def calc_kind_of_input(self, path, text):
        return None

    def calc_kind_of_output(self, path, text):
        return None

    def classify(self, out):
        return ("completed", None)

    def facts(self, out):
        return None

    def output_for(self, inp):
        return Path(inp).with_suffix(".out")

    def detect_version(self, text):
        return None

    def version_key(self, version):
        return tuple(int(x) for x in re.findall(r"\d+", version))

    def final_structure(self, out):
        return None

    def input_structure(self, inp):
        return None

    def extract(self, out, material_id, calc_id):
        return {}

    def extractor_script(self):
        return ""

    def find_sibling(self, out, kind):
        return None

    def write_input(self, calc, work_dir, *, structure, parent, job_name):
        """Writes ``calc.settings`` as JSON (the ``"options"`` provenance map included)."""
        path = Path(work_dir) / (job_name + ".json")
        path.write_text(json.dumps(schema._thaw(calc.settings), sort_keys=True, allow_nan=False))
        return [path]

    def restart_artifacts(self, run):
        return []

    def job_template(self, stage):
        return Path("submit_fake.sh")

    def runtime(self, site):
        return base.Runtime(self.name, (), {}, {})

    def scratch_subdir(self, stage):
        return self.name

    def default_resources(self, stage, kind, node_type=None):
        return base.Resources(ntasks=1)

    def site_tables(self):
        return {}

    def recovery_handlers(self):
        return {}

    def setup_schema(self, mode):
        return {}

    def option_specs(self, sel):
        return () if self.SCHEMA == "legacy" else self.SPECS

    def override_keys(self, kind):
        """Every recorded spec visible under some offered method class (CODES §4 note, ORCH-W6)."""
        if self.SCHEMA == "legacy":
            return ()
        keys = []
        for cls in self.capabilities.method_classes:
            sel = PartialSelection(code=self.name, calc_type=kind, extra={"method_class": cls})
            for s in schema.specs_for(sel):
                if s.record and s.key not in keys:
                    keys.append(s.key)
        return tuple(keys)

    def manual_default(self, setting, calc_kind):
        if self.SCHEMA == "legacy" or setting not in self.MANUAL:
            raise KeyError(setting)
        return self.MANUAL[setting]

    def accepts_handoff(self, calc, parent, parent_code):
        return []


class _ElectronicMixin:
    def kmesh_of(self, inp):
        return None

    def fermi(self, run):
        return None

    def intent_from_input(self, inp):
        return None

    def stage_restart(self, calc, parent, work_dir, job_name):
        return None


class _ClassicalMixin:
    def md_intent_from_input(self, inp):
        return MDIntent()

    def trajectory_of(self, run):
        return None

    def frame(self, run, i):
        return None

    def thermo_series(self, run):
        return None

    def assign_types(self, structure, forcefield):
        return []

    def parameter_files(self, calc):
        return []


_TIER = ManualDefault(NO_MANUAL_DEFAULT, None, "", "MACE tier")


class _FakeDFT(_ElectronicMixin, _FakeBase):
    NAME, LABEL, KIND = "_fakedft", "FAKEPW", "dft"
    MANUAL = {
        "scf.tier": _TIER,
        "scf.energy_tol": ManualDefault(1e-6, "Ry", "conv_thr", "FAKEPW manual 2.1"),
        "spin.polarized": ManualDefault(False, None, "nspin", "FAKEPW manual 2.2"),
        "kmesh.density": ManualDefault(NO_MANUAL_DEFAULT, None, "K_POINTS", "FAKEPW manual 2.3"),
        "scf.max_cycles": ManualDefault(100, None, "electron_maxstep", "FAKEPW manual 2.4"),
        "basis.pw_cutoff": ManualDefault(NO_MANUAL_DEFAULT, "Ry", "ecutwfc", "FAKEPW manual 2.5"),
    }
    # a derived spec: the writer computes the cutoff (QE.md O3); DERIVED_ROUTES links basis.pw_cutoff to it
    SPECS = (OptionSpec(key="fake.cutoff", type="float", units="Ry", scope="code", label="wavefunction cutoff",
                        constraints=Constraints(min=1), advanced=True,
                        help="plane-wave cutoff; computed from the pseudopotentials when not set"),)


class _FakeFF(_ClassicalMixin, _FakeBase):
    NAME, LABEL, KIND = "_fakeff", "FAKEFF", "ff"
    MANUAL = {
        "min.force_tol": ManualDefault(0.0, "eV/Å", "ftol", "FAKEFF minimize"),
        "min.force_norm": ManualDefault("two", None, "min_modify norm", "FAKEFF min_modify"),
        "min.max_steps": ManualDefault(NO_MANUAL_DEFAULT, None, "maxiter", "FAKEFF minimize"),
        "min.energy_tol": ManualDefault(1e-4, None, "etol", "FAKEFF minimize"),
        "min.algorithm": ManualDefault("cg", None, "min_style", "FAKEFF min_style"),
        "md.temperature": ManualDefault(NO_MANUAL_DEFAULT, "K", "temp", "FAKEFF velocity"),
        "md.timestep": ManualDefault(0.001, "ps", "timestep", "FAKEFF timestep"),
        "md.steps": ManualDefault(NO_MANUAL_DEFAULT, None, "run", "FAKEFF run"),
        "md.thermostat": ManualDefault(NO_MANUAL_DEFAULT, None, "fix", "FAKEFF fix"),
        "md.friction": ManualDefault(NO_MANUAL_DEFAULT, None, "damp", "FAKEFF fix langevin"),
        "md.seed": ManualDefault(NO_MANUAL_DEFAULT, None, "seed", "FAKEFF velocity"),
        "md.velocity_init": ManualDefault("uniform", None, "dist", "FAKEFF velocity"),
        "md.frame_stride": ManualDefault(NO_MANUAL_DEFAULT, None, "dump", "FAKEFF dump"),
        "md.analysis.mser_batch": ManualDefault(NO_MANUAL_DEFAULT, None, "", "MACE analysis"),
        "md.analysis.mser_min_batches": ManualDefault(NO_MANUAL_DEFAULT, None, "", "MACE analysis"),
    }

    def manual_default(self, setting, calc_kind):
        """Kind-aware: ``min.*`` only for OPT, ``md.*`` only for MD (a code resolves what the kind writes)."""
        if setting.startswith("md.") and calc_kind != "MD" or setting.startswith("min.") and calc_kind != "OPT":
            raise KeyError(setting)
        return super().manual_default(setting, calc_kind)


class _FakeLeaky(_ElectronicMixin, _FakeBase):
    """Resolves a setting it offers no control for (scf.diis_history): the ratchet must report it."""
    NAME, LABEL, KIND = "_fakeleaky", "FAKELEAK", "dft"
    MANUAL = {"scf.energy_tol": ManualDefault(1e-6, "Ry", "conv_thr", "FAKELEAK manual"),
              "scf.diis_history": ManualDefault(8, None, "mixing_ndim", "FAKELEAK manual")}


class _FakeLegacy(_ElectronicMixin, _FakeBase):
    NAME, LABEL, KIND, SCHEMA = "_fakelegacy", "FAKELEGACY", "dft", "legacy"


FAKES = (_FakeDFT, _FakeFF, _FakeLeaky, _FakeLegacy)
FAKE_NAMES = tuple(c.NAME for c in FAKES)


def dyn_choices(values, ctx):
    """A ``choices_fn``: two offered names and one refused."""
    from mace.core.refusal import Choice
    return [Choice("alpha", "alpha", True), Choice("beta", "beta", True),
            Choice("gamma", "gamma", False, reason="gamma needs a newer FAKEPW build")]


def refuse_negative(values, structure, ctx):
    """A ``check_fn``: refuses a negative ``x.shift``."""
    from mace.core.refusal import Refusal
    v = values.get("x.shift")
    return [Refusal("the shift must not be negative", axis="x.shift", category="setting")] if v is not None and v < 0 \
        else []


@pytest.fixture
def fake_codes(monkeypatch):
    """Registers the fakes through an importable stub module; unregisters them on teardown."""
    stub = types.ModuleType(STUB)
    for cls in FAKES:
        setattr(stub, cls.__name__, cls)
    stub.dyn_choices, stub.refuse_negative = dyn_choices, refuse_negative
    monkeypatch.setitem(sys.modules, STUB, stub)
    for cls in FAKES:
        codes.register(codes.CodeEntry(cls.NAME, f"{STUB}:{cls.__name__}", cls.LABEL))
    try:
        yield {cls.NAME: codes.get(cls.NAME) for cls in FAKES}
    finally:
        for cls in FAKES:
            codes._unregister(cls.NAME)


@pytest.fixture
def cubic():
    return Structure.from_cell([14], [(0.0, 0.0, 0.0)], [(5.0, 0.0, 0.0), (0.0, 5.0, 0.0), (0.0, 0.0, 4.0)],
                               pbc=(True, True, True))


def sel(code=None, kind=None, mclass=None, **extra):
    ex = dict(extra)
    if mclass is not None:
        ex["method_class"] = mclass
    return PartialSelection(code=code, calc_type=kind, extra=ex)


def load(name):
    import importlib
    return importlib.import_module("mace.calculations." + name)


# --- S1-S6 ---------------------------------------------------------------------------------------

def _spec(key, type="float", **kw):
    return OptionSpec(key=key, type=type, scope=kw.pop("scope", "builder"), **kw)


@pytest.mark.parametrize("specs, rule", [
    ([_spec("a.x"), _spec("a.x")], "S1"),
    ([_spec("a.x", cli_flag="--same"), _spec("a.y", cli_flag="--same")], "S1"),
    ([_spec("a.x_y"), _spec("a.x.y")], "S1"),
    ([_spec("a.x", label="Width"), _spec("a.y", label="width")], "S1"),
    ([_spec("options")], "S1"),
    ([_spec("cell")], "S1"),
    ([_spec("a.x", visible_when=axis("hue").eq(1))], "S3"),
    ([_spec("a.x", visible_when=field("a.y").eq(1)), _spec("a.y")], "S3"),
    ([_spec("a.x", depends_on=("a.nope",))], "S3"),
    ([_spec("a.x", depends_on=("a.y",)), _spec("a.y", depends_on=("a.x",))], "S3"),
    ([OptionSpec(key="a.x", type="float", default=DefaultRule("scf.unknown_setting"))], "S4"),
    ([OptionSpec(key="a.x", type="float", default=DefaultRule("scf.energy_tol", tiered=False))], "S4"),
    ([OptionSpec(key="a.x", type="float", default=DefaultRule("scf.max_cycles", policy="nope"))], "S4"),
    ([_spec("a.x", check_fn="not a target")], "S6"),
    ([_spec("a.x", type="dynamic_choice", choices_fn="mod:")], "S6"),
])
def test_validate_specs_rules(specs, rule):
    with pytest.raises(ValueError, match="^" + rule + ": "):
        schema.validate_specs(specs)


def test_builder_axes_only_on_builder_host():
    specs = [_spec("a.x", visible_when=axis("kind").eq("tube"))]
    schema.validate_specs(specs, host="builder")
    with pytest.raises(ValueError, match="^S3: "):
        schema.validate_specs(specs, host="setup")


def test_numeric_literal_in_code_scope_fails_s4():
    with pytest.raises(ValueError, match="^S4: "):
        OptionSpec(key="x.cut", type="float", default=40.0, scope="code")


def test_unknown_policy_in_a_row_fails_s4(monkeypatch):
    rows = deviations.DEVIATIONS + (Deviation(setting="scf.max_cycles_floor", calc_kind="FREQ", kind="mace_choice",
                                              value="policy:nope"),)
    monkeypatch.setattr(deviations, "DEVIATIONS", rows)
    with pytest.raises(ValueError, match="^S4: .*unknown policy 'nope'"):
        schema.validate_specs(load("freq").option_specs())


def test_collision_check(monkeypatch):
    clash = "(^|\\n)FAKE clash"
    monkeypatch.setattr(schema, "_CRYSTAL_REGEXES", [(clash, re.compile(clash, re.I | re.S))])
    with pytest.raises(ValueError, match="^S1: the prompt of a.x"):
        schema.validate_specs([_spec("a.x", label="clash")], label="FAKE")
    schema.validate_specs([_spec("a.x", label="no problem")], label="FAKE")


@pytest.mark.parametrize("name", MODULES)
@pytest.mark.parametrize("label", ["QE", "LAMMPS", "FAKEPW"])
def test_calculation_modules_pass(name, label):
    schema.validate_specs(load(name).option_specs(), label=label)


def test_policy_values_in_the_table():
    found = set()
    for row in deviations.DEVIATIONS:
        if isinstance(row.value, str) and re.match(r"^[a-z][a-z_]*:\S+$", row.value):
            prefix, name = row.value.split(":", 1)
            found.add(row.value)
            if prefix == "policy":
                assert name in core_kmesh.POLICIES or name in ("parent_is", "random_recorded"), row
            else:
                assert prefix in ("hint", "qe_periodicity", "qe_cell_dofree"), row
    assert found == {"policy:scf_density", "policy:parent_is", "policy:random_recorded", "hint:normal", "hint:high",
                     "qe_periodicity:detected", "qe_cell_dofree:dimension"}


# --- §9 order ------------------------------------------------------------------------------------

def _rows(*rows):
    return tuple(rows)


FAKE_ROWS = _rows(
    Deviation(setting="scf.energy_tol", calc_kind="*", tier="Standard", kind="factor", factor=0.1),
    Deviation(setting="scf.energy_tol", calc_kind="*", tier="Tight", kind="factor", factor=0.01),
    Deviation(setting="spin.polarized", kind="switch", value=True),
    Deviation(setting="scf.max_cycles", calc_kind="OPT", kind="factor", factor=2.0),
    Deviation(setting="kmesh.density", kind="mace_choice", value="policy:scf_density"),
    Deviation(setting="kmesh.property_mesh", kind="mace_choice", value="policy:parent_is"),
    Deviation(setting="basis.pw_cutoff", kind="mace_choice", value="hint:normal"),
    Deviation(setting="md.seed", kind="mace_choice", value="policy:random_recorded"),
)


@pytest.fixture
def fake_rows(monkeypatch):
    monkeypatch.setattr(deviations, "DEVIATIONS", FAKE_ROWS)


def _gspec(setting, type="float", units=None, **kw):
    return OptionSpec(key=setting, type=type, units=units, default=DefaultRule(
        setting, tiered=deviations.SETTINGS[setting].tiered), **kw)


def test_order_user_parent_mapped_deviation_policy_none(fake_codes, fake_rows, monkeypatch):
    monkeypatch.delitem(schema._VALUE_POLICIES, "hint", raising=False)
    spec = _gspec("spin.polarized", "bool")
    s = sel("_fakedft", "SP", "dft")
    mapping = IntentMapping(intent=Intent(spin_mode="closed"), substitutions=(), not_carried=())
    got, _ = schema.validate_with_origins([spec], {"spin.polarized": False}, s, parent_values={"spin.polarized": True},
                                          mapped=mapping)
    assert got["spin.polarized"] == ResolvedDefault(False, "user")
    r = schema.resolve_default(spec, code="_fakedft", selection=s, parent_values={"spin.polarized": False},
                               mapped=mapping)
    assert (r.value, r.origin) == (False, "parent")
    r = schema.resolve_default(spec, code="_fakedft", selection=s, mapped=mapping)
    assert (r.value, r.origin) == (False, "parent-mapped")
    r = schema.resolve_default(spec, code="_fakedft", selection=s)       # switch on a manual False
    assert (r.value, r.origin, r.note) == (True, "deviation", "MACE's setting (FAKEPW's manual default is False)")
    r = schema.resolve_default(_gspec("basis.pw_cutoff", "str"), code="_fakedft", selection=s)
    assert (r.value, r.origin, r.note) == (None, "policy", "hint normal, resolved by the code")
    r = schema.resolve_default(_gspec("scf.smearing", "bool"), code="_fakedft", selection=s)
    assert (r.value, r.origin, r.note) == (None, "none", "FAKEPW has no scf.smearing")


def test_factor_in_the_manual_units_then_converted(fake_codes, fake_rows):
    spec = _gspec("scf.energy_tol", units="eV")
    r = schema.resolve_default(spec, code="_fakedft", selection=sel("_fakedft", "SP"))
    assert r.origin == "deviation"
    assert float.hex(r.value) == float.hex(1e-6 * 0.1 * RY_TO_EV)
    assert r.note == "conv_thr default 1e-06 Ry × MACE's factor 0.1"
    r = schema.resolve_default(spec, code="_fakedft", selection=sel("_fakedft", "SP"), tier="Tight")
    assert float.hex(r.value) == float.hex(1e-6 * 0.01 * RY_TO_EV)


def test_units_same_object_and_unknown_pair():
    v = 1.2345e-7
    assert schema._to_spec_units(v, "eV", "eV") is v
    assert schema._to_spec_units(True, "Ry", "eV") is True
    assert schema._to_spec_units(1000.0, "bar", "GPa") == 0.1
    with pytest.raises(ValueError, match="^U2: "):
        schema._to_spec_units(1.0, "furlong", "eV")
    with pytest.raises(ValueError, match="^U2: "):
        schema._to_spec_units(40, "Ry", "K")


def test_manual_units_conversion_and_count_rounding(fake_codes, fake_rows):
    r = schema.resolve_default(_gspec("md.timestep", units="fs"), code="_fakeff", selection=sel("_fakeff", "MD"))
    assert (r.value, r.origin) == (1.0, "manual") and r.note == "FAKEFF manual default (FAKEFF timestep)"
    r = schema.resolve_default(_gspec("scf.max_cycles", "int"), code="_fakedft", selection=sel("_fakedft", "OPT"))
    assert (r.value, type(r.value), r.origin) == (200, int, "deviation")


def test_no_manual_default_with_factor(fake_codes, monkeypatch):
    monkeypatch.setattr(deviations, "DEVIATIONS", (Deviation(setting="md.steps", kind="factor", factor=2.0),))
    r = schema.resolve_default(_gspec("md.steps", "int"), code="_fakeff", selection=sel("_fakeff", "MD"))
    assert (r.value, r.origin) == (None, "none")


def test_tier_none_gives_standard(fake_codes, fake_rows):
    spec = _gspec("scf.energy_tol", units="eV")
    a = schema.resolve_default(spec, code="_fakedft", selection=sel("_fakedft", "SP"))
    b = schema.resolve_default(spec, code="_fakedft", selection=sel("_fakedft", "SP"), tier="Standard")
    assert a == b and a.value is not None


def test_policies(fake_codes, fake_rows, monkeypatch, cubic):
    grid_spec = OptionSpec(key="kmesh.grid", type="triple_i", default=DefaultRule("kmesh.density"))
    s = sel("_fakedft", "SP", "dft")
    r = schema.resolve_default(grid_spec, code="_fakedft", selection=s)
    assert (r.value, r.origin) == (None, "policy") and r.note.endswith("; set from the structure")
    calls = []

    def scf_density(structure, parent_kmesh=None):
        calls.append(parent_kmesh)
        return KMesh(grid=(4, 4, 5))

    monkeypatch.setitem(core_kmesh._POLICY_IMPLS, "scf_density", scf_density)
    r = schema.resolve_default(grid_spec, code="_fakedft", selection=s, ctx=OfferContext(structure=cubic))
    assert (r.value, r.origin) == ((4, 4, 5), "policy") and calls == [None]
    # parent_is is the table's name for core.kmesh's inheritance
    prop = OptionSpec(key="kmesh.property_mesh", type="triple_i", default=DefaultRule("kmesh.property_mesh"))
    monkeypatch.setitem(_FakeDFT.MANUAL, "kmesh.property_mesh", ManualDefault(NO_MANUAL_DEFAULT, None, "", "x"))
    monkeypatch.setitem(core_kmesh._POLICY_IMPLS, "inheritance", lambda st, parent_kmesh=None: KMesh(grid=(2, 2, 2)))
    r = schema.resolve_default(prop, code="_fakedft", selection=sel("_fakedft", "DOSS"),
                               ctx=OfferContext(structure=cubic))
    assert (r.value, r.origin, r.note) == ((2, 2, 2), "policy", core_kmesh.POLICIES["inheritance"].summary)
    # a registered hint value policy
    monkeypatch.setitem(schema._VALUE_POLICIES, "hint", lambda name, spec, selection, ctx: {"normal": 45.0}[name])
    r = schema.resolve_default(_gspec("basis.pw_cutoff", "float"), code="_fakedft", selection=s)
    assert (r.value, r.origin, r.note) == (45.0, "policy", "hint normal")


def test_random_recorded_seed(fake_codes, fake_rows, monkeypatch):
    import secrets
    draws = []
    monkeypatch.setattr(secrets, "randbelow", lambda n: draws.append(n) or 12345)
    specs = load("md").option_specs()
    s = sel("_fakeff", "MD", "forcefield")
    values, refusals = schema.validate(specs, {}, s, draw_seed=True)
    assert values["md.seed"] == 12345 and draws == [2 ** 31] and not refusals
    got, _ = schema.validate_with_origins(specs, {}, s, draw_seed=False)
    assert (got["md.seed"].value, got["md.seed"].origin) == (None, "policy")
    forms = [schema.to_form_json(specs, s) for _ in range(2)]
    seeds = [next(f["default"] for f in form["fields"] if f["key"] == "md.seed") for form in forms]
    assert seeds[0] == seeds[1] and seeds[0]["value"] is None and draws == [2 ** 31]


def test_numbered_kind_reads_the_base_kind(fake_codes, fake_rows):
    a = schema.specs_for(sel("_fakedft", "OPT2", "dft"))
    b = schema.specs_for(sel("_fakedft", "OPT", "dft"))
    assert [s.key for s in a] == [s.key for s in b] and "opt.tier" not in [s.key for s in a]
    r = schema.resolve_default(_gspec("scf.max_cycles", "int"), code="_fakedft", selection=sel("_fakedft", "OPT2"))
    assert (r.value, r.origin) == (200, "deviation")


def test_real_table_tier_moves_its_group_only(fake_codes, monkeypatch):
    monkeypatch.setitem(_FakeDFT.MANUAL, "opt.tier", _TIER)
    monkeypatch.setitem(_FakeDFT.MANUAL, "opt.energy_tol", ManualDefault(1e-4, "Ry", "etot_conv_thr", "m"))
    s = sel("_fakedft", "OPT", "dft")
    specs = schema.specs_for(s)
    got, refusals = schema.validate_with_origins(specs, {"scf.tier": "Tight"}, s)
    assert not refusals
    want = deviations.deviation_for("scf.energy_tol", "OPT", "Tight").factor
    assert float.hex(got["scf.energy_tol"].value) == float.hex(1e-6 * want * RY_TO_EV)
    assert got["opt.tier"].value == "Standard" and got["opt.tier"].origin == "deviation"
    assert (got["opt.energy_tol"].value, got["opt.energy_tol"].origin) == (1e-4 * RY_TO_EV, "manual")  # Standard: none
    got, _ = schema.validate_with_origins(specs, {"opt.tier": "VeryTight"}, s)
    assert got["opt.energy_tol"].value == 1e-4 * deviations.deviation_for("opt.energy_tol", "OPT", "VeryTight").factor \
        * RY_TO_EV
    assert got["scf.energy_tol"].origin == "manual"                 # OPT Standard: the manual value


def test_user_tier_moves_its_group_over_a_same_code_parent(fake_codes, fake_rows, monkeypatch):
    """CODES §9 Tier note: a tier the user sets moves the tiered settings of its group over a same-code
    parent's values; a tier carried from the parent, or a user tier equal to it, keeps them."""
    s = sel("_fakedft", "SP", "dft")
    specs = schema.specs_for(s)
    parent = {"scf.tier": "Standard", "scf.energy_tol": 1.36e-6, "scf.max_cycles": 70}
    tight = 1e-6 * 0.01 * RY_TO_EV
    # a user tier other than the parent's: the tolerance follows the tier's row
    got, refusals = schema.validate_with_origins(specs, {"scf.tier": "Tight"}, s, parent_values=parent)
    assert not refusals
    assert (got["scf.tier"].value, got["scf.tier"].origin) == ("Tight", "user")
    assert got["scf.energy_tol"].origin == "deviation" and float.hex(got["scf.energy_tol"].value) == float.hex(tight)
    assert (got["scf.max_cycles"].value, got["scf.max_cycles"].origin) == (70, "parent")     # not tiered
    # a tier carried from the parent, no user tier: the parent's values
    got, _ = schema.validate_with_origins(specs, {}, s, parent_values={**parent, "scf.tier": "Tight"})
    assert (got["scf.tier"].value, got["scf.tier"].origin) == ("Tight", "parent")
    assert (got["scf.energy_tol"].value, got["scf.energy_tol"].origin) == (1.36e-6, "parent")
    # a user tier equal to the parent's: the parent's values
    got, _ = schema.validate_with_origins(specs, {"scf.tier": "Tight"}, s, parent_values={**parent, "scf.tier": "Tight"})
    assert got["scf.tier"].origin == "user"
    assert (got["scf.energy_tol"].value, got["scf.energy_tol"].origin) == (1.36e-6, "parent")
    # the user's SCF tier leaves the opt group's parent values alone
    monkeypatch.setitem(_FakeDFT.MANUAL, "opt.tier", _TIER)
    monkeypatch.setitem(_FakeDFT.MANUAL, "opt.energy_tol", ManualDefault(1e-4, "Ry", "etot_conv_thr", "m"))
    o = sel("_fakedft", "OPT", "dft")
    got, refusals = schema.validate_with_origins(schema.specs_for(o), {"scf.tier": "Tight"}, o,
                                                 parent_values={**parent, "opt.tier": "Standard",
                                                                "opt.energy_tol": 2e-4})
    assert not refusals and got["scf.energy_tol"].origin == "deviation"
    assert (got["opt.energy_tol"].value, got["opt.energy_tol"].origin) == (2e-4, "parent")


def test_kmesh_pair_precedence(fake_codes, monkeypatch, cubic):
    monkeypatch.setitem(core_kmesh._POLICY_IMPLS, "scf_density", lambda st, parent_kmesh=None: KMesh(grid=(9, 9, 9)))
    s = sel("_fakedft", "SP", "dft")
    specs = schema.specs_for(s)
    ctx = OfferContext(structure=cubic)
    mesh = KMesh(grid=(3, 3, 3))
    mapped = IntentMapping(intent=Intent(kmesh=mesh), substitutions=(
        Substitution("kmesh", "4x4x4", "3x3x3", "mapped", "k mesh 3x3x3 recomputed for the child's cell"),),
        not_carried=())

    def grid(values, **kw):
        got, refusals = schema.validate_with_origins(specs, values, s, ctx=ctx, **kw)
        assert not refusals, refusals
        return got["kmesh.grid"]

    r = grid({"kmesh.grid": [2, 2, 2], "kmesh.spacing": 0.2}, parent_values={"kmesh.grid": (5, 5, 5)}, mapped=mapped)
    assert (r.value, r.origin) == ((2, 2, 2), "user")
    want = grid_from_spacing(reciprocal_lengths(cubic.lattice, cubic.pbc), 0.2, cubic.pbc)
    r = grid({"kmesh.spacing": 0.2}, parent_values={"kmesh.grid": (5, 5, 5)}, mapped=mapped)
    assert (r.value, r.origin, r.note) == (tuple(want), "policy", "from the k spacing 0.2 1/Å")
    r = grid({}, parent_values={"kmesh.grid": (5, 5, 5)}, mapped=mapped)
    assert (r.value, r.origin) == ((5, 5, 5), "parent")
    r = grid({}, mapped=mapped)
    assert (r.value, r.origin, r.note) == ((3, 3, 3), "parent-mapped", "k mesh 3x3x3 recomputed for the child's cell")
    r = grid({})
    assert (r.value, r.origin) == ((9, 9, 9), "policy")
    got, refusals = schema.validate_with_origins(specs, {"kmesh.spacing": 0.0}, s, ctx=ctx)
    assert [x.reason for x in refusals] == ["k-point spacing must be greater than 0 (1/Å)"]


def test_specs_for_drops_dead_controls(fake_codes):
    keys = [s.key for s in schema.specs_for(sel("_fakedft", "SP", "dft"))]
    assert keys == ["scf.tier", "scf.energy_tol", "scf.max_cycles", "spin.polarized", "kmesh.grid",
                    "kmesh.spacing", "fake.cutoff"]
    dropped = schema._dropped_keys(sel("_fakedft", "SP", "dft"))
    assert "scf.smearing_width" in dropped and "kmesh.grid" not in dropped
    keys = [s.key for s in schema.specs_for(sel("_fakeleaky", "SP", "dft"))]
    assert keys == ["scf.energy_tol"]                          # no k-mesh rule: no grid, no spacing
    assert [s.key for s in schema.specs_for(sel(None, "SP"))] == [s.key for s in load("sp").option_specs()]


# --- the codec and the round trips ---------------------------------------------------------------

def _type_specs(tmp_path):
    f = tmp_path / "model.pt"
    f.write_bytes(b"weights")
    specs = {
        "bool": _spec("t.flag", "bool"), "int": _spec("t.count", "int", constraints=Constraints(min=0)),
        "float": _spec("t.width", "float"), "str": _spec("t.name", "str"),
        "choice": _spec("t.mode", "choice", choices=("nvt", "npt")),
        "dynamic_choice": _spec("t.family", "dynamic_choice", choices_fn=f"{STUB}:dyn_choices"),
        "matrix3i": _spec("t.matrix", "matrix3i"), "triple_i": _spec("t.hkl", "triple_i"),
        "vec3f": _spec("t.shift", "vec3f"), "elements": _spec("t.elements", "elements"),
        "text": _spec("t.smiles", "text"), "file": _spec("t.model", "file"),
        "material": _spec("t.material", "material"), "refs": _spec("t.blocks", "refs"),
        "atoms": _spec("t.atoms", "atoms"), "element_map": _spec("t.moments", "element_map"),
        "site_map": _spec("t.site_moments", "site_map"), "orderings": _spec("t.pick", "orderings"),
        "seed": _spec("t.seed", "seed"), "range": _spec("t.range", "range"),
    }
    values = {
        "bool": False, "int": 7, "float": 0.25, "str": "fire", "choice": "npt", "dynamic_choice": "beta",
        "matrix3i": ((2, 1, 0), (-1, 1, 0), (0, 0, 1)), "triple_i": (1, 1, 0), "vec3f": (0.0, 0.5, -1.25),
        "elements": ("Fe", "O"), "text": "C1=CC=CC=C1", "file": {"path": str(f)}, "material": "mp-149",
        "refs": ({"material_id": "mof-5"}, {"path": "blocks/linker.cif"}), "atoms": (0, 2, 5),
        "element_map": {"Fe": 4.0, "O": 0.0}, "site_map": {"Ni1": 0.6, "Ni2": -0.6, "O": 0.0},
        "orderings": ("AFM-1", "AFM-3"), "seed": 2 ** 31 - 1, "range": {"min": 100.0, "max": 300.0, "step": 50.0},
    }
    return specs, {k: base_freeze(v) for k, v in values.items()}


def base_freeze(v):
    from mace.core.identity import freeze
    return freeze(v)


def _cli_argv(spec, value):
    flag = schema._flag(spec)
    t = spec.type
    if t == "bool":
        return [flag if value else "--no-" + flag[2:]]
    if t in ("triple_i", "vec3f"):
        return [flag] + [repr(v) if type(v) is float else str(v) for v in value]
    if t == "refs":
        return [x for r in value for x in (flag, r.get("material_id") or r["path"])]
    if t in ("element_map", "site_map"):
        return [x for k, v in value.items() for x in (flag, f"{k}={v!r}")]
    return [flag, schema._shown_default(spec, value)]


def test_every_type_is_covered(tmp_path):
    specs, _ = _type_specs(tmp_path)
    assert set(specs) == set(TYPES)


@pytest.mark.parametrize("typ", TYPES)
def test_round_trips(typ, tmp_path, fake_codes):
    specs, values = _type_specs(tmp_path)
    spec, value = specs[typ], values[typ]
    # canonical -> CLI tokens -> argparse -> values_from_namespace -> canonical
    parser = argparse.ArgumentParser()
    schema.add_arguments(parser, [spec])
    ns = parser.parse_args(_cli_argv(spec, value))
    assert schema.values_from_namespace(ns, [spec]) == {spec.key: value}
    assert schema.values_from_namespace(parser.parse_args([]), [spec]) == {}
    # canonical -> MCP JSON -> registry.check -> coerce(mcp) -> canonical
    mcp = schema.to_mcp_schema([spec], PartialSelection())
    name = schema._mcp_name(spec)
    checked = check(mcp, {name: schema._surface(spec, value, "mcp")})
    assert schema.coerce(spec, checked[name], source="mcp") == value
    # canonical -> ResolvedDefault -> JSON -> coerce(gui) -> canonical (the frozen containers survive)
    r = ResolvedDefault(value, "user")
    text = json.dumps(schema._surface(spec, r.value, "gui"), allow_nan=False)
    assert schema.coerce(spec, json.loads(text), source="gui") == value
    # plan: canonical JSON (atoms 0-based)
    assert schema.coerce(spec, json.loads(json.dumps(schema._thaw(value))), source="plan") == value


def test_atoms_base_and_text_file(tmp_path):
    spec = _spec("t.atoms", "atoms")
    for source in ("cli", "gui", "mcp"):
        assert schema.coerce(spec, [1, 3] if source != "cli" else "1,3", source=source) == (0, 2)
    assert schema.coerce(spec, [1, 3], source="plan") == (1, 3)
    with pytest.raises(ValueError, match="atom numbers start at 1"):
        schema.coerce(spec, [0], source="gui")
    text = _spec("t.smiles", "text")
    p = tmp_path / "mol.smi"
    p.write_text("CCO")
    parser = argparse.ArgumentParser()
    schema.add_arguments(parser, [text])
    assert schema.values_from_namespace(parser.parse_args(["--t-smiles-file", str(p)]), [text]) == {"t.smiles": "CCO"}


def test_codec_choices_inside_the_contract():
    assert schema.coerce(_spec("t.el", "elements"), ["fe", "o"], source="gui") == ("Fe", "O")
    with pytest.raises(ValueError, match="is not an element symbol"):
        schema.coerce(_spec("t.el", "elements"), ["Xx"], source="gui")
    hkl = _spec("t.hkl", "triple_i", constraints=Constraints(min=1))
    with pytest.raises(ValueError, match=r"^'t.hkl' \(each value\) must be at least 1$"):
        schema.coerce(hkl, [1, 0, 1], source="mcp")
    seed = _spec("t.seed", "seed")
    for bad in (-1, 2 ** 31):
        with pytest.raises(ValueError, match="must be a seed from 0 to"):
            schema.coerce(seed, bad, source="plan")


def test_file_sha256_added_at_validation(tmp_path):
    p = tmp_path / "m.pt"
    p.write_bytes(b"abc")
    spec = _spec("t.model", "file")
    values, refusals = schema.validate([spec], {"t.model": {"path": str(p)}}, PartialSelection(), source="gui")
    import hashlib
    assert not refusals and values["t.model"]["sha256"] == hashlib.sha256(b"abc").hexdigest()


def test_help_imports_nothing_denied(tmp_path):
    code = ("import argparse\nfrom mace.codes import schema\nfrom mace.core.options import OptionSpec\n"
            "specs = [OptionSpec(key='t.' + t, type=t, scope='builder', choices=('a',) if t == 'choice' else (),\n"
            "        choices_fn='m:f' if t == 'dynamic_choice' else None) for t in %r]\n"
            "p = argparse.ArgumentParser()\nschema.add_arguments(p, specs)\np.parse_args(['--help'])\n" % (TYPES,))
    proc = subprocess.run([sys.executable, "-X", "importtime", "-c", code], capture_output=True, text=True,
                          timeout=120, cwd=str(REPO_ROOT), env=minimal_env(PYTHONPATH=str(REPO_ROOT)))
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert "--t-matrix3i" in proc.stdout and "Advanced settings" not in proc.stdout
    names = {ln.split("|")[2].strip() for ln in proc.stderr.splitlines()
             if ln.startswith("import time:") and ln.count("|") == 2}
    assert not sorted({n.split(".")[0] for n in names} & set(DENY))


def test_import_schema_alone_loads_no_heavy_module():
    proc = subprocess.run([sys.executable, "-c", "import sys, mace.codes.schema; print('\\n'.join(sys.modules))"],
                          capture_output=True, text=True, timeout=120, cwd=str(REPO_ROOT),
                          env=minimal_env(PYTHONPATH=str(REPO_ROOT)))
    assert proc.returncode == 0, proc.stderr[-2000:]
    loaded = proc.stdout.split()
    bad = [n for n in loaded if n.split(".")[0] in ("numpy", "argparse")
           or n.startswith(("mace.calculations", "mace.gui", "mace.utils"))]
    assert not bad, bad


# --- no numeric default without resolve_default --------------------------------------------------

def test_every_generator_calls_resolve_default(fake_codes, monkeypatch):
    sentinel = ResolvedDefault("SENTINEL", "deviation", note="from the sentinel")
    real = schema.resolve_default
    monkeypatch.setattr(schema, "resolve_default", lambda spec, **kw: sentinel if isinstance(
        spec.default, DefaultRule) else real(spec, **kw))
    s = sel("_fakedft", "SP", "dft")
    specs = schema.specs_for(s)
    ruled = [x for x in specs if isinstance(x.default, DefaultRule)]
    form = schema.to_form_json(specs, s)
    for f in form["fields"]:
        if f["key"] in {x.key for x in ruled}:
            assert {k: f["default"][k] for k in ("value", "origin", "note")} == {
                "value": "SENTINEL", "origin": "deviation", "note": "from the sentinel"}
    mcp = schema.to_mcp_schema(specs, s)
    for x in ruled:
        assert mcp["properties"][schema._mcp_name(x)]["default"] == "SENTINEL"
    values, _ = schema.validate(specs, {}, s)
    assert all(values[x.key] == "SENTINEL" for x in ruled)
    prompts = []
    schema.ask(specs, s, label="FAKEPW", read=lambda p: prompts.append(p) or "", write=lambda *a, **k: None)
    value_prompts = [p for p in prompts if not p.startswith("Select") and not p.endswith(("[Y/n] ", "[y/N] "))]
    assert value_prompts and all("[SENTINEL]" in p or "[Not set" in p for p in value_prompts)  # UX-2 G10
    parser = argparse.ArgumentParser()
    schema.add_arguments(parser, specs)
    assert "SENTINEL" not in parser.format_help() and "(default" not in parser.format_help()


# --- TUI -----------------------------------------------------------------------------------------

def _tui_lists():
    out = [(load(m).option_specs(), label) for m in MODULES for label in ("QE", "LAMMPS")]
    out.append((_tui_specs(), "FAKEPW"))
    return out


def _tui_specs():
    return (
        _spec("t.mode", "choice", choices=("nvt", "npt"), choice_labels=("[nvt]", "[npt]"), label="ensemble",
              default="nvt"),
        _spec("t.temp", "float", units="K", label="temperature", default=300.0),
        _spec("t.flag", "bool", label="write trajectory", default=True),
        _spec("t.name", "str", label="run name", default="run"),
        _spec("t.elements", "elements", label="elements to fix"),
        _spec("t.skin", "float", units="Å", label="neighbor skin", default=2.0, advanced=True),
        _spec("t.seed", "seed", label="random seed", advanced=True),
    )


def _samples(specs, label):
    return schema._sample_prompts(specs, label)


def test_prompts_unique_prefixed_and_own_regex_only():
    for specs, label in _tui_lists():
        known = [re.compile(k, re.I | re.S) for k in schema.tui_known_questions(specs, label=label)]
        samples = _samples(specs, label)
        # labels.py gives opt.max_steps and min.max_steps one label (UX-1 §1.1); they are never visible together
        same = {p: [i for i, (_, q) in enumerate(samples) if q == p] for _, p in samples}
        assert all(len(ix) == 1 or {samples[i][0] for i in ix} <= {"opt.max_steps", "min.max_steps"}
                   for ix in same.values())
        for n, (key, prompt) in enumerate(samples):
            assert prompt.startswith((label + " ", "Select " + label + " ")), prompt
            hits = [i for i, rx in enumerate(known) if rx.search("some printed text\n" + prompt)]
            assert hits == same[prompt], (key, prompt, hits)


def test_no_crystal_question_matches_and_no_generated_regex_matches_crystal(monkeypatch):
    monkeypatch.syspath_prepend(str(REPO_ROOT / "tests" / "gui"))
    from cli_prompts import all_prompts
    from mace.gui import setup as gui_setup
    crystal = [re.compile(r, re.I | re.S) for m in gui_setup.MODES for r in gui_setup.known_questions(m)]
    prompts, skipped = [], 0
    for mode in gui_setup.MODES:
        for p in all_prompts(mode):
            if p.prompt is None:
                skipped += 1
            else:
                prompts.append(p)
    print(f"cli_prompts: {len(prompts)} prompts checked, {skipped} built at run time skipped")
    q_rows = [re.compile(re.escape(p.prompt), re.I | re.S) for p in prompts if p.prompt.strip()]
    for specs, label in _tui_lists():
        mine = [re.compile(k, re.I | re.S) for k in schema.tui_known_questions(specs, label=label)]
        for key, prompt in _samples(specs, label):
            # a match wholly after the code's prefix is S1's skip (orchestrator decision 3 on UX-1's stops)
            after = prompt.index(label + " ") + len(label) + 1
            assert not any((m := rx.search(prompt)) and m.start() < after for rx in crystal), (key, prompt)
            assert not any(rx.search(prompt) for rx in q_rows), (key, prompt)
        for p in prompts:
            assert not any(rx.search(p.text) for rx in mine), p


class _Script:
    def __init__(self, answers):
        self.answers, self.prompts, self.out = list(answers), [], []

    def read(self, prompt):
        self.prompts.append(prompt)
        assert self.answers, f"no answer left for {prompt!r}"
        return self.answers.pop(0)

    def write(self, *args, **kw):
        self.out.append(" ".join(str(a) for a in args))


def test_ask_scripted_answers_enter_gate_and_back():
    specs = _tui_specs()
    s = PartialSelection()
    # every prompt answered; the gate opens the advanced specs
    sc = _Script(["2", "350", "n", "nve", "fe, o", "y", "1.5", "42"])
    got = schema.ask(specs, s, label="FAKEPW", read=sc.read, write=sc.write)
    assert got == {"t.mode": "npt", "t.temp": 350.0, "t.flag": False, "t.name": "nve", "t.elements": ("Fe", "O"),
                   "t.skin": 1.5, "t.seed": 42}
    assert sc.out[0] == schema.BACK_HINT and "  1: [nvt]" in sc.out
    assert sc.prompts[0] == "Select FAKEPW ensemble (1-2) [[nvt]]: "
    assert sc.prompts[1] == "FAKEPW temperature (K) [300]: " and sc.prompts[2] == "FAKEPW write trajectory? [Y/n] "
    assert sc.prompts[5] == "FAKEPW advanced settings? [y/N] "
    # Enter everywhere returns no key; the gate's n hides the advanced specs
    sc = _Script(["", "", "", "", "", ""])
    assert schema.ask(specs, s, label="FAKEPW", read=sc.read, write=sc.write) == {}
    assert len(sc.prompts) == 6
    # b: nothing to go back to at the first prompt; back one visible prompt; refused on str and elements
    sc = _Script(["b", "1", "b", "2", "400", "b", "b", "1", "", "", "b", "b", ""])
    got = schema.ask(specs, s, label="FAKEPW", read=sc.read, write=sc.write)
    assert "nothing to go back to" in sc.out and not sc.answers
    assert got == {"t.mode": "nvt", "t.name": "b", "t.elements": ("B",)}    # "b" is a value on str and elements


def test_ask_markup_prints_verbatim(capsys):
    specs = _tui_specs()[:1]
    schema.ask(specs, PartialSelection(), label="FAKEPW", read=lambda p: "")
    out = capsys.readouterr().out
    assert "  1: [nvt]" in out and "  2: [npt]" in out


def test_stand_in_cli_through_answer_driver(isolated_dir):
    specs = _tui_specs()
    want = {"t.mode": "npt", "t.temp": 250.0, "t.flag": False, "t.elements": ("Fe",), "t.skin": 1.25}
    rules = {"rules": schema.tui_answer_rules(specs, want, label="STANDIN"),
             "known": schema.tui_known_questions(specs, label="STANDIN")}
    (isolated_dir / "rules.json").write_text(json.dumps(rules))
    script = isolated_dir / "standin.py"
    script.write_text(
        "import json, sys\n"
        f"sys.path.insert(0, {str(REPO_ROOT)!r}); sys.path.insert(0, {str(REPO_ROOT / 'tests')!r})\n"
        "from mace.codes import schema\nfrom mace.core.selection import PartialSelection\n"
        "from test_option_schema_generators import _tui_specs\n"
        "values = schema.ask(_tui_specs(), PartialSelection(), label='STANDIN')\n"
        "print('VALUES=' + json.dumps(schema._thaw(values), sort_keys=True))\n")
    proc = subprocess.run([sys.executable, str(REPO_ROOT / "mace" / "gui" / "answer_driver.py"),
                           str(isolated_dir / "rules.json"), str(isolated_dir / "transcript.json"), str(script)],
                          stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120, cwd=str(isolated_dir),
                          env=minimal_env(PYTHONPATH=str(REPO_ROOT)))
    transcript = json.loads((isolated_dir / "transcript.json").read_text())
    assert proc.returncode == 0 and transcript["error"] is None, (proc.stdout[-2000:], proc.stderr[-2000:], transcript)
    line = proc.stdout.rsplit("VALUES=", 1)[1].splitlines()[0]       # the last prompt has no newline
    assert json.loads(line) == schema._thaw(dict(want))


# --- GUI JSON ------------------------------------------------------------------------------------

def _form_schema():
    return json.loads((REPO_ROOT / "tests" / "data" / "form_schema.json").read_text())


def _structural(form):
    assert form["schema"] == "mace.optionform/1" and form["host"] in schema.HOSTS
    assert set(form) == {"schema", "host", "subject", "selection", "sections", "fields", "refusals",
                         "substitutions", "values", "values_display"}
    assert set(form["subject"]) >= {"code", "calc_type", "kind"}
    keys = {"key", "type", "label", "section", "scope", "units", "help", "required", "advanced", "default",
            "choices", "constraints", "visible_when", "depends_on", "refresh_on", "cli_flag", "dynamic"}
    for f in form["fields"]:
        assert set(f) - {"groups"} == keys, f["key"]
        assert set(f["default"]) == {"value", "origin", "note", "display", "line"} and f["type"] in TYPES
    json.dumps(form, allow_nan=False)


def test_form_json_shape_and_when_round_trip(fake_codes, cubic):
    s = sel("_fakedft", "OPT", "dft")
    specs = schema.specs_for(s) + (OptionSpec(key="x.shift", type="float", scope="code",
                                              check_fn=f"{STUB}:refuse_negative",
                                              visible_when=field("spin.polarized").true()),)
    form = schema.to_form_json(specs, s, values={"scf.tier": "Tight"}, ctx=OfferContext(structure=cubic))
    _structural(form)
    jsonschema = pytest.importorskip("jsonschema")
    jsonschema.validate(form, _form_schema())
    by = {f["key"]: f for f in form["fields"]}
    assert by["scf.tier"]["default"]["origin"] == "user" and "scf.tier" in by["scf.energy_tol"]["refresh_on"]
    assert {"id": "expert", "label": "Expert", "advanced": True} in form["sections"]
    for spec in specs:
        vw = by[spec.key]["visible_when"]
        assert (When.from_json(vw) if vw is not None else None) == spec.visible_when


def test_form_json_schema_file_rejects_a_bad_form(fake_codes):
    jsonschema = pytest.importorskip("jsonschema")
    form = schema.to_form_json(schema.specs_for(sel("_fakedft", "SP", "dft")), sel("_fakedft", "SP", "dft"))
    form["fields"][0]["default"]["origin"] = "guess"
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(form, _form_schema())


def test_when_cases():
    cases = json.loads((REPO_ROOT / "tests" / "data" / "when_cases.json").read_text())
    assert cases
    for case in cases:
        w = When.from_json(case["when"])
        assert When.from_json(w.to_json()) == w
        assert w(case["mapping"]) is case["expect"], case["id"]


# --- MCP -----------------------------------------------------------------------------------------

SUBSET = {"type", "enum", "minimum", "maximum", "maxLength", "minItems", "maxItems", "items", "properties",
          "required", "additionalProperties", "title", "description", "default"}


def _walk(node):
    assert set(node) <= SUBSET, set(node) - SUBSET
    for sub in (node.get("properties") or {}).values():
        _walk(sub)
    if isinstance(node.get("items"), dict):
        _walk(node["items"])


def test_mcp_subset_and_check_texts(tmp_path, fake_codes):
    specs, values = _type_specs(tmp_path)
    s = PartialSelection()
    mcp = schema.to_mcp_schema(list(specs.values()), s)
    assert mcp["additionalProperties"] is False and mcp["type"] == "object"
    for prop in mcp["properties"].values():
        _walk(prop)
    args = {schema._mcp_name(specs[t]): schema._surface(specs[t], v, "mcp") for t, v in values.items()}
    check(mcp, args)
    # the recorded R30 exception: check()'s own texts, before coerce/validate see the value
    cases = [({"t_width": "wide"}, "t_width: expected number, got str"),
             ({"t_mode": "nve"}, "t_mode: one of nvt, npt"),
             ({"t_seed": -1}, "t_seed: at least 0"),
             ({"t_nope": 1}, "arguments: unknown argument t_nope; known: ")]
    for arg, text in cases:
        with pytest.raises(ArgumentError) as exc:
            check(mcp, arg)
        assert str(exc.value).startswith(text), str(exc.value)


# --- R30 -----------------------------------------------------------------------------------------

def _reason_via(surface, specs, key, value, s, ctx=None):
    spec = next(x for x in specs if x.key == key)
    if surface == "cli":
        parser = argparse.ArgumentParser()
        schema.add_arguments(parser, specs)
        if isinstance(value, list):
            tokens = [str(v) for v in value]
        else:
            tokens = [value["path"] if spec.type == "file" else repr(value) if type(value) is float else str(value)]
        try:
            vals = schema.values_from_namespace(parser.parse_args([schema._flag(spec)] + tokens), specs)
        except ValueError as exc:
            return str(exc)
        return schema.validate(specs, vals, s, ctx=ctx)[1][0].reason
    if surface == "mcp":
        mcp = schema.to_mcp_schema(specs, s)
        checked = check(mcp, {schema._mcp_name(spec): value})
        return schema.validate(specs, {key: checked[schema._mcp_name(spec)]}, s, ctx=ctx, source="mcp")[1][0].reason
    return schema.validate(specs, {key: value}, s, ctx=ctx, source=surface)[1][0].reason


def test_r30_same_reason_on_every_surface(fake_codes, cubic):
    s = sel("_fakedft", "SP", "dft")
    specs = schema.specs_for(s) + (
        _spec("x.family", "dynamic_choice", choices_fn=f"{STUB}:dyn_choices", scope="code"),
        _spec("x.model", "file", scope="code", constraints=Constraints(suffixes=(".pt",))),
        _spec("x.shift", "float", scope="code", check_fn=f"{STUB}:refuse_negative"),
    )
    opt_specs = load("opt").option_specs()
    cases = [
        (specs, "x.family", "gamma", s, "gamma needs a newer FAKEPW build"),
        (specs, "kmesh.spacing", 0.0, s, "k-point spacing must be greater than 0 (1/Å)"),
        (specs, "x.shift", -1.0, s, "the shift must not be negative"),
        (specs, "x.model", {"path": "weights.bin"}, s, "'x.model' takes a file ending in .pt"),
        (opt_specs, "opt.max_steps", 50, PartialSelection(calc_type="OPT", extra={"method_class": "forcefield"}),
         "'opt.max_steps' does not apply to Builder OPT with forcefield methods"),
    ]
    for specs_, key, value, s_, want in cases:
        got = {surface: _reason_via(surface, specs_, key, value, s_, OfferContext(structure=cubic))
               for surface in ("cli", "gui", "mcp", "plan")}
        assert set(got.values()) == {want}, (key, got)


def test_r30_static_choice_and_triple_count(fake_codes):
    """CODES §10.4: argparse parses static choices and triples as strings and ``coerce`` refuses them, so
    cli, gui and plan give the codec's text; MCP gives ``check``'s (the recorded §10.5 exception)."""
    s = PartialSelection()
    specs = (_spec("x.mode", "choice", choices=("nvt", "npt")), _spec("x.hkl", "triple_i"),
             _spec("x.shift", "vec3f"))
    cases = [("x.mode", "nve", "'x.mode' must be one of nvt, npt", "x_mode: one of nvt, npt"),
             ("x.hkl", [1, 2], "'x.hkl' takes three values, not 2", "x_hkl: at least 3 items"),
             ("x.shift", [0.5, 0.5, 0.0, 1.0], "'x.shift' takes three values, not 4", "x_shift: at most 3 items")]
    for key, value, want, mcp_text in cases:
        got = {surface: _reason_via(surface, specs, key, value, s) for surface in ("cli", "gui", "plan")}
        assert set(got.values()) == {want}, (key, got)
        with pytest.raises(ArgumentError) as exc:
            _reason_via("mcp", specs, key, value, s)
        assert str(exc.value) == mcp_text, key
    # the help still names the choices and the three values
    parser = argparse.ArgumentParser()
    schema.add_arguments(parser, specs)
    text = parser.format_help()
    assert "{nvt,npt}" in text and "(three values: H K L)" in text and "(three values: X Y Z)" in text
    ns = parser.parse_args(["--x-mode", "npt", "--x-hkl", "1", "-1", "0", "--x-shift", "0", "0.5", "-0.25"])
    assert schema.values_from_namespace(ns, specs) == {"x.mode": "npt", "x.hkl": (1, -1, 0), "x.shift": (0.0, 0.5, -0.25)}


def test_add_arguments_checks_code_specs_on_the_setup_axes():
    """A code spec gated on a Builder-only axis passes ``add_arguments`` only when every spec is Builder scope."""
    gated = OptionSpec(key="x.depth", type="float", scope="code", visible_when=When("eq", "axis:kind", "slab"))
    with pytest.raises(ValueError, match="^S3: x.depth: axis 'kind' is not in the setup vocabulary"):
        schema.add_arguments(argparse.ArgumentParser(), [gated])
    builder = OptionSpec(key="x.depth", type="float", scope="builder", visible_when=When("eq", "axis:kind", "slab"))
    schema.add_arguments(argparse.ArgumentParser(), [builder])


def test_tui_answer_rules_unknown_key():
    with pytest.raises(ValueError, match="^unknown setting t.nope$"):
        schema.tui_answer_rules(_tui_specs(), {"t.nope": 1}, label="FAKEPW")


# --- legacy --------------------------------------------------------------------------------------

def _selection_taking(s):
    spec = _spec("a.x")
    return {
        "specs_for": lambda: schema.specs_for(s),
        "resolve_default": lambda: schema.resolve_default(spec, code=s.code, selection=s),
        "validate": lambda: schema.validate([spec], {}, s),
        "validate_with_origins": lambda: schema.validate_with_origins([spec], {}, s),
        "ask": lambda: schema.ask([spec], s, label="X", read=lambda p: "", write=lambda *a: None),
        "to_form_json": lambda: schema.to_form_json([spec], s),
        "to_mcp_schema": lambda: schema.to_mcp_schema([spec], s),
    }


def test_legacy_code_raises_on_every_selection_taking_name(fake_codes):
    for name, call in _selection_taking(sel("_fakelegacy", "SP")).items():
        with pytest.raises(LegacySchemaError, match="^FAKELEGACY keeps its own Setup path"):
            call()


def _module_exists(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except ModuleNotFoundError:
        return False


def test_crystal_is_legacy():
    """Skips only when CRYSTAL's backend module is absent; a broken registration or import fails."""
    module = codes.entry("crystal").target.partition(":")[0]
    if not _module_exists(module):
        pytest.skip(f"INT-only: {module} does not exist on this branch")
    codes.get("crystal")
    for name, call in _selection_taking(sel("crystal", "SP")).items():
        with pytest.raises(LegacySchemaError):
            call()


def test_provenance_and_write_convention(fake_codes, tmp_path):
    s = sel("_fakedft", "SP", "dft")
    specs = schema.specs_for(s)
    resolved, refusals = schema.validate_with_origins(specs, {"scf.max_cycles": 50}, s, draw_seed=True)
    assert not refusals
    prov = schema.provenance_settings(resolved, specs, derived={"fake.cutoff": 45.0})
    assert prov["options"]["scf.max_cycles"] == {"value": 50, "origin": "user", "note": ""}
    assert prov["options"]["fake.cutoff"]["value"] == 45.0 and prov["options"]["fake.cutoff"]["origin"] == "policy"
    settings = {**{k: r.value for k, r in resolved.items() if r.value is not None}, "options": prov["options"]}
    calc = CalculationSpec(method=MethodDescriptor("dft", "PBE", rung="GGA"), calc_type="SP", code="_fakedft",
                           settings=settings)
    path, = fake_codes["_fakedft"].write_input(calc, tmp_path, structure=None, parent=None, job_name="job")
    written = json.loads(path.read_text())
    assert written["options"]["scf.max_cycles"]["origin"] == "user" and written["scf.max_cycles"] == 50
