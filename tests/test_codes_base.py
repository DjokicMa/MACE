"""Tests for the code registry and the code protocol layer (CODES contract §2-§7, §14, §15).

``mace/codes/__init__.py`` (registry, §6) and ``mace/codes/base.py`` (types, protocols,
``validate_capabilities``, ``CHECKS``, ``evaluate``, ``offer``). Every fake here is an in-test
backend registered through a fixture that unregisters it on teardown (G5).
"""
import dataclasses
import importlib.util
import inspect
import re
import string
import subprocess
import sys
import textwrap
import uuid
from pathlib import Path

import pytest

from helpers import REPO_ROOT, minimal_env
import mace.codes as codes
from mace.codes import base
from mace.core import refusal, selection
from mace.core.calc_types import get_kind
from mace.core.dynamics import MDIntent, md_gaps
from mace.core.methods import MethodDescriptor
from mace.core.options import NO_MANUAL_DEFAULT, DefaultRule, ManualDefault, OptionSpec
from mace.core.run import dotted_version_key
from mace.core.structure import Structure
from mace.codes.base import (CHECKS, CapabilityError, CodeBackend, CodeCapabilities, FacetError, FeatureSupport,
                             LicenseRecord, ModelChoice, ModelSupport, OfferContext, PartialSelection, Refusal,
                             VersionTable, evaluate, offer)


def _run(code):
    return subprocess.run([sys.executable, "-c", textwrap.dedent(code)], cwd=str(REPO_ROOT),
                          env=minimal_env(PYTHONPATH=str(REPO_ROOT)), capture_output=True, text=True,
                          timeout=120)


@pytest.fixture
def registered():
    """Register entries for one test and unregister them afterwards (G5)."""
    added = []

    def add(*entries):
        for e in entries:
            codes.register(e)
            added.append(e.name)

    yield add
    for name in added:
        codes._unregister(name)


@pytest.fixture
def lazy_module(tmp_path, monkeypatch):
    """A fresh importable module (name, path) under ``tmp_path``, not imported yet."""
    def make(body):
        name = "p2c_target_" + uuid.uuid4().hex[:12]
        (tmp_path / (name + ".py")).write_text(textwrap.dedent(body))
        monkeypatch.syspath_prepend(str(tmp_path))
        monkeypatch.delitem(sys.modules, name, raising=False)
        return name
    return make


# --- §6 registry ----------------------------------------------------------------------------------

def test_import_mace_codes_loads_no_base_core_or_backend():
    proc = _run("""
        import sys
        import mace.codes
        bad = [m for m in sys.modules if m == "mace.codes.base" or m.startswith("mace.core")
               or m.startswith("mace.codes.crystal") or m.startswith("mace.methods")]
        print("BAD", bad)
    """)
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert "BAD []" in proc.stdout, proc.stdout


def test_builtin_crystal_entry():
    e = codes.entry("crystal")
    assert e.target == "mace.codes.crystal.backend:CrystalBackend"
    assert (e.label, e.hidden, e.dev, e.submittable) == ("CRYSTAL", False, False, True)
    assert codes.names()[0] == "crystal"


def test_code_categories_and_product_names():
    """UX-5 §1.1 (round 52 Q1 (a), Q2 (a)): the category table in order, each built-in entry's product
    name, category and scope, and every ``label`` (prompts, reasons) unchanged."""
    assert codes.CATEGORIES == (("gto", "Gaussian-type orbitals (DFT/HF)"), ("pw", "Plane waves (DFT)"),
                                ("ff", "Classical force fields (MD)"), ("mlip", "Machine-learned potentials"),
                                ("semi", "Semiempirical (xTB)"))
    want = {"crystal": ("CRYSTAL", "CRYSTAL23", "gto", (), False),     # FIX-W20 b41 (provisional)
            "qe": ("QE", "Quantum ESPRESSO", "pw", (), False),         # every dimensionality pw.x supports
            "lammps": ("LAMMPS", "LAMMPS", "ff", (), False),
            "mlip": ("MLIP", "MACE MLIP engine", "mlip", ("periodic", "molecular"), True),
            "xtb": ("xTB", "xTB", "semi", ("periodic", "molecular"), True),
            "ase": ("ASE", "", "", (), True)}
    for name, (label, product, category, scope, hidden) in want.items():
        e = codes.entry(name)
        assert (e.label, e.product_name, e.category, e.scope, e.hidden) == (label, product, category, scope, hidden)
        assert e.display_name == (product or label)
    assert codes.category_label("pw") == "Plane waves (DFT)" and codes.category_label("") == ""
    with pytest.raises(KeyError):
        codes.category_label("dft")
    plain = codes.CodeEntry("a", "a:b", "A")
    assert (plain.product_name, plain.category, plain.scope, plain.display_name) == ("", "", (), "A")
    # the listed codes come in CATEGORIES order (Settings › Calculation defaults and the Code select group
    # them by the order setup/codes lists them in)
    order = [k for k, _ in codes.CATEGORIES]
    listed = [order.index(codes.entry(n).category) for n in codes.names(include_dev=False) if codes.entry(n).category]
    assert listed == sorted(listed) and codes.names(include_dev=False)[0] == codes.code_or_default(None)


@pytest.mark.parametrize("kwargs", [dict(category="dft"), dict(category="GTO"), dict(scope=["periodic"]),
                                    dict(scope=("bulk",)), dict(scope=("periodic", "periodic")),
                                    dict(product_name=1), dict(product_name=" CRYSTAL23")])
def test_code_entry_category_checks(kwargs):
    with pytest.raises(ValueError):
        codes.CodeEntry("a", "a:b", "A", **kwargs)


def test_code_or_default():
    assert codes.code_or_default(None) == codes.code_or_default("") == "crystal"
    assert codes.code_or_default("qe") == "qe"


def test_register_twice_raises(registered):
    registered(codes.CodeEntry("p2c_dup", "nowhere.mod:X", "DUP"))
    with pytest.raises(ValueError, match="already registered"):
        codes.register(codes.CodeEntry("p2c_dup", "other.mod:Y", "DUP2"))
    with pytest.raises(ValueError):
        codes.register(codes.CodeEntry("crystal", "x.y:Z", "CRYSTAL"))


@pytest.mark.parametrize("kwargs", [dict(name="", target="a:b", label="A"), dict(name="a", target="ab", label="A"),
                                    dict(name="a", target="a:", label="A"), dict(name="a", target="a:b", label=""),
                                    dict(name="a", target="a:b", label="A", hidden=1)])
def test_code_entry_checks(kwargs):
    with pytest.raises(ValueError):
        codes.CodeEntry(**kwargs)


def test_unknown_code_text_leaves_out_hidden_and_dev(registered):
    registered(codes.CodeEntry("p2c_shown", "nowhere.mod:X", "SHOWN"),
               codes.CodeEntry("p2c_hidden", "nowhere.mod:X", "HIDDEN", hidden=True),
               codes.CodeEntry("p2c_dev", "nowhere.mod:X", "DEV", dev=True, submittable=False))
    with pytest.raises(codes.UnknownCode) as info:
        codes.get("x")
    assert str(info.value) == "unknown code 'x' (known: %s)" % ", ".join(
        n for n in codes.names() if n not in ("p2c_hidden", "p2c_dev"))
    assert str(info.value).startswith("unknown code 'x' (known: crystal, ")
    assert "p2c_shown" in str(info.value) and "p2c_hidden" not in str(info.value)
    assert isinstance(info.value, KeyError)
    with pytest.raises(codes.UnknownCode):
        codes.entry("x")


def test_names_filters_hidden_and_dev(registered):
    registered(codes.CodeEntry("p2c_shown", "nowhere.mod:X", "SHOWN"),
               codes.CodeEntry("p2c_hidden", "nowhere.mod:X", "HIDDEN", hidden=True),
               codes.CodeEntry("p2c_dev", "nowhere.mod:X", "DEV", dev=True, submittable=False))
    assert "p2c_hidden" not in codes.names()
    assert "p2c_hidden" in codes.names(include_hidden=True)
    assert "p2c_dev" in codes.names() and "p2c_dev" in codes.names(include_dev=True)
    assert "p2c_dev" not in codes.names(include_dev=False)
    order = codes.names(include_hidden=True)
    assert order.index("p2c_shown") < order.index("p2c_hidden") < order.index("p2c_dev")
    assert codes.entry("p2c_hidden").hidden


def test_get_target_import_error_is_unavailable(registered, lazy_module):
    mod = lazy_module("raise ImportError('needs the optional package zzz')\n")
    registered(codes.CodeEntry("p2c_broken", mod + ":Backend", "BROKEN"),
               codes.CodeEntry("p2c_missing", "p2c_no_such_module_xyz.backend:Backend", "MISSING"))
    with pytest.raises(codes.CodeUnavailable) as info:
        codes.get("p2c_broken")
    assert isinstance(info.value.__cause__, ImportError)
    assert info.value.reason == str(info.value)
    assert "BROKEN" in info.value.reason and "zzz" in info.value.reason
    with pytest.raises(codes.CodeUnavailable) as info:
        codes.get("p2c_missing")
    assert isinstance(info.value.__cause__, ModuleNotFoundError)


def test_get_constructor_error_is_unavailable(registered, lazy_module):
    mod = lazy_module("""
        class Backend:
            def __init__(self):
                raise RuntimeError("no license server.\\nsecond line [bold]")
    """)
    registered(codes.CodeEntry("p2c_ctor", mod + ":Backend", "CTOR"))
    with pytest.raises(codes.CodeUnavailable) as info:
        codes.get("p2c_ctor")
    assert isinstance(info.value.__cause__, RuntimeError)
    reason = info.value.reason
    assert "\n" not in reason and not reason.endswith(".") and len(reason) <= 200 and "[bold]" not in reason


def test_reason_of_a_very_long_label_stays_within_the_limit():
    e = codes.CodeEntry("p2c_long", "x:y", "L" * 250)
    reason = codes._reason(e, "is not available in this installation", RuntimeError("boom"))
    assert len(reason) <= 200 and reason.endswith("(boom)")


def test_for_input_none_when_nothing_claims(tmp_path):
    p = tmp_path / "input.txt"
    p.write_bytes(b"\xff\xfe nothing")
    assert codes.for_input(p) is None
    assert codes.for_input(tmp_path / "missing") is None


def test_for_output_falls_back_to_crystal(tmp_path, monkeypatch):
    p = tmp_path / "run.out"
    p.write_text("whatever\n")
    asked = []
    sentinel = object()

    def fake_get(name="crystal"):
        asked.append(name)
        if name == "crystal":
            return sentinel
        raise codes.CodeUnavailable("not here")

    monkeypatch.setattr(codes, "get", fake_get)
    assert codes.for_output(p) is sentinel
    assert asked[-1] == "crystal" and asked.count("crystal") == 1


# --- in-test backends ---------------------------------------------------------------------------------

_LMP_DATE = re.compile(r"^(\d{1,2})([A-Z][a-z]{2})(\d{4})(?:_update(\d+))?$")
_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
_ACADEMIC = LicenseRecord("fake-off23", "ASL", commercial=False, ack_required=True)
_MIT = LicenseRecord("fake-mp0", "MIT", commercial=True)
_UNKNOWN = LicenseRecord("fake-nogrant", "no grant found")


class _Policy:
    """A fake ModelPolicy: ``missing`` elements are refused, ``model_choices`` gated by M2."""

    def __init__(self, kind, model_choices=(), missing=()):
        self.kind = kind
        self.model_choices = tuple(model_choices)
        self.missing = tuple(missing)
        self.calls = []

    def describe(self, calc):
        return {"kind": self.kind}

    def refusals(self, structure, calc):
        self.calls.append(calc)
        return [Refusal("FAKE has no parameters for %s" % el, axis="method", value=calc.method.name,
                        category="model", fix="add %s parameters" % el) for el in self.missing]

    def licenses(self):
        return [mc.license for mc in self.model_choices]

    def choices(self, sel, ctx):
        return [base.license_choice(mc, ctx, how="mace fake ack") for mc in self.model_choices]


class _Fake:
    """Every ``CodeBackend`` member; the facets come from subclasses."""

    def __init__(self, name, label, caps, model):
        self.name, self.label, self.capabilities, self.model = name, label, caps, model

    def claims_output(self, path, head):
        return head.startswith(b"FAKE OUTPUT")

    def claims_input(self, path, text):
        return text.startswith("&FAKE")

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
        m = _LMP_DATE.match(version)
        if m:                                   # LAMMPS form: (year, month, day, update)
            return (int(m.group(3)), _MONTHS.index(m.group(2)) + 1, int(m.group(1)), int(m.group(4) or 0))
        return dotted_version_key(version)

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
        return []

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

    # decision 58: every spec the code resolves, advanced ones included
    _SPECS = (OptionSpec(key="ecutwfc", type="float", default=DefaultRule("basis.cutoff"), scope="code"),
              OptionSpec(key="mixing_beta", type="float", default=DefaultRule("scf.mixing"), scope="code",
                         advanced=True),
              OptionSpec(key="verbosity", type="choice", choices=("low", "high"), scope="code"))
    _MANUAL = {"basis.cutoff": ManualDefault(value=40.0, units="Ry", native_key="ecutwfc", citation="FAKE manual"),
               "scf.mixing": ManualDefault(value=NO_MANUAL_DEFAULT, units=None, native_key="mixing_beta",
                                           citation="MACE choice")}

    def option_specs(self, sel):
        return () if self.capabilities.schema == "legacy" else self._SPECS

    def override_keys(self, kind):
        return tuple(s.key for s in self._SPECS if isinstance(s.default, DefaultRule))

    def manual_default(self, setting, calc_kind):
        if setting not in self._MANUAL:
            raise KeyError(setting)
        return self._MANUAL[setting]

    def accepts_handoff(self, calc, parent, parent_code):
        return []


class _ElecFake(_Fake):
    def kmesh_of(self, inp):
        return None

    def fermi(self, run):
        return None

    def intent_from_input(self, inp):
        return None

    def stage_restart(self, calc, parent, work_dir, job_name):
        return None


class _DynMethods:
    def md_intent_from_input(self, inp):
        return MDIntent()

    def trajectory_of(self, run):
        return None

    def frame(self, run, i):
        return None

    def thermo_series(self, run):
        return None


class _ClassicalFake(_DynMethods, _Fake):
    def assign_types(self, structure, forcefield):
        return []

    def parameter_files(self, calc):
        return []


def _elec_caps(**over):
    d = dict(
        domain=frozenset({"electronic"}), facets=frozenset({"electronic"}), drive="batch", model_kind="planewave+pp",
        periodicities={3: ("supported", ""), 2: ("supported", ""),
                       0: ("experimental", "0D in FAKE is experimental until its validation"),
                       1: ("unsupported", "FAKE has no 1D Coulomb truncation (`assume_isolated`)")},
        calc_kinds={"SP": ("supported", ""), "OPT": ("supported", ""),
                    "FREQ": ("experimental", "FREQ in FAKE is experimental"),
                    "BAND": ("unsupported", "BAND in FAKE arrives in MACE 1.2.0")},
        calc_kind_limits={("OPT", 0): "FAKE cannot optimize a 0D structure"},
        calc_kind_sources={"structure": {"SP": ("supported", ""), "OPT": ("supported", ""),
                                         "FREQ": ("unsupported", "fake2in makes OPT, SP decks, not FREQ")}},
        method_classes={"dft": ("supported", ""), "hf": ("unsupported", "FAKE has no Hartree-Fock")},
        models={"dft": ModelSupport(("PBE", "HSE06", "HSESOL3C", "SCAN"), "native",
                                    refused={"B3LYP": "B3LYP in FAKE arrives in MACE 1.2.0"}),
                "hf": ModelSupport((), "native", refused={"HF": "FAKE has no Hartree-Fock"})},
        functionals={"PBE": (True, ""), "HSE06": (True, ""), "HSESOL3C": (True, ""), "SCAN": (True, ""),
                     "M06": (False, "M06 needs a FAKE build with libxc")},
        dispersion=frozenset({"D3", "D3BJ"}), corrections=frozenset({"gCP"}),
        dispersion_limits={("D3", "SCAN"): "D3 in FAKE is only for D3-capable functionals"},
        spin_modes=frozenset({"closed", "collinear", "2c"}),
        spin_mode_limits={("2c", "OPT"): "two-component SOC in FAKE runs SP only"},
        charged_cells=(False, "FAKE runs neutral cells only"),
        legacy_reasons=frozenset())
    d.update(over)
    return CodeCapabilities(**d)


def _classical_caps(**over):
    d = dict(
        domain=frozenset({"classical"}), facets=frozenset({"dynamics", "forcefield"}), drive="batch",
        model_kind="forcefield",
        periodicities={n: ("supported", "") for n in (3, 2, 1, 0)},
        calc_kinds={"SP": ("supported", ""), "OPT": ("supported", ""), "MD": ("supported", "")},
        method_classes={"forcefield": ("supported", ""), "mlip": ("supported", "")},
        models={"forcefield": ModelSupport(("UFF", "UFF4MOF"), "native", refused={"DREIDING": "DREIDING in FAKEMD arrives in MACE 1.2.0"}),
                "mlip": ModelSupport(("MP0", "OFF23", "NOGRANT"), "plugin")},
        ensembles={"nvt": ("supported", ""), "nve": ("experimental", "NVE in FAKEMD is experimental"),
                   "npt": ("unsupported", "NPT in FAKEMD arrives in MACE 1.2.0")},
        thermostats={"langevin": ("supported", "")}, cell_dofs=frozenset({"iso"}),
        charged_cells=(True, ""))
    d.update(over)
    return CodeCapabilities(**d)


def _ml_choices():
    return (ModelChoice("MP0", "MP-0", _MIT, default=True), ModelChoice("OFF23", "OFF-23", _ACADEMIC),
            ModelChoice("NOGRANT", "No grant", _UNKNOWN))


@pytest.fixture
def make_code(monkeypatch, registered):
    """Register an in-test backend instance under a fresh name; returns the name."""
    module = sys.modules[__name__]

    def make(kind="elec", label="FAKE", hidden=False, policy=None, cls=None, **caps_over):
        name = "fake_" + uuid.uuid4().hex[:8]
        caps = (_elec_caps if kind == "elec" else _classical_caps)(**caps_over)
        policy = policy or _Policy(caps.model_kind, _ml_choices() if kind != "elec" else ())
        cls = cls or (_ElecFake if kind == "elec" else _ClassicalFake)
        attr = "_INSTANCE_" + name
        monkeypatch.setattr(module, attr, cls(name, label, caps, policy), raising=False)
        registered(codes.CodeEntry(name, "%s:%s" % (__name__, attr), label, hidden=hidden))
        return name
    return make


@pytest.fixture
def seams(monkeypatch):
    """Monkeypatched ``mace.methods`` seams: a name -> class map and a name -> descriptor map."""
    classes, descriptors = {}, {}
    monkeypatch.setattr(base, "_global_method_class", lambda name: classes.get(name))
    monkeypatch.setattr(base, "_descriptor_of", lambda name: descriptors.get(name))
    return classes, descriptors


def _mol():
    return Structure(numbers=(6, 1), positions=((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)), lattice=(None, None, None))


def _ids(result):
    return [c.id for c, _ in result[0]]


# --- §6 registry with real backends -------------------------------------------------------------------

def test_get_imports_target_lazily_and_caches(registered, lazy_module):
    mod = lazy_module("""
        COUNT = []
        def make():
            import test_codes_base as t
            COUNT.append(1)
            return t._ElecFake("p2c_lazy", "LAZY", t._elec_caps(), t._Policy("planewave+pp"))
    """.replace("test_codes_base", __name__))
    registered(codes.CodeEntry("p2c_lazy", mod + ":make", "LAZY"))
    assert mod not in sys.modules
    assert "p2c_lazy" in codes.names()
    assert mod not in sys.modules
    b1 = codes.get("p2c_lazy")
    assert mod in sys.modules and isinstance(b1, CodeBackend)
    assert codes.get("p2c_lazy") is b1 and sys.modules[mod].COUNT == [1]


def test_get_broken_record_is_unavailable_with_capability_error(make_code):
    name = make_code(calc_kinds={"SP": ("maybe", "")})
    with pytest.raises(codes.CodeUnavailable) as info:
        codes.get(name)
    assert isinstance(info.value.__cause__, CapabilityError)
    assert str(info.value.__cause__).startswith("C1: ")
    assert base.lint_reason(info.value.reason) == []


def test_get_c7_in_process_must_be_hidden(make_code):
    shown = make_code(drive="in_process")
    with pytest.raises(codes.CodeUnavailable) as info:
        codes.get(shown)
    assert str(info.value.__cause__).startswith("C7: ")
    hidden = make_code(drive="in_process", hidden=True)
    assert codes.get(hidden).name == hidden


def test_for_output_and_for_input_claiming_code_wins(make_code, tmp_path):
    name = make_code()
    out = tmp_path / "x.out"
    out.write_bytes(b"FAKE OUTPUT v1\n")
    assert codes.for_output(out).name == name
    inp = tmp_path / "x.in"
    inp.write_text("&FAKE\n")
    assert codes.for_input(inp).name == name
    inp.write_text("nothing\n")
    assert codes.for_input(inp) is None


# --- re-exports and §2 reasons --------------------------------------------------------------------------

def test_reexports_are_the_core_objects():
    for name in refusal.__all__:
        assert getattr(base, name) is getattr(refusal, name), name
        assert name in base.__all__
    for name in ("AXES", "SOURCES", "PartialSelection", "OfferContext", "selection_of"):
        assert getattr(base, name) is getattr(selection, name), name
    assert set(base.__all__) <= set(dir(base))


@pytest.mark.parametrize("text,problem", [
    ("FAKE does not run BAND", None),
    ("two lines\nhere", "newline"), ("ends with a period.", "period"), ("x" * 201, "longer"),
    ("a [bold]markup[/bold] string", "markup"), ("LAMMPS has no [nvt] ensemble", "markup"),
    ("", "empty"), ("First sentence. Second one", "sentence"),
    ("HSE06 needs libxc, e.g. QE 7.2 has it", None), ("D3 is only for B3LYP vs. PBE", None),
    ("It needs 7.3, i.e. a newer build", None), ("Costs approx. Two hours", None), ("Compare cf. Table 2", None),
    ("Use e.g. QE. Then stop", "sentence")])
def test_lint_reason(text, problem):
    problems = base.lint_reason(text)
    if problem is None:
        assert problems == []
    else:
        assert any(problem in p for p in problems), problems


def test_lint_reason_legacy_passes_only_through_the_allowlist():
    legacy = "cif2d12 makes OPT, SP, FREQ decks, not BAND." + " x" * 120
    assert base.lint_reason(legacy)
    assert base.lint_reason(legacy, legacy=frozenset({legacy})) == []


def test_every_template_formatted_passes_r1():
    samples = {"what": "FREQ", "code": "QE", "release": "1.2.0", "listing": "SP, OPT", "value": "langevin",
               "min": "7.3", "installed": "7.2", "feature": "libxc", "floor": "7.2", "how": "mace ack fake",
               "child": "QE", "rung": "meta-GGA", "target": "PBE0", "new_rung": "hybrid", "source": "SCAN0",
               "reference": "7.4.1", "status": "untested",
               "limit": "QE has no D3 parameters for HSEsol", "family": "D3"}     # QE's N3 (qe/capabilities.py:81)
    texts = dict(refusal.TEMPLATES)
    texts.update(NOTE_REFERENCE_ASSUMED=base.NOTE_REFERENCE_ASSUMED, NOTE_UNVALIDATED=base.NOTE_UNVALIDATED)
    for name, template in texts.items():
        fields = [f for _, f, _, _ in string.Formatter().parse(template) if f]
        assert base.lint_reason(template.format(**{f: samples[f] for f in fields})) == [], name


def _target_missing(target):
    module = target.partition(":")[0]
    try:
        return importlib.util.find_spec(module) is None
    except ModuleNotFoundError:
        return True


def test_every_registered_code_reason_passes_r1():
    checked = 0
    for name in codes.names(include_hidden=True):
        try:
            backend = codes.get(name)
        except codes.CodeUnavailable as exc:
            if isinstance(exc.__cause__, CapabilityError):
                pytest.fail("%s: %s" % (name, exc.__cause__))
            if _target_missing(codes.entry(name).target):
                continue                         # crystal before P2-D1 (W6)
            raise
        caps = backend.capabilities
        for where, text in base.reason_strings(caps):
            assert base.lint_reason(text, legacy=caps.legacy_reasons) == [], (name, where)
        checked += 1
    print("checked %d registered code(s)" % checked)
    assert checked >= 1


def test_fake_tables_pass_r1_and_reason_strings_cover_them():
    caps = _elec_caps()
    found = dict(base.reason_strings(caps))
    assert "FAKE has no 1D Coulomb truncation (`assume_isolated`)" in found.values()
    assert "M06 needs a FAKE build with libxc" in found.values()
    assert "B3LYP in FAKE arrives in MACE 1.2.0" in found.values()
    for text in found.values():
        assert base.lint_reason(text) == []


def test_bounded_listing_keeps_r1():
    names = ["FUNCTIONAL%02d" % i for i in range(90)]
    text = base.bounded_listing(refusal.NOT_RUN, names, code="CRYSTAL", what="FOO")
    assert len(text) <= 200 and re.search(r", and \d+ more\)$", text)
    shown = text.split("(it runs: ")[1].split(", and ")[0].split(", ")
    assert shown == names[:len(shown)]
    assert text.endswith("and %d more)" % (90 - len(shown)))
    assert base.lint_reason(text) == []
    short = base.bounded_listing(refusal.NOT_RUN, ["SP", "OPT"], code="QE", what="BAND")
    assert short == "QE does not run BAND (it runs: SP, OPT)"
    assert base.bounded_listing(refusal.NOT_RUN, [], code="QE", what="BAND").endswith("(it runs: none)")


# --- §3 capabilities ------------------------------------------------------------------------------------

def _validate(caps, cls=None):
    name = "fake_v"
    backend = (cls or (_ElecFake if "electronic" in caps.domain else _ClassicalFake))(
        name, "FAKE", caps, _Policy(caps.model_kind))
    base.validate_capabilities(caps, backend)


def test_validate_accepts_the_fakes():
    _validate(_elec_caps())
    _validate(_classical_caps())
    base.validate_capabilities(_elec_caps())


@pytest.mark.parametrize("rule,caps", [
    ("C1", lambda: _elec_caps(periodicities={3: ("supported", ""), 1: ("unsupported", "")})),
    ("C1", lambda: _elec_caps(method_classes={"dft": ("supported", ""), "quantum": ("supported", "")})),
    ("C1", lambda: _elec_caps(periodicities={4: ("supported", "")})),
    ("C1", lambda: _elec_caps(dispersion={"D3"})),
    ("C2", lambda: _elec_caps(method_classes={"dft": ("supported", "")})),
    ("C2", lambda: _elec_caps(method_classes={"dft": ("unsupported", "FAKE runs no DFT"), "hf": ("supported", "")})),
    ("C3", lambda: _elec_caps(functionals={"PBE": (True, ""), "B97": (True, "")})),
    ("C3", lambda: _classical_caps(spin_modes=frozenset({"closed"}))),
    ("C4", lambda: _elec_caps(ensembles={"nvt": ("supported", "")})),
    ("C4", lambda: _classical_caps(ensembles={"nvt": ("unsupported", "FAKEMD has no NVT")})),
    ("C5", lambda: _elec_caps(facets=frozenset({"electronic", "quantum"}))),
    ("C5", lambda: _elec_caps(facets=frozenset({"electronic", "dynamics"}))),
    ("C6", lambda: _elec_caps(model_kind="gaussian-basis")),
    ("R-1", lambda: _elec_caps(calc_kinds={"SP": ("unsupported", "no SP here.")})),
])
def test_validate_refuses_each_rule(rule, caps):
    c = caps()
    backend = _ElecFake("fake_v", "FAKE", c, _Policy("planewave+pp")) if "electronic" in c.domain else \
        _ClassicalFake("fake_v", "FAKE", c, _Policy("forcefield"))
    with pytest.raises(CapabilityError) as info:
        base.validate_capabilities(c, backend)
    assert str(info.value).startswith(rule + ": "), str(info.value)


def test_legacy_reason_passes_validation():
    long = "x " * 140
    with pytest.raises(CapabilityError):
        base.validate_capabilities(_elec_caps(calc_kinds={"SP": ("unsupported", long)}))
    base.validate_capabilities(_elec_caps(calc_kinds={"SP": ("unsupported", long)}, legacy_reasons=frozenset({long})))


# --- charged_cells per periodicity (PQ-CHG, README W18 §6.1 Q1 (b)) ------------------------------------------------
_CHARGED_2D = "FAKE does not run charged 2D cells (it runs: charged 3D cells)"
_CHARGED_MAP = {3: (True, ""), 2: (False, _CHARGED_2D)}


@pytest.mark.parametrize("cc", [{4: (True, "")}, {3: (True,)}, {3: ("yes", "")}, {"3": (True, "")},
                                {True: (True, "")}, [(True, "")], {}])   # {}: REV-W18 finding 37, non-empty
def test_charged_cells_mapping_needs_periodicity_keys_and_pairs(cc):
    with pytest.raises(CapabilityError) as info:
        _validate(_elec_caps(charged_cells=cc))
    assert str(info.value).startswith("C1: ") and "charged_cells" in str(info.value), str(info.value)


def test_charged_cells_mapping_reasons_and_the_pair_form_unchanged():
    _validate(_elec_caps(charged_cells=_CHARGED_MAP))
    found = base.reason_strings(_elec_caps(charged_cells=_CHARGED_MAP))
    assert ("charged_cells[2]", _CHARGED_2D) in found and not [w for w, _ in found if w == "charged_cells[3]"]
    assert base.lint_reason(_CHARGED_2D) == []
    # a (bool, reason) record: collected as before, under "charged_cells"
    assert ("charged_cells", "FAKE runs neutral cells only") in base.reason_strings(_elec_caps())
    assert [w for w, _ in base.reason_strings(_elec_caps(charged_cells=(True, ""))) if "charged" in w] == []


def test_charge_check_reads_the_dimensionality_with_a_mapping(make_code):
    import qe_cells
    name = make_code(charged_cells=_CHARGED_MAP)

    def charge_refusals(dim, charge, structure=None):
        refs, _, _ = evaluate(PartialSelection(code=name, calc_type="SP", dimensionality=dim),
                              OfferContext(charge=charge, structure=structure), stop_at_first=False)
        return [r.reason for c, r in refs if c.id == "charge"]

    assert charge_refusals(3, 1) == [] and charge_refusals(2, 0) == []
    assert charge_refusals(2, 1) == [_CHARGED_2D]
    # a periodicity the mapping leaves out is refused (as an absent table value), with the generic text
    assert charge_refusals(1, -1) == ["FAKE does not run charged cells (it runs: neutral cells)"]
    assert charge_refusals(None, 1) == []                                     # unknown: the code's own checks
    assert charge_refusals(None, 1, qe_cells.hbn_monolayer()) == [_CHARGED_2D]  # the context structure's
    assert dict(CHECKS_BY_ID)["charge"].axes == frozenset({"code"})            # the axes stay ("code",)


CHECKS_BY_ID = [(c.id, c) for c in CHECKS]


def test_records_with_mappings_are_frozen_and_unhashable():
    ms = ModelSupport(("UFF",), "native", refused={"X": "no X"})
    caps = _elec_caps()
    for rec in (ms, caps, VersionTable("1.0", features={"method:PBE": FeatureSupport()})):
        with pytest.raises(TypeError):
            hash(rec)
    with pytest.raises(dataclasses.FrozenInstanceError):
        caps.drive = "python"
    with pytest.raises(TypeError):
        caps.periodicities[5] = ("supported", "")
    with pytest.raises(TypeError):
        ms.refused["Y"] = "no Y"
    hash(FeatureSupport(min_version="7.2"))
    assert caps.versions is None and _classical_caps().calc_kind_sources == {}


# --- §4 protocols and facets --------------------------------------------------------------------------

def test_fake_implements_the_protocols():
    elec = _ElecFake("f", "F", _elec_caps(), _Policy("planewave+pp"))
    assert isinstance(elec, CodeBackend) and isinstance(elec, base.ElectronicFacet)
    assert isinstance(elec.model, base.ModelPolicy)
    assert base.has_facet(elec, "electronic") and not base.has_facet(elec, "dynamics")
    assert base.require_facet(elec, "electronic") is elec
    with pytest.raises(FacetError):
        base.require_facet(elec, "dynamics")
    with pytest.raises(FacetError):
        base.has_facet(elec, "quantum")
    assert not isinstance(object(), CodeBackend)
    assert set(base.FACETS) == set(base.FACET_NAMES)


def test_has_facet_needs_both_conditions():
    implements_not_listed = _ClassicalFake("f", "F", _classical_caps(facets=frozenset({"forcefield"}), ensembles={},
                                                                     thermostats={}, cell_dofs=frozenset(),
                                                                     calc_kinds={"SP": ("supported", "")}),
                                           _Policy("forcefield"))
    assert isinstance(implements_not_listed, base.DynamicsFacet)
    assert not base.has_facet(implements_not_listed, "dynamics")
    lists_not_implemented = _ElecFake("f", "F", _elec_caps(facets=frozenset({"electronic", "dynamics"})),
                                      _Policy("planewave+pp"))
    assert not isinstance(lists_not_implemented, base.DynamicsFacet)
    assert not base.has_facet(lists_not_implemented, "dynamics")
    with pytest.raises(FacetError):
        base.require_facet(lists_not_implemented, "dynamics")


def test_decision_58_room():
    fake = _ElecFake("f", "F", _elec_caps(), _Policy("planewave+pp"))
    specs = fake.option_specs(PartialSelection(code="f", calc_type="SP"))
    assert any(s.advanced for s in specs)
    rule_keys = {s.key for s in specs if isinstance(s.default, DefaultRule)}
    assert rule_keys and rule_keys <= set(fake.override_keys("SP"))
    with pytest.raises(KeyError):
        fake.manual_default("no.such_setting", "SP")
    assert fake.manual_default("scf.mixing", "SP").value is NO_MANUAL_DEFAULT
    legacy = _ElecFake("f", "F", _elec_caps(schema="legacy"), _Policy("planewave+pp"))
    assert legacy.option_specs(PartialSelection(code="f", calc_type="SP")) == ()
    # no check reads a setting value and OfferContext carries none
    assert not [c.id for c in CHECKS if "setting" in c.id]
    assert not [f.name for f in dataclasses.fields(OfferContext) if "setting" in f.name]
    for c in CHECKS:
        assert len(inspect.signature(c.fn).parameters) == 3


# --- §5 licenses (M2) -------------------------------------------------------------------------------

def test_model_choice_default_must_be_commercial():
    ModelChoice("MP0", "MP-0", _MIT, default=True)
    for lic in (_ACADEMIC, _UNKNOWN):
        with pytest.raises(ValueError, match="^M2: "):
            ModelChoice("X", "X", lic, default=True)


def test_license_choice():
    acad, unknown = ModelChoice("OFF23", "OFF-23", _ACADEMIC), ModelChoice("NG", "No grant", _UNKNOWN)
    ch = base.license_choice(acad, OfferContext(), how="mace fake ack")
    assert not ch.offered
    assert ch.reason == refusal.NEEDS_ACK.format(what="OFF-23", how="mace fake ack")
    assert base.license_choice(acad, OfferContext(acknowledged=frozenset({"fake-off23"})), how="x").offered
    assert base.license_choice(ModelChoice("MP0", "MP-0", _MIT), OfferContext(), how="x").offered
    assert not base.license_choice(unknown, OfferContext(), how="x").offered
    assert base.license_choice(unknown, OfferContext(acknowledged=frozenset({"fake-nogrant"})), how="x").offered
    user = ModelChoice("MINE", "My model", dataclasses.replace(_UNKNOWN, source="user"))
    assert base.license_choice(user, OfferContext(), how="x").offered
    academic_user = ModelChoice("MINE", "My model", dataclasses.replace(_ACADEMIC, source="user"))
    assert not base.license_choice(academic_user, OfferContext(), how="x").offered


def test_offer_license_gate(make_code):
    name = make_code("classical")
    r = offer(name, "SP", None, _intent("OFF23", "mlip"))
    assert isinstance(r, Refusal) and r.category == "license" and r.axis == "method"
    assert r.reason == refusal.NEEDS_ACK.format(what="OFF-23", how="mace fake ack")
    ok = offer(name, "SP", None, _intent("OFF23", "mlip"), ctx=OfferContext(acknowledged=frozenset({"fake-off23"})))
    assert isinstance(ok, base.Offer) and ok.method == "OFF23"
    assert isinstance(offer(name, "SP", None, _intent("MP0", "mlip")), base.Offer)


def _intent(name, cls="dft", **kw):
    from mace.core.intent import Intent
    dkw = {k: kw.pop(k) for k in ("dispersion", "corrections") if k in kw}
    desc = MethodDescriptor(method_class=cls, name=name, rung="GGA" if cls == "dft" else None, **dkw)
    return Intent(method=desc, **kw)


# --- §7 CHECKS, evaluate, offer ---------------------------------------------------------------------

_CODES_7 = (  # CODES §7, in order
    ("code.registered", {"code"}), ("version.floor", {"code"}), ("calc_type.supported", {"code", "calc_type"}),
    ("source", {"code", "calc_type"}), ("dimensionality", {"code", "dimensionality"}),
    ("kind_x_dim", {"code", "calc_type", "dimensionality"}), ("method_class", {"code", "method"}),
    ("method_name", {"code", "method"}), ("method_x_kind", {"calc_type", "method"}),
    ("dispersion", {"code", "method"}), ("spin_mode", {"code"}), ("spin_mode_x_kind", {"code", "calc_type"}),
    ("ensemble", {"code", "calc_type", "ensemble"}), ("charge", {"code"}),
    ("version.calc_type", {"code", "calc_type"}), ("build.calc_type", {"code", "calc_type"}),
    ("version.method", {"code", "method"}), ("build.method", {"code", "method"}),
    ("version.dimensionality", {"code", "dimensionality"}), ("build.dimensionality", {"code", "dimensionality"}),
    ("version.ensemble", {"code", "calc_type", "ensemble"}), ("build.ensemble", {"code", "calc_type", "ensemble"}),
    ("version.spin_mode", {"code"}), ("model_coverage", {"code", "method"}), ("license", {"code", "method"}),
)


def test_checks_ids_and_axes_pinned():
    assert [c.id for c in CHECKS] == [i for i, _ in _CODES_7]
    assert [set(c.axes) for c in CHECKS] == [a for _, a in _CODES_7]
    assert all(isinstance(c.axes, frozenset) and c.axes <= set(base.AXES) for c in CHECKS)


def _vt(fid, **fs):
    return VersionTable("7.4.1", floor="7.0", features={fid: FeatureSupport(**fs)}, pending=False)


def _vt_lmp(fid, **fs):
    return VersionTable("2Aug2023", floor="2Aug2023", features={fid: FeatureSupport(**fs)}, pending=False)


_LIBXC = frozenset({"libxc"})
_SP_PBE = dict(calc_type="SP", method="PBE")
_MD = dict(calc_type="MD", method="UFF")
# id, code kind ("elec", "classical", None = no code), make_code kwargs, bad (sel, ctx), good (sel, ctx), axis, category;
# a ctx is a function of the registered name
_CASES = [
    ("code.registered", "elec", {}, (dict(code="p2c_nope", calc_type="SP"), None), (dict(calc_type="SP"), None),
     "code", "unsupported"),
    ("version.floor", "elec", dict(versions=VersionTable("7.4.1", floor="7.2", pending=False)),
     (dict(calc_type="SP"), lambda n: dict(versions={n: "7.1"})), (dict(calc_type="SP"), lambda n: dict(versions={n: "7.3"})),
     "code", "version"),
    ("calc_type.supported", "elec", {}, (dict(calc_type="BAND"), None), (dict(calc_type="SP"), None),
     "calc_type", "unsupported"),
    ("source", "elec", {}, (dict(calc_type="FREQ"), lambda n: dict(source="structure")),
     (dict(calc_type="SP"), lambda n: dict(source="structure")), "source", "input"),
    ("dimensionality", "elec", {}, (dict(dimensionality=1), None), (dict(dimensionality=3), None),
     "dimensionality", "unsupported"),
    ("kind_x_dim", "elec", {}, (dict(calc_type="OPT", dimensionality=0), None),
     (dict(calc_type="OPT", dimensionality=3), None), "dimensionality", "unsupported"),
    ("method_class", "elec", {}, (dict(method="UFF"), None), (dict(method="PBE"), None), "method", "unsupported"),
    ("method_name", "elec", {}, (dict(method="NOPE"), None), (dict(method="PBE"), None), "method", "unsupported"),
    ("method_x_kind", None, {}, (dict(calc_type="MD", method="PBE"), None), (dict(calc_type="MD", method="UFF"), None),
     "method", "unsupported"),
    ("dispersion", "elec", {}, (dict(method="PBE"), lambda n: dict(dispersion="D4")),
     (dict(method="PBE"), lambda n: dict(dispersion="D3")), "method", "unsupported"),
    ("spin_mode", "elec", dict(spin_modes=frozenset({"closed", "collinear"}), spin_mode_limits={}),
     (dict(calc_type="SP"), lambda n: dict(spin_mode="2c")), (dict(calc_type="SP"), lambda n: dict(spin_mode="collinear")),
     "code", "unsupported"),
    ("spin_mode_x_kind", "elec", {}, (dict(calc_type="OPT"), lambda n: dict(spin_mode="2c")),
     (dict(calc_type="SP"), lambda n: dict(spin_mode="2c")), "calc_type", "unsupported"),
    ("ensemble", "classical", {}, (dict(_MD, ensemble="npt"), None), (dict(_MD, ensemble="nvt"), None),
     "ensemble", "unsupported"),
    ("charge", "elec", {}, (dict(calc_type="SP"), lambda n: dict(charge=1)), (dict(calc_type="SP"), None),
     "code", "unsupported"),
    ("version.calc_type", "elec", dict(versions=_vt("calc_type:FREQ", min_version="7.3")),
     (dict(calc_type="FREQ"), lambda n: dict(versions={n: "7.2"})), (dict(calc_type="SP"), lambda n: dict(versions={n: "7.2"})),
     "calc_type", "version"),
    ("build.calc_type", "elec", dict(versions=_vt("calc_type:FREQ", requires=_LIBXC)),
     (dict(calc_type="FREQ"), lambda n: dict(site_features={n: frozenset()})),
     (dict(calc_type="SP"), lambda n: dict(site_features={n: frozenset()})), "calc_type", "build"),
    ("version.method", "elec", dict(versions=_vt("method:SCAN", min_version="7.3")),
     (dict(method="SCAN"), lambda n: dict(versions={n: "7.2"})), (dict(method="PBE"), lambda n: dict(versions={n: "7.2"})),
     "method", "version"),
    ("build.method", "elec", dict(versions=_vt("method:SCAN", requires=_LIBXC)),
     (dict(method="SCAN"), lambda n: dict(site_features={n: frozenset({"cuda"})})),
     (dict(method="PBE"), lambda n: dict(site_features={n: frozenset({"cuda"})})), "method", "build"),
    ("version.dimensionality", "elec", dict(versions=_vt("dimensionality:2", min_version="7.3")),
     (dict(dimensionality=2), lambda n: dict(versions={n: "7.2"})),
     (dict(dimensionality=3), lambda n: dict(versions={n: "7.2"})), "dimensionality", "version"),
    ("build.dimensionality", "elec", dict(versions=_vt("dimensionality:2", requires=_LIBXC)),
     (dict(dimensionality=2), lambda n: dict(site_features={n: frozenset()})),
     (dict(dimensionality=3), lambda n: dict(site_features={n: frozenset()})), "dimensionality", "build"),
    ("version.ensemble", "classical", dict(versions=_vt_lmp("ensemble:nve", min_version="7Feb2024")),
     (dict(_MD, ensemble="nve"), lambda n: dict(versions={n: "2Aug2023_update2"})),
     (dict(_MD, ensemble="nvt"), lambda n: dict(versions={n: "2Aug2023_update2"})), "ensemble", "version"),
    ("build.ensemble", "classical", dict(versions=_vt_lmp("ensemble:nve", requires=frozenset({"pkg:KOKKOS"}))),
     (dict(_MD, ensemble="nve"), lambda n: dict(site_features={n: frozenset()})),
     (dict(_MD, ensemble="nvt"), lambda n: dict(site_features={n: frozenset()})), "ensemble", "build"),
    ("version.spin_mode", "elec", dict(versions=_vt("spin_mode:2c", min_version="7.3")),
     (dict(calc_type="SP"), lambda n: dict(versions={n: "7.2"}, spin_mode="2c")),
     (dict(calc_type="SP"), lambda n: dict(versions={n: "7.2"}, spin_mode="collinear")), "code", "version"),
    ("model_coverage", "classical", dict(policy=_Policy("forcefield", missing=("Zn",))),
     (dict(calc_type="SP", method="UFF"), lambda n: dict(structure=_mol())), (dict(calc_type="SP", method="UFF"), None),
     "method", "model"),
    ("license", "classical", {}, (dict(calc_type="SP", method="OFF23"), None), (dict(calc_type="SP", method="MP0"), None),
     "method", "license"),
]


@pytest.fixture
def known_classes(seams):
    classes, _ = seams
    classes.update({"UFF": "forcefield", "PBE": "dft"})
    return seams


def _case(make_code, kind, over, spec):
    name = make_code(kind, **over) if kind else None
    sel_kw, ctx_fn = spec
    sel_kw = dict(sel_kw)
    if kind and "code" not in sel_kw:
        sel_kw["code"] = name
    return PartialSelection(**sel_kw), OfferContext(**(ctx_fn(name) if ctx_fn else {}))


@pytest.mark.parametrize("check_id,kind,over,bad,good,axis,category", _CASES, ids=[c[0] for c in _CASES])
def test_each_check_refuses_its_own_case(make_code, known_classes, check_id, kind, over, bad, good, axis, category):
    sel, ctx = _case(make_code, kind, over, bad)
    refusals, _, _ = evaluate(sel, ctx)
    assert [c.id for c, _ in refusals] == [check_id]
    r = refusals[0][1]
    assert (r.axis, r.category, r.code) == (axis, category, sel.code or "")
    assert r.value == (ctx.source if axis == "source" else getattr(sel, axis))
    assert base.lint_reason(r.reason) == []
    sel, ctx = _case(make_code, kind, over, good)
    assert check_id not in _ids(evaluate(sel, ctx, stop_at_first=False))


def test_cases_cover_every_check():
    assert [c[0] for c in _CASES] == [c.id for c in CHECKS]


def test_table_texts_and_not_run(make_code, known_classes):
    name = make_code()
    r = evaluate(PartialSelection(code=name, calc_type="BAND"))[0][0][1]
    assert r.reason == "BAND in FAKE arrives in MACE 1.2.0"
    r = evaluate(PartialSelection(code=name, calc_type="ELASTIC"))[0][0][1]
    assert r.reason == "FAKE does not run ELASTIC (it runs: SP, OPT, FREQ)"
    r = evaluate(PartialSelection(code=name, dimensionality=1))[0][0][1]
    assert r.reason == "FAKE has no 1D Coulomb truncation (`assume_isolated`)"
    r = evaluate(PartialSelection(code=name, method="B3LYP"))[0][0][1]
    assert r.reason == "B3LYP in FAKE arrives in MACE 1.2.0"
    r = evaluate(PartialSelection(code=name, method="M06"))[0][0][1]
    assert r.reason == "M06 needs a FAKE build with libxc"
    r = evaluate(PartialSelection(code=name, method="UFF"))[0][0][1]
    assert r.reason == "FAKE does not run forcefield methods (it runs: dft)"
    r = evaluate(PartialSelection(code=name, method="NOPE"))[0][0][1]
    assert r.reason == "FAKE does not run NOPE (it runs: PBE, HSE06, HSESOL3C, SCAN)"
    r = evaluate(PartialSelection(code=name, method="HF"))[0][0][1]
    assert r.reason == "FAKE has no Hartree-Fock"


def test_precedence_and_stop_at_first(make_code):
    name = make_code()
    sel = PartialSelection(code=name, calc_type="BAND", dimensionality=1)
    assert _ids(evaluate(sel)) == ["calc_type.supported"]
    assert _ids(evaluate(sel, stop_at_first=False)) == ["calc_type.supported", "dimensionality"]
    r = offer(name, "BAND", Structure(numbers=(1,), positions=((0.0, 0.0, 0.0),),
                                      lattice=((5.0, 0.0, 0.0), None, None)), None)
    assert r.reason == "BAND in FAKE arrives in MACE 1.2.0"


def test_unknown_code_hidden_and_unavailable(make_code, registered):
    hidden = make_code(hidden=True)
    r = offer(hidden, "SP", None, None)
    assert isinstance(r, Refusal) and r.reason.startswith("unknown code %r (known: crystal" % hidden)
    assert isinstance(offer(hidden, "SP", None, None, ctx=OfferContext(include_hidden=True)), base.Offer)
    registered(codes.CodeEntry("p2c_gone", "p2c_no_such_module_xyz:B", "GONE"))
    r = offer("p2c_gone", "SP", None, None)
    assert r.category == "unsupported" and r.reason.startswith("GONE is not available")
    broken = make_code(calc_kinds={"SP": ("unsupported", "")})
    r = offer(broken, "SP", None, None)
    assert (r.category, r.axis, r.value) == ("input", "code", broken)
    assert base.lint_reason(r.reason) == []


def test_experimental_status_and_notes_in_check_order(make_code, seams):
    name = make_code()
    o = offer(name, "FREQ", _mol(), _intent("PBE"))
    assert isinstance(o, base.Offer)
    assert o.status == "experimental"
    assert o.notes == ("FREQ in FAKE is experimental", "0D in FAKE is experimental until its validation")
    assert (o.dimensionality, o.version, o.ensemble) == (0, None, None)
    assert offer(name, "SP", None, _intent("PBE")).status == "supported"


def test_offer_defaults_a_missing_code_to_crystal(make_code, monkeypatch):
    seen = []
    monkeypatch.setattr(base, "evaluate", lambda sel, c=None: (seen.append(sel.code) or [], (), "supported"))
    monkeypatch.setattr(base._registry, "get", lambda name: None)
    for given in (None, ""):
        o = offer(given, "MD", None, None)
        assert o.code == "crystal"
    assert seen == ["crystal", "crystal"]


def test_user_values_in_refusals_are_one_line_without_markup(make_code):
    name = make_code()
    for method in ("[bold]x[/bold]", "two\nlines", "[nvt]\r\nx"):
        r = offer(name, "SP", None, _intent(method))
        assert isinstance(r, Refusal) and base.lint_reason(r.reason) == [], (method, r.reason)
        assert "[" not in r.reason and "\n" not in r.reason
    assert base._what("method", "[b]x[/b]\ny") == "(b)x(/b) y"
    assert base._not_run("FAKE", "[b]\nx", ["a]\nb"]) == "FAKE does not run (b) x (it runs: a) b)"


def test_a_lone_long_value_is_clipped_to_the_reason_limit():
    for values in (["v" * 300], ["v" * 300, "w"], ["a", "v" * 300]):
        text = base.bounded_listing(refusal.NOT_RUN, values, code="QE", what="BAND")
        assert len(text) <= 200 and base.lint_reason(text) == [], text


def test_seams_catch_import_errors_only(monkeypatch):
    from mace.methods import dft
    assert base._descriptor_of("PBE") is not None
    assert base._global_method_class("not-a-method-xyz") is None
    def broken():
        raise ValueError("FUNCTIONAL_CATEGORIES and COMPOSITES_3C disagree")
    monkeypatch.setattr(dft, "_table", broken)
    with pytest.raises(ValueError):
        base._descriptor_of("PBE")
    with pytest.raises(ValueError):
        base._global_method_class("PBE")


def test_offer_without_structure_or_intent_skips_unseen_axes(make_code):
    name = make_code(spin_modes=frozenset({"closed"}), spin_mode_limits={("collinear", "OPT"): "FAKE has no collinear OPT"},
                     versions=_vt("spin_mode:collinear", min_version="7.3"))
    ctx = OfferContext(versions={name: "7.2"})
    o = offer(name, "OPT", None, None, ctx=ctx)
    assert isinstance(o, base.Offer)
    assert (o.method, o.dimensionality, o.ensemble, o.version) == (None, None, None, "7.2")
    sel = PartialSelection(code=name, calc_type="OPT")
    all_ids = _ids(evaluate(sel, OfferContext(versions={name: "7.2"}, spin_mode="collinear"), stop_at_first=False))
    assert all_ids == ["spin_mode", "spin_mode_x_kind", "version.spin_mode"]
    r = offer(name, "OPT", None, _intent("PBE"), ctx=ctx)       # Intent's default spin mode is collinear
    assert r.reason == "FAKE does not run the collinear spin mode (it runs: closed)"


def test_case_insensitive_method_in_table_spelling(make_code):
    name = make_code()
    o = offer(name, "SP", None, _intent("hse06"))
    assert o.method == "HSE06"
    assert offer(name, "SP", None, _intent("b3lyp")).reason == "B3LYP in FAKE arrives in MACE 1.2.0"


def test_spin_mode_skipped_for_classical_code(make_code):
    name = make_code("classical")
    o = offer(name, "SP", None, _intent("uff", "forcefield"))
    assert isinstance(o, base.Offer) and o.method == "UFF"


def test_method_x_kind(make_code, known_classes):
    assert get_kind("MD").valid_method_classes and "dft" not in get_kind("MD").valid_method_classes
    name = make_code()
    ids = _ids(evaluate(PartialSelection(code=name, calc_type="MD", method="PBE"), stop_at_first=False))
    assert "method_x_kind" in ids
    r = dict((c.id, r) for c, r in evaluate(PartialSelection(code=name, calc_type="MD", method="PBE"),
                                            stop_at_first=False)[0])["method_x_kind"]
    assert r.reason.startswith("FAKE does not run MD with dft methods (it runs: ")
    r = evaluate(PartialSelection(calc_type="MD", method="PBE"))[0][0][1]
    assert r.reason.startswith("MACE does not run MD with dft methods (it runs: ") and r.code == ""
    for kind in ("SP", "OPT", "FREQ", "BAND"):          # empty valid_method_classes: every class
        assert not get_kind(kind).valid_method_classes
        for m in ("PBE", "UFF"):
            assert "method_x_kind" not in _ids(evaluate(PartialSelection(calc_type=kind, method=m), stop_at_first=False))


def test_extra_method_class_must_match_the_table(make_code, known_classes):
    name = make_code()
    sel = PartialSelection(code=name, calc_type="SP", method="PBE", extra={"method_class": "mlip"})
    r = evaluate(sel)[0][0][1]
    assert (evaluate(sel)[0][0][0].id, r.reason) == ("method_class", "FAKE does not run PBE as a mlip method (it runs: dft)")
    assert not evaluate(PartialSelection(code=name, calc_type="SP", method="PBE", extra={"method_class": "dft"}))[0]
    # code-less: the surface's class decides method_x_kind
    sel = PartialSelection(calc_type="MD", method="SOMETHING", extra={"method_class": "forcefield"})
    assert not evaluate(sel)[0]


def test_dispersion_limits_and_3c_composites(make_code, seams):
    _, descriptors = seams
    hse3c = MethodDescriptor(method_class="dft", name="HSESOL3C", rung="hybrid", composite="3c", dispersion="D3",
                             corrections=("gCP",), basis="def2-mSVP")
    descriptors["HSESOL3C"] = hse3c
    limit = "D3 in FAKE is only for D3-capable functionals"
    limits = {("D3", "SCAN"): limit, ("D3", "HSESOL3C"): limit}
    name = make_code(dispersion_limits=limits)
    from mace.core.intent import Intent
    o = offer(name, "SP", None, Intent(method=hse3c))
    assert isinstance(o, base.Offer) and o.method == "HSESOL3C"
    assert offer(name, "SP", None, _intent("SCAN", dispersion="D3")).reason == limit
    # the composite's D3 without its gCP is not the composite: the limit applies
    r = offer(name, "SP", None, Intent(method=dataclasses.replace(hse3c, corrections=())))
    assert r.reason == limit
    no_gcp = make_code(dispersion_limits=limits, corrections=frozenset())
    r = offer(no_gcp, "SP", None, Intent(method=hse3c))
    assert (r.reason, r.axis) == ("FAKE does not run the gCP correction (it runs: none)", "method")


def test_model_coverage_needs_a_structure_and_uses_the_seam(make_code, seams):
    _, descriptors = seams
    policy = _Policy("forcefield", missing=("Zn", "Cu"))
    name = make_code("classical", policy=policy)
    assert isinstance(offer(name, "SP", None, _intent("UFF", "forcefield")), base.Offer)
    assert policy.calls == []
    r = offer(name, "SP", _mol(), _intent("UFF", "forcefield"))
    assert (r.reason, r.category, r.fix) == ("FAKE has no parameters for Zn", "model", "add Zn parameters")
    assert policy.calls[-1].method == MethodDescriptor(method_class="forcefield", name="UFF", source=name)
    descriptors["UFF"] = MethodDescriptor(method_class="forcefield", name="UFF", source="seam")
    offer(name, "SP", _mol(), _intent("UFF", "forcefield"))
    assert policy.calls[-1].method.source == "seam"
    md = offer(name, "MD", _mol(), _intent("UFF", "forcefield", md=MDIntent(ensemble="nvt")))
    assert md.reason == "FAKE has no parameters for Zn" and policy.calls[-1].md.ensemble == "nvt"


def test_model_coverage_runs_for_a_dft_name_with_a_descriptor(make_code, seams):
    _, descriptors = seams
    descriptors["PBE"] = MethodDescriptor(method_class="dft", name="PBE", rung="GGA")
    name = make_code(policy=_Policy("planewave+pp", missing=("Zn",)))
    r = offer(name, "SP", _mol(), _intent("PBE"))
    assert isinstance(r, Refusal) and (r.reason, r.category) == ("FAKE has no parameters for Zn", "model")


def test_model_coverage_skips_unknown_dft_names(make_code, seams):
    policy = _Policy("planewave+pp", missing=("Zn",))
    name = make_code(policy=policy)
    assert isinstance(offer(name, "SP", _mol(), _intent("PBE")), base.Offer)   # no rung for a table dft name
    assert policy.calls == []


def test_one_string_per_case_ensemble(make_code):
    name = make_code("classical")
    md = MDIntent(ensemble="npt", pressure_gpa=0.0)
    r = offer(name, "MD", None, _intent("UFF", "forcefield", md=md))
    assert r.reason == "NPT in FAKEMD arrives in MACE 1.2.0" and r.axis == "ensemble"
    caps = codes.get(name).capabilities
    gaps = md_gaps(md, code=name, label="FAKEMD", thermostats=caps.thermostats, barostats=caps.barostats,
                   cell_dofs=caps.cell_dofs)
    assert not [g for g in gaps if "npt" in g.reason.lower() or "ensemble" in g.reason.lower()]
    o = offer(name, "MD", None, _intent("UFF", "forcefield", md=MDIntent(ensemble="nve")))
    assert o.status == "experimental" and o.notes == ("NVE in FAKEMD is experimental",) and o.ensemble == "nve"


# --- §15 versions (synthetic tables) -----------------------------------------------------------------

def test_version_key_orders_lammps_dates():
    fake = _ClassicalFake("f", "F", _classical_caps(), _Policy("forcefield"))
    order = ["28Mar2023", "15Jun2023", "2Aug2023", "2Aug2023_update2", "7Feb2024"]
    keys = [fake.version_key(v) for v in order]
    assert keys == sorted(keys) and len(set(keys)) == len(keys)


def test_below_floor_lammps(make_code):
    name = make_code("classical", versions=VersionTable("2Aug2023", floor="2Aug2023", pending=False))
    r = offer(name, "SP", None, None, ctx=OfferContext(versions={name: "15Jun2023"}))
    assert r.reason == refusal.BELOW_FLOOR.format(code="FAKE", floor="2Aug2023", installed="15Jun2023")
    assert (r.axis, r.category) == ("code", "version")
    assert isinstance(offer(name, "SP", None, None, ctx=OfferContext(versions={name: "2Aug2023_update2"})), base.Offer)


def test_needs_version_on_the_feature_axis_only(make_code):
    name = make_code(versions=_vt("method:SCAN", min_version="7.3"))
    sel = PartialSelection(code=name, calc_type="SP", method="scan", dimensionality=3)
    ctx = OfferContext(versions={name: "7.2"})
    found = evaluate(sel, ctx, stop_at_first=False)[0]
    assert [c.id for c, _ in found] == ["version.method"]
    assert found[0][1].reason == "SCAN needs FAKE 7.3; this site runs FAKE 7.2"


def test_needs_build_and_no_site_record(make_code):
    name = make_code(versions=_vt("method:SCAN", requires=_LIBXC))
    sel = PartialSelection(code=name, calc_type="SP", method="SCAN")
    r = evaluate(sel, OfferContext(site_features={name: frozenset({"cuda"})}))[0][0][1]
    assert r.reason == "SCAN needs a FAKE build with libxc" and r.category == "build"
    assert not evaluate(sel, OfferContext(site_features={name: _LIBXC}))[0]
    assert not evaluate(sel, OfferContext())[0]                       # no site record: reference assumed


def test_version_notes(make_code):
    name = make_code(versions=_vt("method:SCAN", status="untested"))
    o = offer(name, "SP", None, _intent("SCAN"), ctx=OfferContext(versions={name: "7.2"}))
    assert o.status == "supported" and o.version == "7.2"
    assert o.notes == (base.NOTE_UNVALIDATED.format(what="SCAN", code="FAKE", installed="7.2", status="untested",
                                                    reference="7.4.1"),)
    assert offer(name, "SP", None, _intent("SCAN"), ctx=OfferContext(versions={name: "7.4.1"})).notes == ()
    o = offer(name, "SP", None, _intent("SCAN"))
    assert o.notes == (base.NOTE_REFERENCE_ASSUMED.format(code="FAKE", reference="7.4.1"),) and o.version is None
    for text in (o.notes[0], base.NOTE_UNVALIDATED.format(what="SCAN", code="FAKE", installed="7.2",
                                                          status="checked", reference="7.4.1")):
        assert base.lint_reason(text) == []


def test_pending_table_gives_no_feature_verdict_or_note(make_code):
    t = VersionTable("7.4.1", features={"method:SCAN": FeatureSupport(min_version="9.0", status="untested",
                                                                       requires=_LIBXC)})
    assert t.pending
    name = make_code(versions=t)
    for ctx in (OfferContext(), OfferContext(versions={name: "7.2"}, site_features={name: frozenset()})):
        o = offer(name, "SP", None, _intent("SCAN"), ctx=ctx)
        assert isinstance(o, base.Offer) and o.notes == ()


def test_no_version_data_skips_every_version_check(make_code):
    name = make_code()
    assert codes.get(name).capabilities.versions is None
    o = offer(name, "SP", None, _intent("PBE"), ctx=OfferContext(versions={name: "1.0"}))
    assert isinstance(o, base.Offer) and o.notes == ()


# --- at INT only: the real mace.methods seams ---------------------------------------------------------

def test_real_methods_seams():
    pytest.importorskip("mace.methods")
    assert base._global_method_class("HSE06") == "dft"
    assert base._descriptor_of("UFF").method_class == "forcefield"
