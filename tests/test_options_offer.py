"""``options()`` and ``offer()`` never disagree (CODES §7 O1-O5, with the O1/O2-over-candidates note).

The property test runs on ``evaluate`` (X2-4): the verdict on a complete selection ``S`` is
``evaluate(S, ctx, stop_at_first=True)``. Domain D is the complete selections whose every axis value is
a candidate of ``_axis_choices(S.without(a), a, ctx)``; on D, O1 ("``Offer``" iff every ``Choice`` for
``S[a]`` is offered) and O2 (a refusal from check ``c`` grays ``S[a]`` with its reason for every ``a`` in
``c.axes``) hold; outside D the verdict is a refusal (O1'). Selections come from stdlib
``random.Random`` over fixed seeds (O5), plus every complete selection of the real codes, plus the
``selection_of`` round trip through ``offer()``. The fakes are in-test backends registered for this
module only (G5); the CRYSTAL pins (O4) compare against strings computed from today's functions.
"""
import dataclasses
import random
import re
import sys

import pytest

import mace.codes as codes
from mace.codes import base
from mace.codes.base import (AXES, Choice, CodeCapabilities, FeatureSupport, LicenseRecord, ModelChoice, ModelSupport,
                             Offer, OfferContext, PartialSelection, Refusal, VersionTable, evaluate, offer, options)
from mace.core.calc_types import ROLES, get_kind, kinds
from mace.core.dynamics import ENSEMBLES, PRESSURE_ENSEMBLES, MDIntent
from mace.core.intent import Intent
from mace.core.methods import MethodDescriptor
from mace.core.refusal import NOT_RUN, NOT_YET
from mace.core.run import dotted_version_key
from mace.core.structure import Structure

REAL_CODES = codes.names(include_hidden=True)      # before this module registers its fakes
SEEDS = (11701, 11702, 11703, 11704)
PER_SEED = 500                                     # 2,000 random complete selections per run (O5)
_NOT_RUN = re.compile("^" + re.escape(NOT_RUN).replace(r"\{code\}", "(.+?)").replace(r"\{what\}", "(.+)")
                      .replace(r"\{listing\}", "(.*)") + "$")


# --- in-test backends (patterns of tests/test_codes_base.py) ---------------------------------------

_ACADEMIC = LicenseRecord("fake-off23", "ASL", commercial=False, ack_required=True)
_MIT = LicenseRecord("fake-mp0", "MIT", commercial=True)
_UNKNOWN = LicenseRecord("fake-nogrant", "no grant found")


class _Policy:
    """A fake ModelPolicy: ``model_choices`` gated by M2 through ``license_choice``."""

    def __init__(self, kind, model_choices=()):
        self.kind = kind
        self.model_choices = tuple(model_choices)

    def describe(self, calc):
        return {"kind": self.kind}

    def refusals(self, structure, calc):
        return []

    def licenses(self):
        return [mc.license for mc in self.model_choices]

    def choices(self, sel, ctx):
        return [base.license_choice(mc, ctx, how="mace fake ack") for mc in self.model_choices]


class _Fake:
    """Every ``CodeBackend`` member; the facets come from subclasses."""

    def __init__(self, name, label, caps, model):
        self.name, self.label, self.capabilities, self.model = name, label, caps, model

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
        return inp

    def detect_version(self, text):
        return None

    def version_key(self, version):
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
        return None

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
        return ()

    def override_keys(self, kind):
        return ()

    def manual_default(self, setting, calc_kind):
        raise KeyError(setting)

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


class _ClassicalFake(_Fake):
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


def _elec_caps(**over):
    """Experimental kind and dimension, a ``NOT_YET`` functional, a non-pending version table (one
    feature with ``min_version``, one with ``requires``), a dispersion limit and a spin-mode limit."""
    d = dict(
        domain=frozenset({"electronic"}), facets=frozenset({"electronic"}), drive="batch", model_kind="planewave+pp",
        periodicities={3: ("supported", ""), 2: ("supported", ""),
                       0: ("experimental", "0D in FAKE is experimental until its validation"),
                       1: ("unsupported", "FAKE has no 1D Coulomb truncation")},
        calc_kinds={"SP": ("supported", ""), "OPT": ("supported", ""),
                    "FREQ": ("experimental", "FREQ in FAKE is experimental"),
                    "BAND": ("unsupported", NOT_YET.format(what="BAND", code="FAKE", release="1.2.0"))},
        calc_kind_limits={("OPT", 0): "FAKE cannot optimize a 0D structure"},
        calc_kind_sources={"structure": {"SP": ("supported", ""), "OPT": ("supported", ""),
                                         "FREQ": ("unsupported", "fake2in makes OPT, SP decks, not FREQ")}},
        method_classes={"dft": ("supported", ""), "hf": ("unsupported", "FAKE has no Hartree-Fock")},
        models={"dft": ModelSupport(("PBE", "HSE06", "HSESOL3C", "SCAN"), "native",
                                    refused={"B3LYP": NOT_YET.format(what="B3LYP", code="FAKE", release="1.2.0")}),
                "hf": ModelSupport((), "native", refused={"RHF": "FAKE has no Hartree-Fock"})},
        functionals={"PBE": (True, ""), "HSE06": (True, ""), "HSESOL3C": (True, ""), "SCAN": (True, ""),
                     "M06": (False, NOT_YET.format(what="M06", code="FAKE", release="1.2.0"))},
        dispersion=frozenset({"D3", "D3BJ"}), corrections=frozenset({"gCP"}),
        dispersion_limits={("D3", "SCAN"): "D3 in FAKE is only for D3-capable functionals"},
        spin_modes=frozenset({"closed", "collinear", "2c"}),
        spin_mode_limits={("2c", "OPT"): "two-component SOC in FAKE runs SP only"},
        charged_cells=(False, "FAKE runs neutral cells only"),
        versions=VersionTable(reference="7.4", floor="6.0", pending=False, features={
            "calc_type:FREQ": FeatureSupport(min_version="7.2", status="checked"),
            "method:SCAN": FeatureSupport(requires=frozenset({"libxc"}))}))
    d.update(over)
    return CodeCapabilities(**d)


def _classical_caps(**over):
    """Dynamics with ensembles (one ``NOT_YET``, one experimental) and a kind x dimension limit."""
    d = dict(
        domain=frozenset({"classical"}), facets=frozenset({"dynamics", "forcefield"}), drive="batch",
        model_kind="forcefield",
        periodicities={n: ("supported", "") for n in (3, 2, 1, 0)},
        calc_kinds={"SP": ("supported", ""), "OPT": ("supported", ""), "MD": ("supported", "")},
        calc_kind_limits={("MD", 0): "FAKEMD runs no MD on a 0D structure"},
        method_classes={"forcefield": ("supported", ""), "mlip": ("supported", "")},
        models={"forcefield": ModelSupport(("UFF", "UFF4MOF"), "native",
                                           refused={"DREIDING": NOT_YET.format(what="DREIDING", code="FAKEMD",
                                                                               release="1.2.0")}),
                "mlip": ModelSupport(("MP0", "OFF23", "NOGRANT"), "plugin")},
        ensembles={"nvt": ("supported", ""), "nve": ("experimental", "NVE in FAKEMD is experimental"),
                   "npt": ("unsupported", NOT_YET.format(what="the npt ensemble", code="FAKEMD", release="1.2.0"))},
        thermostats={"langevin": ("supported", "")}, cell_dofs=frozenset({"iso"}),
        charged_cells=(True, ""))
    d.update(over)
    return CodeCapabilities(**d)


def _ml_choices():
    return (ModelChoice("MP0", "MP-0", _MIT, default=True), ModelChoice("OFF23", "OFF-23", _ACADEMIC),
            ModelChoice("NOGRANT", "No grant", _UNKNOWN))


_MODULE = sys.modules[__name__]


def _register(name, backend, label, **entry):
    setattr(_MODULE, "_INSTANCE_" + name, backend)
    codes.register(codes.CodeEntry(name, "%s:_INSTANCE_%s" % (__name__, name), label, **entry))


def _unregister(name):
    codes._unregister(name)
    if hasattr(_MODULE, "_INSTANCE_" + name):
        delattr(_MODULE, "_INSTANCE_" + name)


@pytest.fixture(scope="module")
def fakes():
    """An electronic fake, a classical fake and a hidden classical fake, for this module."""
    names = {"elec": "fake_oo_elec", "md": "fake_oo_md", "hidden": "fake_oo_hidden"}
    _register(names["elec"], _ElecFake(names["elec"], "FAKE", _elec_caps(), _Policy("planewave+pp")), "FAKE")
    _register(names["md"], _ClassicalFake(names["md"], "FAKEMD", _classical_caps(),
                                          _Policy("forcefield", _ml_choices())), "FAKEMD")
    _register(names["hidden"], _ClassicalFake(names["hidden"], "HIDDENMD", _classical_caps(),
                                              _Policy("forcefield", _ml_choices())), "HIDDENMD", hidden=True)
    yield names
    for name in names.values():
        _unregister(name)


@pytest.fixture
def registered():
    added = []

    def add(name, target, label, **kw):
        codes.register(codes.CodeEntry(name, target, label, **kw))
        added.append(name)

    yield add
    for name in added:
        codes._unregister(name)


# --- the property harness --------------------------------------------------------------------------

def _pool(fakes):
    """The contexts of the random part: source, spin mode and dispersion, all with hidden codes;
    plus the default context (hidden codes lie outside D) and one with versions and site features."""
    out = [OfferContext(source=s, spin_mode=m, dispersion=d, include_hidden=True)
           for s in (None, "structure") for m in (None, "2c") for d in (None, "D3BJ", "D3")]
    out.append(OfferContext())
    out.append(OfferContext(versions={fakes["elec"]: "7.0"}, site_features={fakes["elec"]: frozenset()},
                            include_hidden=True))
    out.append(OfferContext(versions={fakes["elec"]: "5.0"}, acknowledged=frozenset({"fake-off23"}),
                            include_hidden=True))
    return out


class _Harness:
    """O1, O2 and O1' on one complete selection, with ``_axis_choices`` memoized (most partials
    repeat); neither ``PartialSelection`` nor ``OfferContext`` hashes, so the key is built by hand."""

    def __init__(self, pool):
        self.pool = pool
        self.memo = {}
        self.stats = {"D": 0, "outside": 0, "offers": 0, "refusals": 0}

    def choices(self, partial, axis, ci):
        key = (tuple(getattr(partial, x) for x in AXES), tuple(sorted(partial.extra.items())), axis, ci)
        hit = self.memo.get(key)
        if hit is None:
            hit = self.memo[key] = base._axis_choices(partial, axis, self.pool[ci])
        return hit

    def check(self, S, ci):
        ctx = self.pool[ci]
        refusals, _, _ = evaluate(S, ctx, stop_at_first=True)
        chosen, in_d = {}, True
        for a in AXES:
            if getattr(S, a) is None or (a == "ensemble" and not get_kind(S.calc_type).time_evolution):
                continue        # D has no ensemble axis for a kind that does not evolve in time (X2-20)
            for ch in self.choices(S.without(a), a, ci):
                if ch.value == getattr(S, a):
                    chosen[a] = ch
                    break
            else:
                in_d = False
        if not in_d:
            assert refusals, "O1': %r under context %d is outside D but offered" % (S, ci)
            self.stats["outside"] += 1
            return False
        self.stats["D"] += 1
        offered = all(ch.offered for ch in chosen.values())
        assert offered == (not refusals), "O1: %r under context %d: verdict %r, choices %r" % (
            S, ci, refusals[:1], chosen)
        if refusals:
            self.stats["refusals"] += 1
            c, r = refusals[0]
            for a in c.axes:
                ch = chosen[a]
                assert not ch.offered and ch.reason == r.reason, "O2: %r check %s axis %s: %r vs %r" % (
                    S, c.id, a, ch, r.reason)
        else:
            self.stats["offers"] += 1
        return True


@pytest.fixture(scope="module")
def harness(fakes):
    return _Harness(_pool(fakes))


def _resolved(name, ctx):
    backend, refused = base._resolve(PartialSelection(code=name), ctx)
    return backend


def _registry_kinds(listed):
    return [k.name for r in ROLES for k in kinds(role=r) if k.name in listed]


def _universe(include_hidden=True):
    """Codes, the union of every code's method names (plus a junk name), every registry kind a code
    lists: complete selections drawn from these lie in D or outside it."""
    ctx = OfferContext(include_hidden=include_hidden)
    names = codes.names(include_hidden=True)
    methods, listed = [], set()
    for n in names:
        b = _resolved(n, ctx)
        if b is None:
            continue
        listed.update(b.capabilities.calc_kinds)
        methods.extend(m for m, _ in base._method_candidates(b.capabilities) if m not in methods)
    return names, methods + ["zz"], _registry_kinds(listed)


def _draw(rng, names, methods, kind_names):
    kind = rng.choice(kind_names)
    # an ensemble on a kind that does not evolve in time is complete too, and the verdict ignores it (X2-20)
    ens = rng.choice(ENSEMBLES) if get_kind(kind).time_evolution else rng.choice(ENSEMBLES + (None,))
    return PartialSelection(code=rng.choice(names), method=rng.choice(methods), calc_type=kind,
                            dimensionality=rng.randrange(4), ensemble=ens)


@pytest.mark.parametrize("seed", SEEDS, ids=lambda s: "seed%d" % s)
def test_o1_o2_random(harness, seed):
    names, methods, kind_names = _universe()
    rng = random.Random(seed)
    for _ in range(PER_SEED):
        S = _draw(rng, names, methods, kind_names)
        assert S.complete()
        harness.check(S, rng.randrange(len(harness.pool)))
    assert harness.stats["D"] and harness.stats["outside"] and harness.stats["offers"] and harness.stats["refusals"]


@pytest.mark.parametrize("code", ("crystal", "ase"))
def test_ensemble_on_a_kind_without_time_evolution_is_offered(harness, code):
    """SP with an ensemble: ``evaluate`` offers it (X2-20) and ``options`` lists it as the own value."""
    assert not get_kind("SP").time_evolution
    ctx = OfferContext(include_hidden=True)
    ci = next(i for i, c in enumerate(harness.pool) if c == ctx)
    caps = _resolved(code, ctx).capabilities
    for m, cls in base._method_candidates(caps):
        d = _descriptor(m, cls)
        S = PartialSelection(code=code, method=m, calc_type="SP", dimensionality=3, ensemble="nvt")
        if d is None or evaluate(S, ctx)[0]:
            continue
        got = offer(code, "SP", _structure(3), Intent(method=d, md=_md("nvt")), ctx=ctx)
        assert isinstance(got, Offer)
        own = [c for c in options(S, ctx=ctx)["ensemble"] if c.value == "nvt"]
        assert len(own) == 1 and own[0].offered
        assert harness.check(S, ci) is True
        break
    else:
        pytest.fail("no offered method for %s" % code)


def test_hidden_code_is_outside_d_under_the_default_context(harness, fakes):
    S = PartialSelection(code=fakes["hidden"], method="UFF", calc_type="SP", dimensionality=3)
    ci = next(i for i, c in enumerate(harness.pool) if c == OfferContext())
    assert harness.check(S, ci) is False
    refusals = evaluate(S, harness.pool[ci])[0]
    assert refusals[0][0].id == "code.registered"
    hidden_ci = next(i for i, c in enumerate(harness.pool) if c == OfferContext(include_hidden=True))
    assert harness.check(S, hidden_ci) is True


@pytest.mark.parametrize("code", REAL_CODES)
def test_o1_o2_every_complete_selection_of_a_real_code(harness, code):
    hidden = codes.entry(code).hidden
    ctx = OfferContext(include_hidden=hidden)
    pool_index = next(i for i, c in enumerate(harness.pool) if c == ctx)
    backend = _resolved(code, ctx)
    assert backend is not None, "%s is not available here" % code
    caps = backend.capabilities
    methods = [m for m, _ in base._method_candidates(caps)]
    n = 0
    for kind in _registry_kinds(caps.calc_kinds):
        ensembles = ENSEMBLES if get_kind(kind).time_evolution else (None,)
        for method in methods:
            for d in range(4):
                for e in ensembles:
                    S = PartialSelection(code=code, method=method, calc_type=kind, dimensionality=d, ensemble=e)
                    assert harness.check(S, pool_index), "%r lies outside D" % S
                    n += 1
    assert n >= 1
    if code == "crystal":
        assert n == 16 * 63 * 4


# --- O5: the selection_of round trip ----------------------------------------------------------------

def _structure(dim):
    pbc = (True,) * dim + (False,) * (3 - dim)
    return Structure.from_cell([6, 6], [[0.0, 0.0, 0.0], [0.7, 0.7, 0.7]],
                               [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]], pbc=pbc)


def _descriptor(name, cls):
    from mace.methods import descriptor
    d = descriptor(name)
    if d is not None:
        return d
    return MethodDescriptor(method_class=cls, name=name) if cls != "dft" else None


def _md(ens):
    if ens is None:
        return None
    return MDIntent(ensemble=ens, pressure_gpa=0.0) if ens in PRESSURE_ENSEMBLES else MDIntent(ensemble=ens)


def test_selection_of_round_trip_through_offer(fakes):
    """``offer()`` with a structure and an intent equals ``evaluate`` on what ``selection_of`` gives;
    the selection's axes are the drawn ones (``tests/test_core_types.py`` pins the axis mapping)."""
    rng = random.Random(11799)
    ctx = OfferContext(include_hidden=True)
    pairs = []
    for name in codes.names(include_hidden=True):
        b = _resolved(name, ctx)
        if b is None:
            continue
        for kind in _registry_kinds(b.capabilities.calc_kinds):
            for m, cls in base._method_candidates(b.capabilities):
                pairs.append((name, kind, m, cls))
    checked = offers = 0
    while checked < 200:
        name, kind, m, cls = rng.choice(pairs)
        d = _descriptor(m, cls)
        if d is None:
            continue
        ens = rng.choice(("nve", "nvt", "npt", "nph")) if get_kind(kind).time_evolution else None
        dim = rng.randrange(4)
        got = offer(name, kind, _structure(dim), Intent(method=d, md=_md(ens)), ctx=ctx)
        sel, c = base.selection_of(name, kind, _structure(dim), Intent(method=d, md=_md(ens)), ctx)
        assert (sel.code, sel.calc_type, sel.dimensionality, sel.ensemble) == (name, kind, dim, ens)
        assert sel.method == d.name and d.name.lower() == m.lower()
        refusals = evaluate(sel, c)[0]
        if refusals:
            assert isinstance(got, Refusal) and got.reason == refusals[0][1].reason
        else:
            assert isinstance(got, Offer)
            offers += 1
        checked += 1
    assert 0 < offers < checked


# --- O3 and the shape of options() -------------------------------------------------------------------

def test_options_never_raises(fakes, registered):
    registered("fake_oo_broken", "fake_oo_no_such_module.backend:Backend", "BROKEN")
    names, methods, kind_names = _universe()
    names = names + ["nope", "fake_oo_broken"]
    methods = methods + ["zz", "UFF", "PBE-D3"]
    kind_names = kind_names + ["OTP", "PHONOPY", "CHARGE"]
    pool = _pool(fakes) + [OfferContext(include_dev=False), OfferContext(include_dev=True, include_hidden=True)]
    rng = random.Random(11710)
    for _ in range(500):
        kw = {}
        for axis, values in (("code", names), ("method", methods), ("calc_type", kind_names),
                             ("dimensionality", range(4)), ("ensemble", ENSEMBLES)):
            if rng.random() < 0.5:
                kw[axis] = rng.choice(list(values))
        if rng.random() < 0.2:
            kw["extra"] = {"method_class": rng.choice(("dft", "forcefield", "mlip", "zz"))}
        P = PartialSelection(**kw)
        out = options(P, ctx=rng.choice(pool))
        assert tuple(out) == AXES
        for axis, chs in out.items():
            assert all(isinstance(ch, Choice) for ch in chs)
            if getattr(P, axis) is not None:
                assert any(ch.value == getattr(P, axis) for ch in chs)


def test_options_shape(fakes, registered):
    out = options(PartialSelection())
    assert tuple(out) == AXES
    assert out["ensemble"] == []
    assert [c.value for c in out["dimensionality"]] == [0, 1, 2, 3]
    assert [c.label for c in out["dimensionality"]] == ["0D", "1D", "2D", "3D"]
    code_values = [c.value for c in out["code"]]
    assert fakes["hidden"] not in code_values and fakes["elec"] in code_values and "crystal" in code_values
    assert fakes["hidden"] in [c.value for c in options(PartialSelection(), ctx=OfferContext(include_hidden=True))["code"]]
    assert [c.label for c in out["code"] if c.value == fakes["md"]] == ["FAKEMD"]
    # calc_type: the registry's order and titles; the ensemble only for a kind that evolves in time
    kinds_listed = [c.value for c in out["calc_type"]]
    assert kinds_listed == [k for k in _registry_kinds(set(kinds_listed))] and "MD" in kinds_listed
    assert [c.label for c in out["calc_type"] if c.value == "SP"] == [get_kind("SP").title]
    md = options(PartialSelection(code=fakes["md"], calc_type="MD"))
    assert [c.value for c in md["ensemble"]] == list(ENSEMBLES)
    by = {c.value: c for c in md["ensemble"]}
    assert by["nvt"].offered and by["nvt"].status == "supported" and by["nvt"].note == ""
    assert by["nve"].offered and by["nve"].status == "experimental" and by["nve"].note == "NVE in FAKEMD is experimental"
    assert not by["npt"].offered and by["npt"].reason == "the npt ensemble in FAKEMD arrives in MACE 1.2.0"
    assert options(PartialSelection(code=fakes["md"], calc_type="SP"))["ensemble"] == []
    # method: names, refused names, per class in method_classes order, labeled by the name alone (UX-1 §1.9)
    m = options(PartialSelection(code=fakes["md"]))["method"]
    assert [c.value for c in m] == ["UFF", "UFF4MOF", "DREIDING", "MP0", "OFF23", "NOGRANT"]
    assert m[0].label == "UFF" and m[3].label == "MP0"
    by = {c.value: c for c in m}
    assert not by["DREIDING"].offered and by["DREIDING"].reason.startswith("DREIDING in FAKEMD arrives")
    assert not by["OFF23"].offered and "fake ack" in by["OFF23"].reason and by["MP0"].offered
    em = options(PartialSelection(code=fakes["elec"]))["method"]
    assert [c.value for c in em] == ["PBE", "HSE06", "HSESOL3C", "SCAN", "B3LYP", "RHF", "M06"]
    assert [c.label for c in em][-2:] == ["RHF", "M06"]
    # experimental entries: offered, with the note
    e = options(PartialSelection(code=fakes["elec"], dimensionality=3))
    ct = {c.value: c for c in e["calc_type"]}
    assert ct["FREQ"].offered and ct["FREQ"].status == "experimental" and ct["FREQ"].note == "FREQ in FAKE is experimental"
    assert not ct["BAND"].offered and ct["BAND"].reason == "BAND in FAKE arrives in MACE 1.2.0"
    assert set(ct) == {"SP", "OPT", "FREQ", "BAND"}
    dims = {c.value: c for c in e["dimensionality"]}
    assert dims[0].status == "experimental" and not dims[1].offered and dims[3].status == "supported"
    # a set value that is not a candidate is listed last with its verdict
    typo = options(PartialSelection(code=fakes["elec"], method="zz", calc_type="OTP"))
    assert typo["method"][-1].value == "zz" and not typo["method"][-1].offered
    assert typo["calc_type"][-1].value == "OTP" and not typo["calc_type"][-1].offered
    assert "zz" not in [c.value for c in typo["method"][:-1]]
    # a code that is set but refused contributes no calc_type or method candidates (CRT-W7a F-2(a))
    for P in (PartialSelection(code=fakes["hidden"]), PartialSelection(code="nope")):
        o = options(P)
        assert o["calc_type"] == [] and o["method"] == []
        assert [c.value for c in o["code"]][-1] == P.code and not o["code"][-1].offered
    registered("fake_oo_broken2", "fake_oo_no_such_module.backend:Backend", "BROKEN")
    o = options(PartialSelection(code="fake_oo_broken2"))
    assert o["calc_type"] == [] and o["method"] == []
    assert not {c.value: c for c in o["code"]}["fake_oo_broken2"].offered
    # local graying: a refusal from a check that does not read the axis leaves the value offered
    loc = options(PartialSelection(code=fakes["elec"], calc_type="OPT", dimensionality=1))
    assert {c.value: c for c in loc["method"]}["PBE"].offered
    assert not {c.value: c for c in loc["dimensionality"]}[1].offered


def test_axis_choices_matches_options(fakes):
    P = PartialSelection(code=fakes["md"], calc_type="MD", dimensionality=2)
    out = options(P)
    for axis in AXES:
        assert base._axis_choices(P, axis, OfferContext()) == out[axis]


def test_offer_and_evaluate_bodies_keep_their_seams():
    import inspect
    src = inspect.getsource(base.offer)
    assert "evaluate(sel, c)" in src and "_trace" not in src


# --- O4: the CRYSTAL pins -------------------------------------------------------------------------

def _crystal():
    import mace.gui.setup as setup
    from mace.workflow import spec
    from mace.workflow.common.constants import CALC_TYPES
    return setup, spec, CALC_TYPES


def _soc_text(k):
    setup, spec, calc_types = _crystal()
    not_for = setup.soc_schema()["not_for"]
    if k in not_for:
        return not_for[k]
    if k in calc_types:
        return spec.soc_refusal(k)
    return base.bounded_listing(NOT_RUN, setup.SOC_CALCS, code="CRYSTAL", what="%s in the 2c spin mode" % k)


def test_crystal_offers_every_kind_with_no_structure_or_intent():
    caps = codes.get("crystal").capabilities
    assert len(caps.calc_kinds) == 19
    for k in caps.calc_kinds:
        got = offer("crystal", k, None, None)
        assert isinstance(got, Offer) and got.calc_type == k, (k, got)


def test_crystal_structure_source_follows_check_calc():
    setup, _, _ = _crystal()
    ctx = OfferContext(source="structure")
    offered = []
    for k in codes.get("crystal").capabilities.calc_kinds:
        got = offer("crystal", k, None, None, ctx=ctx)
        if isinstance(got, Offer):
            offered.append(k)
            continue
        with pytest.raises(setup.SetupError) as info:
            setup.check_calc("cif2d12", k)
        assert got.reason == str(info.value) and got.axis == "source" and got.category == "input"
    assert offered == list(setup.CALC_TYPES["cif2d12"])


def test_crystal_two_component_only_for_sp():
    offered = []
    for k in codes.get("crystal").capabilities.calc_kinds:
        got = offer("crystal", k, None, Intent(spin_mode="2c"))
        if isinstance(got, Offer):
            offered.append(k)
        else:
            assert got.reason == _soc_text(k), k
    assert offered == ["SP"]
    assert _soc_text("PHONOPY").startswith("CRYSTAL does not run PHONOPY in the 2c spin mode")


def test_crystal_refuses_md_and_uff_with_not_run():
    from mace.methods import descriptor
    md = offer("crystal", "MD", None, None)
    assert isinstance(md, Refusal) and _NOT_RUN.match(md.reason) and md.reason.startswith("CRYSTAL does not run MD")
    uff = offer("crystal", "SP", None, Intent(method=descriptor("UFF")))
    assert isinstance(uff, Refusal) and _NOT_RUN.match(uff.reason) and uff.axis == "method"


def test_crystal_options_list_the_kinds_not_setup_entries():
    ct = options(PartialSelection(code="crystal"))["calc_type"]
    from mace.workflow.common.constants import CALC_TYPES
    assert [c.value for c in ct] == [k for k in _registry_kinds(set(CALC_TYPES))]
    assert len(ct) == 16 and all(c.offered for c in ct)
    assert not {"PHONOPY", "CHARGE", "POTENTIAL"} & {c.value for c in ct}
    m = options(PartialSelection(code="crystal"))["method"]
    assert len(m) == 63 and all(c.offered for c in m)
    assert m[0].label == m[0].value and m[-1].label == "HFSOL3C"
