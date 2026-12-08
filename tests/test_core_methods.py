"""Tests for the read-only method views in ``mace/methods`` (CORE contract 8 and 9.2; P2-B).

The ladder algorithm is tested in ``test_core_types.py`` (P2-A3); the per-pair ladder data is PX-A's.
"""
import json
import subprocess
import sys

import pytest

from helpers import REPO_ROOT
from mace import methods
from mace.core import calculation
from mace.core.methods import METHOD_CLASSES, RUNGS, TIERS, MethodDescriptor, tier
from mace.methods import dft, forcefields, mlip, semiempirical, tiers

d12 = dft._d12()
CATEGORIES = d12.FUNCTIONAL_CATEGORIES


def _names(category):
    return list(CATEGORIES[category]["functionals"])


# --- DFT ----------------------------------------------------------------------------------------

def test_every_functional_has_exactly_one_descriptor():
    names = [n for info in CATEGORIES.values() for n in info["functionals"]]
    got = [d.name for d in dft.descriptors()]
    assert got == names
    assert len(set(n.upper() for n in names)) == len(names)
    for d in dft.descriptors():
        assert d.source == "d12_constants"
        assert methods.descriptor(d.name) == d


def test_rungs_and_classes_by_category():
    for key, rung in (("LDA", "LDA"), ("GGA", "GGA"), ("HYBRID", "hybrid")):
        for n in _names(key):
            d = methods.descriptor(n)
            assert (d.method_class, d.rung, d.composite) == ("dft", rung, None), n
    for n in _names("HF"):
        d = methods.descriptor(n)
        assert d.method_class == "hf" and d.rung is None, n
        assert (d.composite == "3c") == (n in ("HF3C", "HFSOL3C"))


def test_mgga_split_is_exact():
    names = _names("MGGA")
    assert len(dft.MGGA_LOCAL) == 5 and len(dft.MGGA_HYBRID) == 16
    assert not set(dft.MGGA_LOCAL) & set(dft.MGGA_HYBRID)
    assert sorted(dft.MGGA_LOCAL + dft.MGGA_HYBRID) == sorted(names)
    for n in dft.MGGA_LOCAL:
        assert methods.descriptor(n).rung == "meta-GGA", n
    for n in dft.MGGA_HYBRID:
        assert methods.descriptor(n).rung == "hybrid", n
        assert "% HF" in CATEGORIES["MGGA"]["descriptions"][n], n    # every hybrid carries its HF percentage
    for n in dft.MGGA_LOCAL:
        assert "% HF" not in CATEGORIES["MGGA"]["descriptions"][n], n
    assert methods.descriptor("M06").rung == "hybrid" and methods.descriptor("SCAN0").rung == "hybrid"
    assert methods.descriptor("M06L").rung == "meta-GGA" and methods.descriptor("SCAN").rung == "meta-GGA"


COMPOSITE_ROWS = {"HSESOL3C": ("HSEsol", "hybrid", "D3BJ-3B", ("gCP",)),
                  "HSE3C": ("HSE06", "hybrid", "D3BJ-3B", ("gCP",)),
                  "PBESOL03C": ("PBESOL0", "hybrid", "D3BJ-3B", ("gCP",)),
                  "PBEH3C": ("PBE0", "hybrid", "D3BJ-3B", ("gCP",)),
                  "B973C": ("B97", "GGA", "D3BJ-3B", ("SRB",)), "HF3C": ("RHF", None, "D3BJ", ("gCP", "SRB")),
                  "HFSOL3C": ("RHF", None, "D3BJ", ("gCP", "SRB"))}


def test_composites():
    assert set(COMPOSITE_ROWS) == set(_names("3C")) | {"HF3C", "HFSOL3C"}
    for name, (base, rung, dispersion, corrections) in COMPOSITE_ROWS.items():
        d = methods.descriptor(name)
        assert d.composite == "3c" and d.rung == rung and d.dispersion == dispersion, name
        assert d.corrections == corrections, name
        assert d.basis == d12.required_basis_for(name) and d.basis, name
        assert methods.composite_base(name) == base == dft.base_functional(name.lower())
        base_d = methods.descriptor(base)
        assert base_d.composite is None
        assert base_d.rung == d.rung and base_d.method_class == d.method_class, name
    assert methods.composite_base("PBE0") is None and methods.composite_base("nope") is None


def test_d3_variants_case_insensitive():
    for spelling in ("hsesol-d3", "HSEsol-D3", "HSESOL-d3"):
        d = methods.descriptor(spelling)
        assert d.name == "HSEsol" and d.dispersion == dft.D3_DEFAULT == "D3BJ" and d.rung == "hybrid"
        assert methods.canonical_name(spelling) == "HSEsol-D3"
    assert methods.descriptor("HSEsol").dispersion is None
    assert methods.descriptor("SCAN-D3") is None                  # not D3-capable (_functional_d3_ok)
    assert methods.descriptor("mPW1PW91-D3").name == "mPW1PW91"   # MACE's rule, not CRYSTAL's keyword list
    assert methods.descriptor("HSE3C-D3") is None and methods.descriptor("RHF-D3") is None
    for name in (n for info in CATEGORIES.values() for n in info["functionals"]):
        assert (methods.descriptor(name + "-D3") is not None) == (
            name not in COMPOSITE_ROWS and d12._functional_d3_ok(name)), name


# --- names --------------------------------------------------------------------------------------

def test_no_name_in_two_classes_and_canonical_name():
    seen = {}
    for d in methods.descriptors():
        key = d.name.upper()
        assert key not in seen, "%s is in two tables" % d.name
        seen[key] = d.method_class
    assert set(seen.values()) <= set(METHOD_CLASSES)
    for d in methods.descriptors():
        for spelling in (d.name, d.name.upper(), d.name.lower()):
            assert methods.canonical_name(spelling) == d.name
            assert methods.method_class(spelling) == d.method_class
    assert methods.canonical_name("hsesol") == "HSEsol"
    assert methods.canonical_name("gfn2-xtb") == "GFN2-xTB"
    assert methods.canonical_name("EQEQ") == "EQeq"
    for bad in (None, "", "  ", 3, "B2PLYP", "nope-D3"):
        assert methods.descriptor(bad) is None and methods.canonical_name(bad) is None
        assert methods.method_class(bad) is None


def test_descriptors_by_class():
    assert {d.method_class for d in methods.descriptors()} == set(METHOD_CLASSES) - {"post-hf"}
    for c in METHOD_CLASSES:
        assert all(d.method_class == c for d in methods.descriptors(c))
    assert len(methods.descriptors()) == sum(len(methods.descriptors(c)) for c in METHOD_CLASSES)
    assert methods.descriptors("post-hf") == ()


# --- semiempirical and force fields -------------------------------------------------------------

@pytest.mark.parametrize("backend", ["uff", "xtb", "dftb", "eqeq"])
def test_pinned_tables_match_calculator_registry(backend):
    pytest.importorskip("numpy")
    from mace.calculators import registry
    live = [(m.id, m.default) for m in registry.get(backend).methods()]
    pinned = methods.backend_methods(backend)
    assert [(mid, default) for mid, _, default in pinned] == live
    assert methods.default_method_id(backend) == registry.get(backend).default_method()
    for _, name, _ in pinned:
        assert methods.descriptor(name) is not None


def test_in_process_classes():
    assert [d.name for d in semiempirical.descriptors()] == ["GFN2-xTB", "GFN1-xTB", "SCC-DFTB"]
    assert [d.name for d in forcefields.descriptors()] == ["UFF4MOF", "UFF", "EQeq", "GFN-FF"]
    assert methods.method_class("EQeq") == "forcefield" and methods.method_class("GFN-FF") == "forcefield"
    assert methods.method_class("GFN2-xTB") == "semiempirical"


# --- MLIP ---------------------------------------------------------------------------------------

def test_mlip_descriptors_equal_registry_and_are_classified():
    from mace.preopt import registry
    models = registry.load(scope=None, include_academic=True)
    assert any(registry.is_academic(m) for m in models)
    got = methods.descriptors("mlip")
    assert [d.name for d in got] == [m["id"] for m in models]
    for d, m in zip(got, models):
        assert d.reference == tuple(m["training_data"]) and d.source == "mlip_registry.json"
        assert d.rung is None and d.basis is None
        assert d.name in tiers.REFERENCE_RUNG, "%s needs a REFERENCE_RUNG row" % d.name
    assert set(tiers.REFERENCE_RUNG) == {m["id"] for m in models}
    assert set(tiers.REFERENCE_RUNG.values()) <= set(RUNGS) | {"forcefield"}


# --- tiers (ME2) --------------------------------------------------------------------------------

def test_tiers(monkeypatch):
    monkeypatch.setitem(tiers.REFERENCE_RUNG, "fake-ff-model", "forcefield")
    monkeypatch.setitem(tiers.REFERENCE_RUNG, "fake-pbe-model", "GGA")
    assert tiers.tier_of(MethodDescriptor("mlip", "fake-ff-model")) == 0
    assert tiers.tier_of(MethodDescriptor("mlip", "fake-pbe-model")) == 1
    assert tiers.tier_of(MethodDescriptor("mlip", "unlisted-model")) == TIERS["mlip"]
    assert tiers.reference_tier("fake-pbe-model") == TIERS["dft:GGA"] and tiers.reference_tier("x") is None
    assert tiers.reference_tier("orbmol-v2") == TIERS["dft:hybrid"]
    assert tiers.tier_of(methods.descriptor("HSE06")) == 5          # round 43 PX-A-2 (b), MARCUS_RULINGS.md:588
    assert tiers.tier_of(methods.descriptor("B973C")) == 3          # its base rung (GGA)
    assert tiers.tier_of(methods.descriptor("RHF")) == 3
    assert tiers.tier_of(methods.descriptor("HSESOL3C")) == 5
    assert tiers.tier_of(methods.descriptor("UFF4MOF")) == 0
    for d in methods.descriptors("mlip"):
        assert tiers.tier_of(d) == min(1, tiers.reference_tier(d.name)) == tier(d, reference_tier=tiers.reference_tier)


# --- CS2 through the views ----------------------------------------------------------------------

@pytest.mark.parametrize("backend,method,expected", [
    ("uff", None, "UFF4MOF"), ("uff", "uff", "UFF"), ("uff4mof", None, "UFF4MOF"), ("xtb", None, "GFN2-xTB"),
    ("xtb", "gfnff", "GFN-FF"), ("gfn1", None, "GFN1-xTB"), ("dftb", "skf", "SCC-DFTB"),
    ("dftb", "gfn2", "GFN2-xTB"), ("eqeq", None, "EQeq"), ("mlip", "chgnet-0.3.0", "chgnet-0.3.0"),
    ("mlip:orbmol-v2", None, "orbmol-v2")])
def test_descriptor_for_calcspec(backend, method, expected):
    pytest.importorskip("numpy")
    from mace.calculators.base import CalcSpec
    assert methods.descriptor_for_calcspec(CalcSpec(backend=backend, method=method)).name == expected


def test_descriptor_for_calcspec_defaults_and_errors():
    pytest.importorskip("numpy")
    from mace.calculators.base import CalcSpec
    from mace.preopt import registry
    assert methods.descriptor_for_calcspec(CalcSpec(backend="mlip")).name == registry.default_id(scope="calc")
    for backend, method in (("nope", None), ("uff", "gfn2"), ("mlip", "no-such-model")):
        with pytest.raises(ValueError, match="CS2"):
            methods.descriptor_for_calcspec(CalcSpec(backend=backend, method=method))


@pytest.mark.parametrize("backend,method", [("uff", None), ("uff", "uff"), ("xtb", None), ("xtb", "gfn1"),
                                            ("mlip", None), ("mlip", "orbmol-v2")])
@pytest.mark.parametrize("task", ["sp", "opt", "md"])
def test_calcspec_round_trip(backend, method, task):
    pytest.importorskip("numpy")
    from mace.calculators.base import CalcSpec
    spec = CalcSpec(backend=backend, method=method, task=task)
    cs = methods.calculation_from_calcspec(spec, code="ase")
    assert cs.code == "ase" and cs.method == methods.descriptor_for_calcspec(spec)
    assert CalcSpec(**calculation.to_calcspec_kwargs(cs)) == spec


# --- import alone -------------------------------------------------------------------------------

@pytest.mark.parametrize("module", ["mace.methods", "mace.methods.dft", "mace.methods.semiempirical",
                                    "mace.methods.forcefields", "mace.methods.mlip", "mace.methods.tiers"])
def test_module_imports_alone(module):
    code = "import sys, json; import %s; print(json.dumps(sorted(sys.modules)))" % module
    env = {k: v for k, v in __import__("os").environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = str(REPO_ROOT)
    base = subprocess.run([sys.executable, "-c", "import sys, json; import mace; print(json.dumps(sorted(sys.modules)))"],
                          capture_output=True, text=True, env=env, cwd=str(REPO_ROOT), timeout=120)
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env,
                          cwd=str(REPO_ROOT), timeout=120)
    assert base.returncode == 0 and proc.returncode == 0, proc.stderr[-2000:]
    loaded = set(json.loads(proc.stdout.strip().splitlines()[-1]))
    allowed = set(json.loads(base.stdout.strip().splitlines()[-1]))
    parents = {".".join(module.split(".")[:i]) for i in range(1, len(module.split(".")) + 1)}
    stdlib = set(sys.stdlib_module_names)
    bad = sorted(n for n in loaded - allowed - parents
                 if n.split(".")[0] not in stdlib and n != "mace.core" and not n.startswith("mace.core."))
    assert not bad, "%s loads beyond stdlib, mace and mace.core: %s" % (module, bad[:20])
    for banned in ("d12_constants", "numpy", "mace.calculators", "mace.preopt", "mace.constants"):
        assert banned not in loaded, "%s loads %s" % (module, banned)


# --- C1 and C2 on the real CRYSTAL -> QE ladder data (CORE §8.2 ME3 steps 4-5; PX-A) --------------------------

def _qe_match(source, cands):
    from mace.codes.handoff import ladder_data
    from mace.core.methods import closest_match
    return closest_match(methods.descriptor(source), [methods.descriptor(c) for c in cands],
                         ladder_data("crystal", "qe"), supported_dispersion=frozenset(),
                         supported_corrections=frozenset(), child="QE")


def test_c1_a_tie_goes_to_the_higher_rung():
    # meta-GGA 4 -> GGA 3 and hybrid 5 (TIERS), distance 1 each: the hybrid, on it QE's default HSE06 (QE.md:329)
    m = _qe_match("SCAN", ["PBE", "PBESOL", "HSE06", "PBE0"])
    assert (m.step, m.method.name, m.method.rung) == ("nearest_rung", "HSE06", "hybrid")
    # hybrid 5 -> LDA 2 (distance 3) and GGA 3 (distance 2): GGA, on it the default PBE
    m = _qe_match("HSE06", ["SVWN", "PBE"])
    assert (m.step, m.method.name) == ("nearest_rung", "PBE")


def test_c2_the_closest_on_the_rung_before_the_default():
    # CORE §8.2's case: B3LYP -> {HSE06, PBE0}, default HSE06, gives PBE0 (the global-hybrid group), not "family"
    m = _qe_match("B3LYP", ["HSE06", "PBE0"])
    assert (m.step, m.method.name) == ("rung", "PBE0")
    assert m.substitutions[0].reason == ("QE has no B3LYP functional: PBE0, the closest hybrid functional it has, "
                                         "is used instead")
