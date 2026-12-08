"""Tests for the shared ``mace/core`` result types (CORE contract §5, §8-§12, §14).

One section per module, in dependency order: ``refusal``, ``dynamics``, ``methods``, ``intent``,
``calculation``, ``run``, ``selection``, ``handoff``; then the static checks over all of
``mace/core/`` (C1, C2, C3a, C8).
"""
import ast
import dataclasses
import itertools
import json
import math
import re
import sqlite3
import string
import sys
from pathlib import Path
from types import MappingProxyType

import pytest

from helpers import REPO_ROOT
from mace.core import refusal
from mace.core.refusal import CATEGORIES, STATUS, Choice, Refusal, RefusedError


def _rule_r1(text):
    """CODES §2 R-1: one sentence, no trailing period, no newline, at most 200 characters, no Rich
    markup."""
    assert isinstance(text, str) and text
    assert "\n" not in text and "\r" not in text
    assert not text.endswith(".")
    assert len(text) <= 200
    assert not re.search(r"\[/?[a-z][a-z0-9 _#.-]*\]", text), text
    # one sentence: no sentence break inside (". " followed by a capital)
    assert not re.search(r"[.!?] [A-Z]", text), text


# --- refusal (§11a) -------------------------------------------------------------------------------

def test_status_and_categories():
    assert STATUS == ("supported", "experimental", "unsupported")
    assert CATEGORIES == ("unsupported", "not_yet", "version", "build", "license", "model", "structure",
                          "input", "handoff", "setting", "dev")
    assert "not_yet" not in STATUS


def test_refusal_construction_hash_and_str():
    r = Refusal("NPT in LAMMPS arrives in MACE 1.2.0", axis="ensemble", value="npt", code="lammps",
                category="not_yet")
    assert str(r) == r.reason
    assert hash(r) == hash(Refusal("NPT in LAMMPS arrives in MACE 1.2.0", axis="ensemble", value="npt",
                                   code="lammps", category="not_yet"))
    assert {r, r} == {r}
    with pytest.raises(dataclasses.FrozenInstanceError):
        r.reason = "x"
    assert Refusal("x").category == "unsupported" and Refusal("x").axis == "" and Refusal("x").fix == ""


@pytest.mark.parametrize("kwargs", [
    {"reason": ""}, {"reason": 3}, {"reason": "x", "category": "nope"},
    {"reason": "x", "value": [1, 2]}, {"reason": "x", "value": {"a": 1}}, {"reason": "x", "axis": None},
])
def test_refusal_rejects_bad_fields(kwargs):
    with pytest.raises(ValueError):
        Refusal(**kwargs)


def test_refusal_and_choice_round_trip():
    r = Refusal("x has no y", axis="kmesh", value=(2, 2, (1, "a")), code="qe", category="setting",
                fix="insert SP@crystal")
    assert Refusal.from_dict(json.loads(json.dumps(r.to_dict()))) == r
    c = Choice("HSE06", "HSE06", False, reason="QE has no HSE06 functional (it has: PBE)")
    assert Choice.from_dict(json.loads(json.dumps(c.to_dict()))) == c
    assert hash(c) == hash(Choice.from_dict(c.to_dict()))


def test_choice_rules():
    assert Choice(1, "one", True).status == "supported"
    Choice(1, "one", True, status="experimental", note="0D is experimental in QE")
    with pytest.raises(ValueError):
        Choice(1, "one", True, status="bogus")
    with pytest.raises(ValueError):
        Choice(1, "one", True, reason="offered choices carry no reason")
    with pytest.raises(ValueError):
        Choice(1, "one", False)          # a grayed choice needs its reason
    with pytest.raises(ValueError):
        Choice(1, "one", "yes")


def test_refused_error_carries_its_list():
    rs = [Refusal("a is refused"), Refusal("b is refused", category="setting")]
    err = RefusedError(rs)
    assert isinstance(err, ValueError)
    assert err.refusals == tuple(rs)
    assert "a is refused" in str(err) and "b is refused" in str(err)
    with pytest.raises(ValueError):
        RefusedError([])
    with pytest.raises(ValueError):
        RefusedError(["not a Refusal"])


def test_refused_error_pickles_with_its_refusals():
    """BUILDER_UX_AUDIT.md §2 issue 1 (S1): a refusal raised in a GUI pool worker comes back to the server
    pickled; before the fix ``pickle.loads`` called ``RefusedError("<joined text>")`` and failed, which broke
    the process pool. The list, each Refusal's fields, the message and other attributes survive."""
    import pickle
    rs = [Refusal("RDKit could not read this SMILES", axis="smiles.text", value="c1ccccc1C(=O", code="",
                  category="input", fix="close the parenthesis"), Refusal("b is refused", category="setting")]
    err = RefusedError(rs)
    err.mace_traceback = "Traceback (most recent call last): ..."
    back = pickle.loads(pickle.dumps(err))
    assert type(back) is RefusedError and back.refusals == tuple(rs)
    assert str(back) == str(err) and back.args == err.args
    assert back.mace_traceback == err.mace_traceback


TEMPLATE_FIELDS = {
    "NOT_YET": {"what", "code", "release"},
    "NOT_RUN": {"code", "what", "listing"},
    "NO_SETTING": {"code", "value", "what", "listing"},
    "NEEDS_VERSION": {"what", "code", "min", "installed"},
    "NEEDS_BUILD": {"what", "code", "feature"},
    "BELOW_FLOOR": {"code", "floor", "installed"},
    "NEEDS_ACK": {"what", "how"},
    "NEAREST_RUNG": {"child", "rung", "target", "new_rung", "source"},
    "DROPPED": {"what"},
    "BASIS_DROPPED": set(),
    "FUNCTIONAL_BASE": {"source", "target", "child"},
    "FUNCTIONAL_FAMILY": {"child", "source", "target"},
    "FUNCTIONAL_RUNG": {"child", "source", "target", "rung"},
    "FUNCTIONAL_RUNG_CLOSEST": {"child", "source", "target", "rung"},
    "DISPERSION_VARIANT": {"child", "source", "target"},
    "DISPERSION_LIMIT_DROPPED": {"limit", "family"},
    "SPIN_MODE_NOT_CARRIED": {"child"},
    "KMESH_OWN_RULE": {"child"},
}

SAMPLE = {"what": "NPT", "code": "LAMMPS", "release": "1.2.0", "listing": "langevin, nose-hoover",
          "value": "berendsen", "min": "7.3", "installed": "7.2", "feature": "libxc", "floor": "7.2",
          "how": "mace models acknowledge mace-off", "child": "QE", "rung": "hybrid", "target": "PBE",
          "new_rung": "GGA", "source": "HSE06", "limit": "QE has no D3 parameters for HSEsol", "family": "D3"}


def test_the_nine_contract_templates_verbatim():
    assert refusal.NOT_YET == "{what} in {code} arrives in MACE {release}"
    assert refusal.NOT_RUN == "{code} does not run {what} (it runs: {listing})"
    assert refusal.NO_SETTING == "{code} has no {value} {what} (it has: {listing})"
    assert refusal.NEEDS_VERSION == "{what} needs {code} {min}; this site runs {code} {installed}"
    assert refusal.NEEDS_BUILD == "{what} needs a {code} build with {feature}"
    assert refusal.BELOW_FLOOR == "MACE runs {code} from {floor}; this site runs {code} {installed}"
    assert refusal.NEEDS_ACK == ("{what} is for academic, non-commercial use only: acknowledge its license "
                                 "first ({how})")
    assert refusal.NEAREST_RUNG == ("{child} has no {rung} functional: {target} ({new_rung}) is used instead "
                                    "of {source}")
    assert refusal.DROPPED == "{what} does not cross codes"
    assert refusal.BASIS_DROPPED == "basis sets and pseudopotentials never cross codes"
    # the handoff's four (contracts/MIXED.md §7; CORE §8.2 ME3 step 4, §12 CON-FIX-1)
    assert refusal.FUNCTIONAL_RUNG_CLOSEST == ("{child} has no {source} functional: {target}, the closest {rung} "
                                               "functional it has, is used instead")
    assert refusal.DISPERSION_LIMIT_DROPPED == "{limit}: the {family} correction is dropped"
    assert refusal.SPIN_MODE_NOT_CARRIED == ("{child} runs this step collinear: the parent's spin-orbit coupling is "
                                             "not carried")
    assert refusal.KMESH_OWN_RULE == ("{child} builds its own k mesh from the structure, so the parent's mesh is "
                                      "not carried")


@pytest.mark.parametrize("name", sorted(TEMPLATE_FIELDS))
def test_every_template_formats_with_its_fields_and_meets_r1(name):
    template = getattr(refusal, name)
    assert refusal.TEMPLATES[name] == template
    fields = {f for _, f, _, _ in string.Formatter().parse(template) if f}
    assert fields == TEMPLATE_FIELDS[name]
    text = template.format(**{k: SAMPLE[k] for k in fields})
    _rule_r1(text)
    assert "{" not in text


def test_templates_table_lists_exactly_these():
    assert set(refusal.TEMPLATES) == set(TEMPLATE_FIELDS)
    assert isinstance(refusal.TEMPLATES, MappingProxyType)


# --- dynamics (§5) --------------------------------------------------------------------------------

from mace.core.dynamics import (CALCSPEC_MD_FIELDS, ENSEMBLES, PRESSURE_ENSEMBLES, BiasSpec, MDIntent,  # noqa: E402
                                Reservoir, md_gaps)
from mace.core.units import bar_to_gpa  # noqa: E402

# every CalcSpec field that is not an MD field (mace/calculators/base.py:69-98), classified by hand
NON_MD = {"backend", "method", "task", "device", "threads", "charge", "uhf", "charge_set", "uhf_set", "fmax",
          "steps", "relax_cell", "keep_symmetry", "optimizer", "displacement", "time_limit", "options",
          "dimensionality_vacuum_A", "taut", "taup"}    # taut/taup: NPT settings by name (no MDIntent field)

LAMMPS_THERMOSTATS = {"langevin": ("supported", ""), "nose-hoover": ("supported", "")}


def test_md_intent_defaults_equal_calcspec():
    from mace.calculators.base import CalcSpec
    m, s = MDIntent(), CalcSpec(backend="uff")
    assert ENSEMBLES == ("nve", "nvt", "npt", "nph", "muvt", "osmotic")
    assert PRESSURE_ENSEMBLES == ("npt", "nph", "osmotic")
    assert (m.ensemble, m.temperature_k, m.timestep_fs, m.steps, m.stride, m.seed) == \
        (s.ensemble, s.temperature, s.timestep, s.md_steps, s.interval, s.seed) == ("nvt", 298.15, 1.0, 1000, 10, None)
    assert m.pressure_gpa is None and m.friction_per_fs is None and m.reservoirs == ()


@pytest.mark.parametrize("kwargs, rule", [
    ({"temperature_k": 0.0}, "M1"), ({"temperature_k": -1.0}, "M1"),
    ({"temperature_k": 300}, "M1"), ({"timestep_fs": 0.0}, "M1"), ({"steps": -1}, "M1"),
    ({"steps": 1.0}, "M1"), ({"stride": 0}, "M1"), ({"seed": -1}, "M1"), ({"seed": True}, "M1"),
    ({"friction_per_fs": 0.0}, "M1"), ({"friction_per_fs": float("nan")}, "M1"),
    ({"temperature_k": float("inf")}, "M1"),
    ({"ensemble": "npt"}, "M2"),
    ({"ensemble": "nvt", "pressure_gpa": 1.0}, "M2"),
    ({"ensemble": "nve", "stress_gpa": (1.0,) * 6}, "M2"),
    ({"ensemble": "npt", "stress_gpa": (1.0,) * 5}, "M2"),
    ({"ensemble": "nvt", "barostat": "mttk"}, "M2"),
    ({"ensemble": "nvt", "cell_dofs": "iso"}, "M2"),
    ({"ensemble": "npt", "pressure_gpa": 1.0, "cell_dofs": "wobbly"}, "M2"),
    ({"ensemble": "muvt"}, "M2"),
    ({"ensemble": "nvt", "reservoirs": (Reservoir("Ar", mu_ev=-1.0),)}, "M2"),
    ({"ensemble": "nvt", "exchange_every": 10}, "M2"),
    ({"ensemble": "muvt", "reservoirs": (Reservoir("Ar", mu_ev=-1.0),), "exchange_every": 0}, "M2"),
    ({"ensemble": "muvt", "reservoirs": [Reservoir("Ar", mu_ev=-1.0)]}, "M2"),
])
def test_md_intent_rules(kwargs, rule):
    with pytest.raises(ValueError, match="^" + rule + ": "):
        MDIntent(**kwargs)


def test_md_intent_an_unknown_ensemble_names_the_ensembles():
    # UXR2-ac row 5 (g): the refusal names the ensembles MACE knows, with no rule label (was "M1: ...")
    with pytest.raises(ValueError, match="^ensemble must be one of nve, nvt, npt, nph, muvt, osmotic"):
        MDIntent(ensemble="nvp")


def test_md_intent_valid_ensembles():
    MDIntent(ensemble="nve")
    MDIntent(ensemble="npt", pressure_gpa=1.0, barostat="mttk", cell_dofs="aniso")
    MDIntent(ensemble="nph", stress_gpa=(1.0, 1.0, 1.0, 0.0, 0.0, 0.0))
    MDIntent(ensemble="muvt", reservoirs=(Reservoir("Ar", mu_ev=-1.0),), exchange_every=100)
    MDIntent(ensemble="osmotic", pressure_gpa=0.1, reservoirs=(Reservoir("CO2", pressure_gpa=0.001),))
    assert hash(MDIntent()) == hash(MDIntent())


@pytest.mark.parametrize("kwargs", [{}, {"mu_ev": -1.0, "pressure_gpa": 1.0}, {"mu_ev": -1}])
def test_reservoir_needs_exactly_one_of_mu_and_pressure(kwargs):
    with pytest.raises(ValueError, match="^M2: "):
        Reservoir("Ar", **kwargs)


def test_reservoir_other_fields():
    with pytest.raises(ValueError, match="^M2: "):
        Reservoir("", mu_ev=-1.0)
    with pytest.raises(ValueError, match="^M2: "):
        Reservoir("Ar", mu_ev=-1.0, fugacity_coeff=0.0)


def test_bias_spec_is_frozen_and_unhashable():
    b = BiasSpec("metadynamics", ("d1", "d2"), {"height_ev": 0.01, "sigma": [0.1, 0.2]})
    assert isinstance(b.params, MappingProxyType) and b.params["sigma"] == (0.1, 0.2)
    with pytest.raises(TypeError):
        hash(b)
    with pytest.raises(TypeError):
        b.params["height_ev"] = 1.0
    with pytest.raises(ValueError):
        BiasSpec("annealing", ("d1",))
    with pytest.raises(ValueError):
        BiasSpec("umbrella", ["d1"])


def test_m5_calcspec_md_fields_match_calcspec():
    from mace.calculators.base import CalcSpec
    assert set(CALCSPEC_MD_FIELDS) == {"temperature", "ensemble", "timestep", "md_steps", "friction", "pressure",
                                       "interval", "seed"}
    assert {f.name for f in dataclasses.fields(CalcSpec)} - NON_MD == set(CALCSPEC_MD_FIELDS)
    md_fields = {f.name for f in dataclasses.fields(MDIntent)}
    for name, (target, conv) in CALCSPEC_MD_FIELDS.items():
        assert target in md_fields, name
        assert callable(conv)
    assert CALCSPEC_MD_FIELDS["pressure"] == ("pressure_gpa", bar_to_gpa)
    assert isinstance(CALCSPEC_MD_FIELDS, MappingProxyType)


def test_bar_to_gpa_exact():
    assert bar_to_gpa(1.01325) == 1.01325e-4
    assert math.isclose(bar_to_gpa(5000.0), 0.5, rel_tol=1e-15)


def test_md_gaps_thermostat_outside_the_table():
    m = MDIntent(thermostat="berendsen")
    gaps = md_gaps(m, code="lammps", label="LAMMPS", thermostats=LAMMPS_THERMOSTATS)
    assert len(gaps) == 1
    g = gaps[0]
    assert g.reason == "LAMMPS has no berendsen thermostat (it has: langevin, nose-hoover)"
    assert (g.category, g.code, g.axis, g.value) == ("setting", "lammps", "thermostat", "berendsen")
    assert g.reason == refusal.NO_SETTING.format(code="LAMMPS", value="berendsen", what="thermostat",
                                                 listing="langevin, nose-hoover")
    _rule_r1(g.reason)


def test_md_gaps_all_honored_and_defaults():
    assert md_gaps(MDIntent(), code="lammps", label="LAMMPS", thermostats=LAMMPS_THERMOSTATS) == ()
    assert md_gaps(MDIntent(thermostat="langevin"), code="lammps", label="LAMMPS",
                   thermostats=LAMMPS_THERMOSTATS) == ()


def test_md_gaps_uses_the_table_reason_for_unsupported_entries():
    table = dict(LAMMPS_THERMOSTATS, berendsen=("unsupported", "LAMMPS's berendsen thermostat gives a wrong ensemble"),
                 csvr=("experimental", "new in MACE 1.1.7"))
    gaps = md_gaps(MDIntent(thermostat="berendsen"), code="lammps", label="LAMMPS", thermostats=table)
    assert [g.reason for g in gaps] == ["LAMMPS's berendsen thermostat gives a wrong ensemble"]
    assert md_gaps(MDIntent(thermostat="csvr"), code="lammps", label="LAMMPS", thermostats=table) == ()


def test_md_gaps_barostat_cell_dofs_and_reservoirs_never_the_ensemble():
    m = MDIntent(ensemble="osmotic", pressure_gpa=0.1, barostat="mttk", cell_dofs="tri", thermostat="nose-hoover",
                 reservoirs=(Reservoir("CO2", pressure_gpa=0.001), Reservoir("H2O", mu_ev=-0.5)), exchange_every=10)
    gaps = md_gaps(m, code="lammps", label="LAMMPS", thermostats=LAMMPS_THERMOSTATS,
                   barostats={"nose-hoover": ("supported", "")}, cell_dofs=frozenset({"iso", "aniso"}))
    assert [g.axis for g in gaps] == ["barostat", "cell_dofs", "reservoirs", "reservoirs"]
    assert gaps[0].reason == "LAMMPS has no mttk barostat (it has: nose-hoover)"
    assert gaps[1].reason == "LAMMPS has no tri cell coupling (it has: aniso, iso)"
    assert gaps[2].reason == "LAMMPS has no CO2 reservoir (it has: none)"
    assert gaps[3].value == "H2O"
    for g in gaps:
        _rule_r1(g.reason)
        assert g.category == "setting"
        assert "osmotic" not in g.reason and "ensemble" not in g.reason
    # no barostat table at all: the listing reads "none"
    gaps = md_gaps(MDIntent(ensemble="npt", pressure_gpa=1.0, barostat="mttk"), code="ase", label="ASE",
                   thermostats={})
    assert [g.reason for g in gaps] == ["ASE has no mttk barostat (it has: none)"]
    assert md_gaps(m, code="x", label="X", thermostats=LAMMPS_THERMOSTATS,
                   barostats={"mttk": ("supported", "")}, cell_dofs=frozenset({"tri"}), reservoirs=True) == ()


def test_md_intent_json_round_trip_with_reservoir_and_bias():
    m = MDIntent(ensemble="osmotic", thermostat="nose-hoover", barostat="mttk", temperature_k=350.0,
                 pressure_gpa=0.1, timestep_fs=0.5, steps=200, stride=5, seed=7, friction_per_fs=0.02,
                 cell_dofs="iso", reservoirs=(Reservoir("CO2", pressure_gpa=0.001, fugacity_coeff=0.9),),
                 exchange_every=50, host_group="framework",
                 enhanced_sampling=BiasSpec("umbrella", ("cv1",), {"k": 1.5, "centers": [0.0, 1.0]}))
    back = MDIntent.from_dict(json.loads(json.dumps(m.to_dict())))
    assert back == m
    s = MDIntent(ensemble="nph", stress_gpa=(1.0, 1.0, 1.0, 0.0, 0.0, 0.0))
    assert MDIntent.from_dict(json.loads(json.dumps(s.to_dict()))) == s
    assert MDIntent.from_dict(MDIntent().to_dict()) == MDIntent()


# --- methods (§8) ---------------------------------------------------------------------------------

from mace.core import methods  # noqa: E402
from mace.core.methods import (METHOD_CLASSES, RUNGS, TIERS, LadderData, LadderMatch, MethodDescriptor,  # noqa: E402
                               Substitution, banner_lines, closest_match, tier)


def dft(name, rung, **kw):
    return MethodDescriptor("dft", name, rung=rung, **kw)


@pytest.mark.parametrize("kwargs", [
    {"method_class": "dfT", "name": "PBE", "rung": "GGA"},
    {"method_class": "dft", "name": "PBE"},
    {"method_class": "dft", "name": "PBE", "rung": "GGA+U"},
    {"method_class": "mlip", "name": "mace-mp-0", "rung": "GGA"},
    {"method_class": "dft", "name": "", "rung": "GGA"},
    {"method_class": "dft", "name": "PBE", "rung": "GGA", "composite": "4c"},
    {"method_class": "dft", "name": "PBE", "rung": "GGA", "corrections": ["gCP"]},
    {"method_class": "mlip", "name": "m", "reference": ["PBE"]},
    {"method_class": "dft", "name": "PBE", "rung": "GGA", "dispersion": ""},
    {"method_class": "dft", "name": "PBE", "rung": "GGA", "source": None},
])
def test_me1_errors(kwargs):
    with pytest.raises(ValueError, match="^ME1: "):
        MethodDescriptor(**kwargs)


def test_from_dict_strict_false_drops_unknown_keys():
    m = dft("PBE", "GGA")
    future = dict(m.to_dict(), future_field=3)
    with pytest.raises(ValueError, match="^ME1: "):
        MethodDescriptor.from_dict(future)
    assert MethodDescriptor.from_dict(future, strict=False) == m


def test_method_descriptor_round_trip_and_hash():
    m = dft("HSESOL3C", "hybrid", composite="3c", basis="def2-mSVP", dispersion="D3", corrections=("gCP",),
            source="d12_constants")
    assert MethodDescriptor.from_dict(json.loads(json.dumps(m.to_dict()))) == m
    assert hash(m) == hash(MethodDescriptor.from_dict(m.to_dict()))
    ml = MethodDescriptor("mlip", "mace-mp-0b3", reference=("MPtrj", "sAlex"), model_artifact="calc-7")
    assert MethodDescriptor.from_dict(json.loads(json.dumps(ml.to_dict()))) == ml
    assert set(m.to_dict()) == {f.name for f in dataclasses.fields(MethodDescriptor)}
    with pytest.raises(ValueError):
        MethodDescriptor.from_dict(dict(m.to_dict(), flavor="red"))


@dataclasses.dataclass(frozen=True)
class _LaterDescriptor(MethodDescriptor):
    """A descriptor with a field added later (CORE m11)."""
    spin_orbit: bool = False


def test_fingerprint_stable_across_source_and_added_defaulted_fields():
    a = dft("PBE0", "hybrid", dispersion="D3BJ", source="d12_constants")
    b = dft("PBE0", "hybrid", dispersion="D3BJ", source="qe")
    assert a.fingerprint() == b.fingerprint()
    assert re.fullmatch(r"[0-9a-f]{64}", a.fingerprint())
    later = _LaterDescriptor("dft", "PBE0", rung="hybrid", dispersion="D3BJ")
    assert later.fingerprint() == a.fingerprint()
    assert "spin_orbit" in later.to_dict()
    changed = _LaterDescriptor("dft", "PBE0", rung="hybrid", dispersion="D3BJ", spin_orbit=True)
    assert changed.fingerprint() != a.fingerprint()
    assert _LaterDescriptor.from_dict(changed.to_dict()) == changed
    assert dft("PBE0", "hybrid").fingerprint() != a.fingerprint()


def test_tiers_and_tier():
    assert METHOD_CLASSES == ("forcefield", "mlip", "semiempirical", "dft", "hf", "post-hf")
    assert RUNGS == ("LDA", "GGA", "meta-GGA", "hybrid")
    # round 43 PX-A-2 (b), MARCUS_RULINGS.md:588: LDA ranks below GGA
    assert dict(TIERS) == {"forcefield": 0, "mlip": 1, "semiempirical": 1, "dft:LDA": 2, "dft:GGA": 3, "hf": 3,
                           "dft:meta-GGA": 4, "dft:hybrid": 5, "post-hf": 6}
    assert tier(dft("PZ", "LDA")) == 2 and tier(dft("PBE", "GGA")) == 3
    assert tier(dft("SCAN", "meta-GGA")) == 4 and tier(dft("HSE06", "hybrid")) == 5
    assert tier(dft("HSESOL3C", "hybrid", composite="3c")) == 5
    assert tier(dft("B973C", "GGA", composite="3c")) == 3
    assert tier(MethodDescriptor("hf", "HF-3c", composite="3c")) == 3
    assert tier(MethodDescriptor("post-hf", "MP2")) == 6
    assert tier(MethodDescriptor("forcefield", "UFF")) == 0
    assert tier(MethodDescriptor("semiempirical", "GFN2-xTB")) == 1
    ref = {"ff-trained": 0, "pbe-trained": 2}.get
    assert tier(MethodDescriptor("mlip", "ff-trained"), reference_tier=ref) == 0
    assert tier(MethodDescriptor("mlip", "pbe-trained"), reference_tier=ref) == 1
    assert tier(MethodDescriptor("mlip", "unknown"), reference_tier=ref) == 1
    assert tier(MethodDescriptor("mlip", "ff-trained")) == 1


class FakeLadder:
    """A LadderData for the parent -> QE pair, written by hand."""
    RUNG = {"PZ": "LDA", "PBE": "GGA", "PBESOL": "GGA", "B97": "GGA", "SCAN": "meta-GGA", "R2SCAN": "meta-GGA",
            "HSE06": "hybrid", "HSESOL": "hybrid", "HSE03": "hybrid", "PBE0": "hybrid", "PBEH": "hybrid",
            "B3LYP": "hybrid", "B3PW91": "hybrid", "X3LYP": "hybrid", "HSESOL3C": "hybrid", "B973C": "GGA"}
    BASE = {"HSESOL3C": "HSEsol", "B973C": "B97"}
    FAMILY = {"HSE06": "HSE", "HSESOL": "HSE", "HSE03": "HSE", "PBE": "PBE", "PBESOL": "PBE", "PBE0": "PBE",
              "PBEH": "PBE", "SCAN": "SCAN", "R2SCAN": "SCAN", "B3LYP": "B3LYP", "B3PW91": "B3LYP", "PZ": "PZ",
              "B97": "B97", "X3LYP": "X3LYP"}
    CLOSE = {"HSESOL": ("HSEsol", "HSE06", "HSE03"), "HSE06": ("HSE06", "HSEsol", "HSE03"),
             "PBE0": ("PBE0", "PBE", "PBEh"), "PBE": ("PBE", "PBEsol"), "SCAN": ("SCAN", "R2SCAN"),
             "B3LYP": ("B3LYP", "PBE0")}     # B3LYP's family, then C2's global-hybrid group (CORE §8.2)
    DEFAULT = {"LDA": "PZ", "GGA": "PBE", "meta-GGA": "SCAN", "hybrid": "HSE06"}

    def equivalent(self, a, b):
        return a.upper() == b.upper()

    def base(self, name):
        return self.BASE.get(name.upper())

    def family(self, name):
        n = self.base(name) or name
        return self.FAMILY.get(n.upper())

    def closeness(self, name):
        return self.CLOSE.get(name.upper(), (name,))

    def rung(self, name):
        return self.RUNG.get(name.upper())

    def default_for(self, rung):
        return self.DEFAULT.get(rung)


DATA = FakeLadder()
QE_DISP = frozenset({"D3", "D3BJ", "D3ZERO"})
QE = [dft("PBE", "GGA", source="qe"), dft("HSE06", "hybrid", source="qe"), dft("HSEsol", "hybrid", source="qe"),
      dft("PBE0", "hybrid", source="qe"), dft("SCAN", "meta-GGA", source="qe")]


def match(source, candidates, *, disp=QE_DISP, corr=frozenset(), child="QE"):
    results = {closest_match(source, list(p), DATA, supported_dispersion=disp, supported_corrections=corr,
                             child=child)
               for p in itertools.permutations(candidates)}
    assert len(results) == 1, "the result depends on the candidate order"
    return results.pop()


def test_closest_match_requires_child():
    with pytest.raises(TypeError):
        closest_match(dft("PBE", "GGA"), [], DATA, supported_dispersion=QE_DISP, supported_corrections=frozenset())


def test_fake_ladder_is_ladder_data():
    assert isinstance(DATA, LadderData)


def test_step1_identical():
    m = match(dft("pbe", "GGA", source="d12_constants"), QE)
    assert m.step == "identical" and m.method.name == "PBE" and m.method.source == "qe"
    assert m.substitutions == ()


def test_step2_base_for_a_3c_source():
    m = match(dft("B973C", "GGA", composite="3c"), [dft("B97", "GGA"), dft("PBE", "GGA"), dft("HSE06", "hybrid")])
    assert (m.step, m.method.name) == ("base", "B97")
    assert m.substitutions == (Substitution("functional", "B973C", "B97", "base",
                                            "B973C becomes its base functional B97 in QE"),)


def test_step3_family_by_closeness_order_preferring_the_same_rung():
    m = match(dft("HSEsol", "hybrid"), [dft("HSE03", "hybrid"), dft("HSE06", "hybrid"), dft("PBE", "GGA")])
    assert (m.step, m.method.name) == ("family", "HSE06")
    assert m.substitutions[0].reason == "QE has no HSEsol functional: HSE06 from the same family is used instead"
    # PBE (GGA) comes first in PBE0's closeness, but PBEh is on the source's rung
    m = match(dft("PBE0", "hybrid"), [dft("PBE", "GGA"), dft("PBEh", "hybrid"), dft("B3LYP", "hybrid")])
    assert (m.step, m.method.name) == ("family", "PBEh")
    # nothing in the family on the source's rung: the first family name offered at all
    m = match(dft("PBE0", "hybrid"), [dft("PBE", "GGA"), dft("SCAN", "meta-GGA")])
    assert (m.step, m.method.name) == ("family", "PBE")
    assert not m.substitutions[0].warning


def test_step4_rung_default_then_closeness_then_name():
    # C2 (CORE §8.2 ME3 step 4: "B3LYP -> {HSE06, PBE0} with default HSE06 gives PBE0"): PBE0 is in B3LYP's
    # closeness (its global-hybrid group) but not its family, so step 3 passes it and step 4 ranks it first
    m = match(dft("B3LYP", "hybrid"), [dft("HSE06", "hybrid"), dft("PBE0", "hybrid"), dft("SCAN", "meta-GGA")])
    assert (m.step, m.method.name) == ("rung", "PBE0")
    assert m.substitutions[0].reason == ("QE has no B3LYP functional: PBE0, the closest hybrid functional it has, "
                                         "is used instead")
    # the default is not offered: the first offered name in the default's closeness order (not name order)
    m = match(dft("B3LYP", "hybrid"), [dft("HSE03", "hybrid"), dft("HSEsol", "hybrid"), dft("PBE", "GGA")])
    assert (m.step, m.method.name) == ("rung", "HSEsol")
    # neither: sorted name
    m = match(dft("B3LYP", "hybrid"), [dft("X3LYP", "hybrid"), dft("B3PW91", "hybrid"), dft("PBE", "GGA")])
    assert (m.step, m.method.name) == ("rung", "B3PW91")


def test_step5_nearest_rung_cross_tier_tie_goes_higher_and_lands_on_the_default():
    # C1 (CORE §8.2 ME3 step 5, Marcus's fourth-round "a"): meta-GGA 4 -> GGA 3 and hybrid 5, distance 1 each;
    # the tie goes to the higher rung, and on it the default HSE06
    m = match(dft("SCAN", "meta-GGA"), [dft("HSE06", "hybrid"), dft("PBE0", "hybrid"), dft("PBE", "GGA"),
                                        dft("PBEsol", "GGA")])
    assert (m.step, m.method.name) == ("nearest_rung", "HSE06")
    (s,) = m.substitutions
    assert s.warning and s.step == "nearest_rung"
    assert s.reason == "QE has no meta-GGA functional: HSE06 (hybrid) is used instead of SCAN"
    assert s.reason == refusal.NEAREST_RUNG.format(child="QE", rung="meta-GGA", target="HSE06", new_rung="hybrid",
                                                   source="SCAN")
    assert banner_lines(m.substitutions) == ["Warning: QE has no meta-GGA functional: HSE06 (hybrid) is used "
                                             "instead of SCAN"]


def test_step5_same_tier_tie_goes_to_the_rung_nearest_on_the_ladder():
    m = match(dft("HSE06", "hybrid"), [dft("PZ", "LDA"), dft("PBE", "GGA")])
    assert (m.step, m.method.name, m.method.rung) == ("nearest_rung", "PBE", "GGA")
    # the default of that rung is not offered: as step 4 (closeness of the default, then name)
    m = match(dft("HSE06", "hybrid"), [dft("PZ", "LDA"), dft("PBEsol", "GGA"), dft("revPBE", "GGA")])
    assert (m.step, m.method.name) == ("nearest_rung", "PBEsol")
    m = match(dft("PZ", "LDA"), [dft("SCAN", "meta-GGA"), dft("HSE06", "hybrid")])
    assert (m.step, m.method.name) == ("nearest_rung", "SCAN")


def test_step5_lda_ranks_below_gga():
    """Round 43 PX-A-2 (b): GGA 3 -> LDA 2 and meta-GGA 4, distance 1 each, C1 -> the higher rung. Before LDA had
    its own tier it shared GGA's (distance 0) and the pick was PZ."""
    m = match(dft("PBE", "GGA"), [dft("PZ", "LDA"), dft("SCAN", "meta-GGA")])
    assert (m.step, m.method.name) == ("nearest_rung", "SCAN")
    assert banner_lines(m.substitutions) == ["Warning: QE has no GGA functional: SCAN (meta-GGA) is used instead "
                                             "of PBE"]


def test_not_applicable_across_method_classes():
    for cands in ([MethodDescriptor("forcefield", "UFF"), MethodDescriptor("forcefield", "UFF4MOF")], []):
        m = match(dft("HSESOL3C", "hybrid", composite="3c", basis="def2-mSVP", dispersion="D3",
                      corrections=("gCP",)), cands)
        assert m == LadderMatch(None, "not_applicable", ())
    # mixed classes: only the source's own class is a candidate
    m = match(dft("PBE", "GGA"), [MethodDescriptor("forcefield", "UFF"), dft("PBE", "GGA")])
    assert (m.step, m.method.name) == ("identical", "PBE")


def test_non_dft_classes_identical_family_or_not_applicable():
    m = match(MethodDescriptor("semiempirical", "GFN2-xTB"), [MethodDescriptor("semiempirical", "gfn2-xtb")])
    assert m.step == "identical"
    # no rung to fall back on: the caller uses the child's own defaults
    m = match(MethodDescriptor("semiempirical", "GFN2-xTB"), [MethodDescriptor("semiempirical", "GFN1-xTB")])
    assert m == LadderMatch(None, "not_applicable", ())


@pytest.mark.parametrize("source, supported, expect, step", [
    ("D3BJ", {"D3BJ", "D3ZERO"}, "D3BJ", None),
    ("D3BJ", {"D3ZERO"}, "D3ZERO", "variant"),
    ("D3", {"D3BJ", "D3ZERO"}, "D3BJ", "variant"),
    ("D3ZERO", {"D3", "D3BJ"}, "D3", "variant"),
    ("D3ZERO", {"D3BJ"}, "D3BJ", "variant"),
    ("D3BJ", {"D3", "D3ZERO"}, "D3ZERO", "variant"),
    ("D3", {"D3ZERO"}, "D3ZERO", "variant"),
    ("D3BJ", {"D3"}, "D3", "variant"),
    ("D3ZERO", {"D3", "D4"}, "D3", "variant"),
    ("D4", {"D3BJ"}, None, "dropped"),
    ("D3BJ-3B", {"D3BJ"}, "D3BJ", "variant"),                  # M1: one family, the three-body term dropped
    ("D3BJ", {"D3BJ-3B", "D3BJ"}, "D3BJ", None),
    ("D3BJ-3B", {"D3BJ-3B", "D3BJ"}, "D3BJ-3B", None),
    ("D3BJ-3B", {"D3ZERO", "D3ZERO-3B"}, "D3ZERO-3B", "variant"),  # the three-body flag leads, then the damping
    ("D3BJ", {"D3BJ-3B"}, "D3BJ-3B", "variant"),               # the three-body term added
])
def test_dispersion_family_rule(source, supported, expect, step):
    m = match(dft("PBE", "GGA", dispersion=source), QE, disp=frozenset(supported))
    assert m.step == "identical" and m.method.dispersion == expect
    disp = [s for s in m.substitutions if s.part == "dispersion"]
    if step is None:
        assert disp == []
        return
    (s,) = disp
    assert (s.source, s.target, s.step) == (source, expect, step)
    if step == "variant":
        assert not s.warning
        reason = "QE has no %s dispersion: %s from the same family is used instead" % (source, expect)
        if source.endswith("-3B") != expect.endswith("-3B"):
            reason += "; the three-body dispersion term is %s" % ("dropped" if source.endswith("-3B") else "added")
        assert s.reason == reason
        assert banner_lines([s]) == [s.reason]
    else:
        assert s.warning and s.reason == "the %s dispersion does not cross codes" % source


def test_corrections_and_basis_dropped():
    m = match(dft("PBE", "GGA", basis="pob-TZVP-rev2", corrections=("gCP", "SRB")), QE,
              corr=frozenset({"SRB"}))
    assert m.method.corrections == ("SRB",) and m.method.basis is None
    assert [(s.part, s.source, s.target, s.step, s.warning) for s in m.substitutions] == [
        ("correction", "gCP", None, "dropped", True), ("basis", "pob-TZVP-rev2", None, "dropped", True)]
    assert m.substitutions[0].reason == "the gCP correction does not cross codes"
    assert m.substitutions[1].reason == refusal.BASIS_DROPPED


def test_hsesol3c_to_qe_worked_example():
    src = dft("HSESOL3C", "hybrid", composite="3c", basis="def2-mSVP", dispersion="D3", corrections=("gCP",),
              source="d12_constants")
    m = match(src, QE, disp=frozenset({"D3", "D3BJ"}), corr=frozenset())
    assert m.step == "base"
    assert m.method == dft("HSEsol", "hybrid", dispersion="D3", source="qe")
    assert [(s.part, s.source, s.target, s.step, s.warning) for s in m.substitutions] == [
        ("functional", "HSESOL3C", "HSEsol", "base", False),
        ("correction", "gCP", None, "dropped", True),
        ("basis", "def2-mSVP", None, "dropped", True)]
    assert banner_lines(m.substitutions) == [
        "HSESOL3C becomes its base functional HSEsol in QE",
        "Warning: the gCP correction does not cross codes",
        "Warning: basis sets and pseudopotentials never cross codes"]
    for line in banner_lines(m.substitutions):
        _rule_r1(line[len("Warning: "):] if line.startswith("Warning: ") else line)


def test_identical_source_with_nothing_to_drop_has_no_banner():
    m = match(dft("HSE06", "hybrid", dispersion="D3BJ"), QE)
    assert m.substitutions == () and banner_lines(m.substitutions) == []


def test_substitution_and_match_records():
    s = Substitution("functional", "SCAN", "PBE", "nearest_rung", "QE has no meta-GGA functional", warning=True)
    assert Substitution.from_dict(json.loads(json.dumps(s.to_dict()))) == s
    assert hash(s) == hash(Substitution.from_dict(s.to_dict()))
    with pytest.raises(ValueError):
        Substitution("functional", "SCAN", "PBE", "nearest_rung", "x")          # needs warning=True
    with pytest.raises(ValueError):
        Substitution("functional", "SCAN", None, "dropped", "x")                # dropped needs warning=True
    with pytest.raises(ValueError):
        Substitution("flavor", "a", "b", "base", "x")
    with pytest.raises(ValueError):
        Substitution("functional", "a", "b", "teleport", "x")
    with pytest.raises(ValueError):
        Substitution("functional", "a", "b", "base", "")
    m = LadderMatch(dft("PBE", "GGA"), "nearest_rung", (s,))
    assert LadderMatch.from_dict(json.loads(json.dumps(m.to_dict()))) == m
    with pytest.raises(ValueError):
        LadderMatch(None, "identical", ())
    with pytest.raises(ValueError):
        LadderMatch(dft("PBE", "GGA"), "not_applicable", ())
    with pytest.raises(ValueError):
        LadderMatch(dft("PBE", "GGA"), "variant", ())


# --- intent (§9.1) --------------------------------------------------------------------------------

from mace.core.dimensionality import pbc_for  # noqa: E402
from mace.core.intent import SPIN_MODES, Intent, effective_charge  # noqa: E402
from mace.core.kmesh import KMesh  # noqa: E402
from mace.core.structure import Structure  # noqa: E402

CELL = ((4.0, 0.0, 0.0), (0.0, 4.0, 0.0), (0.0, 0.0, 4.0))


def structure_with(periodicity, *, charge=0, n_unpaired=None):
    return Structure.from_cell((6, 8), ((0.0, 0.0, 0.0), (1.2, 0.0, 0.0)), CELL, pbc=pbc_for(periodicity),
                               charge=charge, n_unpaired=n_unpaired)


def test_intent_defaults_spin_polarized():
    assert SPIN_MODES == ("closed", "collinear", "2c")
    i = Intent()
    assert i.spin_mode == "collinear" and i.spin_polarized
    assert Intent(spin_mode="2c").spin_polarized and not Intent(spin_mode="closed").spin_polarized
    assert hash(i) == hash(Intent())


@pytest.mark.parametrize("kwargs", [
    {"spin_mode": "unrestricted"}, {"charge": 1.0}, {"charge": True}, {"n_unpaired": -1}, {"n_unpaired": 1.0},
    {"method": "PBE"}, {"kmesh": (2, 2, 2)}, {"md": {"ensemble": "nvt"}},
])
def test_intent_rejects_bad_fields(kwargs):
    with pytest.raises(ValueError):
        Intent(**kwargs)


def test_effective_charge():
    charged = structure_with(3, charge=-2, n_unpaired=1)
    assert effective_charge(None, None) == (0, None)
    assert effective_charge(Intent(), None) == (0, None)
    assert effective_charge(None, charged) == (-2, 1)
    assert effective_charge(Intent(), charged) == (-2, 1)
    assert effective_charge(Intent(charge=1), charged) == (1, 1)
    assert effective_charge(Intent(n_unpaired=0), charged) == (-2, 0)
    assert effective_charge(Intent(charge=0, n_unpaired=2), charged) == (0, 2)


def test_intent_json_round_trip():
    i = Intent(method=dft("PBE0", "hybrid", dispersion="D3BJ", corrections=("SRB",)), spin_mode="closed", charge=-1,
               n_unpaired=0, kmesh=KMesh(grid=(4, 4, 1), pbc=(True, True, False), spacing=0.2, rule="spacing:0.2"),
               md=MDIntent(ensemble="npt", pressure_gpa=0.5, thermostat="langevin"))
    assert Intent.from_dict(json.loads(json.dumps(i.to_dict()))) == i
    assert Intent.from_dict(Intent().to_dict()) == Intent()


# --- calculation (§9.2) ---------------------------------------------------------------------------

from mace.core import calc_types  # noqa: E402
from mace.core.calculation import (TASK_TO_CALC_TYPE, CalculationSpec, from_calcspec, intent_of,  # noqa: E402
                                   to_calcspec_kwargs)

PBE = dft("PBE", "GGA", source="test")
UFF = MethodDescriptor("forcefield", "UFF", source="test")
GFN2 = MethodDescriptor("semiempirical", "GFN2-xTB", source="test")
MLIP = MethodDescriptor("mlip", "mace-mp-0b3", reference=("MPtrj",), source="test")


@pytest.fixture
def mc_kind():
    calc_types.register_kind(calc_types.CalcKind(name="MC", stage="dynamics", domain="classical",
                                                 valid_method_classes=frozenset({"forcefield"})), test=True)
    yield "MC"
    calc_types._reset_test_kinds()


def test_task_to_calc_type():
    assert TASK_TO_CALC_TYPE == {"sp": "SP", "opt": "OPT", "freq": "FREQ", "md": "MD"}
    assert isinstance(TASK_TO_CALC_TYPE, MappingProxyType)


def test_cs1_kind_and_md_rules(mc_kind):
    with pytest.raises(ValueError, match="^CS1: .*OTP"):
        CalculationSpec(PBE, "OTP", "crystal")
    with pytest.raises(ValueError, match="^CS1: "):
        CalculationSpec(UFF, "MD", "lammps")
    with pytest.raises(ValueError, match="^CS1: "):
        CalculationSpec(PBE, "OPT", "crystal", md=MDIntent())
    CalculationSpec(UFF, "MD", "lammps", md=MDIntent())
    CalculationSpec(PBE, "OPT", "crystal")
    # a test-only MC kind (classical, no time evolution) may carry md for its ensemble and reservoirs
    CalculationSpec(UFF, mc_kind, "lammps", md=MDIntent(ensemble="muvt", reservoirs=(Reservoir("Ar", mu_ev=-0.1),)))
    CalculationSpec(UFF, mc_kind, "lammps")


@pytest.mark.parametrize("kwargs", [
    {"method": None}, {"method": "PBE"}, {"code": ""}, {"code": None}, {"settings": [("a", 1)]},
    {"md": {"ensemble": "nvt"}},
])
def test_calculation_spec_rejects_bad_fields(kwargs):
    base = {"method": PBE, "calc_type": "SP", "code": "qe"}
    base.update(kwargs)
    with pytest.raises(ValueError):
        CalculationSpec(**base)


def test_calculation_spec_frozen_settings_and_round_trip():
    cs = CalculationSpec(UFF, "MD", "lammps", md=MDIntent(seed=3),
                         settings={"pair": {"style": "lj/cut", "cut": [10.0, 12.0]}, "units": "metal"})
    assert isinstance(cs.settings, MappingProxyType) and cs.settings["pair"]["cut"] == (10.0, 12.0)
    with pytest.raises(TypeError):
        hash(cs)
    with pytest.raises(TypeError):
        cs.settings["units"] = "real"
    assert CalculationSpec.from_dict(json.loads(json.dumps(cs.to_dict()))) == cs


def test_intent_of_reads_charge_and_uhf_only_when_given():
    from mace.calculators.base import CalcSpec
    i = intent_of(from_calcspec(CalcSpec(backend="xtb"), method=GFN2, code="xtb"))
    assert i.charge is None and i.n_unpaired is None and i.method == GFN2 and i.md is None
    assert i.spin_mode == "collinear"
    i = intent_of(from_calcspec(CalcSpec(backend="xtb", charge=2, charge_set=True), method=GFN2, code="xtb"))
    assert i.charge == 2 and i.n_unpaired is None
    i = intent_of(from_calcspec(CalcSpec(backend="xtb", uhf=1, uhf_set=True), method=GFN2, code="xtb"))
    assert i.charge is None and i.n_unpaired == 1
    # the structure's charge survives a run that did not set one (D6)
    assert effective_charge(intent_of(from_calcspec(CalcSpec(backend="xtb"), method=GFN2, code="xtb")),
                            structure_with(0, charge=-1)) == (-1, None)
    md = intent_of(from_calcspec(CalcSpec(backend="uff", task="md"), method=UFF, code="ase"))
    assert md.md == MDIntent(friction_per_fs=0.01)          # CalcSpec.friction maps (OQ-6)
    assert intent_of(CalculationSpec(PBE, "SP", "qe", settings={"spin_mode": "closed"})).spin_mode == "closed"


ROUND_TRIP_SPECS = [
    dict(backend="uff", task="sp"),
    dict(backend="uff", task="opt", fmax=0.01, steps=200, relax_cell=True, optimizer="bfgs"),
    dict(backend="xtb", method="gfn2", task="freq", displacement=0.005, temperature=350.0, charge=-1,
         charge_set=True),
    dict(backend="mlip", method="acesuit-mace-mpa-0-medium", task="md", device="cpu", threads=4, seed=11,
         temperature=300, timestep=0.5, md_steps=50, friction=0.02, interval=5),
    dict(backend="mlip", task="md", ensemble="npt", pressure=5000.0, time_limit=3600.0),
    dict(backend="mlip", task="md", ensemble="nve"),
    dict(backend="xtb", task="charges", uhf=2, uhf_set=True),
    dict(backend="uff", method=None, task="opt", keep_symmetry=True),
    dict(backend="mlip", task="sp", options={"kpts": [2, 2, 2], "nested": {"a": [1, {"b": 2.5}]}, "skf_dir": "x"}),
]


@pytest.mark.parametrize("kwargs", ROUND_TRIP_SPECS)
def test_cs2_exact_round_trip(kwargs):
    from mace.calculators.base import CalcSpec
    s = CalcSpec(**kwargs)
    method = {"uff": UFF, "xtb": GFN2, "mlip": MLIP}[s.backend]
    cs = from_calcspec(s, method=method, code="ase" if s.backend == "uff" else s.backend)
    assert cs.settings["backend"] == s.backend and cs.settings["method_requested"] == s.method
    back = CalcSpec(**to_calcspec_kwargs(cs))
    assert back == s
    for f in dataclasses.fields(CalcSpec):
        assert type(getattr(back, f.name)) is type(getattr(s, f.name)), f.name
    # the stored form round-trips too
    assert CalcSpec(**to_calcspec_kwargs(CalculationSpec.from_dict(json.loads(json.dumps(cs.to_dict()))))) == s


def test_cs2_mapping_details():
    from mace.calculators.base import CalcSpec
    cs = from_calcspec(CalcSpec(backend="xtb", task="charges"), method=GFN2, code="xtb")
    assert cs.calc_type == "SP" and cs.settings["properties"] == ("charges",) and cs.md is None
    cs = from_calcspec(CalcSpec(backend="uff", task="freq"), method=UFF, code="ase")
    assert cs.calc_type == "FREQ" and cs.settings["temperature"] == 298.15 and "calcspec_md" not in cs.settings
    assert cs.settings["ensemble"] == "nvt"               # MD fields of a non-MD task stay under their own names
    nvt = from_calcspec(CalcSpec(backend="uff", task="md"), method=UFF, code="ase")
    assert nvt.calc_type == "MD" and nvt.md.pressure_gpa is None
    assert nvt.settings["calcspec_md"]["pressure"] == 1.01325
    assert not set(CALCSPEC_MD_FIELDS) & set(nvt.settings)
    npt = from_calcspec(CalcSpec(backend="mlip", task="md", ensemble="npt", pressure=5000.0, temperature=310,
                                 friction=0.05, seed=4), method=MLIP, code="mlip")
    m = npt.md
    assert m.ensemble == "npt" and math.isclose(m.pressure_gpa, 0.5, rel_tol=1e-15)
    assert math.isclose(m.temperature_k, 310.0) and type(m.temperature_k) is float
    assert (m.steps, m.stride, m.seed, m.friction_per_fs, m.timestep_fs) == (1000, 10, 4, 0.05, 1.0)
    assert from_calcspec(CalcSpec(backend="uff", task="md", pressure=1.01325), method=UFF,
                         code="ase").md.pressure_gpa is None
    assert from_calcspec(CalcSpec(backend="uff", task="md", ensemble="npt"), method=UFF,
                         code="ase").md.pressure_gpa == 1.01325e-4


def test_to_calcspec_kwargs_from_an_md_intent_alone():
    from mace.calculators.base import CalcSpec
    cs = CalculationSpec(MLIP, "MD", "mlip", md=MDIntent(ensemble="npt", pressure_gpa=0.5, temperature_k=310.0,
                                                         seed=2), settings={"backend": "mlip"})
    s = CalcSpec(**to_calcspec_kwargs(cs))
    assert (s.task, s.ensemble, s.temperature, s.seed) == ("md", "npt", 310.0, 2)
    assert math.isclose(s.pressure, 5000.0)


def test_from_calcspec_raises_a_clear_error_on_a_malformed_spec():
    from mace.calculators.base import CalcSpec
    for bad in (object(), {"backend": "uff"}, CalcSpec):
        with pytest.raises(ValueError, match="^CS2: "):
            from_calcspec(bad, method=UFF, code="ase")
    with pytest.raises(ValueError, match="^CS2: .*otp"):
        from_calcspec(CalcSpec(backend="uff", task="otp"), method=UFF, code="ase")
    with pytest.raises(ValueError, match="^CS2: "):
        from_calcspec(CalcSpec(backend="uff"), method=UFF, code="")
    with pytest.raises(ValueError, match="^CS2: .*M1: "):
        from_calcspec(CalcSpec(backend="uff", task="md", temperature=-5.0), method=UFF, code="ase")


# --- run (§10.1) ----------------------------------------------------------------------------------

from mace.core import run as run_mod  # noqa: E402
from mace.core.identity import canonical_json  # noqa: E402
from mace.core.run import (DEFAULT_CODE, OUTCOME_TO_DB_STATUS, VERSION_SOURCES, Artifact, CodeVersion,  # noqa: E402
                           FermiLevel, Outcome, RunFacts, RunHandle, RunRecord, code_of, dotted_version_key)
from mace.core.trajectory import FrameChoice, FrameRule  # noqa: E402

DB_STATUSES = {"pending", "submitted", "running", "completed", "failed", "cancelled"}  # british-ok: the stored calculations.status value (materials.py:107)


def test_default_code_and_code_of():
    assert DEFAULT_CODE == "crystal"
    for row in ({}, {"code": None}, {"code": ""}, {"code": "  "}, {"code": 3}, None, object()):
        assert code_of(row) == "crystal"
    assert code_of({"code": "qe"}) == "qe"
    con = sqlite3.connect(":memory:")
    con.row_factory = sqlite3.Row
    con.execute("CREATE TABLE old (calc_id TEXT, material_id TEXT)")
    con.execute("CREATE TABLE new (calc_id TEXT, code TEXT)")
    con.execute("INSERT INTO old VALUES ('c1', 'm1')")
    con.execute("INSERT INTO new VALUES ('c1', 'lammps'), ('c2', NULL)")
    assert code_of(con.execute("SELECT * FROM old").fetchone()) == "crystal"
    assert [code_of(r) for r in con.execute("SELECT * FROM new ORDER BY calc_id")] == ["lammps", "crystal"]
    con.close()


def test_outcomes_and_db_status():
    assert [o.value for o in Outcome] == ["completed", "failed", "running", "stopped",
                                          "cancelled", "unknown"]  # british-ok: the stored calculations.status value (materials.py:107)
    assert Outcome("stopped") is Outcome.STOPPED and Outcome.COMPLETED == "completed"
    assert set(OUTCOME_TO_DB_STATUS) == {o.value for o in Outcome}
    assert set(OUTCOME_TO_DB_STATUS.values()) - {None} <= DB_STATUSES
    assert OUTCOME_TO_DB_STATUS["stopped"] == "failed" and OUTCOME_TO_DB_STATUS["unknown"] is None
    assert isinstance(OUTCOME_TO_DB_STATUS, MappingProxyType)


def test_dotted_version_key():
    assert dotted_version_key("7.4.1") == (7, 4, 1)
    assert dotted_version_key("23 v1.0.1") == (23, 1, 0, 1)
    assert dotted_version_key("7.2") < dotted_version_key("7.10")
    with pytest.raises(ValueError):
        dotted_version_key("unknown")


def test_code_version():
    assert VERSION_SOURCES == ("banner", "module", "binary", "reported", "unknown")
    cv = CodeVersion("qe", "7.4.1", source="banner", module="QuantumESPRESSO/7.4.1-foss-2023b", build="MPP")
    assert not hasattr(cv, "key") and not hasattr(CodeVersion, "key")
    assert cv.as_provenance() == {"code_version": "7.4.1", "code_version_source": "banner",
                                  "code_module": "QuantumESPRESSO/7.4.1-foss-2023b", "code_build": "MPP"}
    assert CodeVersion("lammps", None).as_provenance() == {"code_version_source": "unknown"}
    assert CodeVersion.from_dict(json.loads(json.dumps(cv.to_dict()))) == cv
    assert hash(cv) == hash(CodeVersion.from_dict(cv.to_dict()))
    with pytest.raises(ValueError):
        CodeVersion("qe", "7.4.1", source="guess")
    with pytest.raises(ValueError):
        CodeVersion("", "7.4.1")


def test_provenance_key_names_match_mace_calc_and_preopt():
    """R3: the flat keys equal the ones mace calc / mace preopt write today."""
    text = (REPO_ROOT / "mace" / "preopt" / "core.py").read_text(encoding="utf-8")
    assert '"code_version": info.get("version"), "code_module": info.get("module")' in text
    assert '"code_version"' in (REPO_ROOT / "mace" / "calculators" / "tasks.py").read_text(encoding="utf-8")
    keys = set(CodeVersion("qe", "7.4.1", module="m", build="b").as_provenance())
    assert {"code_version", "code_module"} <= keys


def test_fermi_level_artifact_handle_facts_round_trip():
    f = FermiLevel(-4.25, "output", derived=False, spin_ev=(-4.2, -4.3), note="from the output")
    assert FermiLevel.from_dict(json.loads(json.dumps(f.to_dict()))) == f
    unknown = FermiLevel(None, "unknown", note="no Fermi level in this output")
    assert FermiLevel.from_dict(json.loads(json.dumps(unknown.to_dict()))) == unknown
    with pytest.raises(ValueError):
        FermiLevel(-4.0, "guess")
    with pytest.raises(ValueError):
        FermiLevel(-4, "output")
    a = Artifact("wavefunction", "crystal", "runs/x/fort.9", sha256="ab" * 32)
    assert Artifact.from_dict(json.loads(json.dumps(a.to_dict()))) == a
    with pytest.raises(ValueError):
        Artifact("cube", "crystal", "x")
    h = RunHandle("diamond", code="qe", work_dir="runs/diamond", job_name="diamond_opt", calc_id="c1")
    assert RunHandle.from_dict(json.loads(json.dumps(h.to_dict()))) == h and RunHandle("m").code == "crystal"
    with pytest.raises(ValueError):
        RunHandle("")
    facts = RunFacts(Outcome.COMPLETED, calc_kind="OPT", energy_ev=-123.5, final_structure=structure_with(3),
                     scf_cycles=12, raw={"warnings": ["w1"]})
    assert RunFacts.from_dict(json.loads(json.dumps(facts.to_dict()))) == facts
    with pytest.raises(TypeError):
        hash(facts)
    with pytest.raises(ValueError):
        RunFacts("completed")


def full_record():
    frame = FrameChoice(rule=FrameRule("representative"), indices=(37,), discarded=20, method="mser5",
                        stats={"potential_energy_ev": -310.25, "volume_a3": 1200.5}, notes=("cut after 20 frames",))
    sub = Substitution("functional", "HSESOL3C", "HSEsol", "base", "HSESOL3C becomes its base functional HSEsol in QE")
    return RunRecord(
        code="qe", calc_type="OPT", material_id="diamond",
        name_tokens=(("material", "diamond"), ("code", "qe"), ("calc", "opt"), ("method", "HSEsol")),
        written_slots=("material", "code", "calc", "method"),
        method=dft("HSEsol", "hybrid", dispersion="D3", source="qe"),
        code_version=CodeVersion("qe", "7.4.1", source="banner", module="QuantumESPRESSO/7.4.1", build="MPP"),
        md=MDIntent(ensemble="npt", pressure_gpa=0.1, seed=5), geometry_source_calc_id="calc-12",
        frame=frame, substitutions=(sub,), flags={"nonstationary": True, "from_trajectory_frame": 37},
        settings={"vacuum_A": 15.0, "pseudo": {"family": "sssp", "files": ["C.upf"]}})


def row_of(r):
    return {**r.to_columns(), "calc_type": r.calc_type, "material_id": r.material_id,
            "settings_json": canonical_json(r.settings_json_additions())}


def test_run_record_columns_and_settings():
    r = full_record()
    cols = r.to_columns()
    assert list(cols) == ["code", "code_version", "method_json", "method_fingerprint", "geometry_source_calc_id",
                          "flags_json"]
    assert cols["code"] == "qe" and cols["code_version"] == "7.4.1"
    assert cols["method_json"] == canonical_json(r.method.to_dict())
    assert cols["method_fingerprint"] == r.method.fingerprint()
    assert cols["flags_json"] == '{"from_trajectory_frame":37,"nonstationary":true}'
    extra = r.settings_json_additions()
    assert "code" not in extra
    assert extra["geometry_frame"] == r.frame.to_dict()
    assert extra["frame_rule"] == "representative" and extra["frame_method"] == "mser5"
    assert extra["md"] == r.md.to_dict() and extra["substitutions"] == [r.substitutions[0].to_dict()]
    assert (extra["code_version_source"], extra["code_module"], extra["code_build"]) == \
        ("banner", "QuantumESPRESSO/7.4.1", "MPP")
    assert extra["vacuum_A"] == 15.0
    with pytest.raises(TypeError):
        hash(r)


def test_run_record_rules():
    with pytest.raises(ValueError, match="^R2: "):
        RunRecord(code="qe", calc_type="OPT", material_id="")
    with pytest.raises(ValueError):
        RunRecord(code="", calc_type="OPT", material_id="m")
    with pytest.raises(ValueError):
        RunRecord(code="qe", calc_type="OPT", material_id="m", settings={"code": "crystal"})
    with pytest.raises(ValueError):
        RunRecord(code="qe", calc_type="OPT", material_id="m", settings={"md": {}})
    with pytest.raises(ValueError):
        RunRecord(code="qe", calc_type="OPT", material_id="m", code_version=CodeVersion("crystal", "23"))
    with pytest.raises(ValueError):
        RunRecord(code="qe", calc_type="OPT", material_id="m", name_tokens=(("material",),))


def test_run_record_round_trips_through_its_row():
    r = full_record()
    assert RunRecord.from_row(row_of(r)) == r
    assert RunRecord.from_row(json.loads(json.dumps(row_of(r)))) == r
    minimal = RunRecord(code="lammps", calc_type="MD", material_id="argon")
    assert RunRecord.from_row(row_of(minimal)) == minimal
    no_version = RunRecord(code="qe", calc_type="SP", material_id="m", code_version=CodeVersion("qe", None))
    assert RunRecord.from_row(row_of(no_version)) == no_version
    # a method_json written by a newer MACE is read with its unknown keys dropped
    row = row_of(r)
    row["method_json"] = canonical_json(dict(r.method.to_dict(), future_field=1))
    assert RunRecord.from_row(row) == r
    # through sqlite3.Row
    con = sqlite3.connect(":memory:")
    con.row_factory = sqlite3.Row
    row = row_of(r)
    con.execute("CREATE TABLE calculations (%s)" % ", ".join("%s TEXT" % k for k in row))
    con.execute("INSERT INTO calculations VALUES (%s)" % ", ".join("?" * len(row)), list(row.values()))
    assert RunRecord.from_row(con.execute("SELECT * FROM calculations").fetchone()) == r
    con.close()


def test_run_record_from_a_pre_migration_row():
    con = sqlite3.connect(":memory:")
    con.row_factory = sqlite3.Row
    con.execute("CREATE TABLE calculations (calc_id TEXT, material_id TEXT, calc_type TEXT, settings_json TEXT)")
    con.execute("INSERT INTO calculations VALUES ('c1', 'diamond', 'OPT', ?)",
                (json.dumps({"functional": "HSE06", "basis": "pob-TZVP-rev2"}),))
    con.execute("INSERT INTO calculations VALUES ('c2', 'graphene', 'SP', NULL)")
    a, b = [RunRecord.from_row(row) for row in con.execute("SELECT * FROM calculations ORDER BY calc_id")]
    con.close()
    assert (a.code, a.calc_type, a.material_id, a.method, a.code_version) == ("crystal", "OPT", "diamond", None, None)
    assert dict(a.settings) == {"functional": "HSE06", "basis": "pob-TZVP-rev2"} and dict(a.flags) == {}
    assert (b.code, b.material_id, dict(b.settings)) == ("crystal", "graphene", {})


# --- selection (§11) ------------------------------------------------------------------------------

from mace.core.calc_types import KINDS  # noqa: E402
from mace.core.selection import AXES, SOURCES, OfferContext, PartialSelection, resolve_code, selection_of  # noqa: E402


def test_axes_and_sources():
    assert AXES == ("code", "method", "calc_type", "dimensionality", "ensemble")
    assert SOURCES == ("structure", "run", "deck")


def test_resolve_code_precedence():
    step, spec, folder, site = {"code": "qe"}, {"code": "lammps", "execution": {"code": "lammps"}}, \
        {"code": "ase"}, {"code": "xtb"}
    assert resolve_code(step, spec, folder, site) == ("qe", "step")
    assert resolve_code(None, spec, folder, site) == ("ase", "folder")
    assert resolve_code({}, spec, None, site) == ("xtb", "site")
    assert resolve_code(None, spec, None, None) == ("crystal", "default")
    assert resolve_code(None, None, None, None) == ("crystal", "default")
    # empty strings count as missing
    assert resolve_code({"code": ""}, None, {"code": "  "}, {"code": "qe"}) == ("qe", "site")
    assert resolve_code({"code": None}, None, {"code": ""}, {"code": ""}) == ("crystal", "default")
    # the spec level reads nothing until the v2 spec key exists (PX-K): "spec" is unreachable in 1.1.7
    origins = {resolve_code(a, s, b, c)[1]
               for a in (None, {}, {"code": "qe"}) for b in (None, {"code": "ase"}) for c in (None, {"code": "x"})
               for s in (None, {}, {"code": "lammps"}, {"defaults": {"code": "qe"}}, spec)}
    assert "spec" not in origins and origins == {"step", "folder", "site", "default"}


def test_partial_selection_frozen_with_without_complete():
    p = PartialSelection(code="qe", method="PBE")
    with pytest.raises(dataclasses.FrozenInstanceError):
        p.code = "x"
    q = p.with_("calc_type", "SP").with_("dimensionality", 3)
    assert (q.calc_type, q.dimensionality, p.calc_type) == ("SP", 3, None)
    assert q.complete() and not p.complete()
    assert q.without("method").method is None and not q.without("method").complete()
    md = q.with_("calc_type", "MD")
    assert not md.complete() and md.with_("ensemble", "nvt").complete()
    assert not q.with_("calc_type", "OTP").complete()              # an unknown kind is never complete
    b = q.with_("kind", "mof")
    assert b.extra["kind"] == "mof" and b.without("kind").extra == {} and q.extra == {}
    with pytest.raises(ValueError):
        PartialSelection(dimensionality=4)
    with pytest.raises(ValueError):
        PartialSelection(ensemble="nvp")
    with pytest.raises(TypeError):
        hash(p)


def test_as_mapping_method_class_from_extra_and_axes_win():
    p = PartialSelection(code="qe", method="PBE", calc_type="SP", dimensionality=2,
                         extra={"method_class": "dft", "code": "x", "kind": "slab"})
    m = p.as_mapping()
    assert m["axis:method_class"] == "dft" and m["axis:code"] == "qe" and m["axis:kind"] == "slab"
    assert m["axis:ensemble"] is None and m["axis:dimensionality"] == 2
    assert PartialSelection().as_mapping() == {"axis:code": None, "axis:method": None, "axis:calc_type": None,
                                               "axis:dimensionality": None, "axis:ensemble": None,
                                               "axis:method_class": None}


def test_offer_context():
    ctx = OfferContext(versions={"qe": "7.4.1"}, site_features={"qe": frozenset({"libxc"})}, source="run",
                       acknowledged=frozenset({"mace-off"}), charge=1, spin_mode="closed")
    assert ctx.versions["qe"] == "7.4.1" and isinstance(ctx.versions, MappingProxyType)
    with pytest.raises(TypeError):
        hash(ctx)
    for bad in ({"source": "cif"}, {"spin_mode": "up"}, {"charge": 1.0}, {"n_unpaired": -1},
                {"corrections": ("gCP",)}, {"include_dev": "yes"}):
        with pytest.raises(ValueError):
            OfferContext(**bad)


def test_selection_of_explicit_arguments_win_and_none_keeps_ctx():
    ctx = OfferContext(charge=3, n_unpaired=1, spin_mode="2c", dispersion="D3ZERO",
                       corrections=frozenset({"SRB"}), structure=structure_with(0), versions={"qe": "7.4.1"})
    sel, out = selection_of("qe", "SP", None, None, ctx)
    assert sel == PartialSelection(code="qe", calc_type="SP")
    assert (out.charge, out.n_unpaired, out.spin_mode, out.dispersion, out.corrections) == \
        (3, 1, "2c", "D3ZERO", frozenset({"SRB"}))
    assert out.structure == ctx.structure and dict(out.versions) == {"qe": "7.4.1"}
    s = structure_with(2, charge=-1, n_unpaired=0)
    intent = Intent(method=dft("PBE", "GGA", dispersion="D3BJ", corrections=("gCP",)), spin_mode="closed")
    sel, out = selection_of("qe", "SP", s, intent, ctx)
    assert (sel.method, sel.dimensionality, sel.ensemble) == ("PBE", 2, None)
    assert (out.structure, out.charge, out.n_unpaired, out.spin_mode, out.dispersion, out.corrections) == \
        (s, -1, 0, "closed", "D3BJ", frozenset({"gCP"}))
    _, out = selection_of("qe", "SP", s, Intent(charge=2, n_unpaired=2), ctx)
    assert (out.charge, out.n_unpaired, out.spin_mode, out.dispersion) == (2, 2, "collinear", "D3ZERO")
    _, out = selection_of("qe", "SP", None, None)
    assert out == OfferContext()
    # the ensemble only for a time-evolving kind; an unknown kind never raises
    md_intent = Intent(method=UFF, md=MDIntent())
    assert selection_of("lammps", "MD", None, md_intent)[0].ensemble == "nvt"
    assert selection_of("lammps", "SP", None, md_intent)[0].ensemble is None
    assert selection_of("lammps", "OTP", None, md_intent)[0].calc_type == "OTP"


ENSEMBLE_INTENTS = {"nvt": MDIntent(), "npt": MDIntent(ensemble="npt", pressure_gpa=0.0001),
                    "nve": MDIntent(ensemble="nve")}


def intent_with(method_name, ensemble):
    method = UFF if method_name == "UFF" else dft(method_name, "GGA")
    return Intent(method=method, md=None if ensemble is None else ENSEMBLE_INTENTS[ensemble])


def test_selection_of_round_trip_over_complete_selections():
    cases = 0
    for kind in KINDS.values():
        for d in range(4):
            methods_ = ["UFF"] if kind.domain == "classical" else ["PBE", "HSE06"]
            ensembles = sorted(ENSEMBLE_INTENTS) if kind.time_evolution else [None]
            for method_name, ens in itertools.product(methods_, ensembles):
                S = PartialSelection(code="lammps" if kind.domain == "classical" else "qe", method=method_name,
                                     calc_type=kind.name, dimensionality=d, ensemble=ens)
                assert S.complete()
                got = selection_of(S.code, S.calc_type, structure_with(S.dimensionality),
                                   intent_with(S.method, S.ensemble))[0]
                assert got == S
                cases += 1
    assert cases == 16 * 4 * 2 + 4 * 3                # 13 kinds at F_P3; + COOP, XFAC, SPOLBP (V1-P456)
    assert any(k.time_evolution for k in KINDS.values()) and any(not k.time_evolution for k in KINDS.values())


# --- handoff types (§12) --------------------------------------------------------------------------

from mace.core.handoff import HANDOFF_STATUS, MAGMOM_SOURCES, Ask, HandoffVerdict, IntentMapping  # noqa: E402

FREQ_ASK = Ask("freq_geometry", "Reoptimize the geometry with the child's method first?",
               ("reoptimize", "direct"), "reoptimize")


def test_handoff_vocabularies_and_ask():
    assert MAGMOM_SOURCES == ("mulliken", "site_moments", "input", "user", "none")
    assert HANDOFF_STATUS == ("ok", "geometry_only", "ask", "refused")
    answered = dataclasses.replace(FREQ_ASK, answered="direct")
    assert Ask.from_dict(json.loads(json.dumps(answered.to_dict()))) == answered
    assert hash(FREQ_ASK) != hash(answered)
    for bad in ({"default": "maybe"}, {"answered": "maybe"}, {"choices": ()}, {"choices": ["a"]}, {"id": ""}):
        with pytest.raises(ValueError):
            dataclasses.replace(FREQ_ASK, **bad)


def test_intent_mapping():
    sub = Substitution("functional", "HSESOL3C", "HSEsol", "base", "HSESOL3C becomes its base functional HSEsol in QE")
    im = IntentMapping(Intent(method=dft("HSEsol", "hybrid")), (sub,), ("basis",), notes=("k-mesh recomputed",))
    assert IntentMapping.from_dict(json.loads(json.dumps(im.to_dict()))) == im
    with pytest.raises(ValueError):
        IntentMapping(Intent(), [sub], ())
    with pytest.raises(ValueError):
        IntentMapping(None, (), ())


@pytest.mark.parametrize("kwargs", [
    {"status": "maybe"},
    {"status": "ok", "refusals": (Refusal("no"),)},
    {"status": "refused"},
    {"status": "ask"},
    {"status": "ask", "asks": (dataclasses.replace(FREQ_ASK, answered="direct"),)},
    {"status": "ok", "asks": (FREQ_ASK,)},
    {"status": "geometry_only", "asks": (FREQ_ASK,)},
])
def test_h0_violations_raise(kwargs):
    with pytest.raises(ValueError, match="^H0: "):
        HandoffVerdict(**kwargs)


def test_h0_valid_verdicts():
    HandoffVerdict("ok")
    HandoffVerdict("ok", asks=(dataclasses.replace(FREQ_ASK, answered="reoptimize"),))
    HandoffVerdict("geometry_only", not_carried=("force field",))
    HandoffVerdict("ask", asks=(FREQ_ASK,))
    HandoffVerdict("refused", refusals=(Refusal("x cannot seed y", category="handoff"),), asks=(FREQ_ASK,))


def test_handoff_verdict_json_round_trip():
    frame = FrameChoice(rule=FrameRule("representative"), indices=(12,), discarded=10, method="mser5",
                        stats={"potential_energy_ev": -55.5}, notes=())
    v = HandoffVerdict(
        "refused", structure=structure_with(2, charge=1),
        intent=Intent(method=dft("HSEsol", "hybrid", dispersion="D3"), charge=1,
                      kmesh=KMesh(grid=(6, 6, 1), pbc=(True, True, False), spacing=0.15, rule="spacing:0.15")),
        kmesh=KMesh(grid=(6, 6, 1), pbc=(True, True, False)), notes=("k-mesh recomputed",),
        substitutions=(Substitution("basis", "def2-mSVP", None, "dropped", refusal.BASIS_DROPPED, warning=True),),
        not_carried=("basis",), refusals=(Refusal("QE does not run 1D (it runs: 2D, 3D)", axis="dimensionality",
                                                  value=1, code="qe", category="handoff", fix="SP@crystal"),),
        asks=(FREQ_ASK,), inserts=("SP@crystal",), frame=frame)
    back = HandoffVerdict.from_dict(json.loads(json.dumps(v.to_dict())))
    assert back == v
    assert HandoffVerdict.from_dict(HandoffVerdict("ok").to_dict()) == HandoffVerdict("ok")


# --- static checks over all of mace/core (C1, C2, C3a, C8; README §9 item 11) ---------------------

CORE_DIR = Path(REPO_ROOT) / "mace" / "core"
CORE_FILES = sorted(CORE_DIR.glob("*.py"))
C2_STRINGS = ("SLAB", "POLYMER", "MOLECULE", "SHRINK", "GUESSP", ".d12", ".f9")
P2_A3_MODULES = ("refusal", "dynamics", "methods", "intent", "calculation", "run", "selection", "handoff")


class _Imports(ast.NodeVisitor):
    def __init__(self):
        self.stack, self.found = [], []          # found: (module name, enclosing function or None, line)

    def visit_FunctionDef(self, node):
        self.stack.append(node.name)
        self.generic_visit(node)
        self.stack.pop()

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Import(self, node):
        for alias in node.names:
            self.found.append((alias.name, self.stack[-1] if self.stack else None, node.lineno))

    def visit_ImportFrom(self, node):
        self.found.append((node.module or "", self.stack[-1] if self.stack else None, node.lineno))


def test_every_p2_a3_module_exists():
    names = {p.stem for p in CORE_FILES}
    assert set(P2_A3_MODULES) <= names


@pytest.mark.parametrize("path", CORE_FILES, ids=lambda p: p.name)
def test_c1_module_level_imports_are_stdlib_or_core(path):
    visitor = _Imports()
    visitor.visit(ast.parse(path.read_text(encoding="utf-8")))
    bad = []
    for module, func, line in visitor.found:
        root = module.split(".")[0]
        if root == "ase":
            if func not in ("to_ase", "from_ase"):
                bad.append("%s:%d ase outside Structure.to_ase/from_ase" % (path.name, line))
            continue
        if func is not None:
            continue
        if root in sys.stdlib_module_names or root == "__future__":
            continue
        if module == "mace.core" or module.startswith("mace.core."):
            continue
        if module == "mace.constants" and path.name == "units.py":
            continue
        bad.append("%s:%d module-level import of %s" % (path.name, line, module))
    assert not bad, bad


def test_c2_crystal_strings_only_on_the_dim_labels_line():
    hits = []
    for path in CORE_FILES:
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if any(s in line for s in C2_STRINGS):
                if not (path.name == "dimensionality.py" and line.startswith("DIM_LABELS = ")):
                    hits.append("%s:%d" % (path.name, n))
    assert not hits, hits


def test_c3a_no_asdict_or_astuple():
    hits = ["%s:%d" % (p.name, n) for p in CORE_FILES
            for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1)
            if re.search(r"\bas(dict|tuple)\b", line)]
    assert not hits, hits


def test_c8_default_code_defined_only_in_run():
    defined = []
    for path in CORE_FILES:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            targets = node.targets if isinstance(node, ast.Assign) else \
                [node.target] if isinstance(node, ast.AnnAssign) else []
            if any(isinstance(t, ast.Name) and t.id == "DEFAULT_CODE" for t in targets):
                defined.append(path.name)
    assert defined == ["run.py"]
    assert run_mod.DEFAULT_CODE == "crystal"


def test_core_records_have_hand_written_json_round_trips():
    """C5: every P2-A3 record that is stored has to_dict/from_dict."""
    from mace.core import calculation, dynamics, handoff, intent, run, selection
    for cls in (Refusal, Choice, dynamics.Reservoir, dynamics.BiasSpec, dynamics.MDIntent, MethodDescriptor,
                Substitution, LadderMatch, intent.Intent, calculation.CalculationSpec, run.Artifact, run.RunHandle,
                run.RunFacts, run.FermiLevel, run.CodeVersion, handoff.Ask, handoff.IntentMapping,
                handoff.HandoffVerdict):
        assert callable(getattr(cls, "to_dict", None)) and callable(getattr(cls, "from_dict", None)), cls
        assert dataclasses.fields(cls) and cls.__dataclass_params__.frozen, cls
    for cls in (selection.PartialSelection, selection.OfferContext, run.RunRecord):
        assert cls.__dataclass_params__.frozen, cls


class _ReprFloat(float):
    def __repr__(self):
        return "np.float64(%s)" % float.__repr__(self)


def test_c5_float_subclass_written_as_plain_json():
    r = RunRecord(code="qe", calc_type="SP", material_id="m", settings={"vacuum_A": _ReprFloat(15.5)},
                  flags={"weight": _ReprFloat(0.25)})
    assert canonical_json(r.settings_json_additions()) == '{"vacuum_A":15.5}'
    assert r.to_columns()["flags_json"] == '{"weight":0.25}'


def test_c3b_numpy_scalars_rejected_bare_and_coerced_by_named_constructors():
    np = pytest.importorskip("numpy")
    with pytest.raises(ValueError, match="^M1: "):
        MDIntent(temperature_k=np.float64(300.0))
    with pytest.raises(ValueError, match="^M1: "):
        MDIntent(steps=np.int64(10))
    m = MDIntent.from_dict({"temperature_k": np.float64(300.0), "steps": np.int64(10), "seed": np.int64(1)})
    assert type(m.temperature_k) is float and type(m.steps) is int and type(m.seed) is int
    with pytest.raises(ValueError):
        Intent(charge=np.int64(1))
    assert Intent.from_dict({"charge": np.int64(1)}).charge == 1
