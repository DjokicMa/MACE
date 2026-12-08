"""The workflow-side calc-type views (P1-B1, W5) equal their 1.1.6 values, plus the types 1.1.7 adds
(COOP: marked where it is listed).

After the re-bind, ``tests/test_core_calc_types.py`` compares the table with views built from the
table, so it cannot catch a drift. This file pins the 1.1.6 values as literals (copied from the
1.1.6 text of ``mace/workflow/common/constants.py``), pins the re-bound state of ``constants.py``,
``spec.py`` and ``engine.py``, and pins the engine literals that deliberately stay.

Only light modules are imported; ``mace/workflow/engine.py`` is read with ``ast``.
"""

import ast
from collections import Counter
from pathlib import Path

import pytest

from mace.core import calc_types as ct
from mace.workflow import spec
from mace.workflow.common import constants as wc

REPO = Path(__file__).resolve().parents[1]
ENGINE = REPO / "mace" / "workflow" / "engine.py"
KIND_NAMES = {"OPT", "SP", "FREQ", "BAND", "DOSS", "TRANSPORT", "TAU", "CHARGE+POTENTIAL", "ELASTIC",
              "EOS", "QHA", "CPHF", "ORBITALS", "COOP", "XFAC", "SPOLBP"}

_BASE_CALC_TYPES = {
    "OPT": {
        "name": "Geometry Optimization",
        "depends_on": [],
        "generates": ["optimized_geometry"],
    },
    "SP": {
        "name": "Single Point Energy",
        "depends_on": ["OPT"],
        "generates": ["wavefunction"],
    },
    "FREQ": {
        "name": "Frequency Calculation",
        "depends_on": ["OPT"],
        "generates": ["frequencies", "ir_intensities"],
    },
    "BAND": {
        "name": "Band Structure",
        "depends_on": ["SP", "OPT"],
        "generates": ["band_structure"],
    },
    "DOSS": {
        "name": "Density of States",
        "depends_on": ["SP", "OPT"],
        "generates": ["dos"],
    },
    "TRANSPORT": {
        "name": "Transport Properties",
        "depends_on": ["SP", "OPT"],
        "generates": ["conductivity", "seebeck_coefficient"],
    },
    "TAU": {
        "name": "Relaxation Time (deformation potentials)",
        "depends_on": ["SP"],
        "generates": ["relaxation_time"],
    },
    "CHARGE+POTENTIAL": {
        "name": "Charge Density & Potential",
        "depends_on": ["SP", "OPT"],
        "generates": ["charge_density", "electrostatic_potential"],
    },
    "ELASTIC": {
        "name": "Elastic Constants (ELASTIC)",
        "depends_on": ["OPT", "SP"],
        "generates": ["elastic_constants"],
    },
    "EOS": {
        "name": "Equation of State (EOS)",
        "depends_on": ["OPT", "SP"],
        "generates": ["equation_of_state"],
    },
    "QHA": {
        "name": "Quasi-Harmonic Approximation (QHA)",
        "depends_on": ["OPT", "SP"],
        "generates": ["thermal_expansion"],
    },
    "CPHF": {
        "name": "Dielectric Response (CPHF)",
        "depends_on": ["OPT", "SP"],
        "generates": ["polarizability", "dielectric_tensor"],
    },
    "ORBITALS": {
        "name": "Orbitals (Molden files)",
        "depends_on": ["SP", "OPT"],
        "generates": ["orbitals"],
    },
    # new in 1.1.7 (the bonding populations, opt2d3's type 8)
    "COOP": {
        "name": "Bonding Populations (COOP/COHP)",
        "depends_on": ["SP", "OPT"],
        "generates": ["bonding_populations"],
    },
    # new in 1.1.7 (the X-ray structure factors, opt2d3's type 9)
    "XFAC": {
        "name": "X-ray Structure Factors (XFAC)",
        "depends_on": ["SP", "OPT"],
        "generates": ["structure_factors"],
    },    # new in 1.1.7 (the spontaneous polarization, opt2d3's type 10)
    "SPOLBP": {
        "name": "Spontaneous Polarization (Berry phase)",
        "depends_on": ["SP", "OPT"],
        "generates": ["spontaneous_polarization"],
    },

}

_BASE_D12 = ["OPT", "SP", "FREQ", "ELASTIC", "EOS", "QHA", "CPHF"]
_BASE_MODULE = ("ELASTIC", "EOS", "QHA", "CPHF")
_BASE_D3 = ["BAND", "DOSS", "TRANSPORT", "CHARGE+POTENTIAL", "ORBITALS", "COOP", "XFAC", "SPOLBP"]
_BASE_OPTIONAL = ["BAND", "DOSS", "TRANSPORT", "CHARGE+POTENTIAL", "ORBITALS", "COOP", "XFAC", "SPOLBP", "FREQ", "TAU",
                  "ELASTIC", "EOS", "QHA", "CPHF"]
_BASE_SETUP_REQUIREMENT = {
    "SP": "structure", "OPT": "structure", "FREQ": "structure",
    "ELASTIC": "run", "EOS": "run", "QHA": "run", "CPHF": "run", "PHONOPY": "run", "BAND": "run",
    "DOSS": "run", "TRANSPORT": "run", "CHARGE": "run", "POTENTIAL": "run", "CHARGE+POTENTIAL": "run",
    "ORBITALS": "run", "COOP": "run", "XFAC": "run", "SPOLBP": "run",
}

# the engine literals that stay (subsets or other rules, not copies of a view)
_ENGINE_STAYS = Counter({
    ("List", ("OPT", "SP", "FREQ")): 3,
    ("Tuple", ("OPT", "SP", "FREQ", "TAU")): 1,
    ("List", ("OPT", "SP")): 1,
    ("Tuple", ("OPT", "SP")): 2,
    ("List", ("SP", "OPT")): 2,
    ("List", ("BAND", "DOSS")): 2,
    ("List", ("FREQ", "BAND", "DOSS")): 1,
    ("List", ("OPT", "SP", "BAND", "DOSS", "FREQ", "TRANSPORT", "ORBITALS", "COOP", "XFAC", "SPOLBP")): 1,
    ("List", ("OPT", "SP", "BAND", "DOSS", "FREQ")): 1,
    ("Tuple", ("FREQ", "QHA")): 1,      # the steps freq_rod_group applies to (a chain's FREQ and QHA decks)
})
# where the engine reads a plan's properties types: self._d3_types() (spec.PLAN_D3_TYPES), at the sites that
# read D3_CALC_TYPES before CHARGE and POTENTIAL became plan steps
_D3_LOADS = Counter({
    "generate_property_calculation": 1, "_check_and_trigger_pending_calculations": 2,
    "_execute_workflow_step": 1, "_validate_property_templates": 1, "_find_dependency_in_sequence": 1,
    "_check_dependencies_met": 1,
    # PX-E (72f0da675): a CRYSTAL step inside a sampled-frame branch picks its generator by the same tuple
    "_write_in_branch": 1,
})


def _module_assign(path, name):
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    hits = [n for n in tree.body if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == name for t in n.targets)]
    assert len(hits) == 1, name
    return hits[0].value


def _is_literal(node):
    try:
        ast.literal_eval(node)
    except (ValueError, TypeError):
        return False
    return True


def _kind_literals(tree):
    out = []
    for n in ast.walk(tree):
        if isinstance(n, (ast.List, ast.Tuple, ast.Set)) and n.elts and all(
                isinstance(e, ast.Constant) and e.value in KIND_NAMES for e in n.elts):
            out.append((n, type(n).__name__, tuple(e.value for e in n.elts)))
    return out


# --- the 1.1.6 values ------------------------------------------------------------------------

def test_calc_types_equal_the_1_1_6_literal():
    assert wc.CALC_TYPES == _BASE_CALC_TYPES
    assert list(wc.CALC_TYPES) == list(_BASE_CALC_TYPES)
    for t, entry in wc.CALC_TYPES.items():
        assert isinstance(entry["depends_on"], list) and isinstance(entry["generates"], list), t
        assert entry["generates"] == _BASE_CALC_TYPES[t]["generates"], t
    assert wc.CALC_TYPES["CPHF"]["generates"] == ["polarizability", "dielectric_tensor"]
    assert wc.CALC_TYPES["BAND"]["depends_on"] is not wc.CALC_TYPES["DOSS"]["depends_on"]
    assert wc.CALC_TYPES["BAND"]["generates"] is not wc.CALC_TYPES["DOSS"]["generates"]


def test_views_equal_the_1_1_6_literals():
    for got, want, typ in ((wc.D12_CALC_TYPES, _BASE_D12, list), (wc.D3_CALC_TYPES, _BASE_D3, list),
                           (wc.OPTIONAL_CALC_TYPES, _BASE_OPTIONAL, list),
                           (wc.MODULE_STEP_TYPES, _BASE_MODULE, tuple),
                           (spec.D12_TYPES, ("OPT", "SP", "FREQ"), tuple),
                           # a plan's properties steps are opt2d3's types (CHARGE and POTENTIAL too: the route-parity
                           # defect D-6), so spec.D3_TYPES is spec.PLAN_D3_TYPES, opt2d3 --calc-type's choices
                           (spec.D3_TYPES, ("BAND", "DOSS", "TRANSPORT", "CHARGE", "POTENTIAL", "CHARGE+POTENTIAL",
                                            "ORBITALS", "COOP", "XFAC", "SPOLBP"), tuple)):
        assert got == want and type(got) is typ


def test_setup_requirement_equals_the_1_1_6_map():
    types = [t for group in wc.SETUP_CALC_GROUPS for t in _group_types(group)]
    assert set(types) == set(_BASE_SETUP_REQUIREMENT)
    for t in types:
        assert wc.setup_requirement(t) == _BASE_SETUP_REQUIREMENT[t], t


def _group_types(group):
    # a group is (title, [(menu number, type, label), ...]) or a similar row list; find the type names
    found = []

    def walk(x):
        if isinstance(x, str):
            if x in _BASE_SETUP_REQUIREMENT:
                found.append(x)
        elif isinstance(x, dict):
            for v in list(x.keys()) + list(x.values()):
                walk(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                walk(v)
    walk(group)
    return found


# --- the re-bound state ----------------------------------------------------------------------

@pytest.mark.parametrize("path,names", [
    (REPO / "mace" / "workflow" / "common" / "constants.py",
     ("CALC_TYPES", "D12_CALC_TYPES", "MODULE_STEP_TYPES", "D3_CALC_TYPES", "OPTIONAL_CALC_TYPES")),
    (REPO / "mace" / "workflow" / "spec.py", ("D12_TYPES", "D3_TYPES")),
])
def test_names_are_bound_to_the_core_table(path, names):
    assert "mace.core.calc_types" in path.read_text(encoding="utf-8")
    for name in names:
        assert not _is_literal(_module_assign(path, name)), name


def test_engine_census():
    tree = ast.parse(ENGINE.read_text(encoding="utf-8"))
    lits = _kind_literals(tree)
    props, optional = set(_BASE_D3), set(_BASE_OPTIONAL)
    assert not [(n.lineno, v) for n, _t, v in lits if set(v) == props or set(v) == optional]
    assert Counter((t, v) for _n, t, v in lits) == _ENGINE_STAYS
    assert "mace.core.calc_types" in ENGINE.read_text(encoding="utf-8")
    node = _module_assign(ENGINE, "OPTIONAL_CALC_TYPES")
    assert isinstance(node, ast.SetComp)
    value = eval(compile(ast.Expression(node), "<engine>", "eval"), {"_core_kinds": ct.kinds})
    assert isinstance(value, set) and value == set(_BASE_OPTIONAL)

    loads, kinds_loads = Counter(), Counter()

    def visit(node, func):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            func = node.name
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "_d3_types" \
                and isinstance(node.func.value, ast.Name) and node.func.value.id == "self":
            loads[func] += 1
        if isinstance(node, ast.Name) and node.id == "D3_CALC_TYPES" and isinstance(node.ctx, ast.Load):
            kinds_loads[func] += 1
        for child in ast.iter_child_nodes(node):
            visit(child, func)
    visit(tree, None)
    assert loads == _D3_LOADS
    assert kinds_loads == Counter()


# --- MD and later registrations stay out ------------------------------------------------------

def test_no_view_contains_md_and_later_kinds_do_not_enter():
    views = [wc.CALC_TYPES, wc.D12_CALC_TYPES, wc.D3_CALC_TYPES, wc.OPTIONAL_CALC_TYPES,
             wc.MODULE_STEP_TYPES, spec.D12_TYPES, spec.D3_TYPES]
    for v in views:
        assert "MD" not in v
    before = (list(wc.D3_CALC_TYPES), spec.D3_TYPES, dict(wc.CALC_TYPES))
    base = ct.get_kind("BAND")
    fake = ct.CalcKind(**{**{f.name: getattr(base, f.name) for f in __import__("dataclasses").fields(base)},
                          "name": "ZZTEST"})
    try:
        ct.register_kind(fake, test=True)
        assert (list(wc.D3_CALC_TYPES), spec.D3_TYPES, dict(wc.CALC_TYPES)) == before
    finally:
        ct._reset_test_kinds()
