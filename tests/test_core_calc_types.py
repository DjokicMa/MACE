"""mace.core.calc_types: the calculation-kind table and the CRYSTAL views it must reproduce.

Part 1 (P1-A, W4): the table equals today's ``CALC_TYPES`` (CORE CK1), every stage-derived view
equals today's literal copies, the intentional differences are pinned as data, MD has CK2's fields,
``register_kind`` refuses what CK4 refuses, and ``base_kind`` agrees with ``site.base_calc_type``
except where the table is larger on purpose (TAU). Part 2 (P1-D, W6) adds the plan-golden property
test of ``base_kind``.

Only light modules are imported. ``mace/workflow/engine.py`` (numpy, pyarrow, ase, the database)
and ``mace/gui/setup.py`` (it inserts ``Crystal_d12``/``Crystal_d3`` into ``sys.path``) are read
with ``ast``. Literals are found by content, never by line: W5 re-binds them to the core views, and
a name whose assignment is no longer a literal must reference ``mace.core.calc_types`` instead.
"""

import ast
import dataclasses
from pathlib import Path

import pytest

from mace.core import calc_types as ct
from mace.core.calc_types import KINDS, CalcKind, base_kind, get_kind, kinds, register_kind

from mace import completion_checker, examples_suite
from mace.cluster import totals
from mace.properties import inventory
from mace.submission import resources_suggest, site
from mace.utils import calc_detection
from mace.workflow import spec
from mace.workflow.common import constants as wc

REPO = Path(__file__).resolve().parents[1]
ENGINE = REPO / "mace" / "workflow" / "engine.py"
GUI_SETUP = REPO / "mace" / "gui" / "setup.py"
CORE_REF = "calc_types"


def _names(seq):
    return tuple(k.name for k in seq)


ELECTRONIC = _names(kinds(domains={"electronic"}))


def _stage(*stages):
    return tuple(k.name for k in kinds(domains={"electronic"}) if k.stage in stages)


SCF = _stage("scf")
MODULE = _stage("module")
SCF_MODULE = _stage("scf", "module")
PROPERTIES = _stage("properties")
OPTIONAL = frozenset(k.name for k in KINDS.values() if k.optional)

# The intentional differences (CORE CK1 "named views"): set relations to KINDS, and each view's own
# order pinned as a literal tuple. P1-B1/P1-B2 (W5) keep these values when they re-bind the views.
SETUP_ONLY_REGULAR = frozenset({"PHONOPY"})
SETUP_ONLY_PROPERTIES = frozenset({"CHARGE", "POTENTIAL"})
SETUP_REGULAR_ORDER = ("SP", "OPT", "FREQ", "ELASTIC", "EOS", "QHA", "CPHF", "PHONOPY")
SETUP_PROPERTIES_ORDER = ("BAND", "DOSS", "TRANSPORT", "CHARGE", "POTENTIAL", "CHARGE+POTENTIAL", "ORBITALS",
                          "COOP", "XFAC", "SPOLBP")
GUI_SETUP_CALC_TYPES = {"cif2d12": ("OPT", "SP", "FREQ"), "opt2d12": ("SP", "OPT", "FREQ"),
                        "opt2d3": SETUP_PROPERTIES_ORDER}
BUCKET_EXTRA = frozenset({"PROPERTIES"})
BUCKET_ORDER = ("OPT", "SP", "FREQ", "BAND", "DOSS", "TRANSPORT", "CHARGE+POTENTIAL", "ORBITALS", "COOP", "XFAC", "SPOLBP",
                "PROPERTIES", "ELASTIC", "EOS", "QHA", "CPHF")
EXAMPLES_EXTRA = frozenset({"PHONON_BAND", "PHONON_DOS"})
EXAMPLES_ORDER = ("OPT", "SP", "FREQ", "BAND", "DOSS", "TRANSPORT", "CHARGE+POTENTIAL", "ORBITALS", "COOP", "XFAC", "SPOLBP",
                  "PHONON_BAND", "PHONON_DOS", "ELASTIC", "EOS", "QHA", "CPHF")
INVENTORY_ORDER = ("OPT", "SP", "FREQ", "BAND", "DOSS", "TRANSPORT", "CHARGE+POTENTIAL", "ORBITALS", "COOP", "XFAC", "SPOLBP",
                   "ELASTIC", "EOS", "QHA", "CPHF")
NOT_A_RESOURCE_TYPE = frozenset({"TAU"})       # in KINDS, not in site.RESOURCE_TYPES (P1-D decides)

STAGES_EXPECTED = {
    "OPT": "scf", "SP": "scf", "FREQ": "scf",
    "ELASTIC": "module", "EOS": "module", "QHA": "module", "CPHF": "module",
    "BAND": "properties", "DOSS": "properties", "TRANSPORT": "properties",
    "CHARGE+POTENTIAL": "properties", "ORBITALS": "properties", "COOP": "properties", "XFAC": "properties",
    "SPOLBP": "properties",
    "TAU": "external", "MD": "dynamics",
}


@pytest.fixture
def reset_kinds():
    yield
    ct._reset_test_kinds()


# --- the table (CK1, CK2) ---------------------------------------------------------------------

def test_table_order_is_calc_types_then_md():
    assert tuple(KINDS)[:16] == tuple(wc.CALC_TYPES)
    assert tuple(KINDS) == tuple(wc.CALC_TYPES) + ("MD",)
    assert ELECTRONIC == tuple(wc.CALC_TYPES)


@pytest.mark.parametrize("name", list(wc.CALC_TYPES))
def test_each_crystal_kind_matches_calc_types(name):
    k, row = KINDS[name], wc.CALC_TYPES[name]
    assert k.name == name
    assert k.title == row["name"]
    assert k.depends_on == tuple(row["depends_on"])
    assert k.produces == frozenset(row["generates"]) and set(row["generates"]) == k.produces
    assert k.optional is (name in wc.OPTIONAL_CALC_TYPES)
    assert (k.domain, k.time_evolution, k.role) == ("electronic", False, "calc")      # CK1
    assert k.valid_method_classes == frozenset()
    assert k.input_suffix is None
    assert k.stage == STAGES_EXPECTED[name]


def test_md_has_ck2_fields():
    md = get_kind("MD")
    assert md == CalcKind(name="MD", stage="dynamics", depends_on=(),
                          produces=frozenset({"trajectory", "thermo_series"}), optional=False,
                          domain="classical", time_evolution=True,
                          valid_method_classes=frozenset({"forcefield", "mlip", "semiempirical"}), role="calc",
                          title="Molecular Dynamics")
    assert md.input_suffix is None


def test_no_mc_and_no_model_task_in_production():
    assert "MC" not in KINDS
    assert all(k.role == "calc" for k in KINDS.values())
    assert kinds(role="model_task") == ()
    assert [k.name for k in KINDS.values() if k.domain != "electronic"] == ["MD"]


def test_every_core_kind_has_no_input_suffix():
    assert all(k.input_suffix is None for k in KINDS.values())


def test_kinds_filters():
    assert "MD" not in _names(kinds(domains={"electronic"}))
    assert _names(kinds(domains={"classical"})) == ("MD",)
    assert _names(kinds(domains="classical")) == ("MD",)
    assert _names(kinds()) == tuple(KINDS)
    with pytest.raises(ValueError):
        kinds(role="nope")
    with pytest.raises(ValueError):
        kinds(domains={"quantum"})


def test_every_production_entry_passes_check_kind():
    known = {}
    for name, k in KINDS.items():
        ct._check_kind(k, test=False, known=known)
        known[name] = k


def test_kinds_is_read_only():
    with pytest.raises(TypeError):
        KINDS["X"] = KINDS["OPT"]
    with pytest.raises(TypeError):
        del KINDS["OPT"]


def test_get_kind_unknown_names_the_known_kinds():
    with pytest.raises(KeyError) as e:
        get_kind("OTP")
    msg = str(e.value)
    assert "OTP" in msg and all(n in msg for n in KINDS)


def test_calc_kind_is_frozen_hashable_and_to_dict_holds_every_field():
    k = get_kind("BAND")
    with pytest.raises(dataclasses.FrozenInstanceError):
        k.name = "X"
    assert hash(k) == hash(get_kind("BAND"))
    assert len({k, get_kind("BAND"), get_kind("DOSS")}) == 2
    d = k.to_dict()
    assert set(d) == {f.name for f in dataclasses.fields(CalcKind)}
    assert d["depends_on"] == ["SP", "OPT"] and d["produces"] == ["band_structure"]
    assert d["valid_method_classes"] == [] and d["input_suffix"] is None
    assert get_kind("CPHF").to_dict()["produces"] == ["dielectric_tensor", "polarizability"]
    assert all(type(v) in (str, bool, list, type(None)) for v in d.values())


def test_calc_kind_freezes_sequences():
    k = CalcKind(name="X", stage="scf", depends_on=["OPT"], produces={"a"},
                 valid_method_classes=["forcefield"])
    assert k.depends_on == ("OPT",) and type(k.produces) is frozenset
    assert type(k.valid_method_classes) is frozenset
    hash(k)


# --- the stage-derived views equal today's values, in order --------------------------------

def test_scf_and_module_view():
    assert SCF_MODULE == tuple(wc.D12_CALC_TYPES) == site.SCF_TYPES == inventory.SCF


def test_module_view():
    assert MODULE == tuple(wc.MODULE_STEP_TYPES)


def test_scf_view():
    assert SCF == tuple(spec.D12_TYPES)


def test_properties_view():
    assert PROPERTIES == tuple(wc.D3_CALC_TYPES) == site.PROP_TYPES \
        == tuple(calc_detection.PROPERTY_CALC_TYPES)
    assert site.RESOURCE_TYPES == SCF_MODULE + PROPERTIES
    # a plan's properties steps are its own view (spec.PLAN_D3_TYPES): Setup's properties groups in Setup's
    # order, the kinds plus Setup's CHARGE and POTENTIAL groups
    assert tuple(spec.D3_TYPES) == SETUP_PROPERTIES_ORDER
    assert set(spec.D3_TYPES) - set(PROPERTIES) == SETUP_ONLY_PROPERTIES


def test_optional_view():
    assert OPTIONAL == frozenset(wc.OPTIONAL_CALC_TYPES)
    assert len(OPTIONAL) == 14 and OPTIONAL == frozenset(ELECTRONIC) - {"OPT", "SP"}


def _references_core(source: str, node: ast.AST) -> bool:
    return CORE_REF in ast.unparse(node) or "mace.core.calc_types" in source \
        or "from mace.core import calc_types" in source


def _module_assignment(tree, name):
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return node.value
    return None


def test_engine_literals_by_content():
    source = ENGINE.read_text()
    tree = ast.parse(source)
    names = set(KINDS)
    prop_set, matched = set(PROPERTIES), {"properties": 0, "optional": 0}
    for node in ast.walk(tree):
        if not isinstance(node, (ast.List, ast.Tuple, ast.Set)) or not node.elts:
            continue
        if not all(isinstance(e, ast.Constant) and isinstance(e.value, str) for e in node.elts):
            continue
        vals = [e.value for e in node.elts]
        if not set(vals) <= names:
            continue
        if set(vals) == prop_set:
            assert tuple(vals) == PROPERTIES, f"engine.py:{node.lineno}"
            matched["properties"] += 1
        elif set(vals) == OPTIONAL:
            assert isinstance(node, ast.Set), f"engine.py:{node.lineno}"
            matched["optional"] += 1
    print(f"engine.py literals equal to a core view: {matched}")
    value = _module_assignment(tree, "OPTIONAL_CALC_TYPES")
    assert value is not None
    try:
        literal = ast.literal_eval(value)
    except ValueError:
        assert _references_core(source, value)
    else:
        assert frozenset(literal) == OPTIONAL


def test_gui_setup_calc_types_pinned():
    source = GUI_SETUP.read_text()
    value = _module_assignment(ast.parse(source), "CALC_TYPES")
    assert value is not None
    try:
        literal = ast.literal_eval(value)
    except ValueError:
        assert _references_core(source, value)
        return
    assert literal == GUI_SETUP_CALC_TYPES
    assert set(literal["opt2d3"]) == set(PROPERTIES) | SETUP_ONLY_PROPERTIES
    assert set(literal["cif2d12"]) == set(literal["opt2d12"]) == set(SCF)


# --- the intentional differences (set relations; each order pinned) -----------------------

def test_setup_calc_groups():
    groups = {g[0]: tuple(t[0] for t in g[3]) for g in wc.SETUP_CALC_GROUPS}
    assert tuple(groups) == ("regular", "properties")
    assert groups["regular"] == SETUP_REGULAR_ORDER
    assert groups["properties"] == SETUP_PROPERTIES_ORDER
    assert set(groups["regular"]) == set(SCF_MODULE) | SETUP_ONLY_REGULAR
    assert set(groups["properties"]) == set(PROPERTIES) | SETUP_ONLY_PROPERTIES


def test_completion_buckets():
    keys = tuple(completion_checker.CALC_TYPE_TO_BUCKET)
    assert keys == BUCKET_ORDER
    assert set(keys) == (set(ELECTRONIC) - {"TAU"}) | BUCKET_EXTRA


def test_examples_suite_calc_types():
    assert tuple(examples_suite.CALC_TYPES) == EXAMPLES_ORDER
    assert set(examples_suite.CALC_TYPES) == (set(ELECTRONIC) - {"TAU"}) | EXAMPLES_EXTRA


def test_inventory_calc_types():
    assert tuple(inventory.CALC_TYPES) == INVENTORY_ORDER
    assert set(inventory.CALC_TYPES) == set(ELECTRONIC) - {"TAU"}


def test_no_crystal_view_contains_md():
    views = [wc.CALC_TYPES, wc.D12_CALC_TYPES, wc.MODULE_STEP_TYPES, wc.D3_CALC_TYPES,
             wc.OPTIONAL_CALC_TYPES, spec.D12_TYPES, spec.D3_TYPES, site.RESOURCE_TYPES,
             calc_detection.PROPERTY_CALC_TYPES, completion_checker.CALC_TYPE_TO_BUCKET,
             examples_suite.CALC_TYPES, inventory.CALC_TYPES, inventory.SCF,
             SETUP_REGULAR_ORDER + SETUP_PROPERTIES_ORDER]
    for g in wc.SETUP_CALC_GROUPS:
        views.append(tuple(t[0] for t in g[3]))
    assert not any("MD" in v for v in views)


# --- register_kind (CK4) and _check_kind --------------------------------------------------

def _kind(**kw):
    base = dict(name="ZZTEST", stage="scf")
    base.update(kw)
    return CalcKind(**base)


def test_register_kind_requires_test(reset_kinds):
    with pytest.raises(ValueError, match="^CK4: "):
        register_kind(_kind())
    assert "ZZTEST" not in KINDS


def test_register_kind_refuses_duplicate(reset_kinds):
    with pytest.raises(ValueError, match="^CK4: .*OPT"):
        register_kind(_kind(name="OPT"), test=True)


def test_register_kind_refuses_unknown_dependency(reset_kinds):
    with pytest.raises(ValueError, match="^CK4: .*NOPE"):
        register_kind(_kind(depends_on=("OPT", "NOPE")), test=True)


def test_register_kind_refuses_self_dependency(reset_kinds):
    with pytest.raises(ValueError, match="^CK4: "):
        register_kind(_kind(depends_on=("ZZTEST",)), test=True)


@pytest.mark.parametrize("field,value", [("domain", "quantum"), ("role", "helper"),
                                          ("stage", "nowhere"), ("input_suffix", ".in")])
def test_register_kind_refuses_bad_fields(reset_kinds, field, value):
    with pytest.raises(ValueError, match="^CK4: "):
        register_kind(_kind(**{field: value}), test=True)
    assert "ZZTEST" not in KINDS


@pytest.mark.parametrize("kw", [dict(name=""), dict(name="lower"), dict(name=7), dict(stage=""),
                                dict(depends_on="OPT"), dict(optional=1), dict(time_evolution="yes"),
                                dict(title=None)])
def test_check_kind_refuses_malformed_fields(kw):
    with pytest.raises(ValueError, match="^CK4: "):
        ct._check_kind(_kind(**kw), test=True)


def test_check_kind_time_evolution_needs_classical_in_production():
    k = _kind(name="AIMD", stage="dynamics", time_evolution=True)          # domain electronic
    with pytest.raises(ValueError, match="^CK4: .*classical"):
        ct._check_kind(k, test=False)
    ct._check_kind(k, test=True)                                          # waived for tests


def test_check_kind_production_rules():
    with pytest.raises(ValueError, match="^CK3: "):
        ct._check_kind(_kind(role="model_task"), test=False)
    with pytest.raises(ValueError, match="^CK2: "):
        ct._check_kind(_kind(name="MC", stage="dynamics", domain="classical", time_evolution=True),
                       test=False)


def test_test_mc_kind_registers_and_is_reset():
    mc = CalcKind(name="MC", stage="dynamics", domain="classical", time_evolution=True,
                  produces=frozenset({"trajectory"}), title="Monte Carlo")
    try:
        register_kind(mc, test=True)
        assert get_kind("MC") is mc and tuple(KINDS)[-1] == "MC"
        assert "MC" in _names(kinds(domains={"classical"}))
        assert "MC" not in _names(kinds(domains={"electronic"}))
        assert base_kind("mc2") == "MC"
        tm = _kind(name="ZZTASK", stage="dynamics", role="model_task", depends_on=("MC",))
        register_kind(tm, test=True)
        assert _names(kinds(role="model_task")) == ("ZZTASK",)
        assert "ZZTASK" not in _names(kinds())
    finally:
        ct._reset_test_kinds()
    assert "MC" not in KINDS and "ZZTASK" not in KINDS
    assert tuple(KINDS) == tuple(wc.CALC_TYPES) + ("MD",)


# --- base_kind -------------------------------------------------------------------------------

@pytest.mark.parametrize("name", site.RESOURCE_TYPES)
def test_base_kind_agrees_with_site(name):
    for label in (name, name.lower(), name + "2", " " + name + "10 "):
        assert base_kind(label) == site.base_calc_type(label) == name


@pytest.mark.parametrize("label", ["", None, "XYZ", "7"])
def test_base_kind_none(label):
    assert base_kind(label) is None


def test_base_kind_pinned_differences():
    for name in NOT_A_RESOURCE_TYPE:
        assert base_kind(name) == name and site.base_calc_type(name) is None
    assert set(KINDS) - set(site.RESOURCE_TYPES) == NOT_A_RESOURCE_TYPE | {"MD"}
    assert base_kind("md3") == "MD" and site.base_calc_type("MD") is None


# --- part 2 (P1-D, W6): base_kind behind the legacy rules ---
# base_kind is the one normalization; site.base_calc_type and resources_suggest.base_type are its
# views over the types with a [resources.<TYPE>] table (TAU and MD give None), and totals._base_type
# keeps the label's own text when it is not a kind. Each keeps its 1.1.6 answer.

# the 1.1.6 SCF_TYPES + PROP_TYPES (site.py:167-168, resources_suggest.py:99-100 at v1.1.6),
# copied from the 1.1.6 source text, not derived from the table
_REF_TYPES_116 = ("OPT", "SP", "FREQ", "ELASTIC", "EOS", "QHA", "CPHF",
                  "BAND", "DOSS", "TRANSPORT", "CHARGE+POTENTIAL", "ORBITALS")


def _ref_site(name):
    # v1.1.6 mace/submission/site.py:529-533 base_calc_type
    t = str(name or "").strip().upper().rstrip("0123456789")
    return t if t in _REF_TYPES_116 else None


def _ref_rs(name):
    # v1.1.6 mace/submission/resources_suggest.py:168-170 base_type
    t = str(name or "").strip().upper().rstrip("0123456789")
    return t if t in _REF_TYPES_116 else None


def _ref_totals(t):
    # v1.1.6 mace/cluster/totals.py:177-179 _base_type
    t = (t or "").upper()
    return t.rstrip("0123456789") or t


# Every step label of the plan goldens: the workflow_sequence, calc_type and calculation_type
# strings in the artifacts of golden items 5 and 16 (scanned on the P1-D runs). Without the run
# caches, test_plan_golden_labels_cover_the_plan_sources rebuilds the set from its sources.
PLAN_GOLDEN_LABELS = ("BAND", "CHARGE+POTENTIAL", "CPHF", "DOSS", "ELASTIC", "EOS", "FREQ", "OPT",
                      "OPT2", "OPT3", "ORBITALS", "QHA", "SP", "SP2", "TAU", "TRANSPORT")


def _variants(label):
    return (label, label.lower(), label + "2", label + "10")


def _item16_custom_sequences():
    tree = ast.parse((REPO / "tests" / "corpus_golden" / "item_16.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "CUSTOM":
            return [ast.literal_eval(v.elts[0]) for v in node.value.values]
    raise AssertionError("tests/corpus_golden/item_16.py has no CUSTOM")


def test_plan_golden_labels_cover_the_plan_sources():
    assert PLAN_GOLDEN_LABELS == tuple(sorted(set(PLAN_GOLDEN_LABELS)))
    labels = {s for seq in wc.WORKFLOW_TEMPLATES.values() for s in seq}
    labels |= {s for seq in _item16_custom_sequences() for s in seq}
    labels.add("TAU")              # the engine inserts it before an auto-tau TRANSPORT (tau_step.insert_tau)
    assert labels == set(PLAN_GOLDEN_LABELS), (
        "extend PLAN_GOLDEN_LABELS and rerun part 2 for the new labels: "
        f"new {sorted(labels - set(PLAN_GOLDEN_LABELS))}, gone {sorted(set(PLAN_GOLDEN_LABELS) - labels)}")


@pytest.mark.parametrize("label", PLAN_GOLDEN_LABELS)
def test_base_kind_behind_the_legacy_rules(label):
    for v in _variants(label):
        assert base_kind(v) == totals._base_type(v)
        if label in NOT_A_RESOURCE_TYPE:
            assert site.base_calc_type(v) is None and resources_suggest.base_type(v) is None
        else:
            assert base_kind(v) == site.base_calc_type(v) == resources_suggest.base_type(v)


_PADDED = tuple(" " + label + "10 " for label in PLAN_GOLDEN_LABELS)
_INPUTS_116 = (tuple(v for label in PLAN_GOLDEN_LABELS for v in _variants(label)) + _PADDED
               + tuple(label.title() for label in PLAN_GOLDEN_LABELS)
               + ("", None, "7", "123", "XYZ", "PHONOPY", "CHARGE", "POTENTIAL", "PROPERTIES", "DOS",
                  "MD", "md3", "TAU2", "OPT_2", "BAND_SOC"))


def test_legacy_rules_equal_116():
    padded = {}
    for x in _INPUTS_116:
        assert site.base_calc_type(x) == _ref_site(x), x
        assert resources_suggest.base_type(x) == _ref_rs(x), x
        if totals._base_type(x) != _ref_totals(x):
            padded[x] = totals._base_type(x)
    # the one listed difference: a whitespace-padded kind label now gives its kind
    assert padded == {x: base_kind(x) for x in _PADDED}
    assert totals._base_type(" OPT10 ") == "OPT" and _ref_totals(" OPT10 ") == " OPT10 "


def _function(path, name):
    tree = ast.parse((REPO / path).read_text())
    return next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)


def _calls(fn, test):
    return [n for n in ast.walk(fn) if isinstance(n, ast.Call) and test(n.func)]


@pytest.mark.parametrize("path,name,rstrips", [("mace/submission/site.py", "base_calc_type", 0),
                                               ("mace/submission/resources_suggest.py", "base_type", 0),
                                               ("mace/cluster/totals.py", "_base_type", 1)])
def test_legacy_rules_call_base_kind(path, name, rstrips):
    fn = _function(path, name)
    assert _calls(fn, lambda f: isinstance(f, ast.Name) and f.id == "_base_kind")
    assert len(_calls(fn, lambda f: isinstance(f, ast.Attribute) and f.attr == "rstrip")) == rstrips


def test_test_kind_reaches_totals_not_site():
    mc = CalcKind(name="MC", stage="dynamics", domain="classical", time_evolution=True,
                  produces=frozenset({"trajectory"}), title="Monte Carlo")
    try:
        register_kind(mc, test=True)
        assert totals._base_type("mc2") == "MC"
        assert site.base_calc_type("mc2") is None and resources_suggest.base_type("mc2") is None
    finally:
        ct._reset_test_kinds()
    assert "MC" not in KINDS
