"""mace.core.options: OptionSpec, When, Constraints and the defaults records (CODES.md §8-§9).

The local checks (S2, the local parts of S3 and S4, S5, C3b) one case each, freezing (C3), the
dict and canonical JSON round trips of every record (C5), the tagged defaults, and the ``When``
semantics over ``tests/data/when_cases.json``, the fixture P8-G's JavaScript renderer shares.
"""

import copy
import dataclasses
import json
import pickle
from pathlib import Path
from types import MappingProxyType

import pytest

from mace.core import options as op
from mace.core.identity import canonical_json
from mace.core.options import (CTX_REFS, DEVIATION_KINDS, NO_MANUAL_DEFAULT, ORIGINS, SCOPES, TYPES,
                               WHEN_OPS, Constraints, DefaultRule, Deviation, ManualDefault,
                               OptionSpec, ResolvedDefault, When, all_, any_, axis, field, not_)

CASES = json.loads((Path(__file__).parent / "data" / "when_cases.json").read_text())

RULE = DefaultRule(setting="scf.energy_tol", tiered=True)


def _spec(**kw):
    base = dict(key="scf.energy_tol", type="float", default=RULE)
    base.update(kw)
    return OptionSpec(**base)


def _json_round_trip(record):
    text = canonical_json(record.to_dict())
    back = type(record).from_dict(json.loads(text))
    assert back == record
    assert canonical_json(back.to_dict()) == text
    return text


# --- vocabularies ---------------------------------------------------------------------------

def test_vocabularies():
    assert SCOPES == ("generic", "method", "code", "builder")
    assert TYPES == ("bool", "int", "float", "str", "choice", "dynamic_choice", "matrix3i", "triple_i",
                     "vec3f", "elements", "text", "file", "material", "refs", "atoms", "element_map",
                     "site_map", "orderings", "seed", "range")
    assert set(WHEN_OPS) == {"eq", "in", "not", "all", "any", "set", "true", "lt", "le", "gt", "ge"}
    assert CTX_REFS == ("ctx:has_parent", "ctx:parent_code", "ctx:source")
    assert DEVIATION_KINDS == ("none", "switch", "factor", "mace_choice")
    assert ORIGINS == ("user", "parent", "parent-mapped", "deviation", "manual", "policy", "none")


def test_no_manual_default_is_a_stable_singleton():
    assert repr(NO_MANUAL_DEFAULT) == "NO_MANUAL_DEFAULT"
    assert copy.copy(NO_MANUAL_DEFAULT) is NO_MANUAL_DEFAULT
    assert copy.deepcopy(NO_MANUAL_DEFAULT) is NO_MANUAL_DEFAULT
    assert pickle.loads(pickle.dumps(NO_MANUAL_DEFAULT)) is NO_MANUAL_DEFAULT
    with pytest.raises(TypeError):
        canonical_json(NO_MANUAL_DEFAULT)


# --- OptionSpec local checks ----------------------------------------------------------------

def test_minimal_spec_and_defaults():
    s = _spec()
    assert (s.scope, s.record, s.required, s.advanced, s.cli_flag) == ("generic", True, False, False, None)
    assert s.constraints == Constraints()
    assert hash(s) == hash(_spec())


@pytest.mark.parametrize("kw,rule", [
    (dict(type="number"), "S2"),
    (dict(scope="global"), "S2"),
    (dict(type="choice"), "S2"),                                            # choice without choices
    (dict(type="str", choices=("a", "b")), "S2"),                           # choices on a non-choice
    (dict(type="dynamic_choice"), "S2"),                                    # no choices_fn
    (dict(type="str", choices_fn="mod:fn"), "S2"),                          # choices_fn on a non-dynamic
    (dict(type="choice", choices=("a", "b"), choice_labels=("A",)), "S2"),  # labels length
    (dict(key=""), "S2"),
    (dict(depends_on="scf.max_cycles"), "S2"),
    (dict(required="yes"), "S2"),
    (dict(constraints={"min": 0}), "S2"),
    (dict(visible_when=lambda m: True), "S3"),
    (dict(visible_when={"op": "true", "ref": "ctx:has_parent"}), "S3"),
    (dict(default=1e-7), "S4"),                                             # generic literal
    (dict(scope="method", default="PBE"), "S4"),
    (dict(scope="code", default=0), "S4"),
    (dict(record=False), "S4"),                                             # DefaultRule unrecorded
    (dict(key="md.seed", type="seed", default=None, record=False), "S5"),
    (dict(cli_flag="md-steps"), "S2"),
    (dict(cli_flag="--MD"), "S2"),
    (dict(cli_flag="--md_steps"), "S2"),
    (dict(cli_flag="--"), "S2"),
    (dict(scope="builder", default={1, 2}), "C5"),                          # not a JSON value
])
def test_option_spec_local_errors(kw, rule):
    with pytest.raises(ValueError, match=f"^{rule}: "):
        _spec(**kw)


def test_cli_flag_form():
    assert _spec(cli_flag="--md-steps").cli_flag == "--md-steps"
    assert _spec(cli_flag="--k2-mesh").cli_flag == "--k2-mesh"


def test_default_rule_with_record_false_raises_but_none_default_may_be_unrecorded():
    with pytest.raises(ValueError, match="^S4: "):
        _spec(record=False)
    assert _spec(default=None, record=False).record is False


def test_builder_literal_defaults_are_frozen():
    r = OptionSpec(key="scan.range", type="range", scope="builder",
                   default={"min": 0.0, "max": 1.0, "step": 0.1})
    assert isinstance(r.default, MappingProxyType)
    with pytest.raises(TypeError):
        r.default["min"] = 2.0
    with pytest.raises(TypeError):
        hash(r)
    m = OptionSpec(key="supercell.matrix", type="matrix3i", scope="builder",
                   default=[[2, 0, 0], [0, 2, 0], [0, 0, 1]])
    assert m.default == ((2, 0, 0), (0, 2, 0), (0, 0, 1))
    hash(m)
    e = OptionSpec(key="magmom.initial", type="element_map", scope="builder", default={"Fe": 4.0})
    assert dict(e.default) == {"Fe": 4.0}


def test_choices_are_frozen():
    s = _spec(key="md.thermostat", type="choice", choices=["langevin", "nose-hoover"],
              default=DefaultRule(setting="md.thermostat"))
    assert s.choices == ("langevin", "nose-hoover")


def test_seed_spec():
    s = OptionSpec(key="md.seed", type="seed", default=DefaultRule(setting="md.seed"))
    assert s.record is True


def test_visible_when_accepts_a_when():
    w = field("tube.kind").eq("chiral")
    assert callable(w)
    s = OptionSpec(key="tube.n", type="int", scope="builder", default=6, visible_when=w)
    assert s.visible_when is w
    assert OptionSpec.from_dict(s.to_dict()) == s


# --- Constraints (C3b) ----------------------------------------------------------------------

@pytest.mark.parametrize("kw", [dict(min=True), dict(max="1"), dict(step=float("nan")),
                                dict(min_items=1.0), dict(max_items=True), dict(max_length=-1),
                                dict(syntax="xyz"), dict(item_type="complex"), dict(suffixes=".cif"),
                                dict(suffixes=(1,))])
def test_constraints_errors(kw):
    with pytest.raises(ValueError, match="^(C3b|S2): "):
        Constraints(**kw)


def test_constraints_refuse_numpy_scalars():
    numpy = pytest.importorskip("numpy")
    with pytest.raises(ValueError, match="^C3b: "):
        Constraints(min=numpy.float64(1))
    with pytest.raises(ValueError, match="^C3b: "):
        Constraints(max_items=numpy.int64(2))


def test_constraints_freeze_and_round_trip():
    c = Constraints(min=0, max=1.5, step=0.5, suffixes=[".cif", ".xyz"], syntax="smiles", item_type="float")
    assert c.suffixes == (".cif", ".xyz")
    hash(c)
    _json_round_trip(c)
    _json_round_trip(Constraints())


# --- When construction (S3 local part) ------------------------------------------------------

@pytest.mark.parametrize("kw", [
    dict(op="equals", ref="field:x", value=1),
    dict(op="eq", ref="x", value=1),                         # no prefix
    dict(op="eq", ref="field:", value=1),                    # empty name
    dict(op="eq", ref="", value=1),
    dict(op="true", ref="ctx:has_parnt"),                    # A8
    dict(op="eq", ref="field:x", value=[1]),                 # A1: eq with a list
    dict(op="eq", ref="field:x", value={"a": 1}),
    dict(op="in", ref="field:x", value=([1],)),              # A1: non-scalar item
    dict(op="in", ref="field:x", value="OPT"),               # in takes a tuple
    dict(op="lt", ref="field:x", value="5"),
    dict(op="lt", ref="field:x", value=True),
    dict(op="lt", ref="field:x"),
    dict(op="eq", ref="field:x", value=float("inf")),
    dict(op="set", ref="field:x", value=1),
    dict(op="all", ref="field:x", parts=(When("set", "field:x"),)),
    dict(op="all"),
    dict(op="any", parts=()),
    dict(op="not", parts=(When("set", "field:a"), When("set", "field:b"))),
    dict(op="eq", ref="field:x", value=1, parts=(When("set", "field:x"),)),
    dict(op="all", parts=(lambda m: True,)),
])
def test_when_local_errors(kw):
    with pytest.raises(ValueError, match="^S3: "):
        When(**kw)


def test_when_refuses_numpy_values():
    numpy = pytest.importorskip("numpy")
    with pytest.raises(ValueError, match="^S3: "):
        When("eq", "field:x", numpy.float64(1.0))


def test_when_is_hashable_and_freezes_in_values():
    w = When("in", "axis:calc_type", ["OPT", "SP"])
    assert w.value == ("OPT", "SP")
    assert hash(w) == hash(When("in", "axis:calc_type", ("OPT", "SP")))


def test_helpers_build_the_constructor_form():
    assert axis("calc_type").in_("OPT", "MD") == When("in", "axis:calc_type", ("OPT", "MD"))
    assert axis("calc_type").in_(["OPT", "MD"]) == When("in", "axis:calc_type", ("OPT", "MD"))
    assert field("tube.kind").eq("chiral") == When("eq", "field:tube.kind", "chiral")
    assert field("x").set() == When("set", "field:x")
    assert field("x").true() == When("true", "field:x")
    for name in ("lt", "le", "gt", "ge"):
        assert getattr(field("n"), name)(3) == When(name, "field:n", 3)
    a, b = field("a").set(), field("b").set()
    assert all_(a, b) == When("all", parts=(a, b))
    assert any_(a, b) == When("any", parts=(a, b))
    assert not_(a) == When("not", parts=(a,))


def test_codes_section_11_sample_json():
    w = axis("calc_type").in_("OPT", "SP")
    assert w.to_json() == {"op": "in", "ref": "axis:calc_type", "value": ["OPT", "SP"]}
    assert field("x").set().to_json() == {"op": "set", "ref": "field:x"}
    assert not_(field("x").set()).to_json() == {"op": "not", "parts": [{"op": "set", "ref": "field:x"}]}


def test_when_from_json_refuses_unknown_keys():
    with pytest.raises(ValueError, match="^S3: "):
        When.from_json({"op": "set", "ref": "field:x", "vale": 1})


# --- When semantics: the shared fixture --------------------------------------------------------

def test_when_cases_cover_every_op_and_ref_kind():
    ids = [c["id"] for c in CASES]
    assert len(ids) == len(set(ids))

    def ops(w):
        yield w["op"], w.get("ref", "")
        for p in w.get("parts", []):
            yield from ops(p)
    seen = [o for c in CASES for o in ops(c["when"])]
    assert {o for o, _ in seen} == set(WHEN_OPS)
    assert {r.split(":")[0] for _, r in seen if r} == {"axis", "field", "ctx"}
    missing = {c["when"]["op"] for c in CASES
               if c["when"].get("ref") and c["when"]["ref"] not in c["mapping"]}
    assert missing >= set(WHEN_OPS) - {"all", "any", "not"}


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_when_case(case):
    w = When.from_json(case["when"])
    assert w(case["mapping"]) is case["expect"]
    assert When.from_json(w.to_json()) == w
    assert w.to_json() == case["when"]
    assert json.loads(canonical_json(w.to_json())) == case["when"]


# --- DefaultRule, Deviation, ManualDefault, ResolvedDefault ------------------------------------

@pytest.mark.parametrize("setting", ["", "scf", "SCF.energy_tol", "scf.", "scf energy", ".scf.x", "scf..x"])
def test_default_rule_setting_form(setting):
    with pytest.raises(ValueError, match="^S4: "):
        DefaultRule(setting=setting)


def test_default_rule_fields():
    assert DefaultRule(setting="md.analysis.mser_batch").setting == "md.analysis.mser_batch"
    with pytest.raises(ValueError, match="^S4: "):
        DefaultRule(setting="kmesh.density", tiered=1)
    with pytest.raises(ValueError, match="^S4: "):
        DefaultRule(setting="kmesh.density", policy="")
    assert DefaultRule(setting="kmesh.density", policy="scf_density").policy == "scf_density"


def test_deviation_keyword_only():
    d = Deviation(setting="scf.energy_tol", kind="factor", factor=0.1)
    assert (d.calc_kind, d.tier, d.value) == ("*", "*", None)
    with pytest.raises(TypeError):
        Deviation("scf.energy_tol", "*", "*", "factor")
    assert [f.name for f in dataclasses.fields(Deviation)] == [
        "setting", "calc_kind", "tier", "kind", "value", "factor", "reason", "source"]


@pytest.mark.parametrize("kw", [
    dict(kind="scale", factor=0.1),
    dict(kind="factor"),
    dict(kind="factor", factor=0),
    dict(kind="factor", factor=-1.0),
    dict(kind="factor", factor=float("inf")),
    dict(kind="factor", factor=True),
    dict(kind="factor", factor=0.1, value=1),
    dict(kind="switch"),
    dict(kind="mace_choice"),
    dict(kind="switch", value=True, factor=2.0),
    dict(kind="none", value=1),
    dict(kind="none", calc_kind=""),
    dict(kind="none", setting="scf"),
])
def test_deviation_errors(kw):
    base = dict(setting="scf.energy_tol")
    base.update(kw)
    with pytest.raises(ValueError, match="^(S4|C3b): "):
        Deviation(**base)


def test_deviation_refuses_numpy_factor():
    numpy = pytest.importorskip("numpy")
    with pytest.raises(ValueError, match="^C3b: "):
        Deviation(setting="scf.energy_tol", kind="factor", factor=numpy.float64(0.1))


def test_switch_false_is_a_value():
    d = Deviation(setting="spin.polarized", kind="switch", value=False, calc_kind="OPT", tier="Tight")
    assert d.value is False


def test_resolved_default_origin():
    with pytest.raises(ValueError, match="^S4: "):
        ResolvedDefault(value=1, origin="guess")
    assert ResolvedDefault(value=[1, 2], origin="parent-mapped").value == (1, 2)


def test_manual_default_sentinel_and_round_trip():
    m = ManualDefault(value=NO_MANUAL_DEFAULT, units=None, native_key="conv_thr", citation="INPUT_PW conv_thr")
    assert m.to_dict()["value"] == {"no_manual_default": True}
    text = _json_round_trip(m)
    assert ManualDefault.from_dict(json.loads(text)).value is NO_MANUAL_DEFAULT
    _json_round_trip(ManualDefault(value=1e-6, units="Ry", native_key="conv_thr", citation="INPUT_PW conv_thr"))


# --- round trips (C5) and the tagged defaults (A6) -------------------------------------------

def test_tagged_defaults():
    rule = _spec()
    assert rule.to_dict()["default"] == {"rule": {"setting": "scf.energy_tol", "tiered": True, "policy": None}}
    rng = OptionSpec(key="scan.range", type="range", scope="builder",
                     default={"min": 0.0, "max": 1.0, "step": 0.1})
    assert rng.to_dict()["default"] == {"literal": {"min": 0.0, "max": 1.0, "step": 0.1}}
    back = OptionSpec.from_dict(json.loads(canonical_json(rng.to_dict())))
    assert isinstance(back.default, MappingProxyType) and not isinstance(back.default, DefaultRule)
    assert back == rng
    assert _spec(default=None).to_dict()["default"] is None
    with pytest.raises(ValueError, match="^S4: "):
        OptionSpec.from_dict(dict(_spec().to_dict(), default={"setting": "scf.energy_tol"}))


SPECS = [
    _spec(),
    _spec(default=None, required=True, advanced=True, cli_flag="--energy-tol", prompt="SCF energy tolerance?",
          label="Energy tolerance", section="SCF", units="eV", help="Total-energy change between cycles",
          depends_on=("scf.max_cycles",), constraints=Constraints(min=0.0, max=1.0)),
    OptionSpec(key="md.thermostat", type="choice", choices=("langevin", "nose-hoover"),
               choice_labels=("Langevin", "Nose-Hoover"), default=DefaultRule(setting="md.thermostat"),
               visible_when=all_(axis("calc_type").eq("MD"), not_(When("true", "ctx:has_parent")))),
    OptionSpec(key="qe.pseudo_family", type="dynamic_choice", scope="code", choices_fn="mace.codes.qe:families",
               check_fn="mace.codes.qe:check_family"),
    OptionSpec(key="scan.range", type="range", scope="builder", default={"min": 0, "max": 1.5, "step": 0.5},
               constraints=Constraints(item_type="float")),
    OptionSpec(key="supercell.matrix", type="matrix3i", scope="builder", default=[[2, 0, 0], [0, 2, 0], [0, 0, 1]]),
    OptionSpec(key="input.file", type="file", scope="builder", constraints=Constraints(suffixes=(".cif",))),
    OptionSpec(key="md.seed", type="seed", default=DefaultRule(setting="md.seed")),
]


@pytest.mark.parametrize("spec", SPECS, ids=[s.key for s in SPECS])
def test_option_spec_round_trip(spec):
    d = spec.to_dict()
    # UX-1: an empty choice_groups is left out of to_dict, so older JSON reads unchanged; F456-79: adds_elements False
    # is left out too (only an element map that may add elements writes it), so every existing spec dict is unchanged
    assert set(d) | ({"choice_groups"} if not spec.choice_groups else set()) | (
        {"adds_elements"} if not spec.adds_elements else set()) | (
        {"grayed_reason"} if not spec.grayed_reason else set()) == {f.name for f in dataclasses.fields(OptionSpec)}
    if spec.visible_when is not None:
        assert d["visible_when"] == spec.visible_when.to_json()
    _json_round_trip(spec)


@pytest.mark.parametrize("record", [
    RULE, DefaultRule(setting="kmesh.density", policy="scf_density"),
    Deviation(setting="scf.energy_tol", kind="factor", factor=0.1, calc_kind="OPT", tier="Tight",
              reason="tighter SCF", source="DEFAULTS_DEVIATIONS.md"),
    Deviation(setting="spin.polarized", kind="switch", value=True),
    Deviation(setting="md.thermostat", kind="mace_choice", value={"name": "langevin", "damping_fs": 100.0}),
    Deviation(setting="scf.max_cycles", kind="none"),
    ResolvedDefault(value=1e-7, origin="deviation", note="pw.x default 1e-6 Ry x MACE's factor 0.1"),
    ResolvedDefault(value={"Fe": 4.0}, origin="user"),
    ResolvedDefault(value=None, origin="none"),
    Constraints(min_items=1, max_items=3),
    When("ge", "field:md.steps", 100),
], ids=lambda r: type(r).__name__)
def test_record_round_trip(record):
    _json_round_trip(record)


def test_options_imports_only_identity():
    import ast
    tree = ast.parse(Path(op.__file__).read_text())
    mods = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            mods.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            mods.add(node.module)
    assert {m for m in mods if m.startswith("mace")} == {"mace.core.identity"}
    assert not {"argparse", "json", "numpy"} & mods
