"""Generated option surfaces (CODES §8-§11): one module turns a list of ``OptionSpec`` into argparse
flags, TUI prompts, GUI form JSON, an MCP JSON Schema and plan validation, all fed by
``validate_specs``, ``resolve_default`` and one value codec (``coerce``).

Public names that take a selection (``specs_for``, ``resolve_default``, ``validate``,
``validate_with_origins``, ``ask``, ``to_form_json``, ``to_mcp_schema``) raise ``LegacySchemaError``
for a code whose ``capabilities.schema`` is ``"legacy"`` (CRYSTAL keeps its own Setup path, CODES §12
A1). The names that take no selection (``add_arguments``, ``values_from_namespace``,
``tui_known_questions``, ``tui_answer_rules``, ``validate_specs``, ``coerce``,
``provenance_settings``) cannot tell the code; a legacy code never reaches them, because its
``option_specs`` is ``()`` and ``specs_for`` raises first.

Values. A resolved value is in ``spec.units`` (what every surface shows and a plan stores).
Canonical containers are frozen (``mace.core.identity.freeze``): ``matrix3i``, ``triple_i``,
``vec3f``, ``elements``, ``atoms`` and ``refs`` are tuples (the items of ``refs`` read-only
mappings); ``element_map``, ``site_map``, ``file`` and ``range`` are read-only mappings. ``_thaw`` turns them back
into lists and dicts at every JSON boundary. ``atoms`` are 0-based in a plan and 1-based on the CLI,
TUI, GUI and MCP surfaces.

Provenance (the ``write_input`` convention, CORE §9.2 note): ``CalculationSpec.settings`` holds
``validate()``'s values keyed by spec key and, under the one key ``"options"``, the map
``provenance_settings(validate_with_origins(...)[0], specs)["options"]`` (``{key: {"value",
"origin", "note"}}``), so a writer has the origins and notes at write time. The writer stores that
same map, after filling ``derived`` values, as ``RunRecord.settings["options"]``. Only the final
validation (plan, submit, write) passes ``draw_seed=True``.

Module level: stdlib, ``mace.core.*``, ``mace.codes`` and ``mace.codes.base`` only (CODES §1, L6).
``mace.calculations``, ``argparse``, ``secrets``, ``mace.utils`` and ``mace.gui.setup`` are imported
inside the functions that need them, and so is every ``choices_fn``/``check_fn`` target (S6).
"""

import dataclasses
import hashlib
import json
import math
import re
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from mace import codes as _registry
from mace.codes import base as _base
from mace.core import units as _units
from mace.core.calc_types import base_kind
from mace.core.identity import freeze
from mace.core.kmesh import POLICIES, KMesh, grid_from_spacing, policy_impl, reciprocal_lengths
from mace.core.options import (CTX_REFS, NO_MANUAL_DEFAULT, Constraints, DefaultRule, OptionSpec, ResolvedDefault,
                               When)
from mace.core.refusal import Choice, Refusal
from mace.core.selection import AXES, OfferContext, PartialSelection

__all__ = ["LegacySchemaError", "validate_specs", "resolve_default", "register_value_policy", "coerce",
           "validate", "validate_with_origins", "specs_for", "provenance_settings", "check_kmesh_spacing",
           "ask", "tui_known_questions", "tui_answer_rules", "add_arguments", "values_from_namespace",
           "to_form_json", "to_mcp_schema", "PromptLayout", "MergedQuestion", "GoBack", "banner_lines",
           "layout_regexes"]

SOURCES = ("cli", "gui", "mcp", "plan")
HOSTS = ("setup", "builder", "next", "workflow")
FORM_SCHEMA = "mace.optionform/1"
EXPERT_SECTION = {"id": "expert", "label": "Expert", "advanced": True}
BACK_HINT = "Type b to go back"
#: the sections whose specs form a code's key table (CODES §10.2 change; PQ-B2 §1.6-§1.8): ``ask`` skips them in
#: its Expert walk and reaches them through one key loop after it, ``provenance_settings`` records one only when it
#: is set, and an unknown ``<code>.<key>`` gets the backend's ``key_refusal`` text. Today QE's "pw.x keys"
#: (``mace.codes.qe.schema.KEY_SECTION``); another code's table adds its section id here.
KEY_TABLE_SECTIONS = frozenset({"pw_keys"})
#: the record note of a set key-table value (QE_PARITY.md §3.4 "Provenance")
EXPERT_OVERRIDE_NOTE = "expert override (not validated by MACE)"
#: a key-table entry that names a key a curated option sets (QE_PARITY.md §3.4 "Validation"; QE's R32)
OWN_OPTION = "set {key} through its own option ({flag})"
SEED_LIMIT = 2 ** 31

_HOST_AXES = {"setup": AXES + ("method_class",), "next": AXES + ("method_class",),
              "workflow": AXES + ("method_class",),
              "builder": AXES + ("method_class", "kind", "input_dimensionality")}
_BUILDER_RESERVED = ("path", "frame", "output", "cell", "frac", "numbers", "pbc")
_RESERVED_KEYS = ("options",)
_TARGET = re.compile(r"^[A-Za-z_]\w*(\.[A-Za-z_]\w*)*:[A-Za-z_]\w*$")
_PREFIXED = re.compile(r"^([a-z][a-z_]*):(\S+)$")
_POLICY_ALIASES = {"parent_is": "inheritance"}
_RANDOM_RECORDED = "random_recorded"
_TIER_SPEC = {"scf": "scf.tier", "opt": "opt.tier"}
_DEFAULT_TIER = "Standard"
_PAIRED = {"kmesh.spacing": "kmesh.grid"}        # a default=None generic spec kept only with its partner
_BACK = ("b", "back")
_BACK_TYPES = ("choice", "dynamic_choice", "int", "float", "seed", "bool")
_LISTING_MAX = 200

# cross-code values carried by map_intent (step 3): spec key -> attribute path of the child's Intent
_FROM_INTENT = {
    "spin.polarized": ("spin_polarized",),
    "kmesh.grid": ("kmesh", "grid"),
    "md.temperature": ("md", "temperature_k"),
    "md.timestep": ("md", "timestep_fs"),
    "md.steps": ("md", "steps"),
    "md.thermostat": ("md", "thermostat"),
    "md.friction": ("md", "friction_per_fs"),
    "md.seed": ("md", "seed"),
    "md.frame_stride": ("md", "stride"),
    "method.functional": ("method", "name"),
    "method.dispersion": ("method", "dispersion"),
}
_SUBSTITUTION_PART = {"kmesh.grid": "kmesh", "method.functional": "functional", "method.dispersion": "dispersion"}

# linear unit conversions (from the manual's units, to the spec's): mace.core.units names only (U2)
_CONVERSIONS: Dict[Tuple[str, str], Callable[[float], float]] = {
    ("Ry", "eV"): lambda x: x * _units.RY_TO_EV,
    ("Ha", "eV"): lambda x: x * _units.HARTREE_TO_EV,
    ("bohr", "Å"): lambda x: x * _units.BOHR_TO_ANGSTROM,
    ("Ha/bohr", "eV/Å"): lambda x: x * (_units.HARTREE_TO_EV / _units.BOHR_TO_ANGSTROM),
    ("Ry/bohr", "eV/Å"): lambda x: x * (_units.RY_TO_EV / _units.BOHR_TO_ANGSTROM),
    ("bar", "GPa"): _units.bar_to_gpa,
    ("kbar", "GPa"): lambda x: x * _units.KBAR_TO_GPA,
    ("ps", "fs"): lambda x: x * _units.PS_TO_FS,
    ("nm", "Å"): lambda x: x * _units.NM_TO_ANGSTROM,
    ("kJ/mol", "eV"): lambda x: x * _units.KJ_MOL_TO_EV,
}

_SYMBOLS = tuple((
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr "
    "Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb "
    "Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf "
    "Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og").split())
_BY_LOWER = {s.lower(): s for s in _SYMBOLS}

_VALUE_POLICIES: Dict[str, Callable[..., Any]] = {}
_CRYSTAL_REGEXES: Optional[List[Tuple[str, "re.Pattern"]]] = None


class LegacySchemaError(TypeError):
    """A generated surface was asked for a code that keeps its own Setup path (CODES §12 A1)."""


# --- small helpers -----------------------------------------------------------------------------

def _thaw(value: Any) -> Any:
    """Plain JSON form of a canonical value: tuples -> lists, mappings -> dicts (recursively)."""
    if isinstance(value, Mapping):
        return {k: _thaw(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_thaw(v) for v in value]
    return value


def _own_text(spec: OptionSpec) -> str:
    """A spec's own text: the first non-empty of prompt, label, help and key (S1's uniqueness check)."""
    return spec.prompt or spec.label or spec.help or spec.key


def _labels():
    from mace.codes import labels    # lazy: the presentation tables (UX-1)
    return labels


def _text(spec: OptionSpec, code: Optional[str] = None) -> str:
    """A spec's label on every surface (TUI, banner, form label, MCP title): ``labels.label`` (a generic key's row,
    the code's override first), else the spec's own text."""
    return _labels().label(spec, code)


_CODE_OF_LABEL: Dict[str, Optional[str]] = {}


def _code_for(label: str) -> Optional[str]:
    """The registered code whose label is ``label`` (the TUI prefix ``ask`` is given); None for none."""
    if label not in _CODE_OF_LABEL:
        found = None
        try:
            for name in _registry.names(include_hidden=True, include_dev=True):
                if _registry.entry(name).label == label:
                    found = name
                    break
        except Exception:  # boundary: an unloadable registry still prompts with the generic label
            found = None
        _CODE_OF_LABEL[label] = found
    return _CODE_OF_LABEL[label]


def _flag(spec: OptionSpec) -> str:
    return spec.cli_flag or "--" + spec.key.replace(".", "-").replace("_", "-")


def _mcp_name(spec: OptionSpec) -> str:
    return spec.key.replace(".", "_")


def _refs(when: Optional[When]) -> List[str]:
    if when is None:
        return []
    return [when.ref] if when.ref else [r for p in when.parts for r in _refs(p)]


def _backend(code: Optional[str]) -> Any:
    """The backend of ``code`` (None for no code); ``LegacySchemaError`` for a legacy-schema code."""
    if code is None:
        return None
    backend = _registry.get(code)
    if backend.capabilities.schema == "legacy":
        raise LegacySchemaError(f"{backend.label} keeps its own Setup path; generated forms are only for codes "
                                f"with option specs")
    return backend


def _label(backend: Any) -> str:
    return backend.label if backend is not None else "Builder"


def _deviations():
    from mace.calculations import deviations    # lazy: not on the guard's allow list for mace.codes
    return deviations


def _fmt(value: Any) -> str:
    if type(value) is float:
        return repr(value)
    return str(value)


def _setting_refusal(reason: str, key: str, code: Optional[str]) -> Refusal:
    return Refusal(reason, axis=key, code=code or "", category="setting")


# --- S1-S6 ---------------------------------------------------------------------------------------

def _known_policy(name: str) -> bool:
    return name in POLICIES or name in _POLICY_ALIASES or name == _RANDOM_RECORDED


def _crystal_regexes() -> List[Tuple[str, "re.Pattern"]]:
    """Every CRYSTAL Setup regex (``gui.setup.known_questions(mode)`` for each mode), compiled once."""
    global _CRYSTAL_REGEXES
    if _CRYSTAL_REGEXES is None:
        from mace.gui import setup as _setup  # lazy: the TUI paths only (stdlib and mace.core)
        out = []
        for mode in _setup.MODES:
            for rx in _setup.known_questions(mode):
                out.append((rx, re.compile(rx, re.I | re.S)))
        _CRYSTAL_REGEXES = out
    return _CRYSTAL_REGEXES


def validate_specs(specs: Sequence[OptionSpec], *, host: str = "setup", label: Optional[str] = None) -> None:
    """Raise ``ValueError("S<n>: ...")`` on the first cross-spec problem (CODES §8 S1, S3, S4, S6).

    With ``label`` (the TUI paths) also the collision check: no generated prompt may be matched by a
    CRYSTAL Setup regex (``S1``). Local checks (S2, S5, the local parts of S3/S4) are ``OptionSpec``'s.
    """
    if host not in _HOST_AXES:
        raise ValueError(f"S3: host must be one of {HOSTS}, not {host!r}")
    specs = tuple(specs)
    for s in specs:
        if not isinstance(s, OptionSpec):
            raise ValueError(f"S2: a spec list holds OptionSpec values only, not {s!r}")
    seen: Dict[str, Dict[str, str]] = {"key": {}, "flag": {}, "mcp": {}, "prompt": {}}

    def unique(kind: str, name: str, key: str, what: str) -> None:
        other = seen[kind].get(name)
        if other is not None:
            raise ValueError(f"S1: {key} and {other} have the same {what} {name!r}")
        seen[kind][name] = key

    for s in specs:
        unique("key", s.key, s.key, "key")
        if s.key in _RESERVED_KEYS:
            raise ValueError(f"S1: {s.key!r} is reserved (CalculationSpec.settings['options'] holds provenance)")
        if s.scope == "builder" and s.key in _BUILDER_RESERVED:
            raise ValueError(f"S1: builder key {s.key!r} is a reserved Builder tool argument")
        flags = [_flag(s)]
        if s.type == "bool":
            flags.append("--no-" + _flag(s)[2:])
        if s.type == "text":
            flags.append(_flag(s) + "-file")
        for f in flags:
            unique("flag", f, s.key, "CLI flag")
        unique("mcp", _mcp_name(s), s.key, "MCP name")
        if not asked_elsewhere(s):               # no generated prompt (the Magnetic order set, a grayed row)
            unique("prompt", _own_text(s).casefold(), s.key, "prompt")
    vocab = _HOST_AXES[host]
    keys = [s.key for s in specs]
    for i, s in enumerate(specs):
        earlier = set(keys[:i])
        for ref in _refs(s.visible_when):
            if ref.startswith("axis:"):
                if ref[5:] not in vocab:
                    raise ValueError(f"S3: {s.key}: axis {ref[5:]!r} is not in the {host} vocabulary {vocab}")
            elif ref.startswith("field:"):
                if ref[6:] not in earlier:
                    raise ValueError(f"S3: {s.key}: {ref!r} names no earlier field of the form")
            elif ref not in CTX_REFS:
                raise ValueError(f"S3: {s.key}: unknown ref {ref!r}")
        for dep in s.depends_on:
            if dep.startswith("axis:"):
                if dep[5:] not in vocab:
                    raise ValueError(f"S3: {s.key}: depends_on axis {dep[5:]!r} is not in the {host} vocabulary")
            elif dep not in keys:
                raise ValueError(f"S3: {s.key}: depends_on names no field {dep!r}")
    _no_cycle(specs)
    settings = None
    for s in specs:
        if isinstance(s.default, DefaultRule):
            if settings is None:
                settings = _deviations().SETTINGS
            rule = s.default
            if rule.setting not in settings:
                raise ValueError(f"S4: {s.key}: setting {rule.setting!r} is not in deviations.SETTINGS")
            if rule.tiered is not settings[rule.setting].tiered:
                raise ValueError(f"S4: {s.key}: tiered={rule.tiered} differs from SETTINGS[{rule.setting!r}]")
            if rule.policy is not None and not _known_policy(rule.policy):
                raise ValueError(f"S4: {s.key}: unknown policy {rule.policy!r}")
            _check_row_values(s.key, rule.setting)
        for name in ("choices_fn", "check_fn"):
            target = getattr(s, name)
            if target is not None and not _TARGET.match(target):
                raise ValueError(f"S6: {s.key}: {name} must be 'module.path:function', not {target!r}")
    if label is not None:
        _collision_check(specs, label)


def _no_cycle(specs: Sequence[OptionSpec]) -> None:
    graph = {s.key: [d for d in s.depends_on if not d.startswith("axis:")] for s in specs}
    state: Dict[str, int] = {}

    def visit(k: str, path: List[str]) -> None:
        if state.get(k) == 2:
            return
        if state.get(k) == 1:
            raise ValueError(f"S3: depends_on cycle {' -> '.join(path + [k])}")
        state[k] = 1
        for d in graph.get(k, ()):
            visit(d, path + [k])
        state[k] = 2

    for k in graph:
        visit(k, [])


def _check_row_values(key: str, setting: str) -> None:
    """Every ``policy:``/``<prefix>:`` value of the setting's rows names a known policy (S4)."""
    for row in _deviations().DEVIATIONS:
        if row.setting != setting or not isinstance(row.value, str):
            continue
        m = _PREFIXED.match(row.value)
        if m is None:
            continue
        prefix, name = m.groups()
        if prefix == "policy":
            if not _known_policy(name):
                raise ValueError(f"S4: {key}: the {setting} row names the unknown policy {name!r}")
        elif prefix != "hint" and prefix not in _VALUE_POLICIES:
            raise ValueError(f"S4: {key}: the {setting} row names the unknown value policy {prefix!r}")


# --- defaults (CODES §9) -------------------------------------------------------------------------

def register_value_policy(prefix: str, fn: Callable[..., Any]) -> None:
    """Register the resolver of deviation values ``"<prefix>:<name>"`` (``fn(name, spec, selection,
    ctx) -> value or ResolvedDefault``). PQ-A registers ``hint`` for ``basis.pw_cutoff``."""
    if not isinstance(prefix, str) or not re.match(r"^[a-z][a-z_]*$", prefix) or prefix == "policy":
        raise ValueError(f"a value-policy prefix is a lower-case word other than 'policy', not {prefix!r}")
    if not callable(fn):
        raise ValueError(f"the value policy {prefix!r} must be callable, got {fn!r}")
    _VALUE_POLICIES[prefix] = fn


def _numbers(value: Any) -> bool:
    if type(value) in (int, float):
        return True
    return isinstance(value, tuple) and bool(value) and all(_numbers(v) for v in value)


def _to_spec_units(value: Any, from_units: Optional[str], to_units: Optional[str]) -> Any:
    """``value`` converted from ``from_units`` to ``to_units`` (U2): equal units return the object itself;
    bools and strings (and tuples of them) pass; numbers go through the one conversion table."""
    if from_units == to_units:
        return value
    if type(value) in (bool, str) or (isinstance(value, tuple) and all(type(v) in (bool, str) for v in value)):
        return value
    fn = _CONVERSIONS.get((from_units, to_units))
    if fn is None or not _numbers(value):
        raise ValueError(f"U2: no conversion from {from_units!r} to {to_units!r} for {value!r}")
    if isinstance(value, tuple):
        return tuple(_to_spec_units(v, from_units, to_units) for v in value)
    return fn(float(value))


def _as_type(spec: OptionSpec, value: Any) -> Any:
    """A computed number as the spec's type: an ``int`` spec gets an int (rounded up when a factor
    leaves a fraction: a count never shrinks below MACE's value)."""
    if spec.type in ("int", "seed") and type(value) is float and math.isfinite(value):
        return int(value) if value.is_integer() else math.ceil(value)
    if spec.type == "float" and type(value) is int:
        return float(value)
    return value


def _manual_text(manual: Any) -> str:
    units = f" {manual.units}" if manual.units else ""
    return f"{_fmt(_thaw(manual.value))}{units}"


def _from_mapping(key: str, mapped: Any) -> Optional[ResolvedDefault]:
    path = _FROM_INTENT.get(key)
    if path is None or mapped is None:
        return None
    obj = mapped.intent
    for name in path:
        obj = getattr(obj, name, None)
        if obj is None:
            return None
    part = _SUBSTITUTION_PART.get(key)
    note = ""
    if part is not None:
        note = next((s.reason for s in mapped.substitutions if s.part == part), "")
    return ResolvedDefault(freeze(obj), "parent-mapped", note=note)


def _tier_eff(rule: DefaultRule, tier: Optional[str]) -> Optional[str]:
    if tier is not None:
        return tier
    return _DEFAULT_TIER if rule.tiered else None


def _policy(name: str, spec: OptionSpec, selection: PartialSelection, ctx: Optional[OfferContext],
            parent_values: Optional[Mapping[str, Any]]) -> ResolvedDefault:
    """Step 5: a ``core.kmesh`` policy (``parent_is`` is ``inheritance``), ``random_recorded`` or a value
    policy ``"<prefix>:<name>"`` (``name`` holds the prefix then)."""
    if name == _RANDOM_RECORDED:
        return ResolvedDefault(None, "policy", note="a new seed is drawn and recorded when the run is written")
    m = _PREFIXED.match(name)
    if m is not None:
        prefix, inner = m.groups()
        fn = _VALUE_POLICIES.get(prefix)
        if fn is None:
            return ResolvedDefault(None, "policy", note=f"{prefix} {inner}, resolved by the code")
        got = fn(inner, spec, selection, ctx)
        if isinstance(got, ResolvedDefault):
            return got
        return ResolvedDefault(freeze(got), "policy", note=f"{prefix} {inner}")
    real = _POLICY_ALIASES.get(name, name)
    if real not in POLICIES:
        raise ValueError(f"S4: {spec.key}: unknown policy {name!r}")
    impl = policy_impl(real)
    structure = ctx.structure if ctx is not None else None
    if impl is not None and structure is not None:
        parent_kmesh = None
        grid = (parent_values or {}).get("kmesh.grid")
        if grid is not None:
            parent_kmesh = KMesh(grid=tuple(grid))
        mesh = impl(structure, parent_kmesh=parent_kmesh)
        if not isinstance(mesh, KMesh):
            raise ValueError(f"K6: the {real} policy returned {type(mesh).__name__}, not a KMesh")
        return ResolvedDefault(tuple(mesh.grid), "policy", note=POLICIES[real].summary)
    return ResolvedDefault(None, "policy", note=POLICIES[real].summary + "; set from the structure")


def _special(value: Any) -> Optional[str]:
    """A deviation value that names a policy: ``policy:<name>`` -> ``<name>``, other ``<prefix>:<name>``
    -> the whole value; anything else ``None``."""
    if not isinstance(value, str):
        return None
    m = _PREFIXED.match(value)
    if m is None:
        return None
    return m.group(2) if m.group(1) == "policy" else value


def resolve_default(spec: OptionSpec, *, code: Optional[str], selection: PartialSelection, tier: Optional[str] = None,
                    parent_values: Optional[Mapping[str, Any]] = None, mapped: Any = None,
                    ctx: Optional[OfferContext] = None) -> ResolvedDefault:
    """The default of ``spec`` and where it came from (CODES §9 order 2-6; step 1, the user's value,
    is ``validate``'s). The value is in ``spec.units``.

    ``parent_values`` (spec key -> value) is only for a parent of the same code; ``mapped`` (an
    ``IntentMapping``) is the cross-code route. ``code=None`` (a Builder form): the parent's value and a
    builder literal only. A numbered workflow kind (``OPT2``) reads its base kind's rows.
    """
    backend = _backend(code)
    if code is None and selection.code is not None:
        _backend(selection.code)
    if parent_values is not None and parent_values.get(spec.key) is not None:
        return ResolvedDefault(freeze(parent_values[spec.key]), "parent")
    carried = _from_mapping(spec.key, mapped) if code is not None else None
    if carried is not None:
        return carried
    default = spec.default
    if default is None:
        return ResolvedDefault(None, "none")
    if not isinstance(default, DefaultRule):
        return ResolvedDefault(default, "manual", note="")
    if backend is None:
        return ResolvedDefault(None, "none")
    rule = default
    label = _label(backend)
    kind = base_kind(selection.calc_type)
    try:
        manual = backend.manual_default(rule.setting, kind)
    except KeyError:
        return ResolvedDefault(None, "none", note=f"{label} has no {rule.setting}")
    row = _deviations().deviation_for(rule.setting, kind or "*", _tier_eff(rule, tier), code=code)
    no_manual = manual.value is NO_MANUAL_DEFAULT
    if row is not None and row.kind == "factor":
        if no_manual:
            return ResolvedDefault(None, "none", note=f"{label} has no manual default for {rule.setting}")
        value = _scale(manual.value, row.factor)
        value = _as_type(spec, _to_spec_units(value, manual.units, spec.units))
        units = f" {manual.units}" if manual.units else ""
        return ResolvedDefault(value, "deviation", note=f"{manual.native_key} default {_fmt(_thaw(manual.value))}"
                                                        f"{units} × MACE's factor {_fmt(row.factor)}")
    if row is not None and row.kind in ("switch", "mace_choice"):
        special = _special(row.value)
        if special is not None:
            return _policy(special, spec, selection, ctx, parent_values)
        note = "MACE's choice" if no_manual else f"MACE's setting ({label}'s manual default is {_manual_text(manual)})"
        return ResolvedDefault(_as_type(spec, row.value), "deviation", note=note)
    if not no_manual:
        value = _as_type(spec, _to_spec_units(manual.value, manual.units, spec.units))
        return ResolvedDefault(value, "manual", note=f"{label} manual default ({manual.citation})")
    if rule.policy is not None:
        return _policy(rule.policy, spec, selection, ctx, parent_values)
    return ResolvedDefault(None, "none")


def _scale(value: Any, factor: float) -> Any:
    if isinstance(value, tuple):
        return tuple(_scale(v, factor) for v in value)
    if type(value) not in (int, float):
        raise ValueError(f"U2: a factor applies to numbers, not {value!r}")
    return value * factor


# --- the value codec -----------------------------------------------------------------------------

def _int(spec: OptionSpec, raw: Any) -> int:
    if type(raw) is int:
        return raw
    if type(raw) is float and math.isfinite(raw) and raw.is_integer():
        return int(raw)
    if isinstance(raw, str):
        try:
            return int(raw.strip())
        except ValueError:
            pass
    raise ValueError(f"'{spec.key}' must be an integer, not {_shown(raw)}")


def _float(spec: OptionSpec, raw: Any) -> float:
    if type(raw) in (int, float):
        value = float(raw)
    elif isinstance(raw, str):
        try:
            value = float(raw.strip())
        except ValueError:
            raise ValueError(f"'{spec.key}' must be a number, not {_shown(raw)}") from None
    else:
        raise ValueError(f"'{spec.key}' must be a number, not {_shown(raw)}")
    if not math.isfinite(value):
        raise ValueError(f"'{spec.key}' must be a finite number, not {_shown(raw)}")
    return value


def _shown(raw: Any) -> str:
    text = repr(_thaw(raw)) if not isinstance(raw, str) else repr(raw)
    text = text.replace("[", "(").replace("]", ")")
    return text if len(text) <= 60 else text[:57] + "..."


def _bounds(spec: OptionSpec, value: Any, what: str = "") -> None:
    c = spec.constraints
    if c.min is not None and value < c.min:
        raise ValueError(f"'{spec.key}'{what} must be at least {_fmt(c.min)}")
    if c.max is not None and value > c.max:
        raise ValueError(f"'{spec.key}'{what} must be at most {_fmt(c.max)}")


def _tokens(raw: Any) -> List[Any]:
    """A list as given, or a str split on commas and white space."""
    if isinstance(raw, str):
        return [t for t in re.split(r"[\s,]+", raw.strip()) if t]
    if isinstance(raw, (list, tuple)):
        return list(raw)
    return [raw]


def _count(spec: OptionSpec, items: Sequence[Any], what: str) -> None:
    c = spec.constraints
    if c.min_items is not None and len(items) < c.min_items:
        raise ValueError(f"'{spec.key}' needs at least {c.min_items} {what}")
    if c.max_items is not None and len(items) > c.max_items:
        raise ValueError(f"'{spec.key}' takes at most {c.max_items} {what}")


def _symbol(spec: OptionSpec, raw: Any) -> str:
    if isinstance(raw, str):
        sym = _BY_LOWER.get(raw.strip().lower())
        if sym is not None:
            return sym
    raise ValueError(f"'{spec.key}': {_shown(raw)} is not an element symbol")


def _site_key(spec: OptionSpec, raw: Any) -> str:
    """A ``site_map`` key: an element symbol (canonical case), else a site label as given (a CIF's
    ``_atom_site_label``, ``Structure.labels``); the structure's own labels are checked by ``_structure_problem``.
    A starting moment's key stays as given: ``mace.magnetic.study.moment_key`` reads it with the structure."""
    if isinstance(raw, str):
        sym = _BY_LOWER.get(raw.strip().lower())
        if sym is not None and spec.key != "magnetic.moments":
            return sym
        name = raw.strip()
        if name and not re.search(r"[\s,=]", name):
            return name
    raise ValueError(f"'{spec.key}': {_shown(raw)} is not an element symbol or a site label")


def _triple(spec: OptionSpec, raw: Any, conv: Callable[[OptionSpec, Any], Any]) -> Tuple[Any, ...]:
    items = _tokens(raw)
    if len(items) != 3:
        raise ValueError(f"'{spec.key}' takes three values, not {len(items)}")
    out = tuple(conv(spec, v) for v in items)
    for v in out:
        _bounds(spec, v, " (each value)")
    return out


def _matrix(spec: OptionSpec, raw: Any) -> Tuple[Tuple[int, ...], ...]:
    if isinstance(raw, str):
        flat = _tokens(raw)
    elif isinstance(raw, (list, tuple)) and len(raw) == 3 and all(isinstance(r, (list, tuple)) for r in raw):
        flat = [v for r in raw for v in r] if all(len(r) == 3 for r in raw) else []
    else:
        flat = []
    if len(flat) != 9:
        raise ValueError(f"'{spec.key}' takes a 3 × 3 integer matrix (9 integers), not {_shown(raw)}")
    vals = [_int(spec, v) for v in flat]
    for v in vals:
        _bounds(spec, v, " (each value)")
    return (tuple(vals[0:3]), tuple(vals[3:6]), tuple(vals[6:9]))


def _ref(spec: OptionSpec, raw: Any, source: str) -> Mapping[str, Any]:
    if source == "cli" and isinstance(raw, str):
        token = raw.strip()
        if not token:
            raise ValueError(f"'{spec.key}': an empty building-block reference")
        is_path = "/" in token or "\\" in token or bool(Path(token).suffix)
        return MappingProxyType({"path": token} if is_path else {"material_id": token})
    if not isinstance(raw, Mapping):
        raise ValueError(f"'{spec.key}': a building block is a material id or a path, not {_shown(raw)}")
    unknown = sorted(set(raw) - {"material_id", "path", "sha256"})
    if unknown:
        raise ValueError(f"'{spec.key}': unknown building-block keys {', '.join(unknown)}")
    if ("material_id" in raw) == ("path" in raw):
        raise ValueError(f"'{spec.key}': a building block names exactly one of material_id and path")
    if "sha256" in raw and "path" not in raw:
        raise ValueError(f"'{spec.key}': sha256 goes with a path")
    for k, v in raw.items():
        if not isinstance(v, str) or not v:
            raise ValueError(f"'{spec.key}': {k} must be a non-empty string")
    return MappingProxyType(dict(raw))


def _same_case(raw: Any, choices: Sequence[Any]) -> Any:
    """The one choice ``raw`` names without regard to case (``NONE`` for ``none``; U-306), else None."""
    if not isinstance(raw, str):
        return None
    low = raw.strip().lower()
    hits = [c for c in choices if isinstance(c, str) and c.lower() == low]
    return hits[0] if len(hits) == 1 else None


def coerce(spec: OptionSpec, raw: Any, *, source: str) -> Any:
    """A surface value -> the canonical value (CODES §8 table), with the type's constraints; one reason
    text per (type, failure) for every source (R30). ``atoms`` are 1-based on ``cli``, ``gui`` and
    ``mcp`` and 0-based in ``plan``. Raises ``ValueError(reason)``."""
    if source not in SOURCES:
        raise ValueError(f"source must be one of {SOURCES}, not {source!r}")
    t = spec.type
    c = spec.constraints
    if t == "bool":
        if type(raw) is bool:
            return raw
        raise ValueError(f"'{spec.key}' must be true or false, not {_shown(raw)}")
    if t in ("int", "seed"):
        value = _int(spec, raw)
        if t == "seed" and not 0 <= value < SEED_LIMIT:
            raise ValueError(f"'{spec.key}' must be a seed from 0 to {SEED_LIMIT - 1}")
        _bounds(spec, value)
        return value
    if t == "float":
        value = _float(spec, raw)
        _bounds(spec, value)
        return value
    if t in ("str", "text", "material", "dynamic_choice"):
        if not isinstance(raw, str):
            raise ValueError(f"'{spec.key}' must be text, not {_shown(raw)}")
        if t == "material" and not raw.strip():
            raise ValueError(f"'{spec.key}' needs a material id")
        if c.max_length is not None and len(raw) > c.max_length:
            raise ValueError(f"'{spec.key}' takes at most {c.max_length} characters")
        return raw
    if t == "choice":
        for choice in spec.choices:
            if raw == choice and type(raw) is type(choice):
                return choice
        if isinstance(raw, str):
            for choice in spec.choices:
                if str(choice) == raw.strip():
                    return choice
        alias = _labels().alias_of(spec.key, raw.strip() if isinstance(raw, str) else raw)
        if alias is not None and alias in spec.choices:      # G3: accepted, never listed
            return alias
        same = _same_case(raw, spec.choices)
        if same is not None:                                 # U-306: a value read without regard to case
            return same
        raise ValueError(_bounded(f"'{spec.key}' must be one of {{listing}}", spec.choices))
    if t == "triple_i":
        return _triple(spec, raw, _int)
    if t == "vec3f":
        return _triple(spec, raw, _float)
    if t == "matrix3i":
        return _matrix(spec, raw)
    if t == "elements":
        items = [_symbol(spec, v) for v in _tokens(raw)]
        _count(spec, items, "elements")
        if len(set(items)) != len(items):
            raise ValueError(f"'{spec.key}' names an element twice")
        return tuple(items)
    if t == "atoms":
        first = 0 if source == "plan" else 1
        items = []
        for v in _tokens(raw):
            try:
                items.append(_int(spec, v))
            except ValueError:      # the form, not "must be an integer" (REV-B n4); one atom: one number (EFG-10)
                what = (f"one atom number from {first}" if spec.constraints.max_items == 1
                        else f"atom numbers from {first}, comma-separated")
                raise ValueError(f"'{spec.key}' takes {what}, not {_shown(v)}") from None
        _count(spec, items, "atoms")
        if any(i < first for i in items):
            raise ValueError(f"'{spec.key}': atom numbers start at {first}")
        return tuple(i - first for i in items)
    if t == "element_map":
        if (source == "cli" and isinstance(raw, (list, tuple))) or isinstance(raw, str):
            pairs = {}
            # one pair per flag, or several joined by commas (``Na=4,Cl=4``), as site_map; a string on any route
            for token in _tokens(raw) if isinstance(raw, str) else [x for r in raw for x in _tokens(str(r))]:
                el, sep, val = str(token).partition("=")
                if not sep:
                    raise ValueError(f"'{spec.key}' takes Element=value pairs, not {_shown(token)}")
                pairs[el] = val
            raw = pairs
        if not isinstance(raw, Mapping):
            raise ValueError(f"'{spec.key}' takes one value per element, not {_shown(raw)}")
        out: Dict[str, float] = {}
        for el, val in raw.items():
            sym = _symbol(spec, el)
            if sym in out:
                raise ValueError(f"'{spec.key}' names an element twice")
            out[sym] = _float(spec, val)
            _bounds(spec, out[sym], " (each value)")
        _count(spec, list(out), "elements")
        return MappingProxyType(out)
    if t == "site_map":
        if source == "cli" and isinstance(raw, (str, list, tuple)):
            pairs = {}
            # one pair per flag, or several joined by commas (``Ni1=0.6,Ni2=-0.6``)
            for token in _tokens(raw) if isinstance(raw, str) else [x for r in raw for x in _tokens(str(r))]:
                name, sep, val = str(token).partition("=")
                if not sep:
                    raise ValueError(f"'{spec.key}' takes Site=value or Element=value pairs, not {_shown(token)}")
                pairs[name] = val
            raw = pairs
        if not isinstance(raw, Mapping):
            raise ValueError(f"'{spec.key}' takes one value per element or site, not {_shown(raw)}")
        sites: Dict[str, float] = {}
        for name, val in raw.items():
            key = _site_key(spec, name)
            if key in sites:
                raise ValueError(f"'{spec.key}' names {key} twice")
            sites[key] = _float(spec, val)
            _bounds(spec, sites[key], " (each value)")
        _count(spec, list(sites), "values")
        return MappingProxyType(sites)
    if t == "file":
        if isinstance(raw, str):
            raw = {"path": raw}
        if not isinstance(raw, Mapping) or not isinstance(raw.get("path"), str) or not raw.get("path"):
            raise ValueError(f"'{spec.key}' needs a file path")
        unknown = sorted(set(raw) - {"path", "sha256"})
        if unknown:
            raise ValueError(f"'{spec.key}': unknown file keys {', '.join(unknown)}")
        if "sha256" in raw and not (isinstance(raw["sha256"], str) and re.fullmatch(r"[0-9a-f]{64}", raw["sha256"])):
            raise ValueError(f"'{spec.key}': sha256 must be 64 lower-case hex digits")
        if c.suffixes and not any(raw["path"].lower().endswith(s.lower()) for s in c.suffixes):
            raise ValueError(_bounded(f"'{spec.key}' takes a file ending in {{listing}}", c.suffixes))
        return MappingProxyType(dict(raw))
    if t == "refs":
        items = raw if isinstance(raw, (list, tuple)) else [raw]
        out_refs = tuple(_ref(spec, v, source) for v in items)
        _count(spec, out_refs, "building blocks")
        return out_refs
    if t == "range":
        conv = _float if c.item_type != "int" else _int
        if source == "cli" and isinstance(raw, str):
            parts = raw.strip().split(":")
            if len(parts) != 3:
                raise ValueError(f"'{spec.key}' takes min:max:step, not {_shown(raw)}")
            raw = dict(zip(("min", "max", "step"), parts))
        if not isinstance(raw, Mapping) or set(raw) != {"min", "max", "step"}:
            raise ValueError(f"'{spec.key}' takes min, max and step, not {_shown(raw)}")
        rng = {k: conv(spec, raw[k]) for k in ("min", "max", "step")}
        if rng["max"] < rng["min"] or rng["step"] <= 0:
            raise ValueError(f"'{spec.key}' needs min <= max and a step above 0")
        for k in ("min", "max"):
            _bounds(spec, rng[k], " (each value)")
        return MappingProxyType(rng)
    if t == "orderings":
        return _orderings(spec, raw)
    raise ValueError(f"'{spec.key}': no codec for type {t!r}")


#: an ordering id as ``mace.magnetic.study`` names them (``FM``, ``AFM-1``, ``FiM-2``, ``CUSTOM-2``)
_ORDERING_ID = re.compile(r"^[A-Za-z][A-Za-z0-9]*(-[0-9]+)?$")


def _orderings(spec: OptionSpec, raw: Any) -> Any:
    """``orderings`` (CODES §8): a tuple of ordering ids (a list number stays an int, which
    ``mace.magnetic.study.pick`` turns into its id), ``"all"`` or ``"first:N"`` with N from 1; from a list or one
    comma-joined string on every route."""
    what = f"'{spec.key}' takes ordering ids joined by commas, all, or first:N with N from 1, not {_shown(raw)}"
    if isinstance(raw, str):
        low = raw.strip().lower()
        if low == "all":
            return "all"
        if low.startswith("first:"):
            n = low[len("first:"):].strip()
            if n.isdigit() and int(n) >= 1:
                return "first:%d" % int(n)
            raise ValueError(what)
        items: List[Any] = [x.strip() for x in raw.split(",")]
    elif isinstance(raw, (list, tuple)):
        items = list(raw)
    else:
        raise ValueError(what)
    out: List[Any] = []
    for item in items:
        if type(item) is int and item >= 1:
            out.append(item)
        elif isinstance(item, str) and item.strip().isdigit() and int(item) >= 1:
            out.append(int(item))
        elif isinstance(item, str) and _ORDERING_ID.match(item.strip()):
            out.append(item.strip())
        else:
            raise ValueError(what)
    if not out:
        raise ValueError(what)
    return tuple(out)


def _bounded(template: str, values: Sequence[Any], **fields: Any) -> str:
    return _base.bounded_listing(template, [_fmt(v) for v in values], **fields)


def _surface(spec: OptionSpec, value: Any, source: str) -> Any:
    """A canonical value as a surface shows it (JSON; ``atoms`` 1-based except in a plan)."""
    if value is None:
        return None
    if spec.type == "atoms" and source != "plan":
        return [i + 1 for i in value]
    if spec.type == "orderings" and isinstance(value, tuple) and source in ("cli", "mcp"):
        return ",".join(str(v) for v in value)          # the command line's encoding (CODES §8)
    return _thaw(value)


# --- validation ----------------------------------------------------------------------------------

def check_kmesh_spacing(values: Mapping[str, Any], structure: Any, ctx: Any) -> List[Refusal]:
    """``kmesh.spacing``'s check: the spacing is exclusive of 0 (``Constraints`` has no exclusive bound)."""
    v = values.get("kmesh.spacing")
    if v is not None and v <= 0:
        return [Refusal("k-point spacing must be greater than 0 (1/Å)", axis="kmesh.spacing", category="setting")]
    return []


def _import_target(target: str) -> Callable[..., Any]:
    import importlib
    module, _, name = target.partition(":")
    return getattr(importlib.import_module(module), name)


def _mapping(selection: PartialSelection, ctx: Optional[OfferContext], parent_values: Any, mapped: Any
             ) -> Dict[str, Any]:
    out = selection.as_mapping()
    out["ctx:has_parent"] = parent_values is not None or mapped is not None
    out["ctx:parent_code"] = ctx.parent_code if ctx is not None else None
    out["ctx:source"] = ctx.source if ctx is not None else None
    return out


def _offered_choices(spec: OptionSpec, values: Mapping[str, Any], ctx: Optional[OfferContext],
                     code: Optional[str] = None) -> List[Choice]:
    """A list's choices for the resolved ``values``: a dynamic list's own, else the static ones, each grayed with its
    reason where the code limits it for these values (the code schema's ``CHOICE_LIMITS``: key -> a function of the
    values giving ``{value: (reason, short)}``; REV-b 15, a vdW-DF functional grays every dispersion correction)."""
    if spec.type == "dynamic_choice":
        return list(_import_target(spec.choices_fn)(values, ctx))
    labels = spec.choice_labels or tuple(str(c) for c in spec.choices)
    limit = _code_table(code, "CHOICE_LIMITS").get(spec.key)
    limited = ({} if limit is None else limit(values, ctx) if _takes_ctx(limit) else limit(values))
    return [Choice(value=c, label=lab, offered=True) if c not in limited else
            Choice(value=c, label=lab, offered=False, reason=limited[c][0], short=limited[c][1])
            for c, lab in zip(spec.choices, labels)]


def _takes_ctx(limit: Callable[..., Any]) -> bool:
    """Whether a ``CHOICE_LIMITS`` function takes the context too (``limit(values, ctx)``), by its signature: a plain
    function, a ``functools.partial`` or a callable object alike (C-15)."""
    import inspect
    try:
        params = inspect.signature(limit).parameters.values()
    except (TypeError, ValueError):                   # no signature to read (a builtin): the one-argument form
        return False
    if any(p.kind is p.VAR_POSITIONAL for p in params):
        return True
    return sum(1 for p in params if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)) > 1


def _grayed_reasons(offered: Sequence[Choice]) -> List[str]:
    """Why a list offers nothing: the unique reasons of its entries when every one is grayed (BUILDER §15.7: the
    one grayed entry of a refused pair of layers carries the refusal); [] when an entry is offered or none says
    why."""
    if not offered or any(ch.offered for ch in offered):
        return []
    out: List[str] = []
    for ch in offered:
        if ch.reason and ch.reason not in out:
            out.append(ch.reason)
    return out


def _code_table(code: Optional[str], name: str) -> Mapping[str, Any]:
    """A table of the code's schema module (``mace.codes.<code>.schema.<name>``), ``{}`` without one."""
    if not code:
        return {}
    import importlib
    try:
        module = importlib.import_module("mace.codes.%s.schema" % code)
    except ImportError:
        return {}
    return getattr(module, name, None) or {}


def _tier_for(spec: OptionSpec, resolved: Mapping[str, ResolvedDefault], tier: Optional[str]) -> Optional[str]:
    rule = spec.default
    if not isinstance(rule, DefaultRule) or not rule.tiered:
        return tier
    tier_key = _TIER_SPEC.get(rule.setting.split(".")[0])
    r = resolved.get(tier_key) if tier_key else None
    if r is not None and r.value is not None:
        return r.value
    return tier


def _user_tier_moves(spec: OptionSpec, resolved: Mapping[str, ResolvedDefault],
                     parent_values: Optional[Mapping[str, Any]]) -> bool:
    """True when the user set the tier of a tiered spec's group to a tier other than the parent's: the
    tier's rows then move the setting over the parent's value (CODES §9 Tier note). A tier carried
    from the parent, or a user tier equal to it, keeps the parent's values."""
    rule = spec.default
    if parent_values is None or not isinstance(rule, DefaultRule) or not rule.tiered:
        return False
    tier_key = _TIER_SPEC.get(rule.setting.split(".")[0])
    r = resolved.get(tier_key) if tier_key else None
    return r is not None and r.origin == "user" and r.value != parent_values.get(tier_key)


#: the note of a parent's value the current answers do not take (``_parent_not_taken``)
PARENT_NOT_TAKEN = "the parent's {value} does not apply: {reason}"


def _parent_not_taken(spec: OptionSpec, value: Any, resolved: Mapping[str, ResolvedDefault], user: Mapping[str, Any],
                      parent_values: Optional[Mapping[str, Any]], ctx: Optional[OfferContext], structure: Any,
                      code: Optional[str]) -> Optional[str]:
    """Why a parent's value of a list the code limits by the other answers (its ``CHOICE_LIMITS``: QE's dispersion
    by the functional) cannot be this run's default: the list grays it for the values resolved so far, or the
    spec's own check refuses it with them; None while it is taken. A follow-up keeps the parent's value only where
    the child can write it, so the default shown is one the run accepts (decision 43: the parent's values by
    default, every one adjustable)."""
    limit = _code_table(code, "CHOICE_LIMITS").get(spec.key)
    if limit is None:
        return None
    now = {k: r.value for k, r in resolved.items()}
    labels = dict(zip(spec.choices, spec.choice_labels or tuple(str(c) for c in spec.choices)))
    shown = labels.get(value, str(value))
    limited = limit(now)
    if value in limited:
        return PARENT_NOT_TAKEN.format(value=shown, reason=limited[value][0])
    if spec.check_fn is not None:
        current = {**dict(parent_values or {}), **now,
                   **{k: v for k, v in user.items() if v is not _INVALID}, spec.key: value}
        for ref in _import_target(spec.check_fn)(current, structure, ctx) or ():
            if ref.axis == spec.key:
                return PARENT_NOT_TAKEN.format(value=shown, reason=ref.reason)
    return None


def _resolve_all(specs, values, selection, *, ctx, tier, parent_values, mapped, source, draw_seed
                 ) -> Tuple[Dict[str, ResolvedDefault], Dict[str, bool], List[Refusal]]:
    """Every spec's ResolvedDefault (hidden ones too), its visibility, and the refusals."""
    backend = _backend(selection.code)
    specs = tuple(specs)
    validate_specs(specs, host="builder" if selection.code is None else "setup")
    label = _label(backend)
    code = selection.code
    by_key = {s.key: s for s in specs}
    refusals: List[Refusal] = []
    values = dict(values or {})
    unknown = [k for k in values if k not in by_key]
    for k in unknown:
        text = _key_table_refusal(backend, code, k, values[k], by_key)
        if text is not None:
            refusals.append(Refusal(text, axis=_clean_key(k), category="setting", code=code or "", value=k))
            continue
        refusals.append(Refusal(_unknown_text(k, label, by_key), category="setting", code=code or "",
                                value=k if isinstance(k, str) else None))
    user: Dict[str, Any] = {}
    refused = set()                          # keys refused for their value: never also "needs a value"
    grayed_lists: List[Tuple[str, str]] = []     # (reason, key) of a list whose every entry is grayed
    for k, raw in values.items():
        spec = by_key.get(k)
        if spec is None:
            continue
        try:
            user[k] = coerce(spec, raw, source=source)
        except ValueError as exc:
            refusals.append(_setting_refusal(str(exc), k, code))
            user[k] = _INVALID
            refused.add(k)
    mapping = _mapping(selection, ctx, parent_values, mapped)
    follows = _code_table(code, "DEFAULT_FOLLOWS")    # key -> f(resolved values) -> (default, note) or None
    resolved: Dict[str, ResolvedDefault] = {}
    visible: Dict[str, bool] = {}
    structure = ctx.structure if ctx is not None else None
    for spec in specs:
        key = spec.key
        shown = spec.visible_when is None or spec.visible_when(mapping)
        visible[key] = shown
        given = key in user and user[key] is not _INVALID
        if not shown and key in values:
            reason = f"'{key}' does not apply to {label} {selection.calc_type or ''}".rstrip()
            mc = mapping.get("axis:method_class")
            if mc is not None and "axis:method_class" in _refs(spec.visible_when):
                reason += f" with {mc} methods"
            refusals.append(_setting_refusal(reason, key, code))
        if given and spec.type == "dynamic_choice" and shown:
            offered = _offered_choices(spec, {k: r.value for k, r in resolved.items()}, ctx)
            hit = next((ch for ch in offered if ch.value == user[key]), None)
            same = None if hit is not None else _same_case(user[key], [ch.value for ch in offered])
            if same is not None:                 # U-306: a value read without regard to case is the listed one
                user[key] = same
                hit = next(ch for ch in offered if ch.value == same)
            if hit is None or not hit.offered:
                grayed = _grayed_reasons(offered)
                if hit is not None and hit.reason:
                    refusals.append(_setting_refusal(hit.reason, key, code))
                elif grayed:                     # a list whose every entry is grayed says why it offers nothing
                    grayed_lists.extend((reason, key) for reason in grayed)
                else:                            # a list function's own sentence for a value it never lists
                    own = getattr(_import_target(spec.choices_fn), "unknown", "")
                    refusals.append(_setting_refusal(own.format(value=user[key]) if own else _bounded(
                        f"'{key}' must be one of {{listing}}", [ch.value for ch in offered if ch.offered]), key, code))
                refused.add(key)
                given = False
        if given and shown and structure is not None:
            problem = _structure_problem(spec, user[key], structure)
            if problem:
                refusals.append(_setting_refusal(problem, key, code))
                refused.add(key)
                given = False
        if given and spec.type == "file" and shown:
            value, problem = _with_sha(spec, user[key])
            if problem:
                refusals.append(_setting_refusal(problem, key, code))
                refused.add(key)
                given = False
            else:
                user[key] = value
        if given:
            r = ResolvedDefault(user[key], "user")
        elif key == "kmesh.grid" and _spacing(user) is not None:
            s = _spacing(user)
            note = f"from the k spacing {s:.4g} 1/Å"
            if structure is not None:
                grid = grid_from_spacing(reciprocal_lengths(structure.lattice, structure.pbc), s, structure.pbc)
                r = ResolvedDefault(tuple(grid), "policy", note=note)
            else:
                r = ResolvedDefault(None, "policy", note=note)
        else:
            parents = parent_values
            if key in (parent_values or {}) and _user_tier_moves(spec, resolved, parent_values):
                parents = {k: v for k, v in parent_values.items() if k != key}
            r = resolve_default(spec, code=code, selection=selection, tier=_tier_for(spec, resolved, tier),
                                parent_values=parents, mapped=mapped, ctx=ctx)
            dropped = (_parent_not_taken(spec, r.value, resolved, user, parent_values, ctx, structure, code)
                       if r.origin == "parent" else None)
            if dropped is not None:              # the child's own default, with the one note that says why
                parents = {k: v for k, v in (parents or {}).items() if k != key}
                r = resolve_default(spec, code=code, selection=selection, tier=_tier_for(spec, resolved, tier),
                                    parent_values=parents, mapped=mapped, ctx=ctx)
            got = follows[key]({k: v.value for k, v in resolved.items()}) if (
                key in follows and r.origin not in ("parent", "parent-mapped")) else None
            if got is not None:
                r = ResolvedDefault(got[0], r.origin, note=got[1])
            if dropped is not None:
                r = ResolvedDefault(r.value, r.origin, note=dropped)
        if spec.type == "seed" and r.value is None and draw_seed and shown:
            import secrets
            r = ResolvedDefault(secrets.randbelow(SEED_LIMIT), "policy", note="drawn and recorded for this run")
        if shown and spec.required and r.value is None and key not in refused:
            # nothing given for a list whose every entry is grayed: why it offers nothing, not "needs a value"
            grayed = (_grayed_reasons(_offered_choices(spec, {k: x.value for k, x in resolved.items()}, ctx))
                      if spec.type == "dynamic_choice" else [])
            if grayed:
                grayed_lists.extend((reason, key) for reason in grayed)
            else:
                refusals.append(_setting_refusal(f"{_own_text(spec)} needs a value", key, code))
        resolved[key] = r
        mapping["field:" + key] = r.value if shown else None
    current = {k: r.value for k, r in resolved.items() if visible[k]}
    for spec in specs:
        if spec.check_fn is not None and visible[spec.key]:
            for ref in _import_target(spec.check_fn)(current, structure, ctx) or ():
                if ref.reason not in [x.reason for x in refusals]:
                    refusals.append(ref)
    # a grayed list's reason last, once: a spec check that gave the same reason names the setting to change
    for reason, key in grayed_lists:
        if reason not in [x.reason for x in refusals]:
            refusals.append(_setting_refusal(reason, key, code))
    return resolved, visible, refusals


def _unknown_text(key: Any, label: str, by_key: Mapping[str, Any]) -> str:
    return _bounded(f"unknown setting '{_clean_key(key)}' for {label} (known: {{listing}})", list(by_key))


def _key_table_refusal(backend: Any, code: Optional[str], key: Any, value: Any,
                       specs: Optional[Mapping[str, OptionSpec]] = None) -> Optional[str]:
    """The backend's key-table text for an unknown ``<code>.<name>``: an L or P row of its table, by the
    ``(name, value)`` row else the name's (``key_refusal``; CODES §10, PQ-B2 §1.7); for a G row, the option that
    writes it (``OWN_OPTION`` with the flag of its first ``KeyRow.spec``; QE_PARITY §3.4, REV-W17 finding 11);
    ``None`` otherwise."""
    fn = getattr(backend, "key_refusal", None)
    if fn is None or not code or not isinstance(key, str) or not key.startswith(code + "."):
        return None
    name = key[len(code) + 1:]
    shown = str(value) if isinstance(value, (str, int, float)) else None
    text = fn(name, shown)
    if text is not None:
        return text
    # the G row's owner: the backend's ``key_row`` when it has one, else the ``key_row`` of its package's ``schema``
    # module (QE: ``mace.codes.qe.schema``, whose ``KeyRow.spec`` names the specs that write each G row)
    row_of = getattr(backend, "key_row", None)
    package = type(backend).__module__.rpartition(".")[0]
    if row_of is None and package:
        import importlib
        try:
            row_of = getattr(importlib.import_module(package + ".schema"), "key_row", None)
        except ImportError:
            row_of = None
    row = row_of(name) if callable(row_of) else None
    if row is None or getattr(row, "tag", None) != "G" or not getattr(row, "spec", ()):
        return None
    owner = row.spec[0]
    spec = (specs or {}).get(owner)                 # not shown for this kind (an OPT key in SP): the spec's key
    return OWN_OPTION.format(key=name, flag=_flag(spec) if spec is not None else owner)


class _Invalid:
    def __repr__(self):
        return "<invalid>"


_INVALID = _Invalid()


def _clean_key(k: Any) -> str:
    return str(k).replace("[", "(").replace("]", ")")[:60]


def _spacing(user: Mapping[str, Any]) -> Optional[float]:
    s = user.get("kmesh.spacing")
    return s if type(s) is float and s > 0 else None


def _structure_problem(spec: OptionSpec, value: Any, structure: Any) -> str:
    if spec.type == "atoms":
        n = len(structure.numbers)
        bad = [i for i in value if i >= n]
        if bad:
            return f"'{spec.key}': no atom {bad[0] + 1} (the structure has {n})"
    if spec.type == "element_map":
        present = {_SYMBOLS[z - 1] for z in structure.numbers if 1 <= z <= len(_SYMBOLS)}
        missing = [] if spec.adds_elements else [el for el in value if el not in present]
        if missing:
            return f"'{spec.key}': the structure has no {missing[0]}"
    if spec.type == "site_map":
        return site_problem(spec.key, value, structure)
    return ""


def site_elements(structure: Any) -> Dict[str, str]:
    """Each distinct site label of ``structure`` (``Structure.labels``, in order) -> its element symbol; empty for
    a structure without labels."""
    out: Dict[str, str] = {}
    for label, z in zip(getattr(structure, "labels", ()) or (), structure.numbers):
        if label not in out and 1 <= z <= len(_SYMBOLS):
            out[label] = _SYMBOLS[z - 1]
    return out


def _sites_line(spec: OptionSpec, ctx: Optional[OfferContext], write: Callable[..., Any]) -> None:
    """Before a per-site question (a ``site_map`` spec), the structure's site labels, "  Sites: Ni1, Ni2, O1": a line
    of its own, so the question stays one static prompt that its known pattern matches (U-444, CODES §10.2 S1)."""
    structure = getattr(ctx, "structure", None)
    sites = site_elements(structure) if spec.type == "site_map" and structure is not None else {}
    if sites:
        write("  Sites: " + ", ".join(sites))


def _example_text(spec: OptionSpec, code: Optional[str]) -> str:
    """`` (for example …)`` after a question whose answer has a form of its own (the code's ``EXAMPLES`` table of
    its schema module; QE's per-site starting magnetization), else ""."""
    example = _code_table(code, "EXAMPLES").get(spec.key)
    return f" (for example {example})" if example else ""


def _sites_json(structure: Any) -> List[Dict[str, Any]]:
    """A ``site_map`` form field's ``sites``: ``{label, element}`` per distinct site label, with ``moment`` (muB, the
    structure's ``magmoms``) when every site of the label has the same one of at least 0.01 muB."""
    moments: Dict[str, set] = {}
    for i, label in enumerate(getattr(structure, "labels", ()) or ()):
        m = structure.magmoms[i] if structure.magmoms else 0.0
        moments.setdefault(label, set()).add(round(float(m), 2) + 0.0)
    out = []
    for label, el in site_elements(structure).items():
        row: Dict[str, Any] = {"label": label, "element": el}
        ms = moments.get(label, set())
        if len(ms) == 1 and abs(next(iter(ms))) >= 0.01:
            row["moment"] = next(iter(ms))
        out.append(row)
    return out


class _SiteKey:
    """The setting a site map's refusal names (its ``key``)."""

    def __init__(self, key: str):
        self.key = key


def site_problem(key: str, value: Mapping[str, Any], structure: Any) -> str:
    """A site map's keys against the structure (one text per case, every surface; ``key`` names the setting: QE's
    ``qe.starting_magnetization``, CRYSTAL's ``atomspin``): an element key names an element of it, a site key one of
    its site labels, and never an element together with one of its sites."""
    spec = _SiteKey(key)
    present = {_SYMBOLS[z - 1] for z in structure.numbers if 1 <= z <= len(_SYMBOLS)}
    sites = site_elements(structure)
    for key in value:
        if key in _SYMBOLS:
            if key not in present:
                return f"'{spec.key}': the structure has no {key}"
        elif not sites:
            return f"'{spec.key}': this structure has no site labels (a CIF's _atom_site_label gives them)"
        elif key not in sites:
            listed = [label.replace("{", "(").replace("}", ")") for label in sites]
            return _bounded(f"'{spec.key}': the structure has no site {key} (its sites: {{listing}})", listed)
    for key in value:
        if key not in _SYMBOLS and sites[key] in value:
            return f"'{spec.key}' names {sites[key]} and its site {key}: give one or the other"
    return ""


def _with_sha(spec: OptionSpec, value: Mapping[str, Any]) -> Tuple[Any, str]:
    path = Path(value["path"])
    try:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return value, f"'{spec.key}': cannot read {path.name}"
    if value.get("sha256") not in (None, digest):
        return value, f"'{spec.key}': {path.name} changed (its sha256 differs)"
    return MappingProxyType({"path": value["path"], "sha256": digest}), ""


def validate_with_origins(specs: Sequence[OptionSpec], values: Mapping[str, Any], selection: PartialSelection, *,
                          ctx: Optional[OfferContext] = None, tier: Optional[str] = None,
                          parent_values: Optional[Mapping[str, Any]] = None, mapped: Any = None,
                          source: str = "plan", draw_seed: bool = False
                          ) -> Tuple[Dict[str, ResolvedDefault], List[Refusal]]:
    """Every visible spec -> its ``ResolvedDefault`` (user values origin ``user``; hidden specs left
    out), and the refusals (category ``setting``). Raises only ``LegacySchemaError``,
    ``CodeUnavailable`` or ``ValueError`` for an invalid spec list.

    The tier of a tiered setting is the resolved ``scf.tier`` (``scf.*``) or ``opt.tier`` (``opt.*``)
    when the list has it, else ``tier``, else ``Standard``. A tier the user sets (other than the parent's)
    moves its group's tiered settings over a same-code parent's values; a tier carried from the parent
    keeps them. ``kmesh.grid`` follows QE.md Q5: a user grid,
    else a user ``kmesh.spacing`` turned into a grid from ``ctx.structure``, else parent, mapped, policy.
    """
    resolved, visible, refusals = _resolve_all(specs, values, selection, ctx=ctx, tier=tier,
                                               parent_values=parent_values, mapped=mapped, source=source,
                                               draw_seed=draw_seed)
    return {k: r for k, r in resolved.items() if visible[k]}, refusals


def validate(specs: Sequence[OptionSpec], values: Mapping[str, Any], selection: PartialSelection, *,
             ctx: Optional[OfferContext] = None, tier: Optional[str] = None,
             parent_values: Optional[Mapping[str, Any]] = None, mapped: Any = None,
             source: str = "plan", draw_seed: bool = False) -> Tuple[Dict[str, Any], List[Refusal]]:
    """The canonical, fully resolved values of the visible specs (``None`` left out) and the refusals
    (CODES §10.1). Plan, submit and write paths pass ``draw_seed=True``."""
    resolved, refusals = validate_with_origins(specs, values, selection, ctx=ctx, tier=tier,
                                               parent_values=parent_values, mapped=mapped, source=source,
                                               draw_seed=draw_seed)
    return {k: r.value for k, r in resolved.items() if r.value is not None}, refusals


def _generic_specs(kind: Optional[str]) -> Tuple[OptionSpec, ...]:
    if kind is None:
        return ()
    import importlib
    try:
        mod = importlib.import_module("mace.calculations." + kind.lower())
    except ModuleNotFoundError:
        return ()
    if getattr(mod, "CALC_KIND", None) != kind:
        return ()
    return tuple(mod.option_specs())


def _split_generic(selection: PartialSelection, backend: Any) -> Tuple[Tuple[OptionSpec, ...], List[str]]:
    """(kept generic specs, dropped keys): with a code, only fields the code resolves (CRT-W6b M2)."""
    kind = base_kind(selection.calc_type)
    generic = _generic_specs(kind)
    if backend is None:
        return generic, []
    dropped = set()
    for s in generic:
        if isinstance(s.default, DefaultRule):
            try:
                backend.manual_default(s.default.setting, kind)
            except KeyError:
                dropped.add(s.key)
    for s in generic:
        partner = _PAIRED.get(s.key)
        if s.default is None and partner is not None and partner in dropped:
            dropped.add(s.key)
    changed = True
    while changed:
        changed = False
        for s in generic:
            if s.key in dropped:
                continue
            names = {r[6:] for r in _refs(s.visible_when) if r.startswith("field:")} | set(s.depends_on)
            if names & dropped:
                dropped.add(s.key)
                changed = True
    return tuple(s for s in generic if s.key not in dropped), [s.key for s in generic if s.key in dropped]


def _dropped_keys(selection: PartialSelection) -> List[str]:
    """The generic keys ``specs_for`` drops for ``selection`` (the decision-58 test reads them)."""
    return _split_generic(selection, _backend(selection.code))[1]


def specs_for(selection: PartialSelection, *, ctx: Optional[OfferContext] = None) -> Tuple[OptionSpec, ...]:
    """CODES S7's assembly: the generic fields of ``base_kind(selection.calc_type)``'s
    ``mace.calculations`` module that the code resolves, then method-scope fields (none in 1.1.7),
    then ``backend.option_specs(selection)``; checked by ``validate_specs``. ``code=None`` (a Builder
    form) keeps every generic field."""
    backend = _backend(selection.code)
    kept, _ = _split_generic(selection, backend)
    own = tuple(backend.option_specs(selection)) if backend is not None else ()
    out = kept + own
    validate_specs(out, host="builder" if selection.code is None else "setup")
    return out


def provenance_settings(resolved: Mapping[str, ResolvedDefault], specs: Sequence[OptionSpec], *,
                        derived: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """``{"options": {key: {"value", "origin", "note"}}}`` for the ``record=True`` specs in ``resolved``
    (JSON values). ``derived`` (key -> the value the writer computed) fills a resolved ``None`` with
    origin ``policy``, so the record never holds ``None`` for a computed value (QE.md O3). A spec of a
    ``KEY_TABLE_SECTIONS`` section is left out while it has no value (unset and not computed); a user value
    carries the note ``EXPERT_OVERRIDE_NOTE`` (QE_PARITY.md §3.4)."""
    derived = derived or {}
    out: Dict[str, Any] = {}
    for spec in specs:
        r = resolved.get(spec.key)
        if not spec.record or r is None:
            continue
        if r.value is None and derived.get(spec.key) is not None:
            r = ResolvedDefault(freeze(derived[spec.key]), "policy", note=r.note or "computed by the code")
        if spec.section in KEY_TABLE_SECTIONS:                # a key-table value: recorded only when set (PQ-B2 §1.6)
            if r.value is None:
                continue
            if r.origin == "user":
                r = ResolvedDefault(r.value, r.origin, note=EXPERT_OVERRIDE_NOTE)
        out[spec.key] = {"value": _thaw(r.value), "origin": r.origin, "note": r.note}
    return {"options": out}


# --- TUI (CODES §10.2) ---------------------------------------------------------------------------

def _gate_prompt(label: str) -> str:
    return f"{label} advanced settings? [y/N] "


def _shown_default(spec: OptionSpec, value: Any) -> str:
    """A default as the TUI and the answer rules type it (the CLI encoding, ``atoms`` 1-based)."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    t = spec.type
    if t in ("triple_i", "vec3f"):
        return " ".join(_fmt(v) for v in value)
    if t == "matrix3i":
        return "  ".join(" ".join(str(v) for v in row) for row in value)
    if t in ("elements",):
        return ",".join(value)
    if t == "atoms":
        return ",".join(str(i + 1) for i in value)
    if t in ("element_map", "site_map"):
        return ",".join(f"{k}={_fmt(v)}" for k, v in value.items())
    if t == "range":
        return f"{_fmt(value['min'])}:{_fmt(value['max'])}:{_fmt(value['step'])}"
    if t == "file":
        return value["path"]
    if t == "refs":
        return ",".join(r.get("material_id") or r.get("path") for r in value)
    if t == "orderings":
        return ",".join(str(v) for v in value)
    if t == "bool":
        return "yes" if value else "no"
    return _fmt(value)


def _choice_label(spec: OptionSpec, choices: Sequence[Choice], value: Any) -> str:
    for ch in choices:
        if ch.value == value:
            return ch.label
    return "" if value is None else _fmt(value)


def _span(spec: OptionSpec, choices: Sequence[Any]) -> str:
    """``lo-hi`` of a list's numbers (``labels.choice_numbers``: tiers from 0, every other list from 1)."""
    nums = _labels().choice_numbers(spec, list(choices)) or [1]
    return f"{min(nums)}-{max(nums)}"


def _bracket(spec: OptionSpec, default: Any, code: Optional[str]) -> str:
    """A value prompt's default as shown: a number in the code's display unit through ``labels.fmt_num``."""
    if spec.type in ("int", "float") and type(default) in (int, float):
        return _labels().fmt_num(_labels().shown_number(spec, default, code))      # G8: display rounding
    return _shown_default(spec, default)


def _unit_text(spec: OptionSpec, code: Optional[str]) -> str:
    unit = _labels().display_unit_text(spec, code)
    return f" ({unit})" if unit else ""


def _grouped(spec: OptionSpec) -> bool:
    return spec.type in ("choice", "dynamic_choice") and len(spec.choice_groups) >= 2


#: first words of a label that are a person's name and keep their capital after the code's name (``labels.select_text``
#: keeps abbreviations only)
_PROPER_NAMES = frozenset({"Coulomb"})


def _after_label(text: str, code: Optional[str]) -> str:
    """A label as it reads after a registered code's name in a yes/no or value prompt (``QE spin polarized?``):
    ``labels.select_text``, as after ``Select <CODE> ``; a first word of one capital letter is a symbol and kept
    (``QE G = 0 extrapolation?``). Any other prompter (the Builder, a development or test code) keeps its words."""
    first = text.split(" ", 1)[0]
    if not code or not first or len(first) == 1 and first.isupper() or first in _PROPER_NAMES:
        return text
    try:
        product = code in _registry.names(include_hidden=True, include_dev=False)
    except Exception:  # boundary: an unloadable registry keeps the words
        product = False
    return _labels().select_text(text) if product else text


def _prompt(spec: OptionSpec, label: str, default: Any, choices: Sequence[Choice] = ()) -> str:
    code = _code_for(label)
    text = _text(spec, code)
    if spec.type in ("choice", "dynamic_choice"):
        shown = _choice_label(spec, choices, default) if default is not None else _labels().not_set_text(spec, code)
        return f"Select {label} {_labels().select_text(text)} ({_span(spec, choices)}) [{shown}]: "      # G10
    text = _after_label(text, code)
    if spec.type == "bool":
        if default is None:                                  # U6: an unset toggle shows what the code uses
            default = _labels().unset_toggle(spec, code)
        return f"{label} {text}? {'[Y/n]' if default is True else '[y/N]'} "
    text += _unit_text(spec, code) + _example_text(spec, code)
    if default is None and not choices:                      # G10: an unset optional value says what the code does
        return f"{label} {text} [{_labels().not_set_text(spec, code)}]: "
    return f"{label} {text} [{_bracket(spec, default, code)}]: "


def _category_prompt(spec: OptionSpec, label: str, n: int, default: str) -> str:
    """The first question of a list of >= 2 groups (UX-1 §1.7; CRYSTAL's functional category question)."""
    return f"Select {label} {_labels().select_text(_text(spec, _code_for(label)))} category (1-{n}) [{default}]: "


def _regex(spec: OptionSpec, label: str) -> str:
    code = _code_for(label)
    text = _text(spec, code)
    if spec.type in ("choice", "dynamic_choice"):
        return r"(?:^|\n)" + re.escape(f"Select {label} {_labels().select_text(text)}") + r" \(\d+-\d+\) \[[^\n]*\]: $"
    text = _after_label(text, code)
    if spec.type == "bool":
        return r"(?:^|\n)" + re.escape(f"{label} {text}?") + r" \[(?:Y/n|y/N)\] $"
    return (r"(?:^|\n)" + re.escape(f"{label} {text}{_unit_text(spec, code)}{_example_text(spec, code)}")
            + r" \[[^\n]*\]: $")


def _category_regex(spec: OptionSpec, label: str) -> str:
    return (r"(?:^|\n)" + re.escape(f"Select {label} {_labels().select_text(_text(spec, _code_for(label)))} category")
            + r" \(1-\d+\) \[[^\n]*\]: $")


def _gate_regex(label: str) -> str:
    return r"(?:^|\n)" + re.escape(f"{label} advanced settings?") + r" \[y/N\] $"


# --- numbered, grouped and grayed lists (UX-1 §1.7, §1.8) --------------------------------------------------------

def _group_id(group_label: str) -> str:
    lab = _labels()
    return next((gid for gid, gl in lab.DFT_GROUPS + lab.HF_GROUPS if gl == group_label), group_label)


def _group_caption(spec: OptionSpec, code: Optional[str], group_label: str) -> str:
    return _labels().SHORT_REASONS.get((code or "", spec.key, "group:" + _group_id(group_label)), "")


def _caption(spec: OptionSpec, code: Optional[str], ch: Choice) -> str:
    """The short caption of a grayed choice: the ``Choice``'s own, else ``SHORT_REASONS[(code, key, value)]``."""
    return ch.short or _labels().SHORT_REASONS.get((code or "", spec.key, ch.value), "")


def _choice_line(n: int, text: str, offered: bool, caption: str) -> str:
    if offered:
        return f"  {n}: {text}"
    return f"  {n}: {text} (not available: {caption})" if caption else f"  {n}: {text} (not available)"


def _list_lines(spec: OptionSpec, choices: Sequence[Choice], label: str) -> List[str]:
    """The numbered lines of an ungrouped or one-group list (a one-group list has its group label as a heading)."""
    code = _code_for(label)
    out = [f"  {spec.choice_groups[0][0]}:"] if len(spec.choice_groups) == 1 else []
    for n, ch in zip(_labels().choice_numbers(spec, list(choices)), choices):
        out.append(_choice_line(n, ch.label, ch.offered, _caption(spec, code, ch)))
    return out


def _numbered(spec: OptionSpec, choices: Sequence[Choice]) -> Dict[int, Choice]:
    return dict(zip(_labels().choice_numbers(spec, list(choices)), choices))


def _pick(text: str, choices: Sequence[Choice], numbered: Mapping[int, Choice]) -> Optional[Choice]:
    """The choice an answer names: its number (a key of ``numbered``), its value or its label (any case)."""
    if text.isdigit() and int(text) in numbered:
        return numbered[int(text)]
    low = text.lower()
    for ch in choices:
        if text == str(ch.value) or low == ch.label.lower() or low == str(ch.value).lower():
            return ch
    return None


def _not_available(ch: Choice) -> str:
    """The re-ask message of a grayed choice: its label and the full ``Refusal.reason`` (CODES R-1)."""
    return f"{ch.label} is not available: {ch.reason}" if ch.reason else f"{ch.label} is not available"


def _enter_number(lo: Any, hi: Any) -> str:
    """A question's words after a wrong answer at a numbered list (U-309)."""
    return f"Enter a number from {lo} to {hi}."


#: a question's words after a wrong answer at a yes/no question (U-309)
ENTER_YES_NO = "Enter y or n."


def _answer_refusal(spec: OptionSpec, label: str, answer: str, exc: ValueError, choices: Sequence[Choice]) -> str:
    """What a question prints after an answer ``_parse_answer`` refused (U-309): a grayed choice keeps its reason;
    a list says "Enter a number from 1 to 4."; a yes/no question "Enter y or n."; a value "<label> must be <what
    coerce said> (you typed '<answer>')." ``coerce``'s own text (flags, options files, MCP, the form) is not changed."""
    text = str(exc)
    if spec.type in ("choice", "dynamic_choice"):
        if " is not available" in text:
            return text
        nums = _labels().choice_numbers(spec, list(choices)) or [1]
        return _enter_number(min(nums), max(nums))
    if spec.type == "bool":
        return ENTER_YES_NO
    if " must be " not in text:
        return text
    what = text.split(" must be ", 1)[1].split(", not ", 1)[0]
    return f"{_text(spec, _code_for(label))} must be {what} (you typed '{answer.strip()}')."


_BACK_ASKED = object()


def _ask_grouped(spec, label, default, choices, *, read, write, stop, can_back):
    """A list of >= 2 groups as two questions (UX-1 §1.7, D8, as CRYSTAL asks its functionals): the category, then
    that category's choices numbered from 1; a typed value or label is taken at either question, and so is its
    number. Returns the value, ``_INVALID`` for Enter on the default, or ``_BACK_ASKED`` for "b" at the category."""
    code = _code_for(label)
    by_value = {ch.value: ch for ch in choices}
    groups = [(g, [by_value[v] for v in members if v in by_value]) for g, members in spec.choice_groups]
    default_group = next((g for g, members in groups if any(ch.value == default for ch in members)), None)
    if default_group is None:
        default_group = next((g for g, members in groups if any(ch.offered for ch in members)), groups[0][0])
    expected = "one of " + ", ".join(str(n) for n in range(1, len(groups) + 1))
    while True:
        for n, (g, members) in enumerate(groups, 1):
            write(_choice_line(n, g, any(ch.offered for ch in members), _group_caption(spec, code, g)))
        prompt = _category_prompt(spec, label, len(groups), default_group)
        invalid = 0
        while True:
            answer = read(prompt).strip()
            low = answer.lower()
            if can_back and low in _BACK:
                return _BACK_ASKED
            if low == "":
                group = default_group
            elif answer.isdigit() and 1 <= int(answer) <= len(groups):
                group = groups[int(answer) - 1][0]
            else:
                group = next((g for g, _ in groups if g.lower() == low), None)
            if group is None:
                ch = _pick(answer, choices, {})
                if ch is not None and ch.offered:
                    return ch.value
                invalid += 1
                write(_not_available(ch) if ch is not None else _enter_number(1, len(groups)))
                stop(invalid, prompt, expected)
                continue
            if not any(ch.offered for ch in dict(groups)[group]):
                invalid += 1
                caption = _group_caption(spec, code, group)
                write(f"{group} is not available: {caption}" if caption else f"{group} is not available")
                stop(invalid, prompt, expected)
                continue
            break
        members = dict(groups)[group]
        for n, ch in enumerate(members, 1):
            write(_choice_line(n, ch.label, ch.offered, _caption(spec, code, ch)))
        # the resolved default if this group lists it, else the code's default of the group (U-320), else the first
        named = _code_table(code, "CATEGORY_DEFAULT").get(group)
        keep = (next((ch for ch in members if ch.value == default), None)
                or next((ch for ch in members if ch.value == named and ch.offered), None)
                or next(ch for ch in members if ch.offered))
        # G10: no default and the default category kept: Enter records nothing, the bracket says Not set
        unset = default is None and group == default_group
        shown = _labels().not_set_text(spec, code) if unset else keep.label
        prompt = f"Select {label} {_labels().select_text(_text(spec, code))} (1-{len(members)}) [{shown}]: "
        numbered = dict(enumerate(members, 1))
        invalid = 0
        while True:
            answer = read(prompt).strip()
            low = answer.lower()
            if low in _BACK:                       # back to the category question
                break
            if low == "":
                return _INVALID if unset or keep.value == default else keep.value
            ch = _pick(answer, choices, numbered)
            if ch is not None and ch.offered:
                return ch.value
            invalid += 1
            write(_not_available(ch) if ch is not None else _enter_number(1, len(members)))
            stop(invalid, prompt, "one of " + ", ".join(str(n) for n in range(1, len(members) + 1)))


def _key_prompt(label: str) -> str:
    return f"{label} key to set (blank to finish): "


def _key_regex(label: str) -> str:
    return r"(?:^|\n)" + re.escape(_key_prompt(label).rstrip()) + r" $"


def _table(specs: Sequence[OptionSpec]) -> List[OptionSpec]:
    return [s for s in specs if s.section in KEY_TABLE_SECTIONS]


def _sample_prompts(specs: Sequence[OptionSpec], label: str, layout: Optional["PromptLayout"] = None
                    ) -> List[Tuple[str, str]]:
    """(key, a prompt as ``ask`` prints it, with an empty default) for each spec and the Expert gate (and, with a
    layout, each of its gates and merged questions)."""
    out = list(_layout_prompts(label, layout).items()) if layout is not None else []
    for s in specs:
        choices = [Choice(value=c, label=str(c), offered=True) for c in s.choices] or [
            Choice(value="x", label="x", offered=True)]
        out.append((s.key, _prompt(s, label, None, choices)))
        if _grouped(s):
            out.append((s.key + " category", _category_prompt(s, label, len(s.choice_groups), "")))
    if any(s.advanced for s in specs):
        out.append(("expert gate", _gate_prompt(label)))
    if _table(specs):
        out.append(("key loop", _key_prompt(label)))
    return out


def _collision_check(specs: Sequence[OptionSpec], label: str, layout: Optional["PromptLayout"] = None) -> None:
    """S1: no generated prompt may be matched by a CRYSTAL Setup regex.

    ``answer_driver`` gets CRYSTAL's Setup regexes (``gui.setup.known_questions``) only from ``gui.setup.ask``, for
    the CRYSTAL commands of ``gui.setup.MODES``; another code's run (``mace convert --code``) is driven with its own
    ``tui_known_questions`` and ``cli.axis_regexes`` and never with CRYSTAL's list (``tests/test_ux_contract.py``
    proves it). So a match that lies wholly in a setting's words after another code's prefix (``QE Smearing width
    (eV)`` by CRYSTAL's TRANSPORT regex for ``Smearing width (eV)``) cannot misanswer a question and is skipped
    (decision 3 on UX-1's stops); a match that takes in the prefix, and every match for CRYSTAL's own
    label, still raises."""
    other = bool(label) and label != _crystal_label()
    for key, prompt in _sample_prompts(specs, label, layout):
        start = len("Select ") if prompt.startswith("Select " + label + " ") else 0
        after = start + len(label) + 1 if other and prompt.startswith(label + " ", start) else None
        for raw, rx in _crystal_regexes():
            m = rx.search(prompt)
            if m is not None and (after is None or m.start() < after):
                raise ValueError(f"S1: the prompt of {key} ({prompt.strip()!r}) is matched by the CRYSTAL "
                                 f"Setup regex {raw!r}")


def _crystal_label() -> str:
    try:
        return _registry.entry("crystal").label
    except Exception:  # boundary: the default code's label when its entry cannot be read
        return "CRYSTAL"


def tui_known_questions(specs: Sequence[OptionSpec], *, label: str, layout: Optional["PromptLayout"] = None
                        ) -> List[str]:
    """One anchored, escaped regex per prompt (and the Expert gate) for ``answer_driver``'s ``known``
    list; the default bracket is free. ``label`` is the prefix ``ask`` was given. With a ``layout``: its gates
    and merged questions (``layout_regexes``) instead of the one Expert gate."""
    out = [_regex(s, label) for s in specs] + [_category_regex(s, label) for s in specs if _grouped(s)]
    if layout is not None:
        merged = list(layout_regexes(label, layout).values())
        out = [r for r in out if r not in merged] + merged     # a merged question named as its spec: listed once
        if _table(specs):
            out.append(_key_regex(label))
        return out
    if any(s.advanced for s in specs):
        out.append(_gate_regex(label))
    if _table(specs):
        out.append(_key_regex(label))           # Enter at the key loop's prompt finishes it
    return out


def tui_answer_rules(specs: Sequence[OptionSpec], values: Mapping[str, Any], *, label: str,
                     layout: Optional["PromptLayout"] = None) -> List[Dict[str, Any]]:
    """``answer_driver`` rules that answer ``ask``'s prompts with ``values`` (canonical):
    ``{"match", "answer"}`` for value and bool prompts, ``{"match", "choose"}`` for choices, and the
    Expert gate answered ``y`` when an advanced value is given. A key-table value adds a ``"once"`` rule
    that types its key name at the key loop's prompt, in ``values`` order (``tui_known_questions`` finishes
    the loop with Enter). A key not in ``specs`` raises ``ValueError("unknown setting <key>")``."""
    by_key = {s.key: s for s in specs}
    if layout is not None:
        return _layout_rules(by_key, values, label, layout)
    rules: List[Dict[str, Any]] = []
    for key, value in dict(values).items():
        spec = by_key.get(key)
        if spec is None:
            raise ValueError(f"unknown setting {key}")
        rx = _regex(spec, label)
        if spec.section in KEY_TABLE_SECTIONS:
            rules.append({"match": _key_regex(label), "answer": _table_name(spec), "once": True})
        if spec.type == "choice":
            labels = spec.choice_labels or tuple(str(c) for c in spec.choices)
            if _grouped(spec):                   # the category question first (UX-1 §1.7)
                group = next(g for g, members in spec.choice_groups if value in members)
                rules.append({"match": _category_regex(spec, label), "choose": group})
            rules.append({"match": rx, "choose": labels[spec.choices.index(value)]})
        elif spec.type == "dynamic_choice":
            rules.append({"match": rx, "answer": str(value)})
        elif spec.type == "bool":
            rules.append({"match": rx, "answer": "y" if value else "n"})
        else:
            shown = _labels().to_display(spec, freeze(value), _code_for(label))
            rules.append({"match": rx, "answer": _shown_default(spec, shown)})
    if any(by_key[k].advanced for k in values):
        rules.append({"match": _gate_regex(label), "answer": "y"})
    return rules


def _parse_answer(spec: OptionSpec, answer: str, choices: Sequence[Choice], code: Optional[str] = None) -> Any:
    t = spec.type
    text = answer.strip()
    if t in ("choice", "dynamic_choice"):
        ch = _pick(text, choices, _numbered(spec, choices))
        alias = _labels().alias_of(spec.key, text) if ch is None else None
        if alias is not None:                                # G3: a typed alias names its canonical value
            ch = next((c for c in choices if c.value == alias), None)
        if ch is not None:
            if not ch.offered:
                raise ValueError(_not_available(ch))
            return ch.value
        raise ValueError(f"'{spec.key}' takes one of {_span(spec, choices)}")
    if t in ("int", "float") and code is not None and spec.key in _labels().display_units(code):
        try:
            shown = float(text)
        except ValueError:
            return coerce(spec, text, source="cli")
        value = _labels().from_display(spec, shown, code)
        return coerce(spec, value if t == "float" else _as_type(spec, value), source="cli")
    if t == "bool":
        low = text.lower()
        if low in ("y", "yes"):
            return True
        if low in ("n", "no"):
            return False
        raise ValueError(f"'{spec.key}' takes yes or no")
    if t in ("refs", "element_map", "site_map"):
        return coerce(spec, _tokens(text), source="cli")
    if t in ("text", "str", "material"):
        return coerce(spec, answer, source="cli")
    return coerce(spec, text, source="cli")


#: the keys of the Magnetic order set (``mace.magnetic.specs``): ``mace.magnetic.cli.ask`` asks them at its own two
#: places of a flow (MAG-SPEC §6.2), so the generated prompts never do
ASKED_ELSEWHERE = "magnetic."
#: the server function an ``orderings`` field's entries come from (CODES §11 ``"source"``)
ORDERINGS_SOURCE = "magnetic"


def asked_elsewhere(spec: OptionSpec) -> bool:
    """Whether the generated prompts leave ``spec`` out: a grayed spec (nothing is asked or set for it) or one of
    the Magnetic order set (``ASKED_ELSEWHERE``)."""
    return bool(spec.grayed_reason) or spec.key.startswith(ASKED_ELSEWHERE)


def ask(specs: Sequence[OptionSpec], selection: PartialSelection, *, label: str, values: Mapping[str, Any] = (),
        read: Optional[Callable[[str], str]] = None, write: Optional[Callable[[str], None]] = None,
        ctx: Optional[OfferContext] = None, tier: Optional[str] = None,
        parent_values: Optional[Mapping[str, Any]] = None, mapped: Any = None,
        layout: Optional["PromptLayout"] = None) -> Dict[str, Any]:
    """Ask the visible specs in order (CODES §10.2) and return only the keys the user typed (canonical).

    ``layout`` (a code's ``prompt_layout``, QL-H1b): the banner, the "use these default settings?" gate, the
    sections with their own expert gates, a section's defaults gate and the merged questions (``_ask_layout``);
    ``None`` is the walk below, unchanged.

    Enter keeps the resolved default and is not recorded; ``values`` (canonical) are given values the
    prompts show as their defaults. Before the first visible advanced spec one Expert gate is asked
    (``n`` or Enter skips every advanced spec). ``b``/``back`` goes back one answered prompt on choice,
    number, seed and bool prompts. The specs of a ``KEY_TABLE_SECTIONS`` section are not walked: after
    the walk, with the gate answered yes, one key loop asks for a key name and then its value until Enter
    (``_key_loop``; CODES §10.2 change, PQ-B2 §1.8).
    """
    _backend(selection.code)
    specs = tuple(s for s in specs if not asked_elsewhere(s))
    validate_specs(specs, host="builder" if selection.code is None else "setup", label=label)
    if read is None:
        from mace.utils.piped_answers import read_answer as read
    if write is None:
        from mace.utils.ui import print as write
    if layout is not None:
        _collision_check(specs, label, layout)
        return _ask_layout(specs, selection, label=label, values=values, read=read, write=write, ctx=ctx, tier=tier,
                           parent_values=parent_values, mapped=mapped, layout=layout)
    from mace.utils.piped_answers import stop_if_out_of_step
    given = dict(values or {})
    typed: Dict[str, Any] = {}
    stack: List[Tuple[int, Optional[str]]] = []      # answered prompts: (spec index, key or None for the gate)
    expert: Optional[bool] = None
    table = _table(specs)
    i = 0
    write(BACK_HINT)
    while True:
        i, expert = _walk(specs, selection, i, expert, given, typed, stack, label=label, read=read, write=write,
                          ctx=ctx, tier=tier, parent_values=parent_values, mapped=mapped)
        if not table:
            break
        if expert is None:                       # no walked spec was advanced: the gate before the loop
            reply = _ask_one(read, write, stop_if_out_of_step, _gate_prompt(label), ("y", "yes", "n", "no", ""),
                             back=True, nothing=not stack)
            if reply == "b":
                i = _go_back(stack, typed)
                continue
            expert = reply in ("y", "yes")
            stack.append((i, None))
        if not expert or not _key_loop(table, specs, selection, given, typed, label=label, read=read, write=write,
                                       ctx=ctx, tier=tier, parent_values=parent_values, mapped=mapped,
                                       can_back=bool(stack)):
            break
        back_to = stack.pop()                    # "b" at the loop with nothing set: back into the walk
        if back_to[1] is None:
            expert = None
        else:
            typed.pop(back_to[1], None)
        i = back_to[0]
    return typed


def _walk(specs, selection, i, expert, given, typed, stack, *, label, read, write, ctx, tier, parent_values,
          mapped) -> Tuple[int, Optional[bool]]:
    """``ask``'s walk from spec ``i`` to the end (the key-table specs left out): (``len(specs)``, the gate)."""
    from mace.utils.piped_answers import stop_if_out_of_step
    while i < len(specs):
        spec = specs[i]
        if spec.section in KEY_TABLE_SECTIONS:   # reached through the key loop
            i += 1
            continue
        resolved, _ = validate_with_origins(specs, {**given, **typed}, selection, ctx=ctx, tier=tier,
                                            parent_values=parent_values, mapped=mapped, source="plan")
        if spec.key not in resolved:
            i += 1
            continue
        if spec.advanced and expert is None:
            reply = _ask_one(read, write, stop_if_out_of_step, _gate_prompt(label), ("y", "yes", "n", "no", ""),
                             back=True, nothing=not stack)
            if reply == "b":
                i = _go_back(stack, typed)
                continue
            expert = reply in ("y", "yes")
            stack.append((i, None))
            continue
        if spec.advanced and not expert:
            i += 1
            continue
        default = resolved[spec.key].value
        current = {k: r.value for k, r in resolved.items()}
        choices = (_offered_choices(spec, current, ctx, selection.code)
                   if spec.type in ("choice", "dynamic_choice") else [])
        can_back = spec.type in _BACK_TYPES and not any(str(ch.value).lower() in _BACK for ch in choices)
        if _grouped(spec):
            value = _ask_grouped(spec, label, default, choices, read=read, write=write, stop=stop_if_out_of_step,
                                 can_back=can_back and bool(stack))
            low = "b" if value is _BACK_ASKED else ""
            can_back = can_back and value is _BACK_ASKED
        else:
            for line in _list_lines(spec, choices, label):
                write(line)
        prompt = _prompt(spec, label, default, choices)
        _sites_line(spec, ctx, write)
        invalid = 0
        while not _grouped(spec):
            answer = read(prompt)
            low = answer.strip().lower()
            if can_back and low in _BACK:
                if not stack:
                    write("nothing to go back to")
                    continue
                break
            if answer.strip() == "":
                value = _INVALID
                break
            try:
                value = _parse_answer(spec, answer, choices, _code_for(label))
                break
            except ValueError as exc:
                invalid += 1
                write(_answer_refusal(spec, label, answer, exc, choices))
                stop_if_out_of_step(invalid, prompt, _expected(spec, choices))
        if can_back and low in _BACK:
            back_to = stack.pop()
            if back_to[1] is None:
                expert = None
            else:
                typed.pop(back_to[1], None)
            i = back_to[0]
            continue
        if value is not _INVALID:
            typed[spec.key] = value
        stack.append((i, spec.key))
        i += 1
    return i, expert


def _table_name(spec: OptionSpec) -> str:
    """The key a key-table spec sets: its key after the code prefix (``qe.ecfixed`` -> ``ecfixed``)."""
    return spec.key.split(".", 1)[1] if "." in spec.key else spec.key


def _loop_refusal(answer: str, code: str, label: str, specs: Sequence[OptionSpec], backend: Any) -> str:
    """Why the key loop does not take ``answer``: another option's key (``OWN_OPTION``), the backend's L or P
    row text, else the unknown-setting text of ``validate``."""
    name = answer[len(code) + 1:] if code and answer.lower().startswith(code + ".") else answer
    full = f"{code}.{name}" if code else name
    own = {s.key.lower(): s for s in specs if s.section not in KEY_TABLE_SECTIONS}
    other = own.get(full.lower())
    if other is not None:
        return OWN_OPTION.format(key=name, flag=_flag(other))
    text = _key_table_refusal(backend, code, full, None, {s.key: s for s in specs})
    return text if text is not None else _unknown_text(full, label, {s.key: s for s in specs})


def _key_loop(table, specs, selection, given, typed, *, label, read, write, ctx, tier, parent_values, mapped,
              can_back) -> bool:
    """The key-table loop (CODES §10.2; PQ-B2 §1.8): a key name, then its value, until Enter (False). A name
    the table does not take is refused (``_loop_refusal``) and asked again; the value goes through ``coerce``
    and the specs' ``check_fn``s (the refusals of that key). ``b`` at the key prompt undoes the last key the
    loop set, else returns True (back into the walk); ``b`` or Enter at a value prompt sets nothing."""
    from mace.utils.piped_answers import stop_if_out_of_step as stop
    backend = _backend(selection.code)
    code = selection.code or ""
    names = {_table_name(s).lower(): s for s in table}
    names.update({s.key.lower(): s for s in table})
    done: List[str] = []
    prompt = _key_prompt(label)
    invalid = 0
    write(f"{label} expert keys: type a key name, then its value (Enter finishes)")
    while True:
        answer = read(prompt).strip()
        low = answer.lower()
        if low == "":
            return False
        if low in _BACK:
            if done:
                typed.pop(done.pop(), None)
            elif can_back:
                return True
            else:
                write("nothing to go back to")
            continue
        resolved, _ = validate_with_origins(specs, {**given, **typed}, selection, ctx=ctx, tier=tier,
                                            parent_values=parent_values, mapped=mapped, source="plan")
        spec = names.get(low)
        if spec is None or spec.key not in resolved:
            invalid += 1
            write(_loop_refusal(answer, code, label, specs, backend))
            stop(invalid, prompt, "a key name of the table")
            continue
        invalid = 0
        value = _table_value(spec, specs, selection, given, typed, resolved, label=label, read=read, write=write,
                             ctx=ctx, tier=tier, parent_values=parent_values, mapped=mapped)
        if value is not _INVALID:
            typed[spec.key] = value
            done.append(spec.key)


def _table_value(spec, specs, selection, given, typed, resolved, *, label, read, write, ctx, tier, parent_values,
                 mapped) -> Any:
    """One key-table value, asked as the walk asks a spec and checked as ``validate`` checks it."""
    from mace.utils.piped_answers import stop_if_out_of_step as stop
    current = {k: r.value for k, r in resolved.items()}
    choices = _offered_choices(spec, current, ctx, selection.code) if spec.type in ("choice", "dynamic_choice") else []
    for line in _list_lines(spec, choices, label):
        write(line)
    prompt = _prompt(spec, label, resolved[spec.key].value, choices)
    _sites_line(spec, ctx, write)
    can_back = spec.type in _BACK_TYPES and not any(str(ch.value).lower() in _BACK for ch in choices)
    invalid = 0
    while True:
        answer = read(prompt)
        if answer.strip() == "" or can_back and answer.strip().lower() in _BACK:
            return _INVALID
        try:
            value = _parse_answer(spec, answer, choices, _code_for(label))
        except ValueError as exc:
            invalid += 1
            write(_answer_refusal(spec, label, answer, exc, choices))
            stop(invalid, prompt, _expected(spec, choices))
            continue
        _, refusals = validate_with_origins(specs, {**given, **typed, spec.key: value}, selection, ctx=ctx,
                                            tier=tier, parent_values=parent_values, mapped=mapped, source="plan")
        mine = [r for r in refusals if r.axis == spec.key]
        if not mine:
            return value
        invalid += 1
        write(mine[0].reason)
        stop(invalid, prompt, _expected(spec, choices))


def _go_back(stack: List[Tuple[int, Optional[str]]], typed: Dict[str, Any]) -> Optional[int]:
    back_to = stack.pop()
    if back_to[1] is not None:
        typed.pop(back_to[1], None)
    return back_to[0]


def _ask_one(read, write, stop, prompt: str, valid: Sequence[str], *, back: bool, nothing: bool) -> str:
    """The Expert gate: ``"y"``/``"n"`` (Enter is ``n``) or ``"b"`` to go back."""
    invalid = 0
    while True:
        low = read(prompt).strip().lower()
        if back and low in _BACK:
            if nothing:
                write("nothing to go back to")
                continue
            return "b"
        if low in valid:
            return "y" if low in ("y", "yes") else "n"
        invalid += 1
        write(ENTER_YES_NO)
        stop(invalid, prompt, "yes or no")


def _expected(spec: OptionSpec, choices: Sequence[Choice]) -> str:
    if spec.type in ("choice", "dynamic_choice"):
        return "one of " + ", ".join(str(n) for n in _labels().choice_numbers(spec, list(choices)))
    if spec.type == "bool":
        return "yes or no"
    return f"a valid {spec.type} value"


# --- the layout-driven prompts (QL-H1b; CODES §10.2 change; QE_PARITY.md §3.2) -----------------------------------

class GoBack(Exception):
    """``ask`` with ``layout.back_out``: "b" at its first prompt, so the caller re-asks its own last question."""


@dataclasses.dataclass(frozen=True)
class MergedChoice:
    """One choice of a merged question with ``options`` (G1). ``values`` are written when it is picked (the other
    keys of the question cleared); ``asks`` are the keys asked after it (``N - Custom…``); ``match`` the resolved
    values that make it the default (``values`` when None; a choice with ``asks`` is the default when its keys are
    set and no other choice matches); ``offered``/``reason``/``short`` gray it with its full reason and caption;
    ``name`` is the text an answer rule chooses it by (the label when empty); ``note``, when set, is the source its
    default line names while it is the default (``merged_line``; else its first key's source)."""
    label: str
    values: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    asks: Tuple[str, ...] = ()
    match: Optional[Mapping[str, Any]] = None
    offered: bool = True
    reason: str = ""
    short: str = ""
    name: str = ""
    note: str = ""


@dataclasses.dataclass(frozen=True)
class MergedQuestion:
    """One choice that sets several keys (ruling 9: what is optimized). ``choices(dimensionality)`` gives
    ``(label, {key: canonical value})`` in menu order; ``current(dimensionality, values)`` the label of the resolved
    values (the default). The answer writes its keys as typed values (the others of ``keys`` are cleared).

    G1: ``options(values, ctx)`` (resolved values, the offer context), when given, lists ``MergedChoice``s instead
    (grayed choices, ``Custom…`` choices that ask their keys, labels from resolved values); ``start`` is the number
    of the first choice (0 for a tier list, as CRYSTAL numbers its tiers)."""
    id: str
    text: str
    section: str
    keys: Tuple[str, ...]
    choices: Callable[[Optional[int]], Sequence[Tuple[str, Mapping[str, Any]]]]
    current: Callable[[Optional[int], Mapping[str, Any]], str]
    options: Optional[Callable[[Mapping[str, Any], Any], Sequence[MergedChoice]]] = None
    start: int = 1


@dataclasses.dataclass(frozen=True)
class DisplayQuestion:
    """A list asked before the key ``before`` and never recorded (G9: the method type): ``choices()`` the
    ``Choice``s, grayed ones with their reasons; Enter keeps ``default``; a grayed pick is asked again after its full
    reason."""
    id: str
    text: str
    section: str
    before: str
    choices: Callable[[], Sequence[Choice]]
    default: Any


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, float) or isinstance(b, float):
        try:
            return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=0.0)
        except (TypeError, ValueError):
            return False
    return _thaw(a) == _thaw(b)


def merged_options(m: "MergedQuestion", dim: Optional[int], values: Mapping[str, Any], ctx: Any = None
                   ) -> List[MergedChoice]:
    """The choices of ``m`` (its ``options``, else its plain ``choices`` as offered ``MergedChoice``s)."""
    if m.options is not None:
        return list(m.options(values, ctx))
    return [MergedChoice(label, dict(vals)) for label, vals in m.choices(dim)]


def merged_default(m: "MergedQuestion", dim: Optional[int], values: Mapping[str, Any],
                   options: Sequence[MergedChoice]) -> MergedChoice:
    """The choice the resolved ``values`` stand for (Enter keeps it)."""
    if m.options is None:
        label = m.current(dim, values)
        return next((o for o in options if o.label == label), MergedChoice(label, {}))
    for o in options:
        if not o.asks and all(_same(values.get(k), v) for k, v in (o.values if o.match is None else o.match).items()):
            return o
    for o in options:
        if o.asks and all(values.get(k) is not None for k in o.asks):
            return o
    return next((o for o in options if o.offered), options[0])


@dataclasses.dataclass(frozen=True)
class PromptLayout:
    """How ``ask`` arranges a code's specs (a backend's optional ``prompt_layout(selection)``).

    ``sections``: ordered ``(id, label)``; ``section_of``: key -> section id (a key without one goes to a last
    "Other settings" section); ``order``: the key order inside the sections (the rest in spec order after);
    ``advanced``: key -> advanced, over the spec's own flag; ``yes_keys``: what "use these default settings?" Yes
    asks; ``default_gates``: section id -> the words of its own defaults gate ("spin and occupation"); ``merged``:
    the merged questions; ``intro``: lines printed before the defaults (the caller's structure summary);
    ``back_out``: "b" at the first prompt raises ``GoBack``. No sections: one implicit section whose gate is the
    Expert gate of the plain walk."""
    sections: Tuple[Tuple[str, str], ...] = ()
    section_of: Mapping[str, str] = dataclasses.field(default_factory=dict)
    order: Tuple[str, ...] = ()
    advanced: Mapping[str, bool] = dataclasses.field(default_factory=dict)
    yes_keys: Tuple[str, ...] = ()
    default_gates: Mapping[str, str] = dataclasses.field(default_factory=dict)
    merged: Tuple[MergedQuestion, ...] = ()
    intro: Tuple[str, ...] = ()
    back_out: bool = False
    #: G6: sections no surface draws or asks (a key placed in one is taken from a flag or an options file only)
    hidden_sections: Tuple[str, ...] = ()
    #: G9: lists asked and never recorded (the method type)
    questions: Tuple[DisplayQuestion, ...] = ()
    #: G5: the dimensionality detected from the structure, when the caller's answer may differ from it
    detected: Optional[int] = None
    #: key -> the ``When`` (over the resolved values) under which the walk asks it, the banner lists it and the form
    #: draws it (FIX-W20). Display only: the key still resolves and is recorded as before, so no written input or
    #: run record moves (a ``visible_when`` would drop it from both)
    ask_when: Mapping[str, When] = dataclasses.field(default_factory=dict)
    #: key -> ``fn(selection, values, ctx)``: the banner's text after ``<Label>: `` (value and source) where the run
    #: writes something other than the key's resolved value (QE's moments from the structure's file), else None for
    #: the key's own default line. Display only
    banner_text: Mapping[str, Callable[..., Optional[str]]] = dataclasses.field(default_factory=dict)
    #: place -> ``fn(answer)`` the walk calls once the place is answered: ``"defaults"`` (the defaults gate, answer
    #: True for Yes) or a key (its value, typed or the default kept): where a caller asks a block of its own (the
    #: Magnetic order question, MAG-SPEC §6.2)
    after: Mapping[str, Callable[[Any], Any]] = dataclasses.field(default_factory=dict)


_OTHER_SECTION = ("", "Other settings")


def _ask_map(selection: PartialSelection, ctx: Optional[OfferContext], parent_values: Any, mapped: Any,
             current: Mapping[str, Any]) -> Dict[str, Any]:
    """The mapping a layout's ``ask_when`` reads: the selection's axes, the context refs and ``field:<key>`` of each
    resolved value."""
    out = _mapping(selection, ctx, parent_values, mapped)
    out.update({"field:" + k: v for k, v in current.items()})
    return out


def _asked(layout: Optional["PromptLayout"], key: str, mapping: Mapping[str, Any]) -> bool:
    """Whether ``layout`` asks, lists and draws ``key`` for the resolved values in ``mapping`` (``ask_when``)."""
    gate = (getattr(layout, "ask_when", None) or {}).get(key)
    return gate is None or gate(mapping)


def _merged_default_line(m: "MergedQuestion", by_key: Mapping[str, OptionSpec],
                         resolved: Mapping[str, ResolvedDefault], backend: Any, selection: PartialSelection,
                         tier: Optional[str], ctx: Optional[OfferContext], detected: Optional[int] = None
                         ) -> Tuple[Optional[str], Tuple[str, ...]]:
    """``(line, asks)`` of a merged question for its resolved values: ``Default <n> - <label> · <source>`` (R4), the
    source the default choice's ``note`` or else the first of its keys whose default line names one; ``(None, keys)``
    while a ``Custom…`` choice is the default (the keys it asks keep their own lines)."""
    current = {k: r.value for k, r in resolved.items()}
    dim = selection.dimensionality
    options = merged_options(m, dim, current, ctx)
    if not options:
        return None, ()
    default = merged_default(m, dim, current, options)
    if default.asks:
        return None, tuple(default.asks)
    at = next((i for i, o in enumerate(options) if o is default), None)
    if at is None:
        at = next((i for i, o in enumerate(options) if o.label == default.label), None)
    source = default.note
    for key in m.keys:
        spec, r = by_key.get(key), resolved.get(key)
        if source or spec is None or r is None or r.value is None:
            continue
        choices = (_offered_choices(spec, current, ctx, selection.code)
                   if spec.type in ("choice", "dynamic_choice") else [])
        line = _default_line(spec, r, backend, selection, tier, choices, ctx=ctx, current=current, detected=detected)
        if line.startswith("Default ") and " · " in line:
            source = line.split(" · ", 1)[1]
    text = "Default %s" % (default.label if at is None else "%d - %s" % (m.start + at, default.label))
    return (text + " · " + source if source else text), ()


def _merged_noted(m: "MergedQuestion", resolved: Mapping[str, ResolvedDefault], ctx: Optional[OfferContext]) -> bool:
    """Whether the default choice of ``m`` carries its own source (a writer's policy, as a hybrid OPT's atoms only)."""
    current = {k: r.value for k, r in resolved.items()}
    options = merged_options(m, None, current, ctx) if m.options is not None else []
    return bool(options) and bool(merged_default(m, None, current, options).note)


def _custom_named_line(m: "MergedQuestion", by_key: Mapping[str, OptionSpec], resolved: Mapping[str, ResolvedDefault],
                       backend: Any, selection: PartialSelection, tier: Optional[str], ctx: Optional[OfferContext],
                       detected: Optional[int] = None) -> Optional[str]:
    """``<n> - <label> · <source>`` of a ``Custom…`` default whose label names the values it stands for (LAMMPS's
    "Custom… (forces 0.013 eV/Å)"), the source its first key's; None for a plain ``Custom…`` (its keys keep their
    own lines)."""
    current = {k: r.value for k, r in resolved.items()}
    options = merged_options(m, selection.dimensionality, current, ctx)
    default = merged_default(m, selection.dimensionality, current, options) if options else None
    if default is None or not default.asks or not default.name or default.label == default.name:
        return None
    at = next(i for i, o in enumerate(options) if o is default)
    source = ""
    for key in m.keys:
        spec, r = by_key.get(key), resolved.get(key)
        if source or spec is None or r is None or r.value is None:
            continue
        line = _default_line(spec, r, backend, selection, tier, ctx=ctx, current=current, detected=detected)
        if line.startswith("Default ") and " · " in line:
            source = line.split(" · ", 1)[1]
    text = "%d - %s" % (m.start + at, default.label)
    return text + " · " + source if source else text


def merged_line(m: "MergedQuestion", selection: PartialSelection, values: Mapping[str, Any], *,
                specs: Optional[Sequence[OptionSpec]] = None, ctx: Optional[OfferContext] = None) -> str:
    """The default line of the merged question ``m`` (R4, ``Default <n> - <label> · <source>``) as the form draws it:
    its own keys left unset and every other resolved value of ``values`` as it stands (a hybrid functional makes
    "Atoms only" the default of what to optimize). The CLI banner prints the same text (``banner_lines``)."""
    specs = tuple(specs_for(selection, ctx=ctx) if specs is None else specs)
    by_key = {s.key: s for s in specs}
    rest = {k: v for k, v in (values or {}).items() if k in by_key and k not in m.keys and v is not None}
    resolved, _ = validate_with_origins(specs, rest, selection, ctx=ctx, source="plan")
    line, _ = _merged_default_line(m, by_key, resolved, _backend(selection.code), selection, None, ctx)
    return line or ""


def _defaults_prompt(label: str, words: str = "") -> str:
    """The defaults gate (QE_PARITY.md §3.2 step 0a, "keep": CRYSTAL's "use these default settings?" is a Setup
    known question, S1) and a section's own defaults gate (step 11)."""
    if not words:
        return f"{label} keep these default settings? [Y/n] "
    return f"{label} use these default {words} settings? [Y/n] "


def _section_gate_prompt(label: str, section_label: str, key_table: bool = False) -> str:
    """A section's Expert gate; a key-table section's (``KEY_TABLE_SECTIONS``) says what it opens, in the section's
    own words: "QE set other pw.x keys? [y/N] "."""
    if key_table and section_label:
        return f"{label} set {section_label[:1].lower()}{section_label[1:]}? [y/N] "
    return f"{label} {section_label} advanced settings? [y/N] " if section_label else _gate_prompt(label)


def _merged_prompt(label: str, m: MergedQuestion, n: int, default: str) -> str:
    return f"Select {label} {_labels().select_text(m.text)} ({m.start}-{m.start + n - 1}) [{default}]: "


def _display_prompt(label: str, q: DisplayQuestion, n: int, default: str) -> str:
    return f"Select {label} {_labels().select_text(q.text)} (1-{n}) [{default}]: "


def _layout_sections(layout: PromptLayout) -> List[Tuple[str, str]]:
    return list(layout.sections) + [_OTHER_SECTION] if layout.sections else [("", "")]


def _layout_prompts(label: str, layout: PromptLayout) -> Dict[str, str]:
    """Each gate and merged question of ``layout`` (id -> a prompt with an empty default): ``defaults``,
    ``defaults:<section>``, ``expert:<section>`` (``expert`` without sections), ``merged:<id>``."""
    out = {"defaults": _defaults_prompt(label)}
    for sec, words in layout.default_gates.items():
        out["defaults:" + sec] = _defaults_prompt(label, words)
    for sec, sec_label in _layout_sections(layout):
        out[("expert:" + sec) if sec or layout.sections else "expert"] = _section_gate_prompt(
            label, sec_label, sec in KEY_TABLE_SECTIONS)
    for m in layout.merged:
        out["merged:" + m.id] = _merged_prompt(label, m, 2, "")
    for q in layout.questions:
        out["display:" + q.id] = _display_prompt(label, q, 2, "")
    return out


def layout_regexes(label: str, layout: PromptLayout) -> Dict[str, str]:
    """An anchored regex for each prompt ``_layout_prompts`` names (the default bracket free)."""
    out = {}
    for key, prompt in _layout_prompts(label, layout).items():
        if key.startswith("merged:"):
            m = next(x for x in layout.merged if "merged:" + x.id == key)
            out[key] = (r"(?:^|\n)" + re.escape(f"Select {label} {_labels().select_text(m.text)}")
                        + r" \(\d+-\d+\) \[[^\n]*\]: $")
        elif key.startswith("display:"):
            q = next(x for x in layout.questions if "display:" + x.id == key)
            out[key] = (r"(?:^|\n)" + re.escape(f"Select {label} {_labels().select_text(q.text)}")
                        + r" \(1-\d+\) \[[^\n]*\]: $")
        else:
            out[key] = r"(?:^|\n)" + re.escape(prompt.rstrip()) + r" $"
    return out


def _escape_markup(text: str) -> str:
    from mace.utils import ui
    return ui._escape(text)


_BANNER_ORIGINS = ("deviation", "policy", "parent", "parent-mapped", "user")


def _manual_of(backend: Any, spec: OptionSpec, kind: Optional[str]) -> Any:
    """The code's ``ManualDefault`` for ``spec``'s setting, or None (no backend, a literal default, no row)."""
    rule = spec.default
    if backend is None or not isinstance(rule, DefaultRule):
        return None
    try:
        return backend.manual_default(rule.setting, kind)
    except KeyError:
        return None


def _policy_name(spec: OptionSpec, code: Optional[str], selection: PartialSelection,
                 tier: Optional[str]) -> Optional[str]:
    """The policy that resolves ``spec`` (a ``policy:``/``<prefix>:`` deviation value, else the rule's policy)."""
    rule = spec.default
    if not isinstance(rule, DefaultRule):
        return None
    row = _deviations().deviation_for(rule.setting, base_kind(selection.calc_type) or "*", _tier_eff(rule, tier),
                                      code=code)
    if row is not None and row.kind in ("switch", "mace_choice"):
        special = _special(row.value)
        if special is not None:
            return special
    return rule.policy


def _display_policy(spec: OptionSpec, selection: PartialSelection, current: Mapping[str, Any],
                   ctx: Optional[OfferContext] = None) -> Optional[Tuple[Any, str]]:
    """G4: ``(value, policy)`` of an unset field whose value the code's writer resolves (the ``DISPLAY_POLICIES``
    row of ``mace.codes.<code>.defaults``: key -> ``"module:function"`` called with the selection, the resolved values
    and the context), else None. Display only: nothing is stored or typed."""
    target = _labels()._table(selection.code, "DISPLAY_POLICIES").get(spec.key)
    if not target:
        return None
    try:
        return _import_target(target)(selection, current, ctx)
    except Exception:  # boundary: a display hook never breaks a surface; the line says Not set
        return None


def _default_line(spec: OptionSpec, r: ResolvedDefault, backend: Any, selection: PartialSelection,
                  tier: Optional[str], choices: Sequence[Choice] = (), *, ctx: Optional[OfferContext] = None,
                  current: Optional[Mapping[str, Any]] = None, detected: Optional[int] = None) -> str:
    """``labels.default_line`` for one resolved field (display only; ``r`` is untouched): G4's display policies for
    an unset field; G2, a literal-default axis mirror (``record=False``, MACE's default, not the code's) reads as
    MACE's with the code's manual value of the same key; G5, ``detected`` (the dimensionality detected from the
    structure, as the caller names it) for ``POLICY_DETECTED``. The context's structure is not asked for it: it is
    built at the answered dimensionality, so it cannot tell an answer from a detection (U-032)."""
    code = selection.code if backend is not None else None
    kind = base_kind(selection.calc_type)
    manual = _manual_of(backend, spec, kind)
    policy = _policy_name(spec, code, selection, tier) if r.origin == "policy" else None
    if r.value is None and code:
        shown = _display_policy(spec, selection, current or {}, ctx)
        if shown is not None:
            r, policy = ResolvedDefault(shown[0], "policy"), shown[1]
    elif (r.origin == "manual" and backend is not None and not spec.record and spec.default is not None
          and not isinstance(spec.default, DefaultRule)):
        try:
            manual = backend.manual_default(spec.key, kind)
        except KeyError:
            manual = None
        r = ResolvedDefault(r.value, "deviation", r.note)
    return _labels().default_line(spec, r, manual, code, choices=choices, policy=policy, detected=detected)


def _display(spec: OptionSpec, value: Any, code: Optional[str], choices: Sequence[Choice] = ()) -> str:
    """A value as a surface's text (the form's ``display`` keys): a choice's label, else ``labels.fmt_value``."""
    if value is None:
        return ""
    if spec.type in ("choice", "dynamic_choice"):
        return _choice_label(spec, choices, value)
    return _labels().fmt_value(spec, value, code, with_unit=False)


_POSITION: List["re.Pattern"] = []


def _without_position(text: str) -> str:
    """A choice's text without its menu position (``1 - 3D`` -> ``3D``, ``Hybrid 4 - HSE06`` -> ``HSE06``): the
    banner and ``--explain-defaults`` print a choice by its label, the number belonging to the menu alone."""
    if not _POSITION:
        shorts = sorted(set(_labels().GROUP_SHORT.values()), key=len, reverse=True)
        _POSITION.append(re.compile(r"^(?:(?:%s) )?\d+ - " % "|".join(re.escape(g) for g in shorts)))
    return _POSITION[0].sub("", text, count=1)


def _shown_unset(spec: OptionSpec, selection: PartialSelection, current: Mapping[str, Any],
                 ctx: Optional[OfferContext]) -> Optional[Tuple[Any, str]]:
    """G4's ``(value, policy)`` of an unset key the code's writer still writes (a 2D cell's Coulomb cutoff, the
    family, the written cell), else None: such a key is listed by the banner and ``--explain-defaults``."""
    return _display_policy(spec, selection, current, ctx) if selection.code else None


def banner_origin(r: ResolvedDefault) -> str:
    """The origin ``--explain-defaults`` names: a spec's own literal default (``resolve_default``'s "manual" with no
    note, as QE's HSE06 and D3(BJ), which no code manual gives) is MACE's; every other origin as resolved."""
    return "MACE" if r.origin == "manual" and not r.note else r.origin


def _origin_words(spec: OptionSpec, r: ResolvedDefault, code: Optional[str], selection: PartialSelection,
                 tier: Optional[str] = None) -> str:
    """Where ``--explain-defaults`` says a value comes from, in words (U-315): "yours", "from the parent", "MACE's
    default", "<program>'s default" (the code's manual), or a policy's own words ("from the structure")."""
    o = r.origin
    if o == "user":
        return "yours"
    if o in ("parent", "parent-mapped"):
        return "from the parent"
    if o == "manual":
        return "%s's default" % _labels().program(code) if r.note and code else "MACE's default"
    if o == "policy":
        text = _labels().POLICY_TEXT.get(_policy_name(spec, code, selection, tier) or "", "")
        return text if text and text != "MACE" else "MACE's default"
    if o == "deviation":
        return "MACE's default"
    return o


def banner_lines(specs: Sequence[OptionSpec], selection: PartialSelection, *, label: str,
                 values: Mapping[str, Any] = (), ctx: Optional[OfferContext] = None, tier: Optional[str] = None,
                 parent_values: Optional[Mapping[str, Any]] = None, mapped: Any = None,
                 layout: Optional[PromptLayout] = None, full: bool = False) -> List[str]:
    """The defaults banner (UX-1 §1.5; QE_PARITY.md §3.2 step 0): ``layout.intro``, then the values MACE sets or
    you changed (origins deviation, policy, parent, parent-mapped, user) per section in the layout's order, each as
    ``<Label>: <v> · <source>`` (the default line's text); a code with none says it uses its own defaults.

    ``full`` (``--explain-defaults``, decision 4 on UX-1): every resolved value but the key table's,
    in the layout's order, as ``<Label>: <v> (<origin>; <note>)``."""
    resolved, _ = validate_with_origins(specs, dict(values or {}), selection, ctx=ctx, tier=tier,
                                        parent_values=parent_values, mapped=mapped, source="plan")
    backend = _backend(selection.code)
    code = selection.code if backend is not None else None
    by_key = {s.key: s for s in specs}
    order = list(layout.order) if layout is not None else []
    keys = [k for k in order if k in by_key] + [s.key for s in specs if s.key not in order]
    if full:
        out = list(layout.intro) if layout is not None else []
        out.append(f"{label} defaults (value, origin):")
        current = {k: r.value for k, r in resolved.items()}
        for key in keys:
            spec, r = by_key[key], resolved.get(key)
            if r is None or spec.section in KEY_TABLE_SECTIONS:
                continue
            choices = (_offered_choices(spec, current, ctx, selection.code)
                       if spec.type in ("choice", "dynamic_choice") else [])
            unset = _shown_unset(spec, selection, current, ctx) if r.value is None else None
            if unset is not None:                # written by the writer though not set (G4): its value and why
                shown = _without_position(_labels().fmt_value(spec, unset[0], code, choices=choices))
                why = _labels().POLICY_TEXT.get(unset[1], "")
                why = why if why and why != "MACE" else "MACE's default"
                out.append(f"  {_text(spec, code)}: {shown} ({why})")
                continue
            if r.value is None:                  # unset: the caller shows it only with --explain-defaults-all
                out.append(f"  {_text(spec, code)}: - ({r.origin}{'; ' + r.note if r.note else ''})")
                continue
            shown = _labels().fmt_value(spec, r.value, code, choices=choices)
            out.append(f"  {_text(spec, code)}: {_without_position(shown)} "
                       f"({_origin_words(spec, r, code, selection, tier)}{'; ' + r.note if r.note else ''})")
        return out
    sections = _layout_sections(layout) if layout is not None else [("", "")]
    named = {sec for sec, _ in sections}
    rows: Dict[str, List[str]] = {sec: [] for sec, _ in sections}
    current = {k: r.value for k, r in resolved.items()}
    detected = getattr(layout, "detected", None)
    asked_map = _ask_map(selection, ctx, parent_values, mapped, current)
    # a merged question is listed once, by its own label and its choice (members only while Custom… is the default)
    merged_of = {k: m for m in (layout.merged if layout is not None else ()) for k in m.keys if k in by_key}
    merged_done: set = set()
    skip: set = set()

    def section_of(key, spec):
        if layout is None or not layout.sections:
            return ""
        sec = layout.section_of.get(key) or spec.section
        return sec if sec in named else ""

    for key in keys:
        spec, r = by_key[key], resolved.get(key)
        m = merged_of.get(key)
        if m is not None and m.id in merged_done:
            continue
        if m is not None:
            merged_done.add(m.id)
            line, custom = _merged_default_line(m, by_key, resolved, backend, selection, tier, ctx, detected)
            values_line = _custom_named_line(m, by_key, resolved, backend, selection, tier, ctx, detected) if custom else None
            if values_line:                      # a Custom… default that names its values: the one line (R4)
                rows[section_of(key, spec)].append(f"{m.text}: {_without_position(values_line)}")
                continue
            if not custom:
                moved = any(x is not None and x.origin in _BANNER_ORIGINS for x in (resolved.get(k) for k in m.keys))
                if line and (moved or _merged_noted(m, resolved, ctx)):
                    rows[section_of(key, spec)].append(f"{m.text}: {_without_position(line[len('Default '):])}")
                continue
            merged_of = {k: x for k, x in merged_of.items() if x.id != m.id}     # Custom…: the asked keys' lines
            skip.update(k for k in m.keys if k not in custom)
            if key in skip:
                continue
        if r is None or spec.section in KEY_TABLE_SECTIONS or key in skip:
            continue
        # an unset key the writer still writes (G4's display policy) is listed with what it writes (U-308)
        if r.origin not in _BANNER_ORIGINS and not (r.value is None and code and
                                                    _shown_unset(spec, selection, current, ctx) is not None):
            continue
        if not _asked(layout, key, asked_map):
            continue
        own = (layout.banner_text or {}).get(key) if layout is not None else None
        text = own(selection, current, ctx) if own is not None else None
        if text:                                 # what the run writes in place of the value (U-312)
            rows[section_of(key, spec)].append(f"{_text(spec, code)}: {text}")
            continue
        choices = (_offered_choices(spec, current, ctx, selection.code)
                   if spec.type in ("choice", "dynamic_choice") else [])
        line = _default_line(spec, r, backend, selection, tier, choices, ctx=ctx, current=current,
                             detected=detected)
        if line.startswith("Default "):
            text = _without_position(line[len("Default "):]) if choices else line[len("Default "):]
        else:                                    # a value computed later (a seed, a mesh without a structure)
            policy = _policy_name(spec, code, selection, tier) if r.origin == "policy" else None
            text = _labels().POLICY_TEXT.get(policy or "")
            if not text:
                continue
        rows[section_of(key, spec)].append(f"{_text(spec, code)}: {text}")
    out = list(layout.intro) if layout is not None else []
    if not any(rows.values()):
        out.append(f"{label} uses the code's own defaults for every setting.")
        return out
    out.append(f"{label} settings MACE sets or you changed:")
    for sec, sec_label in sections:
        if not rows[sec]:
            continue
        if sec_label:
            out.append(f"  {sec_label}:")
            out += [f"    {row}" for row in rows[sec]]
        else:
            out += [f"  {row}" for row in rows[sec]]
    return out


def _layout_steps(specs: Sequence[OptionSpec], layout: PromptLayout) -> List[Tuple[Any, ...]]:
    """The questions of a layout in order: ``("defaults",)``, ``("spec", key, "yes")`` for the Yes route, then per
    section ``("sdefaults", sec)``, ``("spec", key, sec)`` / ``("merged", id, sec)`` for the basic keys,
    ``("expert", sec)``, the advanced ``("spec", key, sec, "adv")``, or for a key-table section the gate and
    ``("loop", sec)``. A spec asked elsewhere (``asked_elsewhere``) has no step."""
    specs = [s for s in specs if not asked_elsewhere(s)]
    by_key = {s.key: s for s in specs}
    order = [k for k in layout.order if k in by_key] + [s.key for s in specs if s.key not in layout.order]
    named = {sec for sec, _ in layout.sections}
    merged_of = {k: m for m in layout.merged for k in m.keys}

    def sec_of(key):
        if not layout.sections:
            return ""
        sec = layout.section_of.get(key) or by_key[key].section
        return sec if sec in named else ""

    def adv(key):
        return layout.advanced.get(key, by_key[key].advanced)

    hidden = set(layout.hidden_sections)                     # G6: neither drawn nor asked
    order = [k for k in order if (layout.section_of.get(k) or by_key[k].section) not in hidden]
    steps: List[Tuple[Any, ...]] = [("defaults",)]
    steps += [("spec", k, "yes") for k in layout.yes_keys if k in by_key]
    for sec, _ in _layout_sections(layout):
        keys = [k for k in order if sec_of(k) == sec]
        if not keys:
            continue
        if sec in layout.default_gates:
            steps.append(("sdefaults", sec))
        if sec in KEY_TABLE_SECTIONS:
            steps += [("expert", sec), ("loop", sec)]
            continue
        for k in keys:
            if adv(k):
                continue
            steps += [("display", q.id, sec) for q in layout.questions if q.before == k]
            if k in merged_of:
                step = ("merged", merged_of[k].id, sec)
                if step not in steps:
                    steps.append(step)
                continue
            steps.append(("spec", k, sec))
        advanced = [k for k in keys if adv(k)]
        if advanced:
            steps.append(("expert", sec))
            steps += [("spec", k, sec, "adv") for k in advanced]
    return steps


def _ask_gate(read, write, stop, prompt: str, *, default_yes: bool, nothing: bool) -> str:
    """A gate: ``"y"``, ``"n"`` (Enter is the bracket's capital letter) or ``"b"``."""
    invalid = 0
    while True:
        low = read(prompt).strip().lower()
        if low in _BACK:
            if nothing:
                write("nothing to go back to")
                continue
            return "b"
        if low == "":
            return "y" if default_yes else "n"
        if low in ("y", "yes", "n", "no"):
            return low[0]
        invalid += 1
        write(ENTER_YES_NO)
        stop(invalid, prompt, "yes or no")


def _ask_layout(specs, selection, *, label, values, read, write, ctx, tier, parent_values, mapped, layout):
    """``ask`` with a layout (CODES §10.2 change, QL-H1b): the banner, the defaults gate (Yes: only
    ``layout.yes_keys``), then the sections in order, each section's basic specs (a merged question in place of its
    keys), its expert gate and advanced specs; a key-table section is its gate and PQ-B2's key loop. "b" goes back
    one answered question across gates and merged questions."""
    from mace.utils.piped_answers import stop_if_out_of_step as stop
    given = dict(values or {})
    typed: Dict[str, Any] = {}
    by_key = {s.key: s for s in specs}
    merged = {m.id: m for m in layout.merged}
    questions = {q.id: q for q in layout.questions}
    steps = _layout_steps(specs, layout)
    gates: Dict[Tuple[str, ...], bool] = {}
    stack: List[Tuple[int, Any]] = []        # (step index, undo): a gate key, or {key: previous typed value or _INVALID}
    dim = selection.dimensionality
    write(BACK_HINT)
    for line in banner_lines(specs, selection, label=label, values=given, ctx=ctx, tier=tier,
                             parent_values=parent_values, mapped=mapped, layout=layout):
        write(_escape_markup(line))

    def resolve():
        return validate_with_origins(specs, {**given, **typed}, selection, ctx=ctx, tier=tier,
                                     parent_values=parent_values, mapped=mapped, source="plan")[0]

    def nothing():
        return not stack and not layout.back_out

    def back(i):
        if not stack:
            raise GoBack()
        j, undo = stack.pop()
        if isinstance(undo, tuple):
            gates.pop(undo, None)
        else:
            for k, v in undo.items():
                if v is _INVALID:
                    typed.pop(k, None)
                else:
                    typed[k] = v
        return j

    def skipped(step, resolved):
        kind = step[0]
        if kind == "defaults":
            return False
        mp = _ask_map(selection, ctx, parent_values, mapped, {k: r.value for k, r in resolved.items()})

        def present(key):                    # resolved, and asked for these values (``layout.ask_when``)
            return key in resolved and _asked(layout, key, mp)

        if len(step) > 2 and step[2] == "yes":
            return gates.get(("defaults",)) is not True or not present(step[1])
        if gates.get(("defaults",)) is not False:
            return True
        sec = step[1] if kind in ("sdefaults", "expert", "loop") else step[2]
        if kind != "sdefaults" and gates.get(("sdefaults", sec)) is True:
            return True
        keys_here = [s for s in steps if len(s) > 2 and s[0] == "spec" and s[2] == sec]
        if kind == "sdefaults":
            return not any(present(s[1]) for s in keys_here) and not any(
                s[0] == "merged" and s[2] == sec for s in steps)
        if kind == "expert":
            if sec in KEY_TABLE_SECTIONS:
                return not any(by_key[k].section == sec and k in resolved for k in by_key)
            return not any(len(s) > 3 and present(s[1]) for s in keys_here)
        if kind == "loop":
            return gates.get(("expert", sec)) is not True
        if kind == "merged":
            return merged[step[1]].keys[0] not in resolved
        if kind == "display":
            return questions[step[1]].before not in resolved
        if len(step) > 3 and gates.get(("expert", sec)) is not True:
            return True
        return not present(step[1])

    i = 0
    while i < len(steps):
        step = steps[i]
        resolved = resolve()
        if skipped(step, resolved):
            i += 1
            continue
        kind = step[0]
        if kind in ("defaults", "sdefaults", "expert"):
            sec = step[1] if len(step) > 1 else ""
            if kind == "defaults":
                prompt = _defaults_prompt(label)
            elif kind == "sdefaults":
                prompt = _defaults_prompt(label, layout.default_gates[sec])
            else:
                prompt = _section_gate_prompt(label, dict(_layout_sections(layout)).get(sec, ""),
                                              sec in KEY_TABLE_SECTIONS)
            reply = _ask_gate(read, write, stop, prompt, default_yes=kind != "expert", nothing=nothing())
            if reply == "b":
                i = back(i)
                continue
            gates[step] = reply == "y"
            stack.append((i, step))
            if kind == "defaults" and "defaults" in layout.after:
                layout.after["defaults"](reply == "y")
            i += 1
            continue
        if kind == "loop":
            table = [s for s in specs if s.section == step[1]]
            if _key_loop(table, specs, selection, given, typed, label=label, read=read, write=write, ctx=ctx,
                         tier=tier, parent_values=parent_values, mapped=mapped, can_back=True):
                i = back(i)
                continue
            i += 1
            continue
        if kind == "display":
            q = questions[step[1]]
            listed = list(q.choices())
            keep = next((ch for ch in listed if ch.value == q.default), listed[0])
            for n, ch in enumerate(listed, 1):
                write(_choice_line(n, ch.label, ch.offered, ch.short))
            prompt = _display_prompt(label, q, len(listed), keep.label)
            invalid, went_back = 0, False
            while True:
                answer = read(prompt).strip()
                if answer.lower() in _BACK:
                    if nothing():
                        write("nothing to go back to")
                        continue
                    went_back = True
                    break
                if answer == "":
                    break
                ch = _pick(answer, listed, dict(enumerate(listed, 1)))
                if ch is not None and ch.offered:
                    break
                invalid += 1
                write(_not_available(ch) if ch is not None else _enter_number(1, len(listed)))
                stop(invalid, prompt, "one of " + ", ".join(str(n) for n in range(1, len(listed) + 1)))
            if went_back:
                i = back(i)
                continue
            stack.append((i, {}))                # never recorded: nothing to undo
            i += 1
            continue
        if kind == "merged":
            m = merged[step[1]]
            current = {k: r.value for k, r in resolved.items()}
            options = merged_options(m, dim, current, ctx)
            default = merged_default(m, dim, current, options)
            numbers = list(range(m.start, m.start + len(options)))
            for n, o in zip(numbers, options):
                write(_choice_line(n, o.label, o.offered, o.short))
            prompt = _merged_prompt(label, m, len(options), default.label)
            expected = "one of " + ", ".join(str(n) for n in numbers)
            invalid, picked = 0, None
            while True:
                answer = read(prompt).strip()
                low = answer.lower()
                if low in _BACK:
                    if nothing():
                        write("nothing to go back to")
                        continue
                    picked = "b"
                    break
                if low == "":
                    break
                hit = [o for n, o in zip(numbers, options) if answer.isdigit() and int(answer) == n]
                hit = hit or [o for o in options if low in (o.label.lower(), (o.name or o.label).lower())]
                if hit and hit[0].offered:
                    picked = hit[0]
                    break
                invalid += 1
                write(_not_available(hit[0]) if hit else _enter_number(numbers[0], numbers[-1]))
                stop(invalid, prompt, expected)
            if picked == "b":
                i = back(i)
                continue
            undo = {k: typed.get(k, _INVALID) for k in m.keys}
            if picked is not None:
                for k in m.keys:
                    typed.pop(k, None)
                typed.update(picked.values)
            asked = picked if picked is not None else default
            if picked is not None and asked.asks:      # G1: "N - Custom…" asks its keys (Enter keeps each default)
                again = False
                for key in asked.asks:
                    spec = by_key.get(key)
                    res = resolve()
                    if spec is None or key not in res:
                        continue
                    value, back_here = _ask_value(spec, label, res[key].value, res, read=read, write=write,
                                                  stop=stop, ctx=ctx)
                    if back_here:
                        again = True
                        break
                    if value is not _INVALID:
                        typed[key] = value
                if again:                          # "b" at a Custom value: the merged question again
                    for k, v in undo.items():
                        if v is _INVALID:
                            typed.pop(k, None)
                        else:
                            typed[k] = v
                    continue
            stack.append((i, undo))
            i += 1
            continue
        spec = by_key[step[1]]
        default = resolved[spec.key].value
        current = {k: r.value for k, r in resolved.items()}
        if default is None:                      # G4: the value the writer would resolve (Enter records nothing)
            default = (_display_policy(spec, selection, current, ctx) or (None,))[0]
        choices = (_offered_choices(spec, current, ctx, selection.code)
                   if spec.type in ("choice", "dynamic_choice") else [])
        can_back = spec.type in _BACK_TYPES and not any(str(ch.value).lower() in _BACK for ch in choices)
        invalid, value, went_back = 0, _INVALID, False
        if _grouped(spec):
            value = _ask_grouped(spec, label, default, choices, read=read, write=write, stop=stop,
                                 can_back=can_back and not nothing())
            went_back = value is _BACK_ASKED
            if went_back:
                value = _INVALID
        else:
            for line in _list_lines(spec, choices, label):
                write(line)
        prompt = _prompt(spec, label, default, choices)
        _sites_line(spec, ctx, write)
        while not _grouped(spec):
            answer = read(prompt)
            if can_back and answer.strip().lower() in _BACK:
                if nothing():
                    write("nothing to go back to")
                    continue
                went_back = True
                break
            if answer.strip() == "":
                break
            try:
                value = _parse_answer(spec, answer, choices, _code_for(label))
                break
            except ValueError as exc:
                invalid += 1
                write(_answer_refusal(spec, label, answer, exc, choices))
                stop(invalid, prompt, _expected(spec, choices))
        if went_back:
            i = back(i)
            continue
        undo = {spec.key: typed.get(spec.key, _INVALID)}
        if value is not _INVALID:
            typed[spec.key] = value
        stack.append((i, undo))
        if spec.key in layout.after:
            layout.after[spec.key](typed.get(spec.key, default))
        i += 1
    return typed


def _ask_value(spec, label, default, resolved, *, read, write, stop, ctx):
    """One spec's value asked as the layout walk asks it (a ``Custom…`` key, G1): (value or ``_INVALID`` for Enter,
    True when "b" was typed)."""
    current = {k: r.value for k, r in resolved.items()}
    choices = (_offered_choices(spec, current, ctx, _code_for(label))
               if spec.type in ("choice", "dynamic_choice") else [])
    for line in _list_lines(spec, choices, label):
        write(line)
    prompt = _prompt(spec, label, default, choices)
    _sites_line(spec, ctx, write)
    invalid = 0
    while True:
        answer = read(prompt)
        if answer.strip().lower() in _BACK:
            return _INVALID, True
        if answer.strip() == "":
            return _INVALID, False
        try:
            return _parse_answer(spec, answer, choices, _code_for(label)), False
        except ValueError as exc:
            invalid += 1
            write(_answer_refusal(spec, label, answer, exc, choices))
            stop(invalid, prompt, _expected(spec, choices))


def _layout_rules(by_key: Mapping[str, OptionSpec], values: Mapping[str, Any], label: str,
                  layout: PromptLayout) -> List[Dict[str, Any]]:
    """``tui_answer_rules`` for a layout: the custom route (``n`` at the defaults gate) when a value is given, ``n``
    at a section's defaults gate and ``y`` at its expert gate when it holds a given value, the merged questions by
    the label whose values match, the other values as without a layout."""
    rx = layout_regexes(label, layout)
    steps = _layout_steps(tuple(by_key.values()), layout)
    sec_of = {s[1]: s[2] for s in steps if s[0] == "spec" and len(s) > 2 and s[2] != "yes"}
    adv = {s[1] for s in steps if s[0] == "spec" and len(s) > 3}
    for s in by_key.values():
        if s.section in KEY_TABLE_SECTIONS:
            sec_of[s.key] = s.section
            adv.add(s.key)
    values = dict(values)
    for key in values:
        if key not in by_key:
            raise ValueError(f"unknown setting {key}")
    rules: List[Dict[str, Any]] = []
    plain = dict(values)
    for m in layout.merged:
        given = {k: values[k] for k in m.keys if k in values and k not in adv}
        if not given:
            continue
        if m.options is not None:                # G1: a choice that sets them, else the Custom… that asks them
            opts = merged_options(m, None, {}, None)
            found = [o.name or o.label for o in opts if not o.asks and set(given) <= set(o.values)
                     and all(_same(given[k], o.values[k]) for k in given)]
            custom = [o for o in opts if o.asks and set(given) <= set(o.asks) | set(o.values)]
            if not found and not custom:
                raise ValueError(f"no choice of {m.id} sets " + ", ".join(f"{k}={v}" for k, v in given.items()))
            for k in given:
                if found or k not in custom[0].asks:
                    plain.pop(k)
            rules.append({"match": rx["merged:" + m.id], "choose": found[0] if found else
                          custom[0].name or custom[0].label})
            continue
        for k in given:
            plain.pop(k)
        found = [lab for d in (None, 3, 2, 1, 0) for lab, vals in m.choices(d)
                 if set(given) <= set(vals) and all(given.get(k, v) == v for k, v in vals.items())]
        if not found:
            raise ValueError(f"no choice of {m.id} sets " + ", ".join(f"{k}={v}" for k, v in given.items()))
        rules.append({"match": rx["merged:" + m.id], "choose": found[0]})
    rules += tui_answer_rules(tuple(by_key[k] for k in plain), plain, label=label)
    rules = [r for r in rules if r["match"] != _gate_regex(label)]
    if values:
        rules.append({"match": rx["defaults"], "answer": "n"})
    secs = {sec_of.get(k, "") for k in values}
    for sec in layout.default_gates:
        if sec in secs:
            rules.append({"match": rx["defaults:" + sec], "answer": "n"})
    for k in values:
        if k in adv:
            key = ("expert:" + sec_of.get(k, "")) if layout.sections else "expert"
            rule = {"match": rx[key], "answer": "y"}
            if rule not in rules:
                rules.append(rule)
    return rules



def _native_key(backend: Any, spec: OptionSpec, kind: Optional[str], code: Optional[str]) -> str:
    """The code's own keyword of ``spec`` for its help line (UX-1 §1.2): the manual row's, else the code schema's
    ``NATIVE_KEYS`` row (a code-specific spec: QE's pw.x key), else ``""``."""
    key = getattr(_manual_of(backend, spec, kind), "native_key", "") or ""
    if key or not code:
        return key
    return _code_table(code, "NATIVE_KEYS").get(spec.key, "")


def _layout_of(backend: Any, selection: PartialSelection) -> Optional[PromptLayout]:
    """The backend's ``prompt_layout(selection)``, or None (no layout, or one that cannot be made here)."""
    make = getattr(backend, "prompt_layout", None)
    if make is None:
        return None
    try:
        return make(selection)
    except Exception:  # boundary: a layout that cannot be made leaves the form as without one
        return None


# --- argparse (CODES §10.4) ----------------------------------------------------------------------

def _listed_values(spec: OptionSpec, code: Optional[str]) -> List[Any]:
    """The values a dynamic list names before any other answer or a structure (its ``choices_fn`` on nothing),
    offered or grayed, so the CLI's metavar and the MCP enum name the list the form shows (FC3 #7: an installed
    pseudopotential family); [] for a list that needs the answers or the structure to name its values."""
    try:
        return [ch.value for ch in _offered_choices(spec, {}, None, code)]
    except Exception:  # boundary: a list computed from the structure or the other answers
        return []


def add_arguments(parser_or_group: Any, specs: Sequence[OptionSpec], *, layout: Optional["PromptLayout"] = None,
                  selection: Optional[PartialSelection] = None) -> None:
    """One flag per spec, every one ``default=argparse.SUPPRESS``; advanced specs in an "Advanced
    settings" group when the container can make one. Help text carries no number.

    With a ``layout`` (``mace convert --code``'s parser; UX-1 §1.10): one group per layout section in its order,
    titled with the section's label, each flag in its section's group; with a ``selection`` the help is the help
    line (``labels.help_line``: the meaning and the code's own keyword) with the code's display unit, and a value
    flag's metavar is its label's last word (``--k-spacing SPACING``).

    Static choices and triples are parsed as strings (a triple as one or more of them; in a code's parser,
    whose source follows the flags, as exactly three) and refused by ``coerce`` in ``values_from_namespace``,
    so the CLI's refusal texts are the codec's (R30); the metavar names the choices (a set too wide for the page:
    the label's word, and the help's last line lists the set) and the help says a triple takes three values."""
    import argparse
    from mace.utils import helpfmt
    specs = tuple(specs)
    validate_specs(specs, host="builder" if all(s.scope == "builder" for s in specs) else "setup")
    expert = None
    groups: Dict[str, Any] = {}
    if layout is not None and layout.sections and hasattr(parser_or_group, "add_argument_group"):
        listed = {layout.section_of.get(s.key, "") for s in specs}
        for sec, sec_label in _layout_sections(layout):
            if sec in listed:
                groups[sec] = parser_or_group.add_argument_group(sec_label)
    code = selection.code if selection is not None and _backend(selection.code) is not None else None
    backend = _backend(code) if code else None
    kind = base_kind(selection.calc_type) if selection is not None else None
    for spec in specs:
        if spec.grayed_reason:                   # drawn disabled, never set (CODES §11 "grayed")
            continue
        target = parser_or_group
        if groups:
            target = groups.get(layout.section_of.get(spec.key, ""), parser_or_group)
        elif spec.advanced and hasattr(parser_or_group, "add_argument_group"):
            if expert is None:
                expert = parser_or_group.add_argument_group("Advanced settings")
            target = expert
        flag = _flag(spec)
        if code:
            helptext = _labels().help_line(spec, code, _native_key(backend, spec, kind, code)).replace("%", "%%")
            unit = _labels().display_unit_text(spec, code)
        else:
            helptext = (spec.help or spec.label or spec.key).replace("%", "%%")
            unit = spec.units
        if unit:
            helptext += f" ({unit})".replace("%", "%%")
        common = dict(dest=spec.key, default=argparse.SUPPRESS)
        if code and spec.type not in ("bool", "choice", "triple_i", "vec3f"):
            common["metavar"] = _labels().metavar(spec, code)
        if code and spec.type in ("int", "float") and spec.key in _labels().display_units(code):
            common["type"] = _from_display_flag(spec, code)
        named = _listed_values(spec, code) if spec.type == "dynamic_choice" else []
        if 0 < len(named) <= 12:                 # a dynamic list is a free token; its metavar names a short list
            common["metavar"] = "{" + ",".join(str(v) for v in named) + "}"
            if _too_wide(parser_or_group, flag, common["metavar"]):     # the list on a line of its own (helpfmt)
                common["metavar"], helptext = _labels().metavar(spec, code), helpfmt.choices_help(helptext, named)
        elif named:                              # a long one (2,404 topologies) keeps the flag's metavar and its count
            word = _text(spec, code).split()[-1].lower()
            helptext += f"; {len(named):,} " + (word[:-1] + "ies" if word.endswith("y") else word + "s")
        t = spec.type
        if t == "bool" and spec.default is True:
            # R456-D-6: a setting that is on by default lists its off switch, and says that it is on
            target.add_argument(flag, action="store_true", help=argparse.SUPPRESS, **common)
            target.add_argument("--no-" + flag[2:], action="store_false", help=f"{helptext} (on by default)",
                                **common)
        elif t == "bool":
            target.add_argument(flag, action="store_true", help=helptext, **common)
            target.add_argument("--no-" + flag[2:], action="store_false", help=argparse.SUPPRESS, **common)
        elif t == "choice":
            metavar = "{" + ",".join(str(c) for c in spec.choices) + "}"
            if _too_wide(parser_or_group, flag, metavar):    # the set on a line of its own (helpfmt)
                metavar, helptext = _labels().metavar(spec, code), helpfmt.choices_help(helptext, spec.choices)
            target.add_argument(flag, metavar=metavar, help=helptext, **common)
        elif t in ("triple_i", "vec3f"):
            # Miller indices (a key ending in hkl) read H K L; any other integer triple N1 N2 N3 (a grid, a supercell)
            names = "X Y Z" if t == "vec3f" else "H K L" if spec.key.endswith("hkl") else "N1 N2 N3"
            # a code's parser (mace convert --code) reads its source after the flags: three words, so a CIF after
            # the triple is the source; elsewhere one or more, and coerce refuses another count
            shape = dict(nargs=3, metavar=tuple(names.split())) if code else dict(nargs="+",
                                                                                 metavar=names.split()[0])
            target.add_argument(flag, help=f"{helptext} (three values: {names})", **shape, **common)
        elif t in ("refs", "element_map", "site_map"):
            target.add_argument(flag, action="append", help=helptext, **common)
        elif t == "text":
            target.add_argument(flag, help=helptext, **common)
            target.add_argument(flag + "-file", dest=spec.key + "#file", default=argparse.SUPPRESS, metavar="PATH",
                                help=f"read {spec.key} from a file")
        else:
            target.add_argument(flag, help=helptext, **common)


def _too_wide(container: Any, flag: str, metavar: str) -> bool:
    """Whether ``flag metavar`` passes the help page's width in its usage line or its option row (argparse puts
    the usage after ``Usage: <prog> `` while that stays within three quarters of the page)."""
    from mace.utils import helpfmt
    prog = getattr(container, "prog", None) or getattr(getattr(container, "_parser", None), "prog", None) or ""
    lead = len("Usage: ") + len(prog) + 1 if len("Usage: ") + len(prog) <= 0.75 * helpfmt.PAGE_WIDTH else 7
    return max(lead + len("[%s %s]" % (flag, metavar)), len("  %s %s" % (flag, metavar))) > helpfmt.PAGE_WIDTH


def _from_display_flag(spec: OptionSpec, code: str) -> Callable[[str], Any]:
    """argparse ``type=`` of a flag typed in the code's display unit: the canonical value; a text that is not a
    number is passed on as typed, so ``coerce`` refuses it with the codec's own text (R30)."""
    def canonical(text: str) -> Any:
        try:
            shown = float(text)
        except ValueError:
            return text
        value = _labels().from_display(spec, shown, code)
        return value if spec.type == "float" else _as_type(spec, value)
    return canonical


def values_from_namespace(ns: Any, specs: Sequence[OptionSpec]) -> Dict[str, Any]:
    """Only what was typed, coerced with ``source="cli"`` (``ValueError(reason)`` on a bad value)."""
    out: Dict[str, Any] = {}
    for spec in specs:
        if hasattr(ns, spec.key):
            out[spec.key] = coerce(spec, getattr(ns, spec.key), source="cli")
        elif spec.type == "text" and hasattr(ns, spec.key + "#file"):
            path = Path(getattr(ns, spec.key + "#file"))
            out[spec.key] = coerce(spec, path.read_text(encoding="utf-8"), source="cli")
    return out


# --- MCP (CODES §10.5) ---------------------------------------------------------------------------

def _num(spec: OptionSpec, kind: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {"type": kind}
    if spec.constraints.min is not None:
        out["minimum"] = spec.constraints.min
    if spec.constraints.max is not None:
        out["maximum"] = spec.constraints.max
    return out


def _items(spec: OptionSpec, out: Dict[str, Any]) -> Dict[str, Any]:
    if spec.constraints.min_items is not None:
        out["minItems"] = spec.constraints.min_items
    if spec.constraints.max_items is not None:
        out["maxItems"] = spec.constraints.max_items
    return out


def _json_type(value: Any) -> str:
    if type(value) is bool:
        return "boolean"
    if type(value) is int:
        return "integer"
    if type(value) is float:
        return "number"
    return "string"


def _mcp_type(spec: OptionSpec) -> Dict[str, Any]:
    t = spec.type
    if t == "bool":
        return {"type": "boolean"}
    if t == "int":
        return _num(spec, "integer")
    if t == "float":
        return _num(spec, "number")
    if t == "seed":
        return {"type": "integer", "minimum": 0, "maximum": SEED_LIMIT - 1}
    if t in ("str", "material", "dynamic_choice"):
        return {"type": "string"}
    if t == "text":
        out = {"type": "string"}
        if spec.constraints.max_length is not None:
            out["maxLength"] = spec.constraints.max_length
        return out
    if t == "choice":
        kinds = sorted({_json_type(c) for c in spec.choices})
        return {"type": kinds[0] if len(kinds) == 1 else kinds, "enum": list(_thaw(spec.choices))}
    if t == "triple_i":
        return {"type": "array", "minItems": 3, "maxItems": 3, "items": _num(spec, "integer")}
    if t == "vec3f":
        return {"type": "array", "minItems": 3, "maxItems": 3, "items": _num(spec, "number")}
    if t == "matrix3i":
        return {"type": "array", "minItems": 3, "maxItems": 3,
                "items": {"type": "array", "minItems": 3, "maxItems": 3, "items": _num(spec, "integer")}}
    if t == "elements":
        return _items(spec, {"type": "array", "items": {"type": "string"}})
    if t == "atoms":
        return _items(spec, {"type": "array", "items": {"type": "integer", "minimum": 1}})
    if t in ("element_map", "site_map"):
        # an element map that may add elements keeps its text form too ("Cu=0.5, Au=0.5", F456-79)
        return {"type": ["object", "string"]} if spec.adds_elements else {"type": "object"}
    if t == "file":
        return {"type": "object", "properties": {"path": {"type": "string"}, "sha256": {"type": "string"}},
                "required": ["path"], "additionalProperties": False}
    if t == "refs":
        item = {"type": "object", "properties": {"material_id": {"type": "string"}, "path": {"type": "string"},
                                                 "sha256": {"type": "string"}}, "additionalProperties": False}
        return _items(spec, {"type": "array", "items": item})
    if t == "orderings":                     # the command line's encoding: no union of array and string here
        return {"type": "string"}
    if t == "range":
        kind = "integer" if spec.constraints.item_type == "int" else "number"
        return {"type": "object", "properties": {k: {"type": kind} for k in ("min", "max", "step")},
                "required": ["min", "max", "step"], "additionalProperties": False}
    raise ValueError(f"S2: {spec.key}: no MCP form for type {t!r}")


def to_mcp_schema(specs: Sequence[OptionSpec], selection: PartialSelection, *,
                  extra_properties: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """A JSON Schema object of the ``registry.check`` keyword subset, plus ``title``, ``description``
    and ``default`` (the resolved default, informational); property names are keys with ``.`` -> ``_``.
    Conditional fields are optional; ``validate`` refuses an inapplicable value."""
    specs = tuple(specs)
    resolved, visible, _ = _resolve_all(specs, {}, selection, ctx=None, tier=None, parent_values=None,
                                        mapped=None, source="plan", draw_seed=False)
    props: Dict[str, Any] = {}
    required = []
    for spec in specs:
        if spec.grayed_reason:                   # drawn disabled, never set (CODES §11 "grayed")
            continue
        prop = _mcp_type(spec)
        listed = _listed_values(spec, selection.code) if spec.type == "dynamic_choice" else []
        if listed:
            prop["enum"] = _thaw(listed)
        prop["title"] = _text(spec, selection.code)
        if spec.help:
            prop["description"] = spec.help
        value = resolved[spec.key].value
        if value is not None:
            prop["default"] = _surface(spec, value, "mcp")
        props[_mcp_name(spec)] = prop
        if spec.required and spec.visible_when is None:
            required.append(_mcp_name(spec))
    props.update(dict(extra_properties or {}))
    out: Dict[str, Any] = {"type": "object", "properties": props, "additionalProperties": False}
    if required:
        out["required"] = required
    return out


# --- GUI form JSON (CODES §10.3, §11) ------------------------------------------------------------

def _constraints_json(c: Constraints) -> Dict[str, Any]:
    return {k: v for k, v in c.to_dict().items() if v not in (None, [], ())}


def to_form_json(specs: Sequence[OptionSpec], selection: PartialSelection, *, values: Mapping[str, Any] = (),
                 host: str = "setup", ctx: Optional[OfferContext] = None, tier: Optional[str] = None,
                 parent_values: Optional[Mapping[str, Any]] = None, mapped: Any = None, **header: Any
                 ) -> Dict[str, Any]:
    """The ``mace.optionform/1`` form (CODES §11); ``values`` are canonical (a plan's). Every field
    carries its resolved default with origin and note; ``header`` keys go into ``subject``. JSON-safe
    (``json.dumps(..., allow_nan=False)``); never reachable for a legacy code (J4)."""
    backend = _backend(selection.code)
    specs = tuple(specs)
    validate_specs(specs, host=host)
    resolved, visible, _ = _resolve_all(specs, values, selection, ctx=ctx, tier=tier, parent_values=parent_values,
                                        mapped=mapped, source="plan", draw_seed=False)
    current = {k: r.value for k, r in resolved.items() if visible[k]}
    keys = {s.key for s in specs}
    code = selection.code if backend is not None else None
    lab = _labels()
    kind = base_kind(selection.calc_type)
    layout = _layout_of(backend, selection)
    sections: List[Dict[str, Any]] = []
    for s in specs:                              # every spec's own section (UX-1 §1.6; CRT-UX m19)
        if s.section and s.section not in [x["id"] for x in sections]:
            sections.append({"id": s.section, "label": lab.section_label(s.section)})
    if any(s.advanced and not s.section for s in specs):
        sections.append(dict(EXPERT_SECTION))
    fields = []
    for s in specs:
        r = resolved[s.key]
        refresh = list(s.depends_on)
        if isinstance(s.default, DefaultRule) and s.default.tiered:
            tier_key = _TIER_SPEC.get(s.default.setting.split(".")[0])
            if tier_key in keys and tier_key not in refresh:
                refresh.append(tier_key)
        choices = None
        listed: List[Choice] = []
        if s.type in ("choice", "dynamic_choice"):
            listed = _offered_choices(s, current, ctx, code)
            choices = []
            for num, ch in zip(lab.choice_numbers(s, listed), listed):
                d = ch.to_dict()
                if not ch.offered and not d["short"]:
                    d["short"] = _caption(s, code, ch)
                d["num"] = num
                choices.append(d)
        shown = _display_policy(s, selection, current, ctx) if r.value is None and code else None
        dvalue = r.value if shown is None else shown[0]      # G4: the value the writer resolves is the one selected
        gate = (getattr(layout, "ask_when", None) or {}).get(s.key)
        when = s.visible_when if gate is None else gate if s.visible_when is None else When(
            "all", parts=(s.visible_when, gate))
        field = {
            "key": s.key, "type": s.type, "label": _text(s, code),
            "section": s.section or ("expert" if s.advanced else ""),
            "scope": s.scope, "units": lab.display_unit_text(s, code),
            "help": lab.help_line(s, code, _native_key(backend, s, kind, code)),
            "required": s.required, "advanced": s.advanced,
            "default": {"value": _surface(s, dvalue, "gui"), "origin": r.origin, "note": r.note,
                        "display": _display(s, dvalue, code, listed),
                        "line": _default_line(s, r, backend, selection, tier, listed, ctx=ctx, current=current)},
            "choices": _thaw(choices), "constraints": _constraints_json(s.constraints),
            "visible_when": None if when is None else when.to_json(),
            "depends_on": list(s.depends_on), "refresh_on": refresh, "cli_flag": _flag(s),
            "dynamic": s.type == "dynamic_choice",
        }
        if s.choice_groups:
            field["groups"] = [{"label": g, "values": _thaw(list(vs))} for g, vs in s.choice_groups]
        if s.adds_elements:                  # the GUI's element map offers elements the structure lacks (F456-79)
            field["adds_elements"] = True
        if s.type == "orderings":            # the list's entries: a server function the host maps, no route (§11)
            field["source"] = ORDERINGS_SOURCE
        if s.grayed_reason:                  # drawn disabled with its reason; nothing is posted for it (§11)
            field["grayed"] = s.grayed_reason
        if s.type == "site_map" and ctx is not None and ctx.structure is not None:
            # the rows a site map can take: each site label with its element (none: one row per element), and the
            # structure's own moment there (muB, a magnetic CIF's) when one is known
            field["sites"] = _sites_json(ctx.structure)
        fields.append(field)
    refusals = []
    if backend is not None and selection.calc_type is not None:
        refusals = [r.to_dict() for _, r in _base.evaluate(selection, ctx)[0]]
    subject = {"code": selection.code, "calc_type": selection.calc_type, "kind": selection.extra.get("kind")}
    subject.update(header)
    by_key = {s.key: s for s in specs}
    out = {
        "schema": FORM_SCHEMA, "host": host, "subject": _thaw(subject), "selection": _thaw(selection.as_mapping()),
        "sections": sections, "fields": fields, "refusals": refusals,
        "substitutions": [x.to_dict() for x in mapped.substitutions] if mapped is not None else [],
        "values": {k: _surface(by_key[k], v, "gui") for k, v in current.items() if v is not None},
        "values_display": {k: _display(by_key[k], v, code, _offered_choices(by_key[k], current, ctx, code)
                                       if by_key[k].type in ("choice", "dynamic_choice") else ())
                           for k, v in current.items() if v is not None},
    }
    axes = header.get("axes")                    # the model axis as a form row (UX-1 §1.10, CRT-UX M1): LAMMPS
    if isinstance(axes, Mapping) and backend is not None and not any(s.key.startswith("method.") for s in specs):
        rows = lab.axis_rows(selection, axes.get("method") or ())
        if rows:
            out["axis_rows"] = _thaw(rows)
    json.dumps(out, allow_nan=False)
    return out
