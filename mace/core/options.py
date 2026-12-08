"""Option specifications, visibility predicates and default records (CODES contract §8-§9).

One ``OptionSpec`` describes one user-adjustable value; the generators in ``mace/codes/schema.py``
turn a list of them into CLI flags, TUI prompts, GUI form JSON and MCP schemas. A default is never
a hard-coded number for scopes ``generic``, ``method`` and ``code``: it is a ``DefaultRule`` naming
a setting id, resolved from the code's manual default and MACE's ``Deviation`` rows (decision 33),
and the resolved value is recorded and overridable (decision 58).

Checks made here, at construction, are local to one record; the message starts with the rule id
(CORE C4):

- ``S2``: ``type`` in ``TYPES``, ``scope`` in ``SCOPES``; ``choices`` non-empty exactly for
  ``choice``; ``choices_fn`` exactly for ``dynamic_choice``; ``choice_labels`` empty or one per
  choice; ``cli_flag`` ``None`` or ``--`` plus lower-case words joined by ``-``; field types;
  ``Constraints.syntax``/``item_type``/``suffixes``.
- ``S3`` (local part): ``visible_when`` is ``None`` or a ``When``; a ``When``'s op, ref, value and
  parts (below).
- ``S4`` (local part): scopes ``generic``/``method``/``code`` take ``None`` or a ``DefaultRule``
  (scope ``builder`` may hold a literal); a ``DefaultRule`` default needs ``record=True``
  (decision 58); setting ids are dotted lower case (``scf.energy_tol``); ``Deviation``,
  ``ManualDefault`` and ``ResolvedDefault`` fields.
- ``S5``: a ``seed`` is recorded.
- ``C3b``: numeric fields hold exactly ``int`` or ``float`` (``bool`` and numpy scalars are
  refused).
- ``C5``: values of type ``Any`` are JSON values (``canonical_json`` accepts them).

Uniqueness, axis vocabularies per host, field order, ``depends_on`` cycles, known setting ids and
the importability of ``choices_fn``/``check_fn`` are checked across specs by ``validate_specs``.

Values of type ``Any`` are frozen (``mace.core.identity.freeze``: lists become tuples, mappings
read-only), so a record holding a mapping is unhashable. ``to_dict()``/``from_dict()`` give plain
JSON values; ``OptionSpec`` writes its default tagged, ``{"rule": {...}}`` or ``{"literal": ...}``,
and ``ManualDefault`` writes ``NO_MANUAL_DEFAULT`` as ``{"no_manual_default": true}``.

``When`` semantics (the GUI renderer evaluates the same JSON and must agree case by case;
``tests/data/when_cases.json`` is the shared fixture). A predicate reads ``mapping.get(ref)``: a
missing key reads as ``None`` (JSON ``null``). JSON scalars are ``None``, ``bool``, ``int``,
``float`` and ``str`` (exact types).

- ``eq``: the looked-up value equals ``value``. Both must be scalars (a list or a mapping never
  matches); a ``bool`` equals only a ``bool`` (``1`` never equals ``True``); numbers compare by
  value (``1 == 1.0``); other scalars equal only the same type and value (``None == None``).
  This is JavaScript's ``===`` on JSON values, with a missing key read as ``null``.
- ``in``: ``eq`` against any item of the tuple ``value``.
- ``set``: present and not ``None``.
- ``true``: the value is ``True`` itself (no truthiness: ``1``, ``"0"``, ``[]`` are false).
- ``lt``/``le``/``gt``/``ge``: numeric comparison with ``value`` (a number); false when the
  looked-up value is missing, ``None``, a ``bool`` or not a number.
- ``not``/``all``/``any``: over ``parts`` (one part for ``not``; ``all``/``any`` need at least one).

JSON form: ``{"op", "ref", "value", "parts"}``, keys holding their default (``""``, ``None``,
no parts) omitted, tuples as lists.
"""

import dataclasses
import math
import re
from types import MappingProxyType
from typing import Any, Dict, Mapping, Optional, Tuple

from mace.core.identity import canonical_json, freeze

SCOPES = ("generic", "method", "code", "builder")
TYPES = ("bool", "int", "float", "str", "choice", "dynamic_choice", "matrix3i", "triple_i", "vec3f",
         "elements", "text", "file", "material", "refs", "atoms", "element_map", "site_map", "orderings", "seed",
         "range")
WHEN_OPS = ("eq", "in", "not", "all", "any", "set", "true", "lt", "le", "gt", "ge")
REF_PREFIXES = ("axis:", "field:", "ctx:")
CTX_REFS = ("ctx:has_parent", "ctx:parent_code", "ctx:source")
DEVIATION_KINDS = ("none", "switch", "factor", "mace_choice")
ORIGINS = ("user", "parent", "parent-mapped", "deviation", "manual", "policy", "none")
TEXT_SYNTAXES = ("smiles", "molfile", "sdf")
RANGE_ITEM_TYPES = ("int", "float")

_CLI_FLAG = re.compile(r"^--[a-z0-9]+(-[a-z0-9]+)*$")
_SETTING = re.compile(r"^[a-z][a-z0-9_]*(\.[a-z0-9_]+)+$")
_COMPOSITE = ("all", "any", "not")
_NUMERIC_OPS = ("lt", "le", "gt", "ge")
_DEFAULT_RULE_SCOPES = ("generic", "method", "code")


class _NoManualDefault:
    """The type of ``NO_MANUAL_DEFAULT``: the code's manual gives no default for a setting."""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self):
        return "NO_MANUAL_DEFAULT"

    def __reduce__(self):
        return "NO_MANUAL_DEFAULT"

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self


NO_MANUAL_DEFAULT = _NoManualDefault()
_NO_MANUAL_DEFAULT_JSON = {"no_manual_default": True}


# --- helpers -----------------------------------------------------------------------------------

def _thaw(value: Any) -> Any:
    """Plain JSON form of a frozen value: read-only mappings -> dict, tuples -> lists."""
    if isinstance(value, Mapping):
        return {k: _thaw(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_thaw(v) for v in value]
    return value


def _json_value(value: Any, what: str) -> Any:
    """``freeze(value)`` after checking that ``canonical_json`` accepts it (C5)."""
    try:
        canonical_json(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"C5: {what} must be a JSON value ({exc})") from None
    return freeze(value)


def _is_scalar(value: Any) -> bool:
    if type(value) is float:
        return math.isfinite(value)
    return value is None or type(value) in (bool, int, str)


def _is_number(value: Any) -> bool:
    return type(value) is int or (type(value) is float and math.isfinite(value))


def _scalar_eq(a: Any, b: Any) -> bool:
    if not (_is_scalar(a) and _is_scalar(b)):
        return False
    if (type(a) is bool) != (type(b) is bool):
        return False
    if _is_number(a) and _is_number(b):
        return a == b
    return type(a) is type(b) and a == b


def _check_str(value: Any, what: str, rule: str, *, optional: bool = False, nonempty: bool = False) -> None:
    if value is None and optional:
        return
    if not isinstance(value, str) or (nonempty and not value):
        kind = "a non-empty str" if nonempty else "a str"
        raise ValueError(f"{rule}: {what} must be {kind}{' or None' if optional else ''}, not {value!r}")


def _check_bool(value: Any, what: str, rule: str) -> None:
    if type(value) is not bool:
        raise ValueError(f"{rule}: {what} must be True or False, not {value!r}")


def _str_tuple(value: Any, what: str, rule: str) -> Tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ValueError(f"{rule}: {what} must be a list or tuple of str, not {value!r}")
    if not all(isinstance(v, str) for v in value):
        raise ValueError(f"{rule}: {what} must hold str values only")
    return tuple(value)


def _setattr(obj: Any, name: str, value: Any) -> None:
    object.__setattr__(obj, name, value)


def _from_known(cls, data: Mapping[str, Any], rule: str) -> Dict[str, Any]:
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = sorted(set(data) - names)
    if unknown:
        raise ValueError(f"{rule}: unknown {cls.__name__} keys {unknown}")
    return dict(data)


# --- Constraints ---------------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class Constraints:
    """Bounds and limits of one option's value (CODES §8)."""

    min: Optional[float] = None
    max: Optional[float] = None
    step: Optional[float] = None
    min_items: Optional[int] = None
    max_items: Optional[int] = None
    max_length: Optional[int] = None
    syntax: Optional[str] = None
    suffixes: Tuple[str, ...] = ()
    item_type: Optional[str] = None

    def __post_init__(self):
        for name in ("min", "max", "step"):
            v = getattr(self, name)
            if v is not None and not _is_number(v):
                raise ValueError(f"C3b: Constraints.{name} must be a finite int or float, not {v!r}")
        for name in ("min_items", "max_items", "max_length"):
            v = getattr(self, name)
            if v is not None and (type(v) is not int or v < 0):
                raise ValueError(f"C3b: Constraints.{name} must be an int >= 0, not {v!r}")
        if self.syntax is not None and self.syntax not in TEXT_SYNTAXES:
            raise ValueError(f"S2: Constraints.syntax must be one of {TEXT_SYNTAXES} or None, not {self.syntax!r}")
        if self.item_type is not None and self.item_type not in RANGE_ITEM_TYPES:
            raise ValueError(f"S2: Constraints.item_type must be one of {RANGE_ITEM_TYPES} or None, "
                             f"not {self.item_type!r}")
        _setattr(self, "suffixes", _str_tuple(self.suffixes, "Constraints.suffixes", "S2"))

    def to_dict(self) -> Dict[str, Any]:
        return {"min": self.min, "max": self.max, "step": self.step, "min_items": self.min_items,
                "max_items": self.max_items, "max_length": self.max_length, "syntax": self.syntax,
                "suffixes": list(self.suffixes), "item_type": self.item_type}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Constraints":
        return cls(**_from_known(cls, data, "S2"))


# --- When ----------------------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class When:
    """A declarative ``visible_when`` predicate, evaluable in Python and in the GUI (module
    docstring for the semantics)."""

    op: str
    ref: str = ""
    value: Any = None
    parts: Tuple["When", ...] = ()

    def __post_init__(self):
        if self.op not in WHEN_OPS:
            raise ValueError(f"S3: When.op must be one of {WHEN_OPS}, not {self.op!r}")
        if not isinstance(self.parts, (list, tuple)):
            raise ValueError(f"S3: When.parts must be a tuple of When, not {self.parts!r}")
        _setattr(self, "parts", tuple(self.parts))
        if not all(isinstance(p, When) for p in self.parts):
            raise ValueError(f"S3: When.parts must hold When values only ({self.op})")
        if self.op in _COMPOSITE:
            if self.ref != "" or self.value is not None:
                raise ValueError(f"S3: When {self.op!r} takes parts only (no ref, no value)")
            if self.op == "not" and len(self.parts) != 1:
                raise ValueError(f"S3: When 'not' takes exactly one part, not {len(self.parts)}")
            if self.op != "not" and not self.parts:
                raise ValueError(f"S3: When {self.op!r} needs at least one part")
            return
        if self.parts:
            raise ValueError(f"S3: When {self.op!r} takes no parts")
        ref = self.ref
        if not isinstance(ref, str) or not any(ref.startswith(p) and len(ref) > len(p) for p in REF_PREFIXES):
            raise ValueError(f"S3: When.ref must be 'axis:<name>', 'field:<key>' or one of {CTX_REFS}, "
                             f"not {ref!r}")
        if ref.startswith("ctx:") and ref not in CTX_REFS:
            raise ValueError(f"S3: When.ref {ref!r} is not one of {CTX_REFS}")
        value = self.value
        if self.op == "eq":
            if not _is_scalar(value):
                raise ValueError(f"S3: When 'eq' compares JSON scalars (None, bool, int, float, str), "
                                 f"not {value!r}")
        elif self.op == "in":
            if not isinstance(value, (list, tuple)) or not all(_is_scalar(v) for v in value):
                raise ValueError(f"S3: When 'in' takes a tuple of JSON scalars, not {value!r}")
            _setattr(self, "value", tuple(value))
        elif self.op in _NUMERIC_OPS:
            if not _is_number(value):
                raise ValueError(f"S3: When {self.op!r} compares with a finite int or float, not {value!r}")
        elif value is not None:
            raise ValueError(f"S3: When {self.op!r} takes no value, not {value!r}")

    def __call__(self, mapping: Mapping[str, Any]) -> bool:
        op = self.op
        if op == "all":
            return all(p(mapping) for p in self.parts)
        if op == "any":
            return any(p(mapping) for p in self.parts)
        if op == "not":
            return not self.parts[0](mapping)
        v = mapping.get(self.ref)
        if op == "eq":
            return _scalar_eq(v, self.value)
        if op == "in":
            return any(_scalar_eq(v, item) for item in self.value)
        if op == "set":
            return v is not None
        if op == "true":
            return v is True
        if not _is_number(v):
            return False
        if op == "lt":
            return v < self.value
        if op == "le":
            return v <= self.value
        if op == "gt":
            return v > self.value
        return v >= self.value

    def to_json(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"op": self.op}
        if self.ref != "":
            out["ref"] = self.ref
        if self.value is not None:
            out["value"] = list(self.value) if isinstance(self.value, tuple) else self.value
        if self.parts:
            out["parts"] = [p.to_json() for p in self.parts]
        return out

    @staticmethod
    def from_json(obj: Mapping[str, Any]) -> "When":
        if not isinstance(obj, Mapping) or "op" not in obj:
            raise ValueError(f"S3: a When JSON object needs an 'op', not {obj!r}")
        unknown = sorted(set(obj) - {"op", "ref", "value", "parts"})
        if unknown:
            raise ValueError(f"S3: unknown When keys {unknown}")
        return When(op=obj["op"], ref=obj.get("ref", ""), value=obj.get("value"),
                    parts=tuple(When.from_json(p) for p in obj.get("parts", ())))

    def to_dict(self) -> Dict[str, Any]:
        return self.to_json()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "When":
        return cls.from_json(data)


class _RefBuilder:
    """Builds the ``When`` predicates of one ref (``axis(...)``, ``field(...)``)."""

    __slots__ = ("ref",)

    def __init__(self, ref: str):
        self.ref = ref

    def eq(self, value: Any) -> When:
        return When("eq", self.ref, value)

    def in_(self, *values: Any) -> When:
        if len(values) == 1 and isinstance(values[0], (list, tuple)):
            values = tuple(values[0])
        return When("in", self.ref, tuple(values))

    def set(self) -> When:
        return When("set", self.ref)

    def true(self) -> When:
        return When("true", self.ref)

    def lt(self, value: Any) -> When:
        return When("lt", self.ref, value)

    def le(self, value: Any) -> When:
        return When("le", self.ref, value)

    def gt(self, value: Any) -> When:
        return When("gt", self.ref, value)

    def ge(self, value: Any) -> When:
        return When("ge", self.ref, value)


def axis(name: str) -> _RefBuilder:
    """Predicates on a selection axis: ``axis("calc_type").in_("OPT", "MD")``."""
    return _RefBuilder("axis:" + name)


def field(key: str) -> _RefBuilder:
    """Predicates on the form's own current value: ``field("tube.kind").eq("chiral")``."""
    return _RefBuilder("field:" + key)


def all_(*parts: When) -> When:
    return When("all", parts=tuple(parts))


def any_(*parts: When) -> When:
    return When("any", parts=tuple(parts))


def not_(part: When) -> When:
    return When("not", parts=(part,))


# --- defaults (CODES §9) -------------------------------------------------------------------------

def _check_setting(setting: Any, what: str) -> None:
    if not isinstance(setting, str) or not _SETTING.match(setting):
        raise ValueError(f"S4: {what} must be a dotted lower-case setting id such as 'scf.energy_tol', "
                         f"not {setting!r}")


@dataclasses.dataclass(frozen=True)
class DefaultRule:
    """A default resolved from the deviation table for ``setting`` (or a named ``policy``)."""

    setting: str
    tiered: bool = False
    policy: Optional[str] = None

    def __post_init__(self):
        _check_setting(self.setting, "DefaultRule.setting")
        _check_bool(self.tiered, "DefaultRule.tiered", "S4")
        _check_str(self.policy, "DefaultRule.policy", "S4", optional=True, nonempty=True)

    def to_dict(self) -> Dict[str, Any]:
        return {"setting": self.setting, "tiered": self.tiered, "policy": self.policy}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DefaultRule":
        return cls(**_from_known(cls, data, "S4"))


@dataclasses.dataclass(frozen=True, kw_only=True)
class Deviation:
    """One row of MACE's deviation table: how MACE's value for ``setting`` differs from the
    code manual's (``none``: the manual's; ``switch``/``mace_choice``: ``value``; ``factor``:
    manual value x ``factor``). Keyword-only: ``kind`` follows defaulted fields."""

    setting: str
    calc_kind: str = "*"
    tier: str = "*"
    kind: str
    value: Any = None
    factor: Optional[float] = None
    reason: str = ""
    source: str = ""

    def __post_init__(self):
        _check_setting(self.setting, "Deviation.setting")
        _check_str(self.calc_kind, "Deviation.calc_kind", "S4", nonempty=True)
        _check_str(self.tier, "Deviation.tier", "S4", nonempty=True)
        if self.kind not in DEVIATION_KINDS:
            raise ValueError(f"S4: Deviation.kind must be one of {DEVIATION_KINDS}, not {self.kind!r}")
        if self.factor is not None and not _is_number(self.factor):
            raise ValueError(f"C3b: Deviation.factor must be a finite int or float, not {self.factor!r}")
        if self.kind == "factor":
            if self.factor is None or self.factor <= 0:
                raise ValueError(f"S4: a 'factor' deviation needs a factor > 0, not {self.factor!r}")
            if self.value is not None:
                raise ValueError("S4: a 'factor' deviation takes no value")
        else:
            if self.factor is not None:
                raise ValueError(f"S4: only a 'factor' deviation takes a factor ({self.kind!r})")
            if self.kind in ("switch", "mace_choice") and self.value is None:
                raise ValueError(f"S4: a {self.kind!r} deviation needs a value")
            if self.kind == "none" and self.value is not None:
                raise ValueError("S4: a 'none' deviation takes no value (the manual's applies)")
        _check_str(self.reason, "Deviation.reason", "S4")
        _check_str(self.source, "Deviation.source", "S4")
        _setattr(self, "value", _json_value(self.value, "Deviation.value"))

    def to_dict(self) -> Dict[str, Any]:
        return {"setting": self.setting, "calc_kind": self.calc_kind, "tier": self.tier, "kind": self.kind,
                "value": _thaw(self.value), "factor": self.factor, "reason": self.reason,
                "source": self.source}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Deviation":
        return cls(**_from_known(cls, data, "S4"))


@dataclasses.dataclass(frozen=True)
class ManualDefault:
    """A code manual's default for a setting, in the code's native units (``NO_MANUAL_DEFAULT``
    when the manual gives none), with the native keyword and the citation."""

    value: Any
    units: Optional[str]
    native_key: str
    citation: str

    def __post_init__(self):
        _check_str(self.units, "ManualDefault.units", "S4", optional=True)
        _check_str(self.native_key, "ManualDefault.native_key", "S4")
        _check_str(self.citation, "ManualDefault.citation", "S4")
        if self.value is not NO_MANUAL_DEFAULT:
            _setattr(self, "value", _json_value(self.value, "ManualDefault.value"))

    def to_dict(self) -> Dict[str, Any]:
        value = dict(_NO_MANUAL_DEFAULT_JSON) if self.value is NO_MANUAL_DEFAULT else _thaw(self.value)
        return {"value": value, "units": self.units, "native_key": self.native_key, "citation": self.citation}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ManualDefault":
        d = _from_known(cls, data, "S4")
        if d.get("value") == _NO_MANUAL_DEFAULT_JSON:
            d["value"] = NO_MANUAL_DEFAULT
        return cls(**d)


@dataclasses.dataclass(frozen=True)
class ResolvedDefault:
    """A resolved default and where it came from (``origin`` in ``ORIGINS``)."""

    value: Any
    origin: str
    note: str = ""

    def __post_init__(self):
        if self.origin not in ORIGINS:
            raise ValueError(f"S4: ResolvedDefault.origin must be one of {ORIGINS}, not {self.origin!r}")
        _check_str(self.note, "ResolvedDefault.note", "S4")
        _setattr(self, "value", _json_value(self.value, "ResolvedDefault.value"))

    def to_dict(self) -> Dict[str, Any]:
        return {"value": _thaw(self.value), "origin": self.origin, "note": self.note}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ResolvedDefault":
        return cls(**_from_known(cls, data, "S4"))


# --- OptionSpec ----------------------------------------------------------------------------------

def _choice_groups(groups: Any, choices: Tuple[Any, ...], type_: str,
                  key: str) -> Tuple[Tuple[str, Tuple[Any, ...]], ...]:
    """``OptionSpec.choice_groups`` checked (S2): (str label, tuple of values) pairs, labels unique, and for a static
    choice every value of ``choices`` in exactly one group."""
    if not isinstance(groups, (list, tuple)):
        raise ValueError(f"S2: {key}: choice_groups must be a tuple of (label, values), not {groups!r}")
    out = []
    for g in groups:
        if (not isinstance(g, (list, tuple)) or len(g) != 2 or not isinstance(g[0], str) or not g[0]
                or not isinstance(g[1], (list, tuple))):
            raise ValueError(f"S2: {key}: a choice group is (label, values), not {g!r}")
        out.append((g[0], _json_value(tuple(g[1]), f"{key}: choice_groups")))
    labels = [g for g, _ in out]
    if len(set(labels)) != len(labels):
        raise ValueError(f"S2: {key}: choice_groups repeats a group label")
    if out and type_ not in ("choice", "dynamic_choice"):
        raise ValueError(f"S2: {key}: choice_groups are for choice and dynamic_choice specs only")
    if out and type_ == "choice":
        members = [v for _, vs in out for v in vs]
        if sorted(map(repr, members)) != sorted(map(repr, choices)):
            raise ValueError(f"S2: {key}: every choice must be in exactly one choice group")
    return tuple(out)


@dataclasses.dataclass(frozen=True)
class OptionSpec:
    """One user-adjustable option (CODES §8): the SPEC fields, then the CODES additions."""

    key: str
    type: str
    default: Any = None
    choices: Tuple[Any, ...] = ()
    units: Optional[str] = None
    scope: str = "generic"
    visible_when: Optional[When] = None
    depends_on: Tuple[str, ...] = ()
    help: str = ""
    cli_flag: Optional[str] = None
    prompt: Optional[str] = None
    label: str = ""
    section: str = ""
    choice_labels: Tuple[str, ...] = ()
    choices_fn: Optional[str] = None
    check_fn: Optional[str] = None
    constraints: Constraints = Constraints()
    required: bool = False
    advanced: bool = False
    record: bool = True
    #: an ``element_map`` that may name elements the structure lacks (SQS's fractions add them; F456-79)
    adds_elements: bool = False
    #: (group label, the choice values in order) for a grouped list (UX-1 §1.7): every value of ``choices`` in exactly
    #: one group; a group may be empty (a fixed group the code has no method in, listed grayed)
    choice_groups: Tuple[Tuple[str, Tuple[Any, ...]], ...] = ()
    #: why the row is drawn disabled (CODES §11 ``"grayed"``): no value is posted or asked for it; "" for none
    grayed_reason: str = ""

    def __post_init__(self):
        _check_str(self.key, "OptionSpec.key", "S2", nonempty=True)
        key = self.key
        if self.type not in TYPES:
            raise ValueError(f"S2: {key}: type must be one of TYPES, not {self.type!r}")
        if self.scope not in SCOPES:
            raise ValueError(f"S2: {key}: scope must be one of {SCOPES}, not {self.scope!r}")
        for name in ("help", "label", "section", "grayed_reason"):
            _check_str(getattr(self, name), f"{key}: {name}", "S2")
        for name in ("units", "prompt", "choices_fn", "check_fn"):
            _check_str(getattr(self, name), f"{key}: {name}", "S2", optional=True, nonempty=True)
        for name in ("required", "advanced", "record", "adds_elements"):
            _check_bool(getattr(self, name), f"{key}: {name}", "S2")
        if not isinstance(self.choices, (list, tuple)):
            raise ValueError(f"S2: {key}: choices must be a list or tuple, not {self.choices!r}")
        _setattr(self, "choices", _json_value(tuple(self.choices), f"{key}: choices"))
        if bool(self.choices) != (self.type == "choice"):
            raise ValueError(f"S2: {key}: choices must be non-empty exactly when type is 'choice'")
        if (self.choices_fn is not None) != (self.type == "dynamic_choice"):
            raise ValueError(f"S2: {key}: choices_fn must be set exactly when type is 'dynamic_choice'")
        _setattr(self, "choice_labels", _str_tuple(self.choice_labels, f"{key}: choice_labels", "S2"))
        if self.choice_labels and len(self.choice_labels) != len(self.choices):
            raise ValueError(f"S2: {key}: choice_labels must be empty or one per choice "
                             f"({len(self.choice_labels)} labels, {len(self.choices)} choices)")
        _setattr(self, "depends_on", _str_tuple(self.depends_on, f"{key}: depends_on", "S2"))
        _setattr(self, "choice_groups", _choice_groups(self.choice_groups, self.choices, self.type, key))
        if self.cli_flag is not None and (not isinstance(self.cli_flag, str) or not _CLI_FLAG.match(self.cli_flag)):
            raise ValueError(f"S2: {key}: cli_flag must be None or match --[a-z0-9][a-z0-9-]*, "
                             f"not {self.cli_flag!r}")
        if not isinstance(self.constraints, Constraints):
            raise ValueError(f"S2: {key}: constraints must be a Constraints, not {self.constraints!r}")
        # S3, local part: a declarative predicate only (a When is callable, so never test callable())
        if self.visible_when is not None and not isinstance(self.visible_when, When):
            raise ValueError(f"S3: {key}: visible_when must be a When or None, not {self.visible_when!r}")
        # S4, local part
        if isinstance(self.default, DefaultRule):
            if self.record is not True:
                raise ValueError(f"S4: {key}: a DefaultRule default is recorded (record=True; decision 58)")
        elif self.default is not None:
            if self.scope in _DEFAULT_RULE_SCOPES:
                raise ValueError(f"S4: {key}: scope {self.scope!r} takes a DefaultRule or None as default, "
                                 f"not the literal {self.default!r}")
            _setattr(self, "default", _json_value(self.default, f"{key}: default"))
        if self.type == "seed" and self.record is not True:
            raise ValueError(f"S5: {key}: a seed is recorded (record=True)")

    def to_dict(self) -> Dict[str, Any]:
        if self.default is None:
            default = None
        elif isinstance(self.default, DefaultRule):
            default = {"rule": self.default.to_dict()}
        else:
            default = {"literal": _thaw(self.default)}
        return {
            "key": self.key, "type": self.type, "default": default, "choices": _thaw(self.choices),
            "units": self.units, "scope": self.scope,
            "visible_when": None if self.visible_when is None else self.visible_when.to_json(),
            "depends_on": list(self.depends_on), "help": self.help, "cli_flag": self.cli_flag,
            "prompt": self.prompt, "label": self.label, "section": self.section,
            "choice_labels": list(self.choice_labels), "choices_fn": self.choices_fn,
            "check_fn": self.check_fn, "constraints": self.constraints.to_dict(),
            "required": self.required, "advanced": self.advanced, "record": self.record,
            **({"choice_groups": [[g, list(_thaw(vs))] for g, vs in self.choice_groups]} if self.choice_groups else {}),
            **({"adds_elements": True} if self.adds_elements else {}),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "OptionSpec":
        d = _from_known(cls, data, "S2")
        default = d.get("default")
        if default is not None:
            if isinstance(default, Mapping) and set(default) == {"rule"}:
                d["default"] = DefaultRule.from_dict(default["rule"])
            elif isinstance(default, Mapping) and set(default) == {"literal"}:
                d["default"] = default["literal"]
            else:
                raise ValueError(f"S4: an OptionSpec default is written {{'rule': ...}} or {{'literal': ...}}, "
                                 f"not {default!r}")
        if d.get("visible_when") is not None:
            d["visible_when"] = When.from_json(d["visible_when"])
        if d.get("constraints") is not None:
            d["constraints"] = Constraints.from_dict(d["constraints"])
        for name in ("choices", "depends_on", "choice_labels"):
            if name in d and isinstance(d[name], list):
                d[name] = tuple(d[name])
        if "choice_groups" in d:
            d["choice_groups"] = tuple((g, tuple(vs)) for g, vs in d["choice_groups"])
        return cls(**d)
