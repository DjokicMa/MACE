"""Selection types and code selection (CORE contract §11; SPEC §5.6, §5.8).

A ``PartialSelection`` is the point on the axes (code, method, calc type, dimensionality, ensemble) that
``offer()``/``options()`` and the ``When`` predicates read; ``OfferContext`` is everything else a check
needs (versions, build features, license acknowledgments, the structure, charge and spin).
``selection_of`` is the one pure bridge from ``offer()``'s arguments to both; ``resolve_code`` picks the
code of a plan step.

Stdlib and ``mace.core`` only (``mace.methods`` is not imported: the method class comes in ``extra``).
"""
import dataclasses
from typing import Any, Dict, FrozenSet, Mapping, Optional, Tuple

from mace.core.calc_types import get_kind
from mace.core.dynamics import ENSEMBLES
from mace.core.identity import freeze
from mace.core.intent import SPIN_MODES, Intent
from mace.core.run import DEFAULT_CODE
from mace.core.structure import Structure

__all__ = ["AXES", "SOURCES", "PartialSelection", "OfferContext", "selection_of", "resolve_code"]

AXES = ("code", "method", "calc_type", "dimensionality", "ensemble")
SOURCES = ("structure", "run", "deck")         # what the new input is made from


def _opt_str(value: Any) -> bool:
    return value is None or isinstance(value, str)


def _time_evolution(calc_type: Optional[str]) -> Optional[bool]:
    """Whether the kind evolves in time; ``None`` for an unknown or missing kind (never raises)."""
    if calc_type is None:
        return None
    try:
        return get_kind(calc_type).time_evolution
    except KeyError:
        return None


@dataclasses.dataclass(frozen=True)
class PartialSelection:
    """A (possibly partial) point on the axes. ``extra`` holds host axes (the Builder's ``kind``,
    ``input_dimensionality``) and ``method_class``; it is frozen, so a selection is unhashable (C3)."""
    code: Optional[str] = None
    method: Optional[str] = None                # a method name ("HSE06", "PBE", "GFN2-xTB", "UFF", ...)
    calc_type: Optional[str] = None
    dimensionality: Optional[int] = None        # 0-3
    ensemble: Optional[str] = None              # in core.dynamics.ENSEMBLES
    extra: Mapping[str, Any] = dataclasses.field(default_factory=dict)

    def __post_init__(self):
        for name in ("code", "method", "calc_type"):
            if not _opt_str(getattr(self, name)):
                raise ValueError("PartialSelection: %s must be None or a str" % name)
        if self.dimensionality is not None and (type(self.dimensionality) is not int
                                                or not 0 <= self.dimensionality <= 3):
            raise ValueError("PartialSelection: dimensionality must be None or an int 0-3")
        if self.ensemble is not None and self.ensemble not in ENSEMBLES:
            raise ValueError("ensemble must be one of %s (lower case)" % ", ".join(ENSEMBLES))
        if not isinstance(self.extra, Mapping) or not all(isinstance(k, str) for k in self.extra):
            raise ValueError("PartialSelection: extra must be a mapping with str keys")
        object.__setattr__(self, "extra", freeze(self.extra))

    def with_(self, axis: str, value: Any) -> "PartialSelection":
        """A copy with one axis set (an ``AXES`` name, or else a key of ``extra``)."""
        if axis in AXES:
            return dataclasses.replace(self, **{axis: value})
        return dataclasses.replace(self, extra={**self.extra, axis: value})

    def without(self, axis: str) -> "PartialSelection":
        """A copy with one axis unset (an ``AXES`` field becomes ``None``, an ``extra`` key is removed)."""
        if axis in AXES:
            return dataclasses.replace(self, **{axis: None})
        return dataclasses.replace(self, extra={k: v for k, v in self.extra.items() if k != axis})

    def as_mapping(self) -> Dict[str, Any]:
        """``{"axis:<name>": value}`` for the five axes, ``"axis:method_class"`` (``extra["method_class"]``
        or ``None``) and every ``extra`` key; an ``extra`` key never overrides an axis. For ``When``."""
        out = {"axis:" + k: v for k, v in self.extra.items()}
        out.update({"axis:" + a: getattr(self, a) for a in AXES})
        out["axis:method_class"] = self.extra.get("method_class")
        return out

    def complete(self) -> bool:
        """Every axis set; the ensemble only when the kind evolves in time. An unknown kind is never
        complete (``False``, no exception)."""
        if any(getattr(self, a) is None for a in ("code", "method", "calc_type", "dimensionality")):
            return False
        te = _time_evolution(self.calc_type)
        if te is None:
            return False
        return self.ensemble is not None if te else True


@dataclasses.dataclass(frozen=True)
class OfferContext:
    """What a check needs besides the selection. Holds mappings, so it is unhashable (C3)."""
    versions: Mapping[str, Optional[str]] = dataclasses.field(default_factory=dict)       # code -> installed version
    site_features: Mapping[str, FrozenSet[str]] = dataclasses.field(default_factory=dict)  # code -> build features
    acknowledged: FrozenSet[str] = frozenset()  # license components acknowledged
    structure: Optional[Structure] = None       # enables ModelPolicy.refusals and structure checks
    source: Optional[str] = None                # in SOURCES; None = not known (no source check)
    parent_code: Optional[str] = None           # the parent's code when the input comes from a run
    charge: int = 0
    n_unpaired: Optional[int] = None
    spin_mode: Optional[str] = None             # in core.intent.SPIN_MODES
    dispersion: Optional[str] = None
    corrections: FrozenSet[str] = frozenset()
    include_hidden: bool = False
    include_dev: Optional[bool] = None          # None: follow the registry

    def __post_init__(self):
        for name in ("versions", "site_features"):
            if not isinstance(getattr(self, name), Mapping):
                raise ValueError("OfferContext: %s must be a mapping" % name)
        if not all(isinstance(v, frozenset) for v in self.site_features.values()):
            raise ValueError("OfferContext: site_features values must be frozensets")
        for name in ("acknowledged", "corrections"):
            if not isinstance(getattr(self, name), frozenset):
                raise ValueError("OfferContext: %s must be a frozenset" % name)
        if self.structure is not None and not isinstance(self.structure, Structure):
            raise ValueError("OfferContext: structure must be None or a Structure")
        if self.source is not None and self.source not in SOURCES:
            raise ValueError("OfferContext: source %r is not one of %s" % (self.source, ", ".join(SOURCES)))
        if self.spin_mode is not None and self.spin_mode not in SPIN_MODES:
            raise ValueError("OfferContext: spin_mode %r is not one of %s" % (self.spin_mode, ", ".join(SPIN_MODES)))
        if type(self.charge) is not int:
            raise ValueError("OfferContext: charge must be an int")
        if self.n_unpaired is not None and (type(self.n_unpaired) is not int or self.n_unpaired < 0):
            raise ValueError("OfferContext: n_unpaired must be None or an int >= 0")
        if not _opt_str(self.parent_code) or not _opt_str(self.dispersion):
            raise ValueError("OfferContext: parent_code and dispersion must be None or a str")
        if type(self.include_hidden) is not bool or (self.include_dev is not None and type(self.include_dev) is not bool):
            raise ValueError("OfferContext: include_hidden must be a bool and include_dev None or a bool")
        object.__setattr__(self, "versions", freeze(self.versions))
        object.__setattr__(self, "site_features", freeze(self.site_features))


def selection_of(code: str, kind: str, structure: Optional[Structure], intent: Optional[Intent],
                 ctx: Optional[OfferContext] = None) -> Tuple[PartialSelection, OfferContext]:
    """The one bridge from ``offer()``'s arguments to the ``CHECKS`` inputs. Pure.

    Selection: ``code``, ``calc_type=kind``, ``method=intent.method.name``,
    ``dimensionality=structure.periodicity``, ``ensemble=intent.md.ensemble`` (only for a kind that
    evolves in time). Context: ``ctx`` (or ``OfferContext()``) with ``structure``, ``charge``/``n_unpaired``
    (as ``effective_charge``), ``spin_mode``, ``dispersion`` and ``corrections`` taken from the explicit
    arguments. An explicit value always wins over ``ctx``; a ``None`` argument, or a value it does not set
    (``None``, no corrections), leaves ``ctx``'s value.
    """
    method = intent.method if intent is not None else None
    md = intent.md if intent is not None else None
    sel = PartialSelection(code=code, calc_type=kind, method=None if method is None else method.name,
                           dimensionality=None if structure is None else structure.periodicity,
                           ensemble=md.ensemble if md is not None and _time_evolution(kind) else None)
    base = ctx if ctx is not None else OfferContext()
    changes: Dict[str, Any] = {}
    if structure is not None:
        changes["structure"] = structure
    charge = intent.charge if intent is not None else None
    if charge is None and structure is not None:
        charge = structure.charge
    if charge is not None:
        changes["charge"] = charge
    n_unpaired = intent.n_unpaired if intent is not None else None
    if n_unpaired is None and structure is not None:
        n_unpaired = structure.n_unpaired
    if n_unpaired is not None:
        changes["n_unpaired"] = n_unpaired
    if intent is not None:
        changes["spin_mode"] = intent.spin_mode
    if method is not None and method.dispersion is not None:
        changes["dispersion"] = method.dispersion
    if method is not None and method.corrections:
        changes["corrections"] = frozenset(method.corrections)
    return sel, dataclasses.replace(base, **changes) if changes else base


def _code_in(cfg: Optional[Mapping[str, Any]]) -> Optional[str]:
    value = cfg.get("code") if isinstance(cfg, Mapping) else None
    return value.strip() if isinstance(value, str) and value.strip() else None


def _spec_code(spec: Optional[Mapping[str, Any]]) -> Optional[str]:
    """The spec-level default code. A spec has no such key in 1.1.7 (``TOP_KEYS`` has no defaults and
    unknown keys are refused; version 2 sets the code per step), so this reads nothing: the spec level
    arrives in 1.2.0."""
    return None


def resolve_code(step: Optional[Mapping[str, Any]], spec: Optional[Mapping[str, Any]],
                 folder_cfg: Optional[Mapping[str, Any]], site_cfg: Optional[Mapping[str, Any]]) -> Tuple[str, str]:
    """``(code name, origin)``: ``step["code"]`` > the spec-level default > the folder's ``code`` > the
    site's ``code`` > ``DEFAULT_CODE``; origin in ``step``, ``spec``, ``folder``, ``site``, ``default``.
    Empty strings count as missing. Names only: validity against the registry is the caller's."""
    for origin, value in (("step", _code_in(step)), ("spec", _spec_code(spec)),
                          ("folder", _code_in(folder_cfg)), ("site", _code_in(site_cfg))):
        if value is not None:
            return value, origin
    return DEFAULT_CODE, "default"
