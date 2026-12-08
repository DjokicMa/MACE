"""Refusals, choices and the reason templates (CORE contract §11a; CODES contract §2).

A ``Refusal`` is the one user-facing answer to "why can this not run": its ``reason`` is shown
verbatim by the CLI, the GUI and MCP (CODES R-1..R-3), so the wording is assembled only here, from
the templates below (R-2). ``mace/codes/base.py`` re-exports every name unchanged.

Templates: the nine of the contract (``NOT_YET`` .. ``DROPPED``), ``BASIS_DROPPED`` (CORE §8 ME4)
and the closest-match ladder's steps (``FUNCTIONAL_BASE``, ``FUNCTIONAL_FAMILY``,
``FUNCTIONAL_RUNG``, ``FUNCTIONAL_RUNG_CLOSEST``, ``DISPERSION_VARIANT``; one banner line per
``Substitution``), and the cross-code handoff's lines (``DISPERSION_LIMIT_DROPPED``,
``SPIN_MODE_NOT_CARRIED``, ``KMESH_OWN_RULE``; CORE §12, MIXED §7). ``TEMPLATES`` maps each name to its text.

Stdlib only.
"""
import dataclasses
from types import MappingProxyType
from typing import Any, Dict, Mapping, Sequence, Tuple

__all__ = ["STATUS", "CATEGORIES", "Refusal", "Choice", "RefusedError", "TEMPLATES",
           "NOT_YET", "NOT_RUN", "NO_SETTING", "NEEDS_VERSION", "NEEDS_BUILD", "BELOW_FLOOR", "NEEDS_ACK",
           "NEAREST_RUNG", "DROPPED", "BASIS_DROPPED", "FUNCTIONAL_BASE", "FUNCTIONAL_FAMILY",
           "FUNCTIONAL_RUNG", "FUNCTIONAL_RUNG_CLOSEST", "DISPERSION_VARIANT", "DISPERSION_LIMIT_DROPPED",
           "SPIN_MODE_NOT_CARRIED", "KMESH_OWN_RULE"]

STATUS = ("supported", "experimental", "unsupported")      # capability table status
CATEGORIES = ("unsupported", "not_yet", "version", "build", "license", "model", "structure", "input",
              "handoff", "setting", "dev")

# --- reason templates: the only place reason wording is assembled (CODES R-2) --------------------
NOT_YET = "{what} in {code} arrives in MACE {release}"
NOT_RUN = "{code} does not run {what} (it runs: {listing})"
NO_SETTING = "{code} has no {value} {what} (it has: {listing})"          # md_gaps: thermostat, barostat, cell DOFs
NEEDS_VERSION = "{what} needs {code} {min}; this site runs {code} {installed}"
NEEDS_BUILD = "{what} needs a {code} build with {feature}"
BELOW_FLOOR = "MACE runs {code} from {floor}; this site runs {code} {installed}"
NEEDS_ACK = "{what} is for academic, non-commercial use only: acknowledge its license first ({how})"
NEAREST_RUNG = "{child} has no {rung} functional: {target} ({new_rung}) is used instead of {source}"   # decision 53
DROPPED = "{what} does not cross codes"
# CORE §8 ME4: a parent's basis set (or pseudopotential family) never reaches the child
BASIS_DROPPED = "basis sets and pseudopotentials never cross codes"
# the closest-match ladder's functional and dispersion steps (CORE §8 ME3/ME4; README OQ-8)
FUNCTIONAL_BASE = "{source} becomes its base functional {target} in {child}"
FUNCTIONAL_FAMILY = "{child} has no {source} functional: {target} from the same family is used instead"
FUNCTIONAL_RUNG = "{child} has no {source} functional: {target}, its {rung} default, is used instead"
# the same step when the pick on that rung is not the child's default there (C2; CORE §8.2 ME3 step 4)
FUNCTIONAL_RUNG_CLOSEST = ("{child} has no {source} functional: {target}, the closest {rung} functional it has, "
                           "is used instead")
DISPERSION_VARIANT = "{child} has no {source} dispersion: {target} from the same family is used instead"
# the same step when the three-body term ("-3B") is not carried as it was ({change}: added | dropped; CORE §8 ME4)
DISPERSION_VARIANT_THREE_BODY = DISPERSION_VARIANT + "; the three-body dispersion term is {change}"
# the cross-code handoff (CORE §12 CON-FIX-1; MIXED §7): a dispersion the child has no parameters for with the
# mapped functional ({limit}: the child's dispersion_limits reason; ruling 5), a two-component parent (C3), and a
# child that builds its own k mesh from the structure (CORE K5)
DISPERSION_LIMIT_DROPPED = "{limit}: the {family} correction is dropped"
SPIN_MODE_NOT_CARRIED = "{child} runs this step collinear: the parent's spin-orbit coupling is not carried"
KMESH_OWN_RULE = "{child} builds its own k mesh from the structure, so the parent's mesh is not carried"

TEMPLATES: Mapping[str, str] = MappingProxyType({
    "NOT_YET": NOT_YET, "NOT_RUN": NOT_RUN, "NO_SETTING": NO_SETTING, "NEEDS_VERSION": NEEDS_VERSION,
    "NEEDS_BUILD": NEEDS_BUILD, "BELOW_FLOOR": BELOW_FLOOR, "NEEDS_ACK": NEEDS_ACK,
    "NEAREST_RUNG": NEAREST_RUNG, "DROPPED": DROPPED, "BASIS_DROPPED": BASIS_DROPPED,
    "FUNCTIONAL_BASE": FUNCTIONAL_BASE, "FUNCTIONAL_FAMILY": FUNCTIONAL_FAMILY,
    "FUNCTIONAL_RUNG": FUNCTIONAL_RUNG, "FUNCTIONAL_RUNG_CLOSEST": FUNCTIONAL_RUNG_CLOSEST,
    "DISPERSION_VARIANT": DISPERSION_VARIANT, "DISPERSION_LIMIT_DROPPED": DISPERSION_LIMIT_DROPPED,
    "SPIN_MODE_NOT_CARRIED": SPIN_MODE_NOT_CARRIED, "KMESH_OWN_RULE": KMESH_OWN_RULE,
})


def _check_value(value: Any, owner: str) -> None:
    """A refused/offered value is a hashable JSON-like scalar or a tuple of them."""
    if value is None or type(value) in (str, int, float, bool):
        return
    if type(value) is tuple:
        for v in value:
            _check_value(v, owner)
        return
    raise ValueError("%s: value must be a str, int, float, bool, None or a tuple of them, not %s"
                     % (owner, type(value).__name__))


def _value_to_json(value: Any) -> Any:
    return [_value_to_json(v) for v in value] if isinstance(value, tuple) else value


def _value_from_json(value: Any) -> Any:
    return tuple(_value_from_json(v) for v in value) if isinstance(value, list) else value


@dataclasses.dataclass(frozen=True)
class Refusal:
    """Why a value is not offered; ``str(refusal)`` is its ``reason``. Hashable."""
    reason: str                       # the user-facing sentence; identical on every surface (CODES R-1..R-3)
    axis: str = ""                    # an AXES name, "source", a Builder axis, a setting key, or ""
    value: Any = None                 # the refused value (str, int, float, bool, None or a tuple: hashable)
    code: str = ""                    # the code whose table produced it, or a Builder table's id ("R-fw-2"; "" else)
    category: str = "unsupported"     # in CATEGORIES
    fix: str = ""                     # an optional one-click remedy shown next to the reason

    def __post_init__(self):
        if not isinstance(self.reason, str) or not self.reason:
            raise ValueError("Refusal: reason must be a non-empty str")
        for name in ("axis", "code", "fix"):
            if not isinstance(getattr(self, name), str):
                raise ValueError("Refusal: %s must be a str" % name)
        if self.category not in CATEGORIES:
            raise ValueError("Refusal: category %r is not one of %s" % (self.category, ", ".join(CATEGORIES)))
        _check_value(self.value, "Refusal")

    def __str__(self) -> str:
        return self.reason

    def to_dict(self) -> Dict[str, Any]:
        return {"reason": self.reason, "axis": self.axis, "value": _value_to_json(self.value),
                "code": self.code, "category": self.category, "fix": self.fix}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Refusal":
        return cls(reason=d["reason"], axis=d.get("axis", ""), value=_value_from_json(d.get("value")),
                   code=d.get("code", ""), category=d.get("category", "unsupported"), fix=d.get("fix", ""))


@dataclasses.dataclass(frozen=True)
class Choice:
    """One value a surface lists; grayed (``offered=False``) with the refusal's reason. Hashable."""
    value: Any
    label: str
    offered: bool
    reason: str = ""                  # == the Refusal.reason that grays it out; "" when offered
    status: str = "supported"         # "experimental" stays offered and carries `note`
    note: str = ""
    short: str = ""                   # the list's short caption of a grayed value (``codes.labels.SHORT_REASONS``)
    later: bool = False               # grayed because a later MACE version brings it (Refusal.category "not_yet")

    def __post_init__(self):
        _check_value(self.value, "Choice")
        if type(self.offered) is not bool:
            raise ValueError("Choice: offered must be a bool")
        for name in ("label", "reason", "note", "short"):
            if not isinstance(getattr(self, name), str):
                raise ValueError("Choice: %s must be a str" % name)
        if type(self.later) is not bool:
            raise ValueError("Choice: later must be a bool")
        if self.status not in STATUS:
            raise ValueError("Choice: status %r is not one of %s" % (self.status, ", ".join(STATUS)))
        if self.offered and self.reason:
            raise ValueError("Choice: an offered choice has no reason (use note)")
        if not self.offered and not self.reason:
            raise ValueError("Choice: a choice that is not offered needs the refusal's reason")

    def to_dict(self) -> Dict[str, Any]:
        return {"value": _value_to_json(self.value), "label": self.label, "offered": self.offered,
                "reason": self.reason, "status": self.status, "note": self.note, "short": self.short,
                "later": self.later}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Choice":
        return cls(value=_value_from_json(d.get("value")), label=d["label"], offered=d["offered"],
                   reason=d.get("reason", ""), status=d.get("status", "supported"), note=d.get("note", ""),
                   short=d.get("short", ""), later=d.get("later", False))


class RefusedError(ValueError):
    """Raised by writers and validators before anything touches disk; ``.refusals`` holds them all."""

    def __init__(self, refusals: Sequence[Refusal]):
        items: Tuple[Refusal, ...] = tuple(refusals)
        if not items:
            raise ValueError("RefusedError needs at least one Refusal")
        if not all(isinstance(r, Refusal) for r in items):
            raise ValueError("RefusedError takes Refusal objects")
        self.refusals = items
        super().__init__("; ".join(r.reason for r in items))

    def __reduce__(self):
        # pickled with its Refusal list (a GUI pool worker's refusal comes back to the server pickled; the
        # default rebuilds it from the joined message, which __init__ refuses)
        return (type(self), (self.refusals,), dict(self.__dict__))
