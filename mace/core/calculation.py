"""One calculation, code-neutral: method, kind, code, MD settings and code-native settings (CORE contract §9.2).

``CalculationSpec`` is what a new code's writer and the provenance of ``mace calc`` read. ``from_calcspec``
maps today's ``mace.calculators.base.CalcSpec`` onto it totally and bit-exactly (CS2), duck-typed through
``dataclasses.fields`` so ``mace/core`` never imports ``mace.calculators``; ``to_calcspec_kwargs`` maps it
back, so ``CalcSpec(**to_calcspec_kwargs(from_calcspec(s, method=m, code=c))) == s``.

Stdlib and ``mace.core`` only.
"""
import dataclasses
from types import MappingProxyType
from typing import Any, Dict, Mapping, Optional

from mace.core.calc_types import get_kind
from mace.core.dynamics import CALCSPEC_MD_FIELDS, PRESSURE_ENSEMBLES, MDIntent
from mace.core.identity import freeze
from mace.core.intent import SPIN_MODES, Intent
from mace.core.methods import MethodDescriptor

__all__ = ["TASK_TO_CALC_TYPE", "CalculationSpec", "intent_of", "from_calcspec", "to_calcspec_kwargs"]

TASK_TO_CALC_TYPE: Mapping[str, str] = MappingProxyType({"sp": "SP", "opt": "OPT", "freq": "FREQ", "md": "MD"})
_CALC_TYPE_TO_TASK = {v: k for k, v in TASK_TO_CALC_TYPE.items()}
_CHARGES = ("charges",)
# settings keys from_calcspec adds next to the CalcSpec field names (never CalcSpec keyword arguments)
_MAPPING_KEYS = ("backend", "method_requested", "properties", "calcspec_md")
# MDIntent fields read back as CalcSpec values when no raw "calcspec_md" is stored
_MD_FLOATS = ("temperature_k", "timestep_fs", "friction_per_fs", "pressure_gpa")


def _thaw(value: Any) -> Any:
    """Frozen value -> plain value (mappings -> dict, tuples -> lists), as ``to_dict`` does (C3a)."""
    if isinstance(value, Mapping):
        return {k: _thaw(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_thaw(v) for v in value]
    return value


@dataclasses.dataclass(frozen=True)
class CalculationSpec:
    """A calculation for one code. ``settings`` (code-native, opaque to the core) is frozen, so a
    ``CalculationSpec`` is unhashable (C3)."""
    method: MethodDescriptor
    calc_type: str                              # a CalcKind name
    code: str                                   # a registered code name
    md: Optional[MDIntent] = None
    settings: Mapping[str, Any] = dataclasses.field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.method, MethodDescriptor):
            raise ValueError("CS1: method must be a MethodDescriptor")
        try:
            kind = get_kind(self.calc_type)
        except KeyError as exc:
            raise ValueError("CS1: %s" % exc.args[0]) from None
        if not isinstance(self.code, str) or not self.code:
            raise ValueError("CS1: code must be a non-empty str (a registered code name)")
        if self.md is not None and not isinstance(self.md, MDIntent):
            raise ValueError("CS1: md must be None or an MDIntent")
        if kind.time_evolution and self.md is None:
            raise ValueError("CS1: kind %s evolves in time and needs md" % kind.name)
        if not kind.time_evolution and self.md is not None and kind.domain != "classical":
            raise ValueError("CS1: kind %s takes no md" % kind.name)
        if not isinstance(self.settings, Mapping):
            raise ValueError("CS1: settings must be a mapping")
        object.__setattr__(self, "settings", freeze(self.settings))

    def to_dict(self) -> Dict[str, Any]:
        return {"method": self.method.to_dict(), "calc_type": self.calc_type, "code": self.code,
                "md": None if self.md is None else self.md.to_dict(), "settings": _thaw(self.settings)}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "CalculationSpec":
        md = d.get("md")
        return cls(method=MethodDescriptor.from_dict(d["method"]), calc_type=d["calc_type"], code=d["code"],
                   md=None if md is None else MDIntent.from_dict(md), settings=dict(d.get("settings") or {}))


def intent_of(cs: CalculationSpec) -> Intent:
    """The intent of ``cs``: its method and md; ``charge`` from ``settings["charge"]`` only when
    ``settings["charge_set"]`` is True and ``n_unpaired`` from ``settings["uhf"]`` only when
    ``settings["uhf_set"]`` is True (``CalcSpec`` stores 0 for "not given", which must not override a
    charged structure); ``spin_mode`` from ``settings["spin_mode"]`` when present."""
    s = cs.settings
    charge = s.get("charge") if s.get("charge_set") is True else None
    n_unpaired = s.get("uhf") if s.get("uhf_set") is True else None
    spin_mode = s.get("spin_mode")
    return Intent(method=cs.method, spin_mode=spin_mode if spin_mode in SPIN_MODES else "collinear",
                  charge=charge, n_unpaired=n_unpaired, md=cs.md)


def _md_intent(raw: Mapping[str, Any]) -> MDIntent:
    """``MDIntent`` from the raw ``CalcSpec`` MD values (pressure only for ``PRESSURE_ENSEMBLES``)."""
    kwargs = {}
    for name, (target, convert) in CALCSPEC_MD_FIELDS.items():
        value = raw[name]
        if value is None or (name == "pressure" and raw["ensemble"] not in PRESSURE_ENSEMBLES):
            continue
        value = convert(value)
        # the named constructor coerces to builtin scalars (C3b): CalcSpec may hold 300 for 300.0 K
        if target in _MD_FLOATS:
            value = float(value)
        elif target in ("steps", "stride", "seed"):
            value = int(value)
        kwargs[target] = value
    return MDIntent(**kwargs)


def from_calcspec(spec, *, method: MethodDescriptor, code: str) -> CalculationSpec:
    """Map a ``CalcSpec`` (duck-typed) onto a ``CalculationSpec`` (CS2).

    ``code`` is the caller's (a calculator backend is never a code name); ``settings["backend"]`` and
    ``settings["method_requested"]`` keep the backend and the requested method name. ``task`` becomes
    ``calc_type`` (``"charges"``: ``"SP"`` with ``settings["properties"] = ("charges",)``). For
    ``task == "md"`` the MD fields become ``md`` and are also kept raw in ``settings["calcspec_md"]``;
    every other field goes to ``settings`` under its own name. A malformed spec is a ``ValueError``
    starting ``"CS2: "``.
    """
    if not dataclasses.is_dataclass(spec) or isinstance(spec, type):
        raise ValueError("CS2: expected a CalcSpec instance, got %s" % type(spec).__name__)
    names = [f.name for f in dataclasses.fields(spec)]
    missing = [n for n in ("backend", "method", "task") if n not in names]
    if missing:
        raise ValueError("CS2: the spec has no %s field" % ", ".join(missing))
    if not isinstance(code, str) or not code:
        raise ValueError("CS2: code must be a non-empty str (map the backend to a registered code first)")
    task = spec.task
    if task == "charges":
        calc_type = "SP"
    elif task in TASK_TO_CALC_TYPE:
        calc_type = TASK_TO_CALC_TYPE[task]
    else:
        raise ValueError("CS2: unknown task %r (known: %s, charges)" % (task, ", ".join(TASK_TO_CALC_TYPE)))
    is_md = task == "md"
    if is_md:
        missing = [n for n in CALCSPEC_MD_FIELDS if n not in names]
        if missing:
            raise ValueError("CS2: the spec has no MD field %s" % ", ".join(missing))
    settings: Dict[str, Any] = {"backend": spec.backend, "method_requested": spec.method}
    for name in names:
        if name in ("backend", "method", "task") or (is_md and name in CALCSPEC_MD_FIELDS):
            continue
        if name in _MAPPING_KEYS:
            raise ValueError("CS2: the spec field %r collides with a mapping key" % name)
        settings[name] = getattr(spec, name)
    if task == "charges":
        settings["properties"] = _CHARGES
    md = None
    if is_md:
        raw = {name: getattr(spec, name) for name in CALCSPEC_MD_FIELDS}
        settings["calcspec_md"] = raw
        try:
            md = _md_intent(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError("CS2: the spec's MD fields give no valid MDIntent: %s" % exc) from None
    try:
        return CalculationSpec(method=method, calc_type=calc_type, code=code, md=md, settings=settings)
    except TypeError as exc:
        raise ValueError("CS2: %s" % exc) from None


def _calcspec_md_from(md: MDIntent) -> Dict[str, Any]:
    """CalcSpec MD values from an ``MDIntent`` (used when no raw values are stored)."""
    out = {"ensemble": md.ensemble, "temperature": md.temperature_k, "timestep": md.timestep_fs,
           "md_steps": md.steps, "interval": md.stride, "seed": md.seed}
    if md.friction_per_fs is not None:
        out["friction"] = md.friction_per_fs
    if md.pressure_gpa is not None:
        out["pressure"] = md.pressure_gpa * 1e4       # the inverse of units.bar_to_gpa (x / 1e4, exact 1e4)
    return out


def to_calcspec_kwargs(cs: CalculationSpec) -> Dict[str, Any]:
    """Keyword arguments that rebuild the ``CalcSpec`` ``cs`` came from (the reverse of CS2).

    Frozen values are thawed the ``to_dict`` way (mappings -> dict, tuples -> lists), so JSON-like
    values such as ``options={"kpts": [2, 2, 2]}`` come back exactly; a tuple inside ``options`` comes
    back as a list. Without stored raw MD values the MD fields are derived from ``cs.md`` (pressure in
    bar).
    """
    s = cs.settings
    if "backend" not in s:
        raise ValueError("CS2: settings has no 'backend' (not built from a CalcSpec)")
    if cs.calc_type == "SP" and s.get("properties") == _CHARGES:
        task = "charges"
    elif cs.calc_type in _CALC_TYPE_TO_TASK:
        task = _CALC_TYPE_TO_TASK[cs.calc_type]
    else:
        raise ValueError("CS2: kind %s has no CalcSpec task" % cs.calc_type)
    kwargs: Dict[str, Any] = {"backend": s["backend"], "method": s.get("method_requested"), "task": task}
    for key, value in s.items():
        if key not in _MAPPING_KEYS:
            kwargs[key] = _thaw(value)
    if "calcspec_md" in s:
        kwargs.update(_thaw(s["calcspec_md"]))
    elif cs.md is not None:
        kwargs.update(_calcspec_md_from(cs.md))
    return kwargs
