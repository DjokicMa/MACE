"""Method descriptors, tiers and the closest-match ladder (CORE contract §8; SPEC §5.7; decisions 43, 53).

``MethodDescriptor`` names a method the way its registry does and carries what crosses codes with it
(dispersion, other corrections) and what never does (the basis). ``tier`` orders method classes
and DFT rungs for display (ME2). ``closest_match`` is the ladder a cross-code follow-up uses to pick
the child's method (ME3-ME5): it never refuses for lack of an exact equivalent, and every part it
changes is one ``Substitution`` whose ``reason`` is one banner line (``banner_lines`` is the only
formatter). The per-pair data (``LadderData``) lives with the codes (``mace/codes/handoff.py``).

Stdlib and ``mace.core`` only.
"""
import dataclasses
import hashlib
from types import MappingProxyType
from typing import (Any, Callable, Dict, FrozenSet, List, Mapping, Optional, Protocol, Sequence, Tuple,
                    runtime_checkable)

from mace.core.identity import canonical_json
from mace.core.refusal import (BASIS_DROPPED, DISPERSION_VARIANT, DISPERSION_VARIANT_THREE_BODY, DROPPED,
                               FUNCTIONAL_BASE, FUNCTIONAL_FAMILY, FUNCTIONAL_RUNG, FUNCTIONAL_RUNG_CLOSEST,
                               NEAREST_RUNG)

__all__ = ["METHOD_CLASSES", "RUNGS", "COMPOSITES", "TIERS", "PRIMARY_LEVELS", "MethodDescriptor", "tier",
           "LadderData", "SUBSTITUTION_PARTS", "SUBSTITUTION_STEPS", "MATCH_STEPS", "Substitution", "LadderMatch",
           "dispersion_family", "closest_match", "banner_lines"]

METHOD_CLASSES = ("forcefield", "mlip", "semiempirical", "dft", "hf", "post-hf")
RUNGS = ("LDA", "GGA", "meta-GGA", "hybrid")   # a composite (3c) method has the rung of its base functional
COMPOSITES = ("3c",)

TIERS: Mapping[str, int] = MappingProxyType({
    "forcefield": 0, "mlip": 1, "semiempirical": 1, "dft:LDA": 2, "dft:GGA": 3, "hf": 3,
    "dft:meta-GGA": 4, "dft:hybrid": 5, "post-hf": 6})          # no "dft:3c": a 3c method uses its rung

#: a method class's level for a material's primary method (mace.properties.rows.METHOD_LEVELS): electronic-structure
#: methods above classical and machine-learned force fields, above a run whose class is not known (0)
PRIMARY_LEVELS: Mapping[str, int] = MappingProxyType({
    "semiempirical": 2, "dft": 2, "hf": 2, "post-hf": 2, "forcefield": 1, "mlip": 1})

SUBSTITUTION_PARTS = ("functional", "dispersion", "correction", "basis", "kmesh", "spin_mode")
SUBSTITUTION_STEPS = ("base", "family", "rung", "nearest_rung", "variant", "dropped", "mapped")
WARNING_STEPS = ("nearest_rung", "dropped")
MATCH_STEPS = ("identical", "base", "family", "rung", "nearest_rung", "not_applicable")
_WARNING = "Warning: "


def _str_tuple(value: Any) -> bool:
    return type(value) is tuple and all(isinstance(v, str) and v for v in value)


def _opt_name(value: Any) -> bool:
    return value is None or (isinstance(value, str) and bool(value))


@dataclasses.dataclass(frozen=True)
class MethodDescriptor:
    """One method as its registry names it. Hashable; ``to_dict`` is the stored form (``method_json``)."""
    method_class: str                          # in METHOD_CLASSES
    name: str                                  # the registry's own name ("HSESOL3C", "PBE0", "GFN2-xTB", "UFF4MOF")
    rung: Optional[str] = None                 # dft: required, in RUNGS; other classes: None
    composite: Optional[str] = None            # "3c" for composite methods (HSE-3c, B97-3c, HF-3c, PBEh-3c)
    basis: Optional[str] = None                # Gaussian basis / pseudopotential family / None
    dispersion: Optional[str] = None           # "D3BJ", "D3BJ-3B", "D3ZERO", "D3", None
    corrections: Tuple[str, ...] = ()          # other carried corrections: "gCP", "SRB"
    reference: Tuple[str, ...] = ()            # mlip: the registry's training-data strings, verbatim
    model_artifact: Optional[str] = None       # mlip trained by MACE: the TRAIN calc_id
    source: str = ""                           # registry it came from ("d12_constants", "mlip_registry.json", ...)

    def __post_init__(self):
        if self.method_class not in METHOD_CLASSES:
            raise ValueError("ME1: method_class %r is not one of %s" % (self.method_class, ", ".join(METHOD_CLASSES)))
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("ME1: name must be a non-empty str")
        if self.method_class == "dft":
            if self.rung not in RUNGS:
                raise ValueError("ME1: a dft method needs a rung in %s, got %r" % (", ".join(RUNGS), self.rung))
        elif self.rung is not None:
            raise ValueError("ME1: only dft methods have a rung (%s has %r)" % (self.method_class, self.rung))
        if self.composite is not None and self.composite not in COMPOSITES:
            raise ValueError("ME1: composite must be None or one of %s" % ", ".join(COMPOSITES))
        for name in ("basis", "dispersion", "model_artifact"):
            if not _opt_name(getattr(self, name)):
                raise ValueError("ME1: %s must be None or a non-empty str" % name)
        for name in ("corrections", "reference"):
            if not _str_tuple(getattr(self, name)):
                raise ValueError("ME1: %s must be a tuple of non-empty str" % name)
        if not isinstance(self.source, str):
            raise ValueError("ME1: source must be a str")

    def to_dict(self) -> Dict[str, Any]:
        """Every field (iterated from ``dataclasses.fields``, so a field added later is stored too)."""
        out = {}
        for f in dataclasses.fields(self):
            v = getattr(self, f.name)
            out[f.name] = list(v) if isinstance(v, tuple) else v
        return out

    @classmethod
    def from_dict(cls, d: Mapping[str, Any], *, strict: bool = True) -> "MethodDescriptor":
        """``strict=False`` drops unknown keys (a row written by a newer MACE); constructed input stays strict."""
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = sorted(set(d) - known)
        if unknown and strict:
            raise ValueError("ME1: unknown MethodDescriptor keys %s" % ", ".join(unknown))
        return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in d.items() if k in known})

    def fingerprint(self) -> str:
        """sha256 of ``canonical_json`` of ``to_dict()`` without ``source`` and without every field equal
        to its default, so a defaulted field added later never changes an old fingerprint (m11)."""
        kept = {}
        for f in dataclasses.fields(self):
            if f.name == "source":
                continue
            v = getattr(self, f.name)
            if f.default is not dataclasses.MISSING and v == f.default:
                continue
            if f.default_factory is not dataclasses.MISSING and v == f.default_factory():
                continue
            kept[f.name] = list(v) if isinstance(v, tuple) else v
        return hashlib.sha256(canonical_json(kept).encode("utf-8")).hexdigest()


def tier(m: MethodDescriptor, *, reference_tier: Optional[Callable[[str], Optional[int]]] = None) -> int:
    """The ladder position of ``m`` (ME2): a dft method by its rung (a 3c method by its base rung), other
    classes by class; an MLIP is capped at its reference's tier when ``reference_tier(m.name)`` knows it."""
    if m.method_class == "dft":
        return TIERS["dft:" + m.rung]
    t = TIERS[m.method_class]
    if m.method_class == "mlip" and reference_tier is not None:
        ref = reference_tier(m.name)
        if ref is not None:
            t = min(t, ref)
    return t


@runtime_checkable
class LadderData(Protocol):
    """One instance per (parent code, child code): the functional names both sides know."""

    def equivalent(self, a: str, b: str) -> bool:        # FUNCTIONAL_EQUIV identity (e.g. HSE06 in both codes)
        ...

    def base(self, name: str) -> Optional[str]:          # a composite's base functional ("HSESOL3C" -> "HSEsol")
        ...

    def family(self, name: str) -> Optional[str]:        # "HSE", "B3LYP", "PBE"; a composite -> its base's family
        ...

    def closeness(self, name: str) -> Sequence[str]:     # same-family names, closest first
        ...

    def rung(self, name: str) -> Optional[str]:          # in RUNGS; a composite -> the rung of its base functional
        ...

    def default_for(self, rung: str) -> Optional[str]:   # the CHILD code's MACE default functional on that rung
        ...


@dataclasses.dataclass(frozen=True)
class Substitution:
    """One part of a method (or k-mesh) that changes across a code boundary; ``reason`` is its banner line."""
    part: str                                  # in SUBSTITUTION_PARTS
    source: str                                # the parent's value
    target: Optional[str]                      # the child's value; None = dropped
    step: str                                  # in SUBSTITUTION_STEPS
    reason: str                                # the banner line, built from core/refusal.py templates
    warning: bool = False                      # True for "nearest_rung" and "dropped" (a warning banner)

    def __post_init__(self):
        if self.part not in SUBSTITUTION_PARTS:
            raise ValueError("ME5: part %r is not one of %s" % (self.part, ", ".join(SUBSTITUTION_PARTS)))
        if self.step not in SUBSTITUTION_STEPS:
            raise ValueError("ME5: step %r is not one of %s" % (self.step, ", ".join(SUBSTITUTION_STEPS)))
        if not isinstance(self.source, str) or not _opt_name(self.target):
            raise ValueError("ME5: source must be a str and target None or a non-empty str")
        if (self.target is None) != (self.step == "dropped"):
            raise ValueError("ME5: target is None exactly for step 'dropped'")
        if not isinstance(self.reason, str) or not self.reason:
            raise ValueError("ME5: reason must be a non-empty str (the banner line)")
        if type(self.warning) is not bool:
            raise ValueError("ME5: warning must be a bool")
        if self.step in WARNING_STEPS and not self.warning:
            raise ValueError("ME5: step %r is shown as a warning (warning=True)" % self.step)

    def to_dict(self) -> Dict[str, Any]:
        return {"part": self.part, "source": self.source, "target": self.target, "step": self.step,
                "reason": self.reason, "warning": self.warning}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Substitution":
        return cls(part=d["part"], source=d["source"], target=d.get("target"), step=d["step"],
                   reason=d["reason"], warning=bool(d.get("warning", False)))


@dataclasses.dataclass(frozen=True)
class LadderMatch:
    """``closest_match``'s result: the child's method (with the carried dispersion and corrections)."""
    method: Optional[MethodDescriptor]         # None only for "not_applicable"
    step: str                                  # in MATCH_STEPS
    substitutions: Tuple[Substitution, ...]

    def __post_init__(self):
        if self.step not in MATCH_STEPS:
            raise ValueError("ME3: step %r is not one of %s" % (self.step, ", ".join(MATCH_STEPS)))
        if (self.method is None) != (self.step == "not_applicable"):
            raise ValueError("ME3: method is None exactly for step 'not_applicable'")
        if self.method is not None and not isinstance(self.method, MethodDescriptor):
            raise ValueError("ME3: method must be a MethodDescriptor")
        if type(self.substitutions) is not tuple or not all(isinstance(s, Substitution) for s in self.substitutions):
            raise ValueError("ME5: substitutions must be a tuple of Substitution")

    def to_dict(self) -> Dict[str, Any]:
        return {"method": None if self.method is None else self.method.to_dict(), "step": self.step,
                "substitutions": [s.to_dict() for s in self.substitutions]}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "LadderMatch":
        m = d.get("method")
        return cls(method=None if m is None else MethodDescriptor.from_dict(m), step=d["step"],
                   substitutions=tuple(Substitution.from_dict(s) for s in d.get("substitutions") or ()))


# --- the ladder (ME3-ME5) -------------------------------------------------------------------------

THREE_BODY = "-3B"                                   # a dispersion name's three-body (Axilrod-Teller-Muto) suffix


def _two_body(name: str) -> str:
    return name[:-len(THREE_BODY)] if name.endswith(THREE_BODY) and len(name) > len(THREE_BODY) else name


def dispersion_family(name: str) -> str:
    """The dispersion family: the name without a trailing ``-3B``, then without a trailing ``BJ`` or ``ZERO``
    (``D3BJ``/``D3BJ-3B``/``D3ZERO``/``D3ZERO-3B``/``D3`` -> ``D3``)."""
    name = _two_body(name)
    for suffix in ("ZERO", "BJ"):
        if name.endswith(suffix) and len(name) > len(suffix):
            return name[:-len(suffix)]
    return name


def _first(cands: Sequence[MethodDescriptor], name: str, data: LadderData) -> Optional[MethodDescriptor]:
    """The candidate equivalent to ``name`` (several: the first by name, so candidate order never matters)."""
    hits = [c for c in cands if c.name == name or data.equivalent(name, c.name)]
    return min(hits, key=lambda c: (c.name, c.fingerprint())) if hits else None


def _on_rung(cands: Sequence[MethodDescriptor], rung: str, data: LadderData,
             source: str) -> Optional[MethodDescriptor]:
    """Step 4's pick on one rung (C2): by the order of the source's closeness (its family, then its per-rung
    group), then the child's default, then the default's closeness order, else by name."""
    on = [c for c in cands if c.rung == rung]
    if not on:
        return None
    names = list(data.closeness(data.base(source) or source) or ())
    default = data.default_for(rung)
    if default:
        names += [default] + list(data.closeness(default) or ())
    for name in names:
        hit = _first(on, name, data)
        if hit is not None:
            return hit
    return min(on, key=lambda c: (c.name, c.fingerprint()))


def _rung_rank(r: str, source_rung: str) -> Tuple[int, int, int, int]:
    """Smallest first: tier distance, then the higher tier and the higher rung (C1: a tie never downgrades)."""
    t, ts = TIERS["dft:" + r], TIERS["dft:" + source_rung]
    return (abs(t - ts), -t, abs(RUNGS.index(r) - RUNGS.index(source_rung)), -RUNGS.index(r))


def _functional(source: MethodDescriptor, cands: Sequence[MethodDescriptor], data: LadderData,
                child: str) -> Tuple[Optional[MethodDescriptor], str, Optional[Substitution]]:
    """ME3 steps 1-5, first hit wins."""
    hit = _first(cands, source.name, data)
    if hit is not None:
        return hit, "identical", None
    base = data.base(source.name)
    if base:
        hit = _first(cands, base, data)
        if hit is not None:
            return hit, "base", Substitution("functional", source.name, hit.name, "base",
                                             FUNCTIONAL_BASE.format(source=source.name, target=hit.name, child=child))
    names = list(data.closeness(base or source.name) or ())
    src_rung = data.rung(source.name) or source.rung
    # only same-family names count here; closeness may go on with the rung's cross-family group (C2, step 4)
    src_family = data.family(base or source.name)
    family = [h for h in (_first(cands, n, data) for n in names
                          if src_family is not None and data.family(n) == src_family) if h is not None]
    if family:
        same = [h for h in family if src_rung is not None and h.rung == src_rung]
        hit = (same or family)[0]
        return hit, "family", Substitution("functional", source.name, hit.name, "family",
                                           FUNCTIONAL_FAMILY.format(child=child, source=source.name, target=hit.name))
    if src_rung is None:
        return None, "not_applicable", None            # no rung to fall back on (a non-dft class)
    hit = _on_rung(cands, src_rung, data, source.name)
    if hit is not None:
        default = data.default_for(src_rung)
        on_default = bool(default) and hit == _first([c for c in cands if c.rung == src_rung], default, data)
        return hit, "rung", Substitution("functional", source.name, hit.name, "rung",
                                         (FUNCTIONAL_RUNG if on_default else FUNCTIONAL_RUNG_CLOSEST).format(
                                             child=child, source=source.name, target=hit.name, rung=src_rung))
    offered = sorted({c.rung for c in cands if c.rung in RUNGS}, key=lambda r: _rung_rank(r, src_rung))
    if not offered:
        return None, "not_applicable", None
    r = offered[0]
    hit = _on_rung(cands, r, data, source.name)
    return hit, "nearest_rung", Substitution(
        "functional", source.name, hit.name, "nearest_rung",
        NEAREST_RUNG.format(child=child, rung=src_rung, target=hit.name, new_rung=r, source=source.name),
        warning=True)


def _dispersion(name: Optional[str], supported: FrozenSet[str],
                child: str) -> Tuple[Optional[str], Optional[Substitution]]:
    """ME4: kept, else the closest member of its family, else dropped. The source's three-body flag leads, then
    its damping scheme: ZERO source: exact, bare, BJ; BJ source: exact, ZERO, bare; bare source: exact, BJ, ZERO
    (with the source's flag first, then the other). A member with the other flag says the term is added/dropped."""
    if name is None or name in supported:
        return name, None
    fam = dispersion_family(name)
    three = _two_body(name) != name
    damping = _two_body(name)
    if damping == fam + "ZERO":
        order = (fam + "ZERO", fam, fam + "BJ")
    elif damping == fam + "BJ":
        order = (fam + "BJ", fam + "ZERO", fam)
    else:
        order = (fam, fam + "BJ", fam + "ZERO")
    for flag in ((THREE_BODY, "") if three else ("", THREE_BODY)):
        for member in (d + flag for d in order):
            if member == name or member not in supported:
                continue
            if (flag == THREE_BODY) == three:
                reason = DISPERSION_VARIANT.format(child=child, source=name, target=member)
            else:
                reason = DISPERSION_VARIANT_THREE_BODY.format(child=child, source=name, target=member,
                                                              change="dropped" if three else "added")
            return member, Substitution("dispersion", name, member, "variant", reason)
    return None, Substitution("dispersion", name, None, "dropped",
                              DROPPED.format(what="the %s dispersion" % name), warning=True)


def closest_match(source: MethodDescriptor, candidates: Sequence[MethodDescriptor], data: LadderData, *,
                  supported_dispersion: FrozenSet[str], supported_corrections: FrozenSet[str],
                  child: str) -> LadderMatch:
    """The child's closest method to ``source`` (ME3-ME5).

    ``candidates`` are the child code's offered methods; only those of ``source``'s method class take
    part, and their order never changes the result. ``child`` is the child code's name as shown to
    users (the banner lines name it). The returned method is the chosen candidate with the carried
    dispersion and corrections; its basis is the candidate's own (a basis never crosses). Without a
    candidate of the same class, or for a class without rungs when no name matches, the step is
    ``"not_applicable"`` and the caller uses the child's own defaults.
    """
    cands = [c for c in candidates if c.method_class == source.method_class]
    method, step, sub = _functional(source, cands, data, child) if cands else (None, "not_applicable", None)
    if method is None:
        return LadderMatch(None, "not_applicable", ())
    subs = [sub] if sub is not None else []
    dispersion, dsub = _dispersion(source.dispersion, frozenset(supported_dispersion), child)
    if dsub is not None:
        subs.append(dsub)
    kept = []
    for corr in source.corrections:
        if corr in supported_corrections:
            kept.append(corr)
        else:
            subs.append(Substitution("correction", corr, None, "dropped",
                                     DROPPED.format(what="the %s correction" % corr), warning=True))
    if source.basis is not None:
        subs.append(Substitution("basis", source.basis, None, "dropped", BASIS_DROPPED, warning=True))
    method = dataclasses.replace(method, dispersion=dispersion, corrections=tuple(kept))
    return LadderMatch(method, step, tuple(subs))


def banner_lines(subs: Sequence[Substitution]) -> List[str]:
    """The one formatter for CLI, GUI and MCP: one line per ``Substitution`` (its ``reason``), with a
    ``"Warning: "`` prefix when ``warning`` is set."""
    return [(_WARNING if s.warning else "") + s.reason for s in subs]
