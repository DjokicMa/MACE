"""Handoff result types and pure helpers (CORE contract §12; SPEC §5.6; decisions 43-45, 53, 56).

The types every cross-run handoff returns: ``Ask`` (a question the check cannot answer alone),
``IntentMapping`` (the child's intent and what changed on the way) and ``HandoffVerdict`` (the one
result of ``check_handoff``). Two pure helpers build what a child starts from:
``structure_for_child`` (I6, H1, H2: a copy of the parent's structure without velocities or guessed
moments, with the handoff appended to its provenance) and ``map_intent`` (the closest-match ladder
of §8 for the method, ``map_kmesh`` of §4 for the k mesh). The orchestrating ``check_handoff``,
``parent_structure`` and the per-pair ladder data live in ``mace/codes/handoff.py`` (CODES §13).

H0 (the part checkable from the verdict alone) is enforced at construction: ``refused`` iff there are
refusals; otherwise ``ask`` iff an ask is unanswered. ``IntentMapping`` carries no ladder step: a
``"not_applicable"`` match is a mapping whose method is None with ``"method"`` in ``not_carried``,
which ``check_handoff`` reports as ``geometry_only``.

Stdlib and ``mace.core`` only.
"""
import dataclasses
from types import MappingProxyType
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple

from mace.core import kmesh as _kmesh
from mace.core.intent import Intent
from mace.core.kmesh import KMesh
from mace.core.methods import LadderData, MethodDescriptor, Substitution, closest_match, dispersion_family
from mace.core.refusal import DISPERSION_LIMIT_DROPPED, SPIN_MODE_NOT_CARRIED, Refusal
from mace.core.structure import PBC, Structure
from mace.core.trajectory import FrameChoice

__all__ = ["MAGMOM_SOURCES", "HANDOFF_STATUS", "DISPERSION_DROP", "Ask", "IntentMapping", "HandoffVerdict",
           "KMESH_NOT_CARRIED", "structure_for_child", "map_intent"]

MAGMOM_SOURCES = ("mulliken", "site_moments", "input", "user", "none")
HANDOFF_STATUS = ("ok", "geometry_only", "ask", "refused")
DISPERSION_DROP = ("drop", "refuse")            # map_intent's dispersion_drop (ruling 5: "drop" is the default)
_NO_LIMITS: Mapping[Tuple[str, str], str] = MappingProxyType({})


def _strs(value: Any) -> bool:
    return type(value) is tuple and all(isinstance(v, str) for v in value)


def _of(value: Any, cls: type) -> bool:
    return type(value) is tuple and all(isinstance(v, cls) for v in value)


@dataclasses.dataclass(frozen=True)
class Ask:
    """A question ``check_handoff`` cannot answer alone (decision 30's FREQ geometry ask). Hashable."""
    id: str                                     # "freq_geometry"
    question: str                               # shown text
    choices: Tuple[str, ...]                    # ("reoptimize", "direct")
    default: str                                # "reoptimize"
    answered: Optional[str] = None              # filled from --freq-geometry / the GUI

    def __post_init__(self):
        if not isinstance(self.id, str) or not self.id or not isinstance(self.question, str) or not self.question:
            raise ValueError("H0: Ask.id and Ask.question must be non-empty str")
        if not _strs(self.choices) or not self.choices:
            raise ValueError("H0: Ask.choices must be a non-empty tuple of str")
        if self.default not in self.choices:
            raise ValueError("H0: Ask.default %r is not one of its choices" % (self.default,))
        if self.answered is not None and self.answered not in self.choices:
            raise ValueError("H0: Ask.answered %r is not one of its choices" % (self.answered,))

    def to_dict(self) -> Dict[str, Any]:
        return {"id": self.id, "question": self.question, "choices": list(self.choices), "default": self.default,
                "answered": self.answered}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Ask":
        return cls(id=d["id"], question=d["question"], choices=tuple(d["choices"]), default=d["default"],
                   answered=d.get("answered"))


@dataclasses.dataclass(frozen=True)
class IntentMapping:
    """``map_intent``'s result: the child's intent and what changed or was left behind."""
    intent: Intent                              # the child's intent (method from the ladder, md, spin, charge, kmesh)
    substitutions: Tuple[Substitution, ...]     # functional, dispersion, correction, basis, kmesh
    not_carried: Tuple[str, ...]                # "basis", "force field", "thermostat", ... (shown once per edge)
    notes: Tuple[str, ...] = ()                 # k-mesh notes and other shown lines

    def __post_init__(self):
        if not isinstance(self.intent, Intent):
            raise ValueError("H0: IntentMapping.intent must be an Intent")
        if not _of(self.substitutions, Substitution):
            raise ValueError("H0: IntentMapping.substitutions must be a tuple of Substitution")
        if not _strs(self.not_carried) or not _strs(self.notes):
            raise ValueError("H0: IntentMapping.not_carried and notes must be tuples of str")

    def to_dict(self) -> Dict[str, Any]:
        return {"intent": self.intent.to_dict(), "substitutions": [s.to_dict() for s in self.substitutions],
                "not_carried": list(self.not_carried), "notes": list(self.notes)}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "IntentMapping":
        return cls(intent=Intent.from_dict(d["intent"]),
                   substitutions=tuple(Substitution.from_dict(s) for s in d.get("substitutions") or ()),
                   not_carried=tuple(d.get("not_carried") or ()), notes=tuple(d.get("notes") or ()))


@dataclasses.dataclass(frozen=True)
class HandoffVerdict:
    """The one result type of ``check_handoff``. ``geometry_only`` (amber): the geometry crosses, nothing
    else is carried (e.g. a force-field parent). Unhashable when ``frame`` is set (its stats mapping)."""
    status: str                                 # in HANDOFF_STATUS
    structure: Optional[Structure] = None       # structure_for_child() output; None when refused before it
    intent: Optional[Intent] = None             # the child's intent after map_intent
    kmesh: Optional[KMesh] = None               # None on same-code edges
    notes: Tuple[str, ...] = ()
    substitutions: Tuple[Substitution, ...] = ()
    not_carried: Tuple[str, ...] = ()
    refusals: Tuple[Refusal, ...] = ()          # non-empty iff status == "refused"; the first is the shown reason
    asks: Tuple[Ask, ...] = ()                  # unanswered asks iff status == "ask"
    inserts: Tuple[str, ...] = ()               # one-click remedies ("SP@crystal"), mirrored in Refusal.fix
    frame: Optional[FrameChoice] = None         # the MD frame used (decisions 45, 56)

    def __post_init__(self):
        if self.status not in HANDOFF_STATUS:
            raise ValueError("H0: status %r is not one of %s" % (self.status, ", ".join(HANDOFF_STATUS)))
        for name, cls in (("structure", Structure), ("intent", Intent), ("kmesh", KMesh), ("frame", FrameChoice)):
            value = getattr(self, name)
            if value is not None and not isinstance(value, cls):
                raise ValueError("H0: %s must be None or a %s" % (name, cls.__name__))
        for name in ("notes", "not_carried", "inserts"):
            if not _strs(getattr(self, name)):
                raise ValueError("H0: %s must be a tuple of str" % name)
        for name, cls in (("substitutions", Substitution), ("refusals", Refusal), ("asks", Ask)):
            if not _of(getattr(self, name), cls):
                raise ValueError("H0: %s must be a tuple of %s" % (name, cls.__name__))
        if (self.status == "refused") != bool(self.refusals):
            raise ValueError("H0: status 'refused' exactly when there are refusals (status %r, %d refusals)"
                             % (self.status, len(self.refusals)))
        if self.status != "refused":
            unanswered = any(a.answered is None for a in self.asks)
            if (self.status == "ask") != unanswered:
                raise ValueError("H0: status 'ask' exactly when an ask is unanswered (status %r)" % self.status)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "structure": None if self.structure is None else self.structure.to_dict(),
            "intent": None if self.intent is None else self.intent.to_dict(),
            "kmesh": None if self.kmesh is None else self.kmesh.to_dict(),
            "notes": list(self.notes), "substitutions": [s.to_dict() for s in self.substitutions],
            "not_carried": list(self.not_carried), "refusals": [r.to_dict() for r in self.refusals],
            "asks": [a.to_dict() for a in self.asks], "inserts": list(self.inserts),
            "frame": None if self.frame is None else self.frame.to_dict(),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "HandoffVerdict":
        s, i, k, f = d.get("structure"), d.get("intent"), d.get("kmesh"), d.get("frame")
        return cls(
            status=d["status"], structure=None if s is None else Structure.from_dict(s),
            intent=None if i is None else Intent.from_dict(i), kmesh=None if k is None else KMesh.from_dict(k),
            notes=tuple(d.get("notes") or ()),
            substitutions=tuple(Substitution.from_dict(x) for x in d.get("substitutions") or ()),
            not_carried=tuple(d.get("not_carried") or ()),
            refusals=tuple(Refusal.from_dict(x) for x in d.get("refusals") or ()),
            asks=tuple(Ask.from_dict(x) for x in d.get("asks") or ()), inserts=tuple(d.get("inserts") or ()),
            frame=None if f is None else FrameChoice.from_dict(f))


# --- pure helpers (CORE §12) ----------------------------------------------------------------------

# map_intent's note when the parent's mesh cannot be carried (a later owner of core/refusal.py may move
# it into TEMPLATES, as CODES §15 did for the version notes)
KMESH_NOT_CARRIED = "the parent's k mesh has no cell or spacing: the child uses its own k mesh"


def structure_for_child(parent: Structure, *, child_code: str, parent_ref: Optional[str] = None,
                        parent_code: Optional[str] = None, magmom_source: str = "none",
                        same_md_code: bool = False) -> Structure:
    """The structure a child run starts from: a new copy of ``parent`` (I6), which is never changed.

    Velocities are dropped unless ``same_md_code`` (H2); magnetic moments are kept as they are (μB,
    signed; the child's writer converts them) unless ``magmom_source`` is ``"none"`` (H1). Every other
    field is copied unchanged and the periodicity is never detected again. Appended to the provenance:
    ``("parent", parent_ref)`` when given, ``("code", parent_code)`` when given and the parent records no
    code yet, then ``("handoff_to", child_code)`` and ``("magmom_source", magmom_source)``.
    """
    if not isinstance(parent, Structure):
        raise ValueError("I6: the parent must be a Structure, not %s" % type(parent).__name__)
    if not isinstance(child_code, str) or not child_code.strip():
        raise ValueError("I6: child_code must be a non-empty str")
    if magmom_source not in MAGMOM_SOURCES:
        raise ValueError("I6: magmom_source %r is not one of %s" % (magmom_source, ", ".join(MAGMOM_SOURCES)))
    changes: Dict[str, Any] = {}
    if not same_md_code:
        changes["velocities"] = ()
    if magmom_source == "none":
        changes["magmoms"] = ()
    pairs: List[Tuple[str, str]] = []
    if parent_ref is not None:
        pairs.append(("parent", parent_ref))
    if parent_code is not None and not any(key == "code" for key, _ in parent.provenance):
        pairs.append(("code", parent_code))
    pairs += [("handoff_to", child_code), ("magmom_source", magmom_source)]
    return dataclasses.replace(parent, **changes).with_provenance(*pairs)


def map_intent(parent: Intent, *, parent_code: str, child_code: str, data: LadderData,
               child_candidates: Sequence[MethodDescriptor], supported_dispersion: FrozenSet[str],
               supported_corrections: FrozenSet[str], child_cell: Optional[Tuple] = None,
               child_pbc: Optional[PBC] = None, child_label: Optional[str] = None,
               dispersion_limits: Mapping[Tuple[str, str], str] = _NO_LIMITS, dispersion_drop: str = "drop",
               supported_spin_modes: Optional[FrozenSet[str]] = None) -> IntentMapping:
    """The child's intent for ``parent`` across a code boundary (§8 ME3-ME5, §4 K4). Pure.

    Equal codes: ``parent`` itself, with no substitutions. Otherwise the method is ``closest_match``'s
    (its substitutions as they come; ``child_label``, else ``child_code``, names the child in them); a
    parent without a method, or a ``"not_applicable"`` match, gives no method and ``"method"`` in
    ``not_carried``. The k mesh is ``map_kmesh``'s for the child's cell when ``child_cell`` and
    ``child_pbc`` are given and the parent's mesh has a cell or a spacing (its notes verbatim); else no
    mesh, ``"k mesh"`` in ``not_carried`` and ``KMESH_NOT_CARRIED`` (K4's ``ValueError`` gives the same; any other
    error from ``map_kmesh`` propagates). Spin mode, charge, unpaired electrons and the MD settings are
    copied. The order of ``child_candidates`` never matters.

    CON-FIX-1 (ruling 5, C3): a carried dispersion whose ``(dispersion, mapped functional)`` is in the child's
    ``dispersion_limits`` is dropped with ``DISPERSION_LIMIT_DROPPED`` (a warning, in place of a variant line);
    with ``dispersion_drop="refuse"`` it is kept, so the child's ``offer()`` refuses it with the limit text. A
    ``"2c"`` parent into a child whose ``supported_spin_modes`` lack it (and have ``"collinear"``) maps to
    ``"collinear"`` with ``SPIN_MODE_NOT_CARRIED``. The defaults (no limits, ``None``) change nothing.
    """
    if dispersion_drop not in DISPERSION_DROP:
        raise ValueError("map_intent: dispersion_drop must be %s, not %r"
                         % (" or ".join(repr(c) for c in DISPERSION_DROP), dispersion_drop))
    if parent_code == child_code:
        return IntentMapping(parent, (), (), ())
    label = child_label or child_code
    method: Optional[MethodDescriptor] = None
    subs: Tuple[Substitution, ...] = ()
    not_carried: List[str] = []
    notes: List[str] = []
    if parent.method is not None:
        m = closest_match(parent.method, child_candidates, data, supported_dispersion=supported_dispersion,
                          supported_corrections=supported_corrections, child=label)
        if m.step != "not_applicable":
            method, subs = m.method, m.substitutions
            limit = (None if method.dispersion is None or method.composite is not None
                     else dispersion_limits.get((method.dispersion, method.name)))
            if limit is not None and dispersion_drop == "drop":
                source = parent.method.dispersion or method.dispersion
                drop = Substitution("dispersion", source, None, "dropped", DISPERSION_LIMIT_DROPPED.format(
                    limit=limit, family=dispersion_family(source)), warning=True)
                subs = (tuple(s for s in subs if s.part == "functional") + (drop,)
                        + tuple(s for s in subs if s.part not in ("functional", "dispersion")))
                method = dataclasses.replace(method, dispersion=None)
    spin_mode = parent.spin_mode
    if (spin_mode == "2c" and supported_spin_modes and "2c" not in supported_spin_modes
            and "collinear" in supported_spin_modes):
        spin_mode = "collinear"
        subs += (Substitution("spin_mode", "2c", None, "dropped", SPIN_MODE_NOT_CARRIED.format(child=label),
                              warning=True),)
    if method is None:
        not_carried.append("method")
    kmesh: Optional[KMesh] = None
    mesh = parent.kmesh
    if mesh is not None:
        if child_cell is not None and child_pbc is not None and (mesh.cell is not None or mesh.spacing is not None):
            try:
                kmesh, mesh_notes = _kmesh.map_kmesh(mesh, child_cell, child_pbc)
                notes.extend(mesh_notes)
            except ValueError as exc:   # K4 only: a cell with no periodic axis gives no spacing either
                if not str(exc).startswith("K4:"):
                    raise
                kmesh = None
        if kmesh is None:
            not_carried.append("k mesh")
            notes.append(KMESH_NOT_CARRIED)
    intent = Intent(method=method, spin_mode=spin_mode, charge=parent.charge, n_unpaired=parent.n_unpaired,
                    kmesh=kmesh, md=parent.md)
    return IntentMapping(intent, subs, tuple(not_carried), tuple(notes))
