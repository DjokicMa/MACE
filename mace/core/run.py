"""Run identity and provenance (CORE contract §10.1; decision 50).

``DEFAULT_CODE`` is the one definition of the code a record without one belongs to (C8), and
``code_of`` the one reader of ``calculations.code`` outside ``mace/database`` (R1). ``RunRecord`` is
what a run stores about its identity: six columns of the 1.1.7 migration (``to_columns``) plus keys
merged into ``calculations.settings_json`` (``settings_json_additions``); ``from_row`` reads them back
(R4) and tolerates rows written before the migration.

The row that round-trips is
``{**r.to_columns(), "calc_type": r.calc_type, "material_id": r.material_id,
"settings_json": canonical_json(r.settings_json_additions())}``.

Stdlib and ``mace.core`` only.
"""
import dataclasses
import json
import math
import os
import re
from collections.abc import Mapping as _MappingABC
from enum import Enum
from types import MappingProxyType
from typing import Any, Dict, Mapping, Optional, Tuple

from mace.core.dynamics import MDIntent
from mace.core.identity import canonical_json, freeze
from mace.core.methods import MethodDescriptor, Substitution
from mace.core.structure import Structure
from mace.core.trajectory import FrameChoice

__all__ = ["DEFAULT_CODE", "code_of", "Outcome", "OUTCOME_TO_DB_STATUS", "ARTIFACT_KINDS", "Artifact", "RunHandle",
           "RunFacts", "FERMI_SOURCES", "FermiLevel", "VERSION_SOURCES", "CodeVersion", "dotted_version_key",
           "RunRecord"]

DEFAULT_CODE = "crystal"


def _column(row: Any, key: str) -> Any:
    """``row[key]`` for a mapping or an ``sqlite3.Row``; ``None`` when the key is absent."""
    if row is None:
        return None
    if isinstance(row, _MappingABC):
        return row.get(key)
    keys = getattr(row, "keys", None)
    if keys is None or key not in keys():
        return None
    return row[key]


def code_of(row) -> str:
    """``row["code"]`` when the key exists and holds a non-empty string, else ``DEFAULT_CODE`` (rows
    written before the 1.1.7 migration). ``row`` is a mapping or an ``sqlite3.Row``; never raises (R1)."""
    try:
        value = _column(row, "code")
    except Exception:
        return DEFAULT_CODE
    return value if isinstance(value, str) and value.strip() else DEFAULT_CODE


class Outcome(str, Enum):
    COMPLETED = "completed"
    FAILED = "failed"
    RUNNING = "running"
    STOPPED = "stopped"
    CANCELLED = "cancelled"  # british-ok: the stored calculations.status value (materials.py:107)
    UNKNOWN = "unknown"


# calculations.status values are pending/submitted/running/completed/failed/... (materials.py:107);
#  None = leave the row's status unchanged; "stopped" (killed by walltime or the user mid-run) is failed,
#  with the error class in RunFacts.error_class
OUTCOME_TO_DB_STATUS: Mapping[str, Optional[str]] = MappingProxyType({
    "completed": "completed", "failed": "failed", "running": "running", "stopped": "failed",
    "cancelled": "cancelled",  # british-ok: the stored calculations.status value (materials.py:107)
    "unknown": None})

ARTIFACT_KINDS = ("structure", "wavefunction", "restart", "density", "trajectory", "log", "model")
FERMI_SOURCES = ("wavefunction", "output", "derived_from_bands", "unknown")
VERSION_SOURCES = ("banner", "module", "binary", "reported", "unknown")


def _name(value: Any) -> bool:
    return isinstance(value, str) and bool(value)


def _opt_str(value: Any) -> bool:
    return value is None or isinstance(value, str)


def _opt_float(value: Any) -> bool:
    return value is None or (type(value) is float and math.isfinite(value))


def _thaw(value: Any) -> Any:
    if isinstance(value, _MappingABC):
        return {k: _thaw(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_thaw(v) for v in value]
    return value


@dataclasses.dataclass(frozen=True)
class Artifact:
    """A file a run leaves that another run may read. Hashable."""
    kind: str                                   # in ARTIFACT_KINDS
    code: str                                   # who can read it; wavefunctions/densities never cross codes
    path: str
    sha256: Optional[str] = None

    def __post_init__(self):
        if self.kind not in ARTIFACT_KINDS:
            raise ValueError("Artifact: kind %r is not one of %s" % (self.kind, ", ".join(ARTIFACT_KINDS)))
        if not _name(self.code) or not _name(self.path) or not _opt_str(self.sha256):
            raise ValueError("Artifact: code and path must be non-empty str, sha256 None or a str")

    def to_dict(self) -> Dict[str, Any]:
        return {"kind": self.kind, "code": self.code, "path": self.path, "sha256": self.sha256}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Artifact":
        return cls(kind=d["kind"], code=d["code"], path=os.fspath(d["path"]), sha256=d.get("sha256"))


@dataclasses.dataclass(frozen=True)
class RunHandle:
    """Where a run is (not ``mace.properties.registry.RunRef``). Hashable."""
    material_id: str
    code: str = DEFAULT_CODE
    work_dir: str = ""
    job_name: str = ""
    calc_id: Optional[str] = None

    def __post_init__(self):
        if not _name(self.material_id) or not _name(self.code):
            raise ValueError("RunHandle: material_id and code must be non-empty str")
        if not isinstance(self.work_dir, str) or not isinstance(self.job_name, str) or not _opt_str(self.calc_id):
            raise ValueError("RunHandle: work_dir and job_name must be str, calc_id None or a str")

    def to_dict(self) -> Dict[str, Any]:
        return {"material_id": self.material_id, "code": self.code, "work_dir": self.work_dir,
                "job_name": self.job_name, "calc_id": self.calc_id}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "RunHandle":
        return cls(material_id=d["material_id"], code=d.get("code") or DEFAULT_CODE,
                   work_dir=os.fspath(d.get("work_dir") or ""), job_name=d.get("job_name") or "",
                   calc_id=d.get("calc_id"))


@dataclasses.dataclass(frozen=True)
class RunFacts:
    """The common subset a code's ``facts()`` returns. ``raw`` is frozen, so it is unhashable (C3)."""
    outcome: Outcome
    calc_kind: Optional[str] = None
    error_class: Optional[str] = None
    energy_ev: Optional[float] = None
    final_structure: Optional[Structure] = None
    scf_cycles: Optional[int] = None
    raw: Mapping[str, Any] = dataclasses.field(default_factory=dict)    # code-specific extras, untouched

    def __post_init__(self):
        if not isinstance(self.outcome, Outcome):
            raise ValueError("RunFacts: outcome must be an Outcome")
        if not _opt_str(self.calc_kind) or not _opt_str(self.error_class):
            raise ValueError("RunFacts: calc_kind and error_class must be None or a str")
        if not _opt_float(self.energy_ev):
            raise ValueError("RunFacts: energy_ev must be None or a finite float")
        if self.final_structure is not None and not isinstance(self.final_structure, Structure):
            raise ValueError("RunFacts: final_structure must be None or a Structure")
        if self.scf_cycles is not None and (type(self.scf_cycles) is not int or self.scf_cycles < 0):
            raise ValueError("RunFacts: scf_cycles must be None or an int >= 0")
        if not isinstance(self.raw, _MappingABC):
            raise ValueError("RunFacts: raw must be a mapping")
        object.__setattr__(self, "raw", freeze(self.raw))

    def to_dict(self) -> Dict[str, Any]:
        return {"outcome": self.outcome.value, "calc_kind": self.calc_kind, "error_class": self.error_class,
                "energy_ev": self.energy_ev,
                "final_structure": None if self.final_structure is None else self.final_structure.to_dict(),
                "scf_cycles": self.scf_cycles, "raw": _thaw(self.raw)}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "RunFacts":
        s, e, n = d.get("final_structure"), d.get("energy_ev"), d.get("scf_cycles")
        return cls(outcome=Outcome(d["outcome"]), calc_kind=d.get("calc_kind"), error_class=d.get("error_class"),
                   energy_ev=None if e is None else float(e),
                   final_structure=None if s is None else Structure.from_dict(s),
                   scf_cycles=None if n is None else int(n), raw=dict(d.get("raw") or {}))


@dataclasses.dataclass(frozen=True)
class FermiLevel:
    """What ``ElectronicFacet.fermi`` returns (eV); not "Fermi", which would shadow
    ``mace.utils.fermi_level.Fermi``. Hashable."""
    energy_ev: Optional[float]                  # None when it cannot be known
    source: str                                 # in FERMI_SOURCES
    derived: bool = False
    spin_ev: Optional[Tuple[float, float]] = None   # (alpha, beta) when the code reports them separately
    note: str = ""                              # why (e.g. an output's "no Fermi level" placeholder)

    def __post_init__(self):
        if not _opt_float(self.energy_ev):
            raise ValueError("FermiLevel: energy_ev must be None or a finite float")
        if self.source not in FERMI_SOURCES:
            raise ValueError("FermiLevel: source %r is not one of %s" % (self.source, ", ".join(FERMI_SOURCES)))
        if type(self.derived) is not bool or not isinstance(self.note, str):
            raise ValueError("FermiLevel: derived must be a bool and note a str")
        if self.spin_ev is not None and (type(self.spin_ev) is not tuple or len(self.spin_ev) != 2
                                         or not all(_opt_float(x) and x is not None for x in self.spin_ev)):
            raise ValueError("FermiLevel: spin_ev must be None or a tuple of two finite floats")

    def to_dict(self) -> Dict[str, Any]:
        return {"energy_ev": self.energy_ev, "source": self.source, "derived": self.derived,
                "spin_ev": None if self.spin_ev is None else list(self.spin_ev), "note": self.note}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "FermiLevel":
        e, s = d.get("energy_ev"), d.get("spin_ev")
        return cls(energy_ev=None if e is None else float(e), source=d["source"], derived=bool(d.get("derived")),
                   spin_ev=None if s is None else tuple(float(x) for x in s), note=d.get("note", ""))


@dataclasses.dataclass(frozen=True)
class CodeVersion:
    """The version of the code that ran (decision 50). No ``key()``: versions are ordered only by the
    owning code's ``version_key`` (LAMMPS dates do not order by their integers). Hashable."""
    code: str
    version: Optional[str]                      # normalized text: "23 v1.0.1", "7.4.1", "2Aug2023_update2"
    source: str = "unknown"                     # in VERSION_SOURCES; the banner wins over the module
    module: Optional[str] = None                # "QuantumESPRESSO/7.4.1-foss-2023b"
    build: Optional[str] = None                 # "MPP", "kokkos-cuda"

    def __post_init__(self):
        if not _name(self.code):
            raise ValueError("R3: CodeVersion.code must be a non-empty str")
        if self.source not in VERSION_SOURCES:
            raise ValueError("R3: source %r is not one of %s" % (self.source, ", ".join(VERSION_SOURCES)))
        for name in ("version", "module", "build"):
            if not _opt_str(getattr(self, name)):
                raise ValueError("R3: CodeVersion.%s must be None or a str" % name)

    def as_provenance(self) -> Dict[str, str]:
        """The flat provenance keys of ``mace calc``/``mace preopt``; ``None`` values omitted."""
        out = {"code_version": self.version, "code_version_source": self.source, "code_module": self.module,
               "code_build": self.build}
        return {k: v for k, v in out.items() if v is not None}

    def to_dict(self) -> Dict[str, Any]:
        return {"code": self.code, "version": self.version, "source": self.source, "module": self.module,
                "build": self.build}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "CodeVersion":
        return cls(code=d["code"], version=d.get("version"), source=d.get("source", "unknown"),
                   module=d.get("module"), build=d.get("build"))


def dotted_version_key(version: str) -> Tuple[int, ...]:
    """The integers of a dotted version, in order: ``"7.4.1"`` -> ``(7, 4, 1)``, ``"23 v1.0.1"`` ->
    ``(23, 1, 0, 1)``. For codes whose versions are dotted numbers; ``ValueError`` without a number."""
    parts = re.findall(r"\d+", str(version))
    if not parts:
        raise ValueError("no version number in %r" % (version,))
    return tuple(int(p) for p in parts)


# settings_json keys RunRecord writes itself; RunRecord.settings may not use them (nor "code")
_SETTINGS_KEYS = ("name_tokens", "written_slots", "md", "geometry_frame", "frame_rule", "frame_method",
                  "substitutions", "code_version_source", "code_module", "code_build")


@dataclasses.dataclass(frozen=True)
class RunRecord:
    """What a run stores about its identity (DB row + plan step). ``flags``/``settings`` are frozen, so a
    ``RunRecord`` is unhashable (C3)."""
    code: str
    calc_type: str
    material_id: str                            # explicit; required for every non-CRYSTAL run and Builder save
    name_tokens: Tuple[Tuple[str, str], ...] = ()   # slot -> value for every slot, incl. omitted ones
    written_slots: Tuple[str, ...] = ()         # the slots the file name actually contains
    method: Optional[MethodDescriptor] = None
    code_version: Optional[CodeVersion] = None
    md: Optional[MDIntent] = None
    geometry_source_calc_id: Optional[str] = None
    frame: Optional[FrameChoice] = None
    substitutions: Tuple[Substitution, ...] = ()
    flags: Mapping[str, Any] = dataclasses.field(default_factory=dict)     # "nonstationary", "academic_license", ...
    settings: Mapping[str, Any] = dataclasses.field(default_factory=dict)  # "vacuum_A", "pseudo", "frame_rotation", ...

    def __post_init__(self):
        if not isinstance(self.material_id, str) or not self.material_id.strip():
            raise ValueError("R2: RunRecord.material_id must be a non-empty str (never derived from a file name)")
        if not _name(self.code) or not _name(self.calc_type):
            raise ValueError("R4: RunRecord.code and calc_type must be non-empty str")
        if type(self.name_tokens) is not tuple or not all(
                type(p) is tuple and len(p) == 2 and all(isinstance(x, str) for x in p) for p in self.name_tokens):
            raise ValueError("R4: name_tokens must be a tuple of (slot, value) str pairs")
        if type(self.written_slots) is not tuple or not all(isinstance(s, str) for s in self.written_slots):
            raise ValueError("R4: written_slots must be a tuple of str")
        for name, cls in (("method", MethodDescriptor), ("code_version", CodeVersion), ("md", MDIntent),
                          ("frame", FrameChoice)):
            value = getattr(self, name)
            if value is not None and not isinstance(value, cls):
                raise ValueError("R4: %s must be None or a %s" % (name, cls.__name__))
        if self.code_version is not None and self.code_version.code != self.code:
            raise ValueError("R4: code_version.code %r differs from code %r" % (self.code_version.code, self.code))
        if not _opt_str(self.geometry_source_calc_id):
            raise ValueError("R4: geometry_source_calc_id must be None or a str")
        if type(self.substitutions) is not tuple or not all(isinstance(s, Substitution) for s in self.substitutions):
            raise ValueError("R4: substitutions must be a tuple of Substitution")
        for name in ("flags", "settings"):
            if not isinstance(getattr(self, name), _MappingABC):
                raise ValueError("R4: %s must be a mapping" % name)
        reserved = sorted(set(self.settings) & (set(_SETTINGS_KEYS) | {"code"}))
        if reserved:
            raise ValueError("R4: settings may not use the keys %s (RunRecord writes them; the code is a column)"
                             % ", ".join(reserved))
        object.__setattr__(self, "flags", freeze(self.flags))
        object.__setattr__(self, "settings", freeze(self.settings))

    def to_columns(self) -> Dict[str, Optional[str]]:
        """The six columns of the 1.1.7 migration; ``code_version`` holds the version text only."""
        return {
            "code": self.code,
            "code_version": None if self.code_version is None else self.code_version.version,
            "method_json": None if self.method is None else canonical_json(self.method.to_dict()),
            "method_fingerprint": None if self.method is None else self.method.fingerprint(),
            "geometry_source_calc_id": self.geometry_source_calc_id,
            "flags_json": canonical_json(self.flags),
        }

    def settings_json_additions(self) -> Dict[str, Any]:
        """Keys merged into ``calculations.settings_json`` (never ``"code"``: the column is the one source).

        Unset parts are left out. ``geometry_frame`` is ``FrameChoice.to_dict()`` in full;
        ``frame_rule`` and ``frame_method`` are flat copies for queries.
        """
        out: Dict[str, Any] = _thaw(self.settings)
        if self.name_tokens:
            out["name_tokens"] = [list(p) for p in self.name_tokens]
        if self.written_slots:
            out["written_slots"] = list(self.written_slots)
        if self.md is not None:
            out["md"] = self.md.to_dict()
        if self.frame is not None:
            out["geometry_frame"] = self.frame.to_dict()
            out["frame_rule"] = self.frame.rule.text()
            out["frame_method"] = self.frame.method
        if self.substitutions:
            out["substitutions"] = [s.to_dict() for s in self.substitutions]
        if self.code_version is not None:
            prov = self.code_version.as_provenance()
            prov.pop("code_version", None)              # the column holds it
            out.update(prov)
        return out

    @classmethod
    def from_row(cls, row) -> "RunRecord":
        """Rebuild from a ``calculations`` row (a mapping or an ``sqlite3.Row``). Columns a pre-migration
        row lacks read as ``None``: the code falls back to ``DEFAULT_CODE``, no method, flags ``{}``."""
        raw = _column(row, "settings_json")
        if raw is None or raw == "":
            sj: Dict[str, Any] = {}
        elif isinstance(raw, _MappingABC):
            sj = dict(raw)
        else:
            try:
                sj = json.loads(raw)
            except ValueError as exc:
                raise ValueError("R4: settings_json is not JSON: %s" % exc) from None
            if not isinstance(sj, dict):
                raise ValueError("R4: settings_json is not a JSON object")
        code = code_of(row)
        version = _column(row, "code_version")
        cv = None
        if version is not None or "code_version_source" in sj:
            cv = CodeVersion(code=code, version=version, source=sj.get("code_version_source", "unknown"),
                             module=sj.get("code_module"), build=sj.get("code_build"))
        method_json = _column(row, "method_json")
        flags_json = _column(row, "flags_json")
        frame = sj.get("geometry_frame")
        md = sj.get("md")
        settings = {k: v for k, v in sj.items() if k not in _SETTINGS_KEYS and k != "code"}
        return cls(
            code=code, calc_type=_column(row, "calc_type"), material_id=_column(row, "material_id"),
            name_tokens=tuple(tuple(p) for p in sj.get("name_tokens") or ()),
            written_slots=tuple(sj.get("written_slots") or ()),
            method=None if method_json is None else MethodDescriptor.from_dict(json.loads(method_json), strict=False),
            code_version=cv, md=None if md is None else MDIntent.from_dict(md),
            geometry_source_calc_id=_column(row, "geometry_source_calc_id"),
            frame=None if frame is None else FrameChoice.from_dict(frame),
            substitutions=tuple(Substitution.from_dict(s) for s in sj.get("substitutions") or ()),
            flags={} if flags_json is None else json.loads(flags_json), settings=settings)
