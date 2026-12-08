"""Material classes: a base structure, its sites and allowed modifications, and how to enumerate them
(BUILDER §6.2, BK53-BK56; PB-X1b fix X1b-21).

A class is one canonical JSON document (``"schema": "mace.builder.class/1"``) kept as
``<name>@<version>.json`` in the project library (``<project>/.mace/builder/classes/``) and the user
library (``<config dir>/builder/classes/``, ``mace.utils.license_ack.config_dir()``). A written version is
immutable (BK53): a new content is a new version. A material saved from a class carries the class JSON
beside its build record (BK55); ``list_classes`` finds those through the P8-E reader seam and never parses
``metadata_json`` itself (BK56). The library files stay the source of truth (§16 O8).

``apply`` validates the ``enumerate`` block like a recipe (``source="plan"``), realizes the base (a
``recipe`` base only through ``record.rebuild``, so availability, the license gate and an opt-in
acknowledgment apply, X1b-21) and runs the enumeration through ``mace.builder.jobs.run`` (PB-A7), resolved
when called: before PB-A7 lands it refuses with a ``not_yet`` reason.

Guarded (BK3): standard library, ``mace.core`` and guarded ``mace.builder`` modules at module level;
``mace.codes.schema``, ``mace.database``, ``mace.gui.structures`` and ``mace.utils.license_ack`` inside
functions.
"""
from __future__ import annotations

import dataclasses
import hashlib
import importlib
import json
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Tuple, Union

from mace.core.identity import canonical_json, freeze
from mace.core.refusal import Refusal, RefusedError
from mace.core.structure import BuildRecord, Structure

from . import deps, record
from .base import NOCTX, UnknownKind

__all__ = ["SCHEMA", "MaterialClass", "ClassEntry", "ClassListing", "project_library", "user_library",
           "save_class", "load_class", "list_classes", "apply", "CONFLICT", "CHANGED", "NOT_YET_JOBS"]

SCHEMA = "mace.builder.class/1"
FIELDS = ("schema", "name", "version", "base", "sites", "allowed_modifications", "enumerate", "notes")
_NAME = re.compile(r"[A-Za-z0-9-]{1,48}")
_SHA256 = re.compile(r"[0-9a-f]{64}")

SCHEMA_TEXT = "{what} is a {schema} class; this MACE reads " + SCHEMA
UNKNOWN_FIELDS = "a class has no field {keys} (its fields: " + ", ".join(FIELDS) + ")"
MISSING_FIELD = "a class needs a {field}"
NAME_TEXT = "a class name uses letters, digits and '-' only and has at most 48 characters"
VERSION_TEXT = "a class version is a whole number from 1 up"
BASE_TEXT = "a class base is exactly one of a material id, a file path with its sha256, or a recipe"
FIELD_TEXT = "the class field {field} must be {what}"
#: BK53
CONFLICT = "two classes named {name}@{version} differ; rename one"
FILE_TEXT = "the file {file} holds the class {tag}, not {expected}"
UNREADABLE = "the class file {file} is not a JSON object"
NO_ENUMERATE = "the class {tag} has no enumerate block"
UNKNOWN_KIND = "the class {tag} enumerates with {kind}, which this MACE does not have"
NOT_ENUMERATING = "the class {tag} enumerates with {kind}, which does not enumerate"
#: PB-A3 brief §1.6 (as BK37's "changed since the build")
CHANGED = "the input {path} changed since the class was saved"
MISSING_INPUT = "the input {path} of the class {tag} does not exist"
UNREADABLE_INPUT = "the input {path} of the class {tag} is not a structure MACE can read"
NEEDS_DB = "the class {tag} is based on the material {id}: give the materials.db that holds it"
NO_MATERIAL = "the material {id} is not in {db}"
NO_STRUCTURE = "the structure file of the material {id} is missing ({path})"
#: PB-A3 brief §1.8: mace.builder.jobs (PB-A7, W22) is missing or has no run
NOT_YET_JOBS = "applying a class needs MACE's enumeration jobs, which this version does not have yet"


def _refuse(text: str, category: str = "input") -> RefusedError:
    return RefusedError([Refusal(text, axis="class", category=category)])


def _thaw(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {k: _thaw(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_thaw(v) for v in value]
    return value


def _is_int(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _base_ok(base: Any) -> bool:
    if not isinstance(base, Mapping):
        return False
    keys = set(base)
    if keys == {"material_id"}:
        return isinstance(base["material_id"], str) and bool(base["material_id"])
    if keys == {"path", "sha256"}:
        return (isinstance(base["path"], str) and bool(base["path"]) and isinstance(base["sha256"], str)
                and _SHA256.fullmatch(base["sha256"]) is not None)
    if keys == {"recipe"}:
        if not isinstance(base["recipe"], str):
            return False
        try:
            obj = json.loads(base["recipe"])
        except ValueError:
            return False
        return isinstance(obj, dict) and isinstance(obj.get("kind"), str)
    return False


def _enumerate_ok(block: Any) -> bool:
    if block is None:
        return True
    return (isinstance(block, Mapping) and set(block) <= {"kind", "params", "seed"}
            and isinstance(block.get("kind"), str) and isinstance(block.get("params", {}), Mapping)
            and (block.get("seed") is None or _is_int(block["seed"])))


def _problems(c: "MaterialClass") -> List[Refusal]:
    out: List[str] = []
    if not (isinstance(c.name, str) and _NAME.fullmatch(c.name)):
        out.append(NAME_TEXT)
    if not (_is_int(c.version) and c.version >= 1):
        out.append(VERSION_TEXT)
    if not _base_ok(c.base):
        out.append(BASE_TEXT)
    for field in ("sites", "allowed_modifications"):
        v = getattr(c, field)
        if not (isinstance(v, (list, tuple)) and all(isinstance(x, Mapping) for x in v)):
            out.append(FIELD_TEXT.format(field=field, what="a list of objects"))
    if not _enumerate_ok(c.enumerate):
        out.append(FIELD_TEXT.format(field="enumerate", what="an object with a kind, its params and a seed"))
    if not isinstance(c.notes, str):
        out.append(FIELD_TEXT.format(field="notes", what="text"))
    if not out:
        try:
            canonical_json(c.to_dict())
        except (TypeError, ValueError):
            out.append(FIELD_TEXT.format(field="content", what="plain JSON (text, numbers, lists, objects)"))
    return [Refusal(t, axis="class", category="input") for t in out]


@dataclasses.dataclass(frozen=True)
class MaterialClass:
    """One class document (§6.2); immutable once written (BK53). Mappings and lists are kept read-only."""
    name: str
    version: int
    base: Mapping[str, Any]
    sites: Tuple[Any, ...] = ()
    allowed_modifications: Tuple[Any, ...] = ()
    enumerate: Optional[Mapping[str, Any]] = None
    notes: str = ""

    def __post_init__(self):
        problems = _problems(self)
        if problems:
            raise RefusedError(problems)
        for field in ("base", "sites", "allowed_modifications", "enumerate"):
            object.__setattr__(self, field, freeze(getattr(self, field)))

    @property
    def tag(self) -> str:
        """``<name>@<version>``: the ``material_class`` of every candidate record (CORE §2 field rule)."""
        return f"{self.name}@{self.version}"

    def to_dict(self) -> Dict[str, Any]:
        return {"schema": SCHEMA, "name": self.name, "version": self.version, "base": _thaw(self.base),
                "sites": _thaw(self.sites), "allowed_modifications": _thaw(self.allowed_modifications),
                "enumerate": _thaw(self.enumerate), "notes": self.notes}

    def to_json(self) -> str:
        return canonical_json(self.to_dict())

    @classmethod
    def from_dict(cls, d: Mapping[str, Any], *, what: str = "this document") -> "MaterialClass":
        """A class document; an unknown major schema or an unknown field is refused with a reason."""
        if not isinstance(d, Mapping):
            raise _refuse(SCHEMA_TEXT.format(what=what, schema="unknown"))
        schema = d.get("schema")
        name, _, version = str(schema or "").rpartition("/")
        if name != SCHEMA.rpartition("/")[0] or version.split(".")[0] != "1":
            raise _refuse(SCHEMA_TEXT.format(what=what, schema=schema or "unknown"))
        extra = sorted(str(k) for k in d if k not in FIELDS)
        if extra:
            raise _refuse(UNKNOWN_FIELDS.format(keys=", ".join(extra)))
        for field in ("name", "version", "base"):
            if field not in d:
                raise _refuse(MISSING_FIELD.format(field=field))
        return cls(name=d["name"], version=d["version"], base=d["base"], sites=d.get("sites", ()),
                   allowed_modifications=d.get("allowed_modifications", ()), enumerate=d.get("enumerate"),
                   notes=d.get("notes", ""))

    @classmethod
    def from_json(cls, text: str, *, what: str = "this document") -> "MaterialClass":
        try:
            data = json.loads(text)
        except ValueError:
            raise _refuse(UNREADABLE.format(file=what)) from None
        return cls.from_dict(data, what=what)


# --- libraries (BK53) -------------------------------------------------------------------------------

def project_library(project: Union[str, Path]) -> Path:
    return Path(project) / ".mace" / "builder" / "classes"


def user_library() -> Path:
    """``<config dir>/builder/classes``: the one config-dir rule (``license_ack.config_dir``)."""
    from mace.utils import license_ack
    return Path(license_ack.config_dir()) / "builder" / "classes"


def load_class(path: Union[str, Path]) -> MaterialClass:
    p = Path(path)
    try:
        text = p.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        raise _refuse(UNREADABLE.format(file=p.name)) from None
    cls = MaterialClass.from_json(text, what=p.name)
    if p.name != f"{cls.tag}.json":
        raise _refuse(FILE_TEXT.format(file=p.name, tag=cls.tag, expected=p.name[:-len(".json")]))
    return cls


def save_class(cls: MaterialClass, library: Union[str, Path]) -> Path:
    """Write ``<name>@<version>.json`` into ``library``; the same class again is a no-op, another content
    under the same name and version is refused (BK53). Returns the file."""
    lib = Path(library)
    path = lib / f"{cls.tag}.json"
    data = (cls.to_json() + "\n").encode("utf-8")
    for _ in range(2):
        if path.exists():
            if load_class(path) == cls:
                return path
            raise _refuse(CONFLICT.format(name=cls.name, version=cls.version))
        lib.mkdir(parents=True, exist_ok=True)
        try:
            with open(path, "xb") as fh:     # never replaces a written version
                fh.write(data)
            return path
        except FileExistsError:              # written meanwhile: compare with it
            continue
    raise _refuse(CONFLICT.format(name=cls.name, version=cls.version))


class ClassEntry(NamedTuple):
    cls: MaterialClass
    source: str                              # "project", "user" or "db"
    location: Tuple[str, ...]                # the file, or the material ids that carry the class


class ClassListing(NamedTuple):
    entries: Tuple[ClassEntry, ...]
    problems: Tuple[Refusal, ...]            # BK53 conflicts and unreadable files


def _open_db(db: Any) -> Any:
    """A ``MaterialDatabase`` for ``db`` (a path or one already open), None for no or a missing file."""
    if db is None or hasattr(db, "materials_with_class"):
        return db
    p = Path(db)
    if not p.is_file():
        return None
    from mace.database.materials import MaterialDatabase
    return MaterialDatabase(str(p), ase_db_path=str(p.parent / "structures.db"))


def _materials_with_class(db: Any) -> List[Tuple[str, Any]]:
    """``(material_id, class JSON)`` of every material in ``db`` that carries a class, by material_id: an
    open database through its ``materials_with_class``; a path through ``store.connect_read_only`` (a
    listing never creates or migrates the file); none for no or a missing file."""
    if db is None:
        return []
    if hasattr(db, "materials_with_class"):
        return db.materials_with_class()
    p = Path(db)
    if not p.is_file():
        return []
    from . import store
    conn = store.connect_read_only(p)
    try:
        if not conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'materials'").fetchone():
            return []
        rows = conn.execute("SELECT material_id, metadata_json FROM materials "
                            "WHERE metadata_json IS NOT NULL ORDER BY material_id").fetchall()
    finally:
        conn.close()
    out = []
    for material_id, text in rows:
        meta = json.loads(text) if text else None
        if isinstance(meta, dict) and meta.get("material_class") is not None:
            out.append((material_id, meta["material_class"]))
    return out


def list_classes(project: Union[str, Path], *, db: Any = None) -> ClassListing:
    """BK53/BK55: the project library, then the user library, then the classes found in ``db`` (through
    ``materials_with_class``). The first copy of a ``name@version`` wins; an equal copy later is left
    out, a different one is reported with BK53's text."""
    entries: List[ClassEntry] = []
    problems: List[Refusal] = []
    first: Dict[str, ClassEntry] = {}

    def add(cls: MaterialClass, source: str, location: Tuple[str, ...]) -> None:
        prev = first.get(cls.tag)
        if prev is None:
            first[cls.tag] = ClassEntry(cls, source, location)
            entries.append(first[cls.tag])
        elif prev.cls != cls:
            problems.append(Refusal(CONFLICT.format(name=cls.name, version=cls.version), axis="class",
                                    category="input"))

    for source, lib in (("project", project_library(project)), ("user", user_library())):
        found = []
        for p in (sorted(lib.glob("*.json")) if lib.is_dir() else ()):
            try:
                found.append((load_class(p), p))
            except RefusedError as exc:
                problems.extend(exc.refusals)
        for cls, p in sorted(found, key=lambda x: (x[0].name.casefold(), x[0].name, x[0].version)):
            add(cls, source, (str(p),))
    groups: Dict[str, Tuple[MaterialClass, List[str]]] = {}
    for material_id, doc in _materials_with_class(db):
        try:
            cls = MaterialClass.from_dict(doc, what=f"the class of {material_id}")
        except RefusedError as exc:
            problems.extend(exc.refusals)
            continue
        groups.setdefault(cls.to_json(), (cls, []))[1].append(material_id)
    for cls, ids in groups.values():
        add(cls, "db", tuple(ids))
    return ClassListing(tuple(entries), tuple(problems))


# --- apply (BK54, X1b-21) -----------------------------------------------------------------------------

def _jobs_run() -> Callable[..., Any]:
    """``mace.builder.jobs.run`` resolved now through ``sys.modules`` first (``import_module``; a ``None``
    entry raises ``ModuleNotFoundError``), so the module of this process is the one used."""
    try:
        jobs = importlib.import_module("mace.builder.jobs")
    except ModuleNotFoundError as exc:
        if exc.name != "mace.builder.jobs":
            raise
        jobs = None
    run = getattr(jobs, "run", None)
    if not callable(run):
        raise _refuse(NOT_YET_JOBS, category="not_yet")
    return run


def _sha(path: Path) -> Optional[str]:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def _read_structure(path: Path, tag: str, shown: str) -> Structure:
    """A structure file through MACE's reader (the GUI's: CIF origins as cif2d12, the file's pbc), with its
    sidecar's record as ``origin`` when it has one (BK34a: its license pairs are inherited)."""
    try:
        with deps.require("ase", "Applying a material class"):      # the structure readers are ase's
            from mace.gui.structures import read_structure
            p = read_structure(path)
    except (OSError, ValueError) as exc:
        if isinstance(exc, RefusedError):
            raise
        raise _refuse(UNREADABLE_INPUT.format(path=shown, tag=tag)) from None
    from . import bio
    try:
        named = bio.read_named(path, None)              # a written result's chain, residue and atom names (F456-121)
    except (OSError, ValueError, LookupError):
        named = None
    pbc = tuple(bool(x) for x in p["pbc"])
    names = ({"labels": named.labels, "groups": named.groups}
             if named is not None and named.n_sites == len(p["numbers"]) else {})
    s = Structure.from_cell([int(z) for z in p["numbers"]], p["cart"],
                            [row if f else None for row, f in zip(p["cell"], pbc)], pbc=pbc, **names)
    side = record.sidecar_path(path)
    if side.is_file():
        try:
            s = dataclasses.replace(s, origin=record.read_sidecar(side))
        except (RefusedError, OSError, ValueError, KeyError, TypeError):
            pass
    return s


def _material_structure(cls: MaterialClass, material_id: str, database: Any
                        ) -> Tuple[Structure, Dict[str, Any]]:
    if database is None:
        raise _refuse(NEEDS_DB.format(tag=cls.tag, id=material_id))
    row = database.get_material(material_id)
    if not row:
        raise _refuse(NO_MATERIAL.format(id=material_id, db=Path(database.db_path).name))
    source = row.get("source_file") or ""
    path = record.source_path(database, row)        # a Builder row relative to the db's folder (store.save)
    if path is None or not path.is_file():
        raise _refuse(NO_STRUCTURE.format(id=material_id, path=source or "none"))
    s = _read_structure(path, cls.tag, source)
    try:
        rec = database.get_build_record(material_id)
    except ValueError:
        rec = None
    if rec is not None:
        s = dataclasses.replace(s, origin=rec)
    return s, {"material_id": material_id}


def _path_structure(cls: MaterialClass, shown: str, sha256: str, project: Path
                    ) -> Tuple[Structure, Dict[str, Any]]:
    path = Path(shown)
    full = path if path.is_absolute() else project / path
    digest = _sha(full)
    if digest is None:
        raise _refuse(MISSING_INPUT.format(path=shown, tag=cls.tag))
    if digest != sha256:
        raise _refuse(CHANGED.format(path=shown))
    return _read_structure(full, cls.tag, shown), {"path": str(full), "sha256": digest}


def _realize_base(cls: MaterialClass, *, project: Path, database: Any, ctx: Any, registry: Any
                  ) -> Tuple[Structure, Optional[Dict[str, Any]]]:
    base = cls.base
    if "material_id" in base:
        return _material_structure(cls, base["material_id"], database)
    if "path" in base:
        return _path_structure(cls, base["path"], base["sha256"], project)
    # X1b-21: a recipe base only through rebuild (availability, the license gate, the acknowledgment)
    try:
        rec = BuildRecord(recipe=canonical_json(json.loads(base["recipe"])))
    except ValueError:
        raise _refuse(BASE_TEXT) from None
    source = None
    inputs = rec.recipe_dict().get("inputs") or ()
    if inputs and inputs[0].get("material_id"):
        source = _material_structure(cls, inputs[0]["material_id"], database)[0]
    elif inputs and inputs[0].get("path"):
        source = _read_structure(Path(inputs[0]["path"]), cls.tag, inputs[0]["path"])
    report = record.rebuild(rec, ctx=ctx, source=source, db=database, registry=registry)
    if report.verdict == "refused" or report.structure is None:
        raise RefusedError(report.refusals or [Refusal(BASE_TEXT, axis="class", category="input")])
    return report.structure, None


def apply(cls: MaterialClass, *, project: Union[str, Path], out: Union[str, Path], db: Any = None,
          ctx: Any = NOCTX, registry: Any = None) -> Any:
    """BK54: enumerate ``cls`` into the job folder ``out`` through ``jobs.run``; every candidate's record
    gets ``material_class = cls.tag``. ``db``: the ``materials.db`` (a path or an open database) a
    ``material_id`` base is read from. ``registry``: the kinds (tests pass fakes). Raises ``RefusedError``
    before ``jobs.run`` is called: ``not_yet`` while ``mace.builder.jobs`` has no ``run``, a bad
    ``enumerate`` block (an unknown key or a bad value, never a silent default), a base that cannot be
    realized (changed, missing, or refused by the license gate)."""
    run = _jobs_run()
    if registry is None:
        from . import default_registry
        registry = default_registry()
    block = cls.enumerate
    if block is None:
        raise _refuse(NO_ENUMERATE.format(tag=cls.tag))
    try:
        kind = registry.get(block["kind"])
    except UnknownKind:
        raise _refuse(UNKNOWN_KIND.format(tag=cls.tag, kind=block["kind"])) from None
    if not kind.enumerates:
        raise _refuse(NOT_ENUMERATING.format(tag=cls.tag, kind=kind.id))
    database = _open_db(db)
    structure, source_ref = _realize_base(cls, project=Path(project), database=database, ctx=ctx,
                                          registry=registry)
    values: Dict[str, Any] = dict(_thaw(block.get("params") or {}))
    if block.get("seed") is not None:
        values["seed"] = block["seed"]
    from mace.codes import schema
    from mace.core.selection import OfferContext, PartialSelection
    offer = OfferContext(structure=structure)
    _, refusals = schema.validate_with_origins(registry.specs(kind), values, PartialSelection(extra={"kind": kind.id}),
                                               ctx=offer, source="plan")
    refusals = list(registry.availability(kind, offer)) + list(refusals)
    if refusals:
        raise RefusedError(refusals)
    return run(kind, source=structure, values=values, out=Path(out), source_ref=source_ref, ctx=ctx,
               db=database, material_class=cls.tag, registry=registry)
