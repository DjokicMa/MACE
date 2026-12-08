"""Save a built structure: its file, its sidecar and one ``materials`` row (BUILDER §6.1, BK45-BK52;
PB-X1b fixes X1b-06 and X1b-23).

A save writes ``<id>.cif`` (3D) or ``<id>.extxyz`` (0D-2D, with its ``pbc`` flags and a
``GUI_BOX_VACUUM_A`` box, BK36) into ``folder``, the ``<id>.build.json`` sidecar beside it (BK35) and one
``materials`` row through ``MaterialDatabase.create_material`` with ``source_type="builder"`` and
``metadata={"build": record, "build_schema": 1}`` (+ ``"material_class"``, BK55). Nothing else: no
``calculations`` or ``properties`` row, no table or ``user_version`` change (decision 32), and no
``structures.db`` (BK47's departure: nothing in MACE reads it, so a second copy there could only drift).

The order (BK48, BK49): the lock, the id, ``check_name``, the files, the ``INSERT``. ``WriterBusy`` from the
GUI's lock propagates before anything is written (the route answers 409 with its text). A race that still
collides at the ``INSERT`` (``materials.material_id`` is a primary key) removes the two files and returns
the refusal ``check_name`` would give.

Guarded (BK3): standard library, ``mace.core`` and guarded ``mace.builder`` modules at module level;
``mace.database``, ``mace.gui.structures`` and ase only inside functions (BK50, the pyarrow import-order class).
"""
from __future__ import annotations

import contextlib
import dataclasses
import io
import json
import os
import re
import sqlite3
from pathlib import Path
from typing import Any, ContextManager, Dict, List, Mapping, NamedTuple, Optional, Tuple, Union

from mace.core.dimensionality import DIM_LABELS
from mace.core.naming import is_variant_token
from mace.core.refusal import Refusal
from mace.core.structure import BuildRecord, Structure

from . import deps, naming, record
from .base import GUI_BOX_VACUUM_A

__all__ = ["SaveResult", "save", "check_name", "default_id", "GRAMMAR", "TAKEN_ID", "TAKEN_ALIAS",
           "TAKEN_FILE", "CONFUSED", "DUPLICATE", "LADDER", "NO_FOLDER", "MAX_DEFAULT_NUMBERS", "connect_read_only"]

#: PB-A3 brief §1.3 (a): a user name fails ``core.naming.is_variant_token``
GRAMMAR = "a material name uses letters, digits and '-' only and has at most 48 characters"
#: BK45: equal, case-folded, to an existing id, an alias, or a file stem under the folder
TAKEN_ID = "the name {token} is already used by the material {e}; choose another name"
TAKEN_ALIAS = "the name {token} is already an alias of the material {e} ({alias}); choose another name"
TAKEN_FILE = "the name {token} is already used by the file {file}; choose another name"
#: BK45: the prefix/substring matchers (the user-name text)
CONFUSED = "the name {token} would be confused with the material {e} by MACE's name matching; choose another name"
#: BK45: an existing id whose record has the same parent and variant
DUPLICATE = "this variant is already saved as {id}"
#: BK44: the ladder (drop r, re-salt k = 1 ... 16) found no free token
LADDER = ("{token} and its {n} re-salted codes would all be confused with existing materials by MACE's name "
          "matching; choose a name")
NO_FOLDER = "the folder {folder} does not exist"
#: X1b-23: at most six numbers in a default id (``supercell-2-2-2``, ``tube-6-6``)
MAX_DEFAULT_NUMBERS = 6
_BUILD_SCHEMA = 1


@dataclasses.dataclass(frozen=True)
class SaveResult:
    """What a save wrote: the material id, the structure file and its sidecar; all None with refusals."""
    material_id: Optional[str]
    path: Optional[Path]
    sidecar: Optional[Path]
    refusals: Tuple[Refusal, ...] = ()


class _Existing(NamedTuple):
    ids: Tuple[str, ...]                     # materials.material_id
    aliases: Tuple[Tuple[str, str], ...]     # (alias, material_id) from material_aliases
    stems: Dict[str, str]                    # case-folded file stem -> the file, relative to the folder


def _refusal(text: str, token: Optional[str] = None) -> Refusal:
    return Refusal(text, axis="name", value=token, category="input")


# --- reading what exists (read-only) -----------------------------------------------------------------

def connect_read_only(db: Path) -> sqlite3.Connection:
    """One read-only connection to an existing ``db`` (``mode=ro``: never creates or migrates a database;
    ``MaterialDatabase`` initializes the file on its first connection)."""
    return sqlite3.connect(Path(db).resolve().as_uri() + "?mode=ro", uri=True)


class _ReadOnlyDb:
    """What ``record.source_path`` and ``record.rebuild`` read of a materials database (``db_path``,
    ``get_material``, ``get_build_record``), through one read-only connection per call
    (``connect_read_only``): a ``MaterialDatabase`` initializes its file on its first connection even
    with ``auto_initialize=False`` (``_get_connection`` -> ``_ensure_initialized``), and a read never writes.
    The one reader of the Build tab's routes and ``mace build`` (PB-A6, Q-A1 (a))."""

    def __init__(self, path):
        self.db_path = Path(path).resolve()

    def _one(self, sql: str, args=()):
        conn = connect_read_only(self.db_path)
        try:
            conn.row_factory = sqlite3.Row
            return conn.execute(sql, args).fetchone()
        finally:
            conn.close()

    def resolve_material_id(self, material_id: str) -> str:
        if not self._one("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'material_aliases'"):
            return material_id
        row = self._one("SELECT material_id FROM material_aliases WHERE alias = ?", (material_id,))
        return row[0] if row else material_id

    def get_material(self, material_id: str) -> Optional[Dict[str, Any]]:
        row = self._one("SELECT * FROM materials WHERE material_id = ?", (self.resolve_material_id(material_id),))
        return dict(row) if row is not None else None

    def get_build_record(self, material_id: str):
        """``MaterialDatabase.get_build_record``'s answer (the P8-E seam's rule: alias-resolved, schema 1)."""
        row = self.get_material(material_id)
        meta = json.loads(row["metadata_json"]) if row is not None and row.get("metadata_json") else None
        if not isinstance(meta, dict) or meta.get("build") is None:
            return None
        schema = meta.get("build_schema", 1)
        if schema != 1:
            raise ValueError(f"material {material_id}: build record schema {schema} is newer than this MACE reads")
        return BuildRecord.from_dict(meta["build"])


def _db_names(db: Path) -> Tuple[Tuple[str, ...], Tuple[Tuple[str, str], ...]]:
    """The material ids and aliases of ``db`` through one read-only connection (``mode=ro``: never creates
    or migrates a database; ``MaterialDatabase`` initializes the file on its first connection). A missing
    file has none."""
    db = Path(db)
    if not db.is_file():
        return (), ()
    conn = connect_read_only(db)
    try:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table' "
                                             "AND name IN ('materials', 'material_aliases')")}
        ids = tuple(r[0] for r in conn.execute("SELECT material_id FROM materials ORDER BY rowid")) \
            if "materials" in tables else ()
        aliases = tuple((r[0], r[1]) for r in conn.execute(
            "SELECT alias, material_id FROM material_aliases ORDER BY rowid")) if "material_aliases" in tables else ()
    finally:
        conn.close()
    return ids, aliases


def _stems(folder: Path) -> Dict[str, str]:
    """Case-folded file stems (the name up to its first '.') under ``folder``, recursively, symlinked
    folders not followed and hidden (dot) folders not entered (the GUI neither lists nor writes them)."""
    from mace.gui.roots import hidden_component
    out: Dict[str, str] = {}
    folder = Path(folder)
    if not folder.is_dir():
        return out
    for root, dirs, names in os.walk(folder, followlinks=False):
        dirs[:] = sorted(d for d in dirs if not hidden_component((d,)))
        for n in sorted(names):
            stem = n.split(".", 1)[0]
            if stem:
                out.setdefault(stem.casefold(), (Path(root) / n).relative_to(folder).as_posix())
    return out


def _existing(db: Path, folder: Path) -> _Existing:
    ids, aliases = _db_names(db)
    return _Existing(ids, aliases, _stems(folder))


def _conflicts(token: str, ex: _Existing) -> List[Refusal]:
    """BK45 / X1b-06 against what exists: equal (case-folded) ids, aliases and file stems, then
    ``naming.matcher_conflicts`` over the ids and aliases (case-sensitive, as the matchers are)."""
    low = token.casefold()
    out: List[Refusal] = []
    equal = set()
    for e in ex.ids:
        if e.casefold() == low:
            out.append(_refusal(TAKEN_ID.format(token=token, e=e), token))
            equal.add(e)
    for alias, mid in ex.aliases:
        if alias.casefold() == low:
            out.append(_refusal(TAKEN_ALIAS.format(token=token, alias=alias, e=mid), token))
            equal.add(alias)
    if low in ex.stems:
        out.append(_refusal(TAKEN_FILE.format(token=token, file=ex.stems[low]), token))
    names = list(ex.ids) + [a for a, _ in ex.aliases]
    for e in naming.matcher_conflicts(token, names):
        if e not in equal and e.casefold() != low:
            out.append(_refusal(CONFUSED.format(token=token, e=e), token))
    return out


def check_name(token: str, *, db: Path, folder: Path) -> List[Refusal]:
    """BK45, read-only: why ``token`` cannot be a new material id in ``db`` with its file in ``folder``
    (empty: it can). Never creates a database."""
    return _conflicts(token, _existing(db, folder))


# --- the id ----------------------------------------------------------------------------------------

def _numbers(value: Any) -> List[int]:
    """The integers of one parameter value: an int, a list of ints, or a matrix (its diagonal when the
    rest is zero)."""
    def is_int(x: Any) -> bool:
        return isinstance(x, int) and not isinstance(x, bool)
    if is_int(value):
        return [value]
    if isinstance(value, (list, tuple)) and value:
        if all(is_int(x) for x in value):
            return list(value)
        if all(isinstance(row, (list, tuple)) and len(row) == len(value) and all(is_int(x) for x in row)
               for row in value):
            if all(value[i][j] == 0 for i in range(len(value)) for j in range(len(value)) if i != j):
                return [value[i][i] for i in range(len(value))]
            return [x for row in value for x in row]
    return []


def _spec_order(kind_id: str, params: Mapping[str, Any]) -> List[str]:
    """The kind's parameter keys in spec order (the recipe's sorted order for a kind not installed)."""
    from . import default_registry
    from .base import UnknownKind
    try:
        keys = [s.key for s in default_registry().specs(default_registry().get(kind_id))]
    except UnknownKind:
        keys = []
    return [k for k in keys if k in params] + sorted(k for k in params if k not in keys)


def _sanitize(text: str) -> str:
    """BK43's characters: ``[A-Za-z0-9-]``, any other run one '-', no leading or trailing '-', at most
    48 characters (``core.naming.is_variant_token``)."""
    t = re.sub(r"-{2,}", "-", re.sub(r"[^A-Za-z0-9-]+", "-", text)).strip("-")
    return t[:48].rstrip("-")


def _tube_numbers(params: Mapping[str, Any]) -> Mapping[str, Any]:
    """The recipe's own tube.m (BK31), else, for a record saved before the kind stored it, the type's m."""
    from .nano import _tube_nm
    if "tube.n" not in params or "tube.m" in params:
        return params
    return {**params, "tube.m": _tube_nm(params)[1]}


#: the integers a kind resolves from its choices, which BK31 leaves out of the recipe (a spec whose When is false):
#: an armchair (6, 6) tube's recipe holds tube.n only, its m is the kind's (m = n; zigzag m = 0), and the id names it
_RESOLVED_NUMBERS = {"nano.tube": _tube_numbers}


def default_id(rec: BuildRecord) -> str:
    """X1b-23: the id of a save without a name of a build that is not an enumeration candidate: the
    record's ``source_id`` with ':' -> '-' (``cod:1000041`` -> ``cod-1000041``), else the kind's name after
    the dot and its integer parameters in spec order with the ones the kind resolves (``supercell-2-2-2``,
    ``tube-6-6-1``: the tube's n, m and length; at most six numbers), sanitized
    by BK43; ``v{h}`` (``naming.variant_token`` of the recipe) when that fails ``naming.token_passes``."""
    source_id = next((v for k, v in rec.provenance if k == "source_id" and v), None)
    recipe = rec.recipe_dict()
    if source_id:
        text = source_id.replace(":", "-")
    else:
        kind_id = str(recipe.get("kind", ""))
        params = recipe.get("params") or {}
        if kind_id in _RESOLVED_NUMBERS:
            params = _RESOLVED_NUMBERS[kind_id](params)
        nums: List[int] = []
        for key in _spec_order(kind_id, params):
            nums += _numbers(params[key])
        text = "-".join([kind_id.rpartition(".")[2]] + [str(n) for n in nums[:MAX_DEFAULT_NUMBERS]])
    token = _sanitize(text)
    if token and naming.token_passes(token) and is_variant_token(token):
        return token
    return naming.variant_token(recipe, base=rec.parent)


def _own_readable(name: str, base: Optional[str], variant: Mapping[str, Any]) -> Optional[str]:
    """The readable part when ``name`` is the candidate's own BK41 token (as its job listed it), else None
    (a user name)."""
    tries = ([name.rsplit("-", 1)[0]] if "-" in name else []) + [""]
    for r in tries:
        if naming.variant_token(variant, base=base, readable=r) == name:
            return r
    return None


def _ladder(base: Optional[str], variant: Mapping[str, Any], readable: str) -> List[str]:
    """Every token BK44's ladder can give this variant (the first, ``v{h}``, the re-salted ones)."""
    seen: List[str] = []
    naming.resalt_token(base, variant, readable=readable, conflicts=lambda tok: seen.append(tok) or True)
    return seen


def _same_variant(a: Optional[BuildRecord], b: BuildRecord) -> bool:
    return (a is not None and a.parent == b.parent and a.variant is not None
            and json.loads(a.variant) == json.loads(b.variant))


def _duplicate(rec: BuildRecord, tokens: List[str], ids: Tuple[str, ...], db: Path) -> Optional[str]:
    """BK45: an existing id among ``tokens`` (case-folded), or ending in ``-{h}`` with a ladder hash ``h``
    (the same variant saved under its job's readable token), whose stored record has the same parent and
    variant, read through the P8-E seam."""
    wanted = {t.casefold() for t in tokens}
    hashes = {t[1:] for t in tokens if re.fullmatch(r"v[0-9a-f]{6}", t)}
    clash = [e for e in ids if e.casefold() in wanted or e.rpartition("-")[2] in hashes]
    if not clash:
        return None
    m = _database(db)
    for e in clash:
        try:
            other = m.get_build_record(e)
        except ValueError:                   # a build record schema this MACE does not read
            continue
        if _same_variant(other, rec):
            return e
    return None


def _choose_id(rec: BuildRecord, name: Optional[str], *, db: Path, folder: Path
               ) -> Tuple[Optional[str], List[Refusal]]:
    """BK41-BK48: (id, []) or (None, refusals). A user name is checked for the grammar only here (its
    conflicts are ``check_name``'s, refused, never re-salted); an enumeration candidate (``rec.variant``
    set) keeps its BK41 token and follows BK44's ladder; any other build takes ``default_id``."""
    if name is not None and not is_variant_token(name):
        return None, [_refusal(GRAMMAR, name if isinstance(name, str) else None)]
    if rec.variant is None:
        return (name if name is not None else default_id(rec)), []
    variant = json.loads(rec.variant)
    readable = "" if name is None else _own_readable(name, rec.parent, variant)
    ex = _existing(db, folder)
    tokens = ([name] if name is not None else []) + _ladder(rec.parent, variant, readable or "")
    dup = _duplicate(rec, tokens, ex.ids, db)
    if dup is not None:
        return None, [_refusal(DUPLICATE.format(id=dup), dup)]
    if readable is None:                     # a user name on a candidate
        return name, []
    token = naming.resalt_token(rec.parent, variant, readable=readable,
                                conflicts=lambda tok: bool(_conflicts(tok, ex)))
    if token is None:
        first = name if name is not None else naming.variant_token(variant, base=rec.parent)
        return None, [_refusal(LADDER.format(token=first, n=naming.MAX_SALT), first)]
    return token, []


# --- writing ------------------------------------------------------------------------------------------

def _database(db: Path):
    from mace.database.materials import MaterialDatabase
    db = Path(db)
    # the structure store is never asked for (BK47): its path is only set beside the database
    return MaterialDatabase(str(db), ase_db_path=str(db.parent / "structures.db"))


def _formula_and_group(structure: Structure, atoms: Any) -> Tuple[str, Optional[int]]:
    """BK47: the reduced formula and, for 3D only, spglib's space group number."""
    from mace.gui.structures import reduced_formula, symmetry
    formula = reduced_formula(structure.numbers)[0]
    if structure.periodicity != 3:
        return formula, None
    sym = symmetry(atoms.cell[:], atoms.get_scaled_positions(wrap=False), atoms.numbers, structure.pbc)
    number = sym.get("number") if sym.get("available", True) else None
    return formula, (int(number) if number is not None else None)


def _structure_bytes(structure: Structure) -> Tuple[bytes, str, Any]:
    """BK36 with the ASE calls of ``mcp_server/tools/structure.py`` ``write_structure``: CIF for 3D,
    extended XYZ with its ``pbc`` flags and a ``GUI_BOX_VACUUM_A`` box for 0D-2D. A structure with chain, residue
    and atom names (both ``labels`` and ``groups``, BK110) is extended XYZ at every periodicity, with both arrays
    (``bio.pack_names``) and, for 3D, its cell: ASE's CIF writer has no residue column."""
    import warnings
    import ase.io
    from ase import Atoms
    three_d = structure.periodicity == 3
    named = bool(structure.labels) and bool(structure.groups)
    boxed = structure.to_ase(vacuum=None if three_d else GUI_BOX_VACUUM_A)
    atoms = Atoms(numbers=list(boxed.numbers), positions=boxed.positions, cell=boxed.cell[:],
                  pbc=list(structure.pbc))
    if named:
        from . import bio
        for key in ("labels", "groups"):
            atoms.new_array(key, list(getattr(structure, key)), dtype=object)
        bio.pack_names(atoms)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if three_d and not named:            # ase's CIF writer writes bytes
            if structure.symmetry is not None and structure.symmetry.source.startswith("crystal."):
                from . import crystal        # a built or reduced crystal's CIF is in its space group (PB-C1)
                got = crystal.file_cif(structure, atoms)
                if got is not None:
                    return got[0], ".cif", atoms
            buf = io.BytesIO()
            ase.io.write(buf, atoms, format="cif")
            return buf.getvalue(), ".cif", atoms
        text = io.StringIO()
        ase.io.write(text, atoms, format="extxyz")
        return text.getvalue().encode(), ".extxyz", atoms


def _source_file(path: Path, db: Path) -> str:
    """The file relative to the database's folder when it is inside it, else absolute."""
    p, root = path.resolve(), Path(db).resolve().parent
    try:
        return p.relative_to(root).as_posix()
    except ValueError:
        return str(p)


def _class_json(material_class: Any) -> Optional[Dict[str, Any]]:
    if material_class is None:
        return None
    if hasattr(material_class, "to_dict"):
        return material_class.to_dict()
    return json.loads(json.dumps(dict(material_class)))


def save(structure: Structure, rec: BuildRecord, *, name: Optional[str] = None, db: Union[str, Path],
         folder: Union[str, Path], lock: Optional[ContextManager] = None,
         material_class: Any = None) -> SaveResult:
    """BK47-BK49: save ``structure`` with its record. ``lock``: the GUI's
    ``dbwriters.holding(db, "Builder save")`` (``WriterBusy`` propagates); the CLI and MCP pass none.
    ``material_class``: the class document (``classes.MaterialClass`` or its JSON) stored beside
    ``"build"`` (BK55). ``folder`` must exist; confining it to the served root is the GUI route's
    (``st.resolve``, BK49)."""
    db, folder = Path(db), Path(folder)
    with (lock if lock is not None else contextlib.nullcontext()):
        if not folder.is_dir():
            return SaveResult(None, None, None, (Refusal(NO_FOLDER.format(folder=folder), axis="folder",
                                                         category="input"),))
        material_id, refusals = _choose_id(rec, name, db=db, folder=folder)
        if not refusals:
            refusals = check_name(material_id, db=db, folder=folder)
        if refusals:
            return SaveResult(None, None, None, tuple(refusals))
        missing = deps.refusal("ase", "Saving a built structure")    # BK36's writers are ase's
        if missing is not None:
            return SaveResult(None, None, None, (missing,))
        return _write(structure, rec, material_id, db=db, folder=folder, material_class=material_class)


def _write(structure: Structure, rec: BuildRecord, material_id: str, *, db: Path, folder: Path,
           material_class: Any) -> SaveResult:
    data, ext, atoms = _structure_bytes(structure)
    formula, space_group = _formula_and_group(structure, atoms)
    metadata: Dict[str, Any] = {"build": rec.to_dict(), "build_schema": _BUILD_SCHEMA}
    cls = _class_json(material_class)
    if cls is not None:
        metadata["material_class"] = cls
    path = folder / f"{material_id}{ext}"
    written: List[Path] = []
    done = False
    try:
        try:
            with open(path, "xb") as fh:     # a file that appeared since check_name is never replaced
                written.append(path)
                fh.write(data)
        except FileExistsError:
            return SaveResult(None, None, None, (_refusal(TAKEN_FILE.format(
                token=material_id, file=path.name), material_id),))
        side = record.sidecar_path(path)
        try:
            with open(side, "xb"):           # nor a sidecar another process made since check_name
                written.append(side)
        except FileExistsError:
            return SaveResult(None, None, None, (_refusal(TAKEN_FILE.format(
                token=material_id, file=side.name), material_id),))
        side = record.write_sidecar(path, rec)
        try:
            _database(db).create_material(
                material_id, formula, space_group, dimensionality=DIM_LABELS[structure.periodicity],
                source_type="builder", source_file=_source_file(path, db), metadata=metadata)
        except sqlite3.IntegrityError:       # BK48: a race at the INSERT
            for p in written:                # first, so the refusal names the material, not these files
                with contextlib.suppress(FileNotFoundError):
                    p.unlink()
            written = []
            refusals = _conflicts(material_id, _existing(db, folder)) or [
                _refusal(TAKEN_ID.format(token=material_id, e=material_id), material_id)]
            return SaveResult(None, None, None, tuple(refusals))
        done = True
        return SaveResult(material_id, path, side, ())
    finally:
        if not done:
            for p in written:
                with contextlib.suppress(FileNotFoundError):
                    p.unlink()
