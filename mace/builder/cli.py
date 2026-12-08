"""``mace build``: the Builder from the command line (BUILDER §13.1, BK93-BK96; PB-A6).

``list``, ``run KIND`` (one flag per parameter, from ``schema.add_arguments``, BK93), ``run --resume``, ``save``,
``rebuild``, ``show``, ``jobs``, ``class`` and ``setup``. Every build goes through the registry's ``run`` (BK7);
every refusal prints its reason and exits 2 (BK8); ``rebuild`` exits ``record.exit_code`` (BK38). ``mace_cli``
hands ``mace build <subcommand> ...`` to ``main`` before its curated-help check, so ``mace build --help`` and
``mace help build`` stay the static ``COMMAND_HELP['build']`` and never import this module (BK1, BK95); a kind's
parser is built only when ``mace build run KIND`` is dispatched.

The functions under "shared" are the MCP tools' too (``mace.builder.mcp``: ``builder_save``, ``builder_rebuild``,
``builder_show``). Tests reach fake kinds only through ``MACE_BUILDER_TEST_HOOKS=1`` together with
``MACE_BUILDER_TEST_KINDS=<module>`` (``mace.gui.builder_routes.registry``'s seam); without both, hidden kinds
are unknown (BK28).

Guarded (BK3): the standard library, ``mace.core`` and guarded ``mace.builder`` modules at module level;
``mace.codes.schema``, the structure reader and ase only inside functions.
"""
from __future__ import annotations

import argparse
import dataclasses
import importlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from mace.core.identity import approx_equal, canonical_json, structure_fingerprint
from mace.core.refusal import Refusal, RefusedError
from mace.core.structure import BuildRecord, Structure

PROG = "mace build"
#: the test seam (both required; names beside the GUI's MACE_GUI_TEST_BUILDER_KINDS)
TEST_HOOKS_ENV = "MACE_BUILDER_TEST_HOOKS"
TEST_KINDS_ENV = "MACE_BUILDER_TEST_KINDS"
DEFAULT_DB = "materials.db"

#: an enumerating kind without --out (the GUI's ``builder_routes`` text in the terminal's words; provisional)
NEEDS_OUT = "{kind} writes a job folder: give --out PATH"
#: PB-A5b's texts (``mace.gui.builder_routes.NO_RECORD`` / ``NO_MATERIAL_RECORD``; the tests pin the equality)
NO_RECORD = "this structure has no build record"
NO_MATERIAL_RECORD = "the material {id} has no build record"
#: PB-A5b's EDITED up to its last clause verbatim, then the terminal's way (none) to store it without its record
EDITED = ("this structure was changed after it was built, so its build record no longer describes it; rebuild it "
          "or build it again; MACE has no terminal command that stores a structure without a build record")
#: the edit rule's third answer (REVIEW-P1-A M3): the record could not be rebuilt here, so whether the file was
#: changed is not known; never EDITED (provisional)
UNCHECKED = "this structure's build record could not be checked (rebuild: {why}); {hint}"
#: UNCHECKED's why where this machine rebuilds a tolerance kind's record only within the kind's tolerance (RF456-R3-1):
#: a structure that differs from the rebuild by more than ``record.EXACT_TOL`` may be an edit below that tolerance
TOL_ONLY = "within_tolerance: here it rebuilds only to its kind's tolerance, {tol:g} Å, so a smaller edit cannot be told"
SAVE_HINT = "give --root DIR (the folder the build ran in) or build it again"
#: a kind that builds from a structure, run without one (BUILDER_UX_AUDIT B9: the flag to give; provisional)
NEEDS_SOURCE = "{kind} builds from a structure: give --input PATH or --material ID"
#: a rebuild whose input is a material, with no materials.db to read it from (provisional)
REBUILD_NEEDS_DB = "the record's input is the material {id}: {how}"
REBUILD_DB_HOW = "give --db PATH (the materials.db that holds it)"
FRAME_NEEDS_INPUT = "--frame needs --input: it picks the frame of the input file"
NEEDS_DB = "db: give the materials.db that holds the material"
NOT_A_FILE = "{path} is not a file"
#: a show/rebuild/class target that is neither a file nor (without a database) a material id
NO_SUBJECT = "{target} is not a file, and there is no {db} to find it in as a material (give --db PATH)"
EXISTS = "{path} exists: give --yes to replace it"
WRONG_SUFFIX = "{what} is written as {ext}: give --out a name ending in {ext}"
RESUME_NO_KIND = "run --resume takes no KIND or settings: the recipe and seed come from the job's job.json"
NO_KIND = "give a KIND (mace build list shows them) or --resume OUT"
OUT_OR_SAVE = "give --out or --save: --save writes <material id>.cif or .extxyz into the current folder"
NAME_NEEDS_SAVE = "--name is the material id of --save: give --save too, or --out FILE for the file's name"
NO_SETUP = "no setup for {tool}"
NO_JOB = "{out} has no job.json: it is not a Builder job folder"
CLASS_NOT_FOUND = "no class {tag} in the project library, the user library or the database"
#: the origin of a value in the run summary (decision 58: every default shown with its origin; provisional)
ORIGIN_WORDS = {"user": "yours", "manual": "default", "parent": "from the parent", "parent-mapped": "from the parent",
                "deviation": "MACE's setting", "none": "not set"}


class Refused(Exception):
    """A refusal of a ``mace build`` step: its reasons go to stderr and the exit status is 2."""

    def __init__(self, reasons: Sequence[Any]):
        self.reasons = [r.reason if isinstance(r, Refusal) else str(r) for r in reasons]
        super().__init__("; ".join(self.reasons))


# ------------------------------------------------------------------------------------------- the registry
def test_hooks() -> bool:
    return bool(os.environ.get(TEST_KINDS_ENV, "").strip()) and os.environ.get(TEST_HOOKS_ENV) == "1"


def registry():
    """``mace.builder.default_registry()``, plus the kinds and setup hooks of the module named by
    MACE_BUILDER_TEST_KINDS when MACE_BUILDER_TEST_HOOKS=1 is set too (as ``builder_routes.registry``)."""
    import mace.builder as B
    if not test_hooks():
        return B.default_registry()
    mod = importlib.import_module(os.environ[TEST_KINDS_ENV].strip())
    d = B.default_registry()
    return B.Registry(d.kinds(include_hidden=True) + tuple(mod.KINDS),
                      {**d.setup_hooks(), **dict(getattr(mod, "SETUP", None) or {})})


def get_kind(reg, name: str):
    """The kind ``name`` (an id or an alias); a hidden kind is unknown without the test seam (BK28), with the
    registry's own UnknownKind text."""
    kind = reg.get(name)
    if kind.hidden and not test_hooks():
        type(reg)(reg.kinds()).get(name)            # raises UnknownKind: the text of a name that is not there
    return kind


# ------------------------------------------------------------------------------------------- shared helpers
def _sha(path: Path) -> Optional[str]:
    import hashlib
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


def read_structure(path: Path, frame: Optional[int] = None, kind: Any = None,
                   cif_setting: Optional[str] = None) -> Structure:
    """A structure file through MACE's one reader (the GUI's, ``mace supercell``'s and the MCP tools'), with its
    sidecar's record as ``origin`` when it has one (BK34a: its license pairs are inherited). The source of a
    biomolecule ``kind`` given as a PDB or mmCIF file, or as an extended XYZ file with names, is
    ``bio.source_for``'s instead (0D, with its chain, residue and atom names; BK110). For any other kind an extended
    XYZ file with both ``labels`` and ``groups`` (a saved or written result with names) keeps them, and its cell.
    ``cif_setting`` (``--cif-setting``, Read as…): the setting a CIF without symmetry operators is in."""
    from . import bio, deps, record
    path = Path(path)
    if not path.is_file():
        raise Refused([NOT_A_FILE.format(path=path)])
    s = None if cif_setting else bio.source_for(kind, path, frame)
    if s is None:
        try:
            with deps.require("ase", "Reading a structure file"):
                from mace.gui import structures as S
                if cif_setting:
                    from mace.utils import read_as
                    if path.suffix.lower() not in (".cif", ".mcif"):
                        raise read_as.ReadAsRefused(read_as.NOT_A_CIF.format(name=path.name))
                    p = S.read_cif(path, setting=str(cif_setting))
                    print(p["source"]["read_as"]["line"], file=sys.stderr)
                else:
                    p = S.read_structure(path, -1 if frame is None else int(frame))
        except RefusedError as exc:
            raise Refused(exc.refusals) from None
        except (OSError, ValueError) as exc:
            raise Refused([f"{path}: {exc}"]) from None
        try:
            named = bio.read_named(path, frame)
        except (OSError, ValueError, LookupError):
            named = None                             # the file was read above: only its names are left out
        pbc = tuple(bool(x) for x in p["pbc"])
        names = ({"labels": named.labels, "groups": named.groups}
                 if named is not None and named.n_sites == len(p["numbers"]) else {})
        s = Structure.from_cell([int(z) for z in p["numbers"]], p["cart"],
                                [row if f else None for row, f in zip(p["cell"], pbc)], pbc=pbc, **names)
    side = record.sidecar_path(path)
    if side.is_file() and side != path:
        try:
            s = dataclasses.replace(s, origin=record.read_sidecar(side))
        except (RefusedError, OSError, ValueError, KeyError, TypeError):
            pass
    return s


def material_structure(reader, material_id: str, kind: Any = None) -> Structure:
    """The structure of a saved material (its ``source_file``, ``record.source_path``'s rule) with its build
    record as ``origin``; read for ``kind`` as ``read_structure`` reads a file for it."""
    from . import classes, record
    row = reader.get_material(material_id)
    if not row:
        raise Refused([classes.NO_MATERIAL.format(id=material_id, db=Path(reader.db_path).name)])
    path = record.source_path(reader, row)
    if path is None or not path.is_file():
        raise Refused([classes.NO_STRUCTURE.format(id=material_id, path=row.get("source_file") or "none")])
    s = read_structure(path, kind=kind)
    try:
        rec = reader.get_build_record(material_id)
    except ValueError:
        rec = None
    return dataclasses.replace(s, origin=rec) if rec is not None else s


def reader_for(db: Optional[Path]):
    """The read-only materials reader of an existing ``db`` (``store._ReadOnlyDb``), else None."""
    from . import store
    if db is None or not Path(db).is_file():
        return None
    return store._ReadOnlyDb(db)


def aligned(structure: Structure, like: Structure) -> Structure:
    """``structure`` moved along its non-periodic axes so that its lowest coordinate there is ``like``'s: a vacuum
    box (any size) only translates a 0D-2D structure along those axes, so this undoes the box of a written file. A
    3D structure is ``framed`` instead (a CIF keeps neither the cell's orientation nor an atom's image)."""
    if all(structure.pbc) and all(like.pbc):
        return framed(structure, like)
    if all(structure.pbc) or not structure.positions or not like.positions:
        return structure
    shift = [0.0, 0.0, 0.0]
    for axis in range(3):
        if not structure.pbc[axis]:
            shift[axis] = min(p[axis] for p in like.positions) - min(p[axis] for p in structure.positions)
    return Structure.from_cell(list(structure.numbers), [[p[i] + shift[i] for i in range(3)] for p in structure.positions],
                               list(structure.lattice), pbc=structure.pbc)


def framed(structure: Structure, like: Structure) -> Structure:
    """A 3D ``structure`` turned rigidly into ``like``'s frame (the proper rotation that takes its cell vectors
    closest to ``like``'s), each atom then moved by whole cell vectors to the image nearest ``like``'s atom of the
    same index. A CIF keeps a cell's lengths, angles and fractional coordinates only: ASE writes the cell turned
    into the standard orientation (a along x) and the atoms wrapped into it, so this undoes both and nothing else
    (another atom count, or a structure that is not 3D, is returned as it is)."""
    import numpy as np
    if not (all(structure.pbc) and all(like.pbc)) or len(structure.numbers) != len(like.numbers) or not like.positions:
        return structure
    a, b = np.asarray(structure.lattice, float), np.asarray(like.lattice, float)
    u, _, vt = np.linalg.svd(a.T @ b)
    turn = u @ np.diag([1.0, 1.0, float(np.sign(np.linalg.det(u @ vt)))]) @ vt
    cell = a @ turn
    pos = np.asarray(structure.positions, float) @ turn
    pos -= np.round((pos - np.asarray(like.positions, float)) @ np.linalg.inv(cell)) @ cell
    return Structure.from_cell(list(structure.numbers), pos.tolist(), cell.tolist(), pbc=structure.pbc)


def same_structure(a: Structure, b: Structure) -> bool:
    """PB-A5b's second edit test (``builder_routes._edited``): equal numbers, positions and lattice within
    ``record.EXACT_TOL``."""
    from .record import EXACT_TOL
    return (list(a.numbers) == list(b.numbers) and approx_equal(a.positions, b.positions, tol=EXACT_TOL)
            and approx_equal(a.lattice, b.lattice, tol=EXACT_TOL))


def record_of(target: str, *, db: Optional[Path] = None, resolve: Callable[[str], Path] = Path
              ) -> Tuple[BuildRecord, Dict[str, Any]]:
    """The record a ``show``/``rebuild``/``class save`` names: a sidecar (``X.build.json``), a record JSON
    (``X.json``), a built file (its sidecar), else a material id in ``db``. ``(record, subject)`` where ``subject``
    holds ``path`` (the file named) or ``material_id`` and ``reader``."""
    from . import record
    text = str(target)
    path = resolve(text)
    if path.is_file():
        if path.name.endswith(".json"):
            try:
                return record._load(path), {"path": path}
            except RefusedError as exc:
                raise Refused(exc.refusals) from None
            except (OSError, ValueError, KeyError, TypeError) as exc:
                raise Refused([f"{text}: not a build record ({exc})"]) from None
        side = record.sidecar_path(path)
        rec = None
        if side.is_file():
            try:
                rec = record.read_sidecar(side)
            except RefusedError as exc:
                raise Refused(exc.refusals) from None
        if rec is None:
            rec = _candidate_record(path)
        if rec is None:
            raise Refused([NO_RECORD])
        return rec, {"path": path}
    reader = reader_for(db)
    if reader is None:
        raise Refused([NO_SUBJECT.format(target=text, db=db if db is not None else DEFAULT_DB)])
    try:
        rec = reader.get_build_record(text)
    except ValueError as exc:
        raise Refused([str(exc)]) from None
    if rec is None:
        raise Refused([NO_MATERIAL_RECORD.format(id=text)])
    return rec, {"material_id": text, "reader": reader}


def _candidate_record(path: Path) -> Optional[BuildRecord]:
    """BK66: a file under ``<out>/candidates/`` takes its record from ``mace.builder.jobs.candidate_record``
    (PB-A7), resolved now; None while it is absent."""
    if path.parent.name != "candidates":
        return None
    fn = getattr(importlib.import_module("mace.builder.jobs"), "candidate_record", None)
    return fn(path) if callable(fn) else None


# ---------------------------------------------------------------- record paths (the --root rule, §1.5)
def _rewrite(obj: Any, subs: Sequence[Tuple[str, str]]) -> Any:
    """``obj`` with each string equal to a key of ``subs`` replaced (exact, never inside other text)."""
    table = dict(subs)
    if isinstance(obj, str):
        return table.get(obj, obj)
    if isinstance(obj, dict):
        return {k: _rewrite(v, subs) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_rewrite(v, subs) for v in obj]
    return obj


def with_paths(rec: BuildRecord, paths: Mapping[str, str]) -> BuildRecord:
    """``rec`` with every recorded path that is a key of ``paths`` written as its value (the record's recipe)."""
    if not paths:
        return rec
    recipe = _rewrite(rec.recipe_dict(), list(paths.items()))
    return dataclasses.replace(rec, recipe=canonical_json(recipe))


def _recorded_paths(rec: BuildRecord, reg) -> List[str]:
    """Every path the record names: its inputs' and its ``file``/``refs`` parameters'."""
    recipe = rec.recipe_dict()
    out = [str(e["path"]) for e in recipe.get("inputs") or () if e.get("path")]
    try:
        specs = {s.key: s for s in reg.specs(reg.get(str(recipe.get("kind", ""))))}
    except KeyError:                                 # UnknownKind: rebuild refuses it itself
        specs = {}
    for key, value in (recipe.get("params") or {}).items():
        t = specs[key].type if key in specs else ""
        items = value if t == "refs" and isinstance(value, list) else [value] if t == "file" else []
        out += [str(i["path"]) for i in items if isinstance(i, dict) and i.get("path")]
    return out


@dataclasses.dataclass(frozen=True)
class RootedRecord(BuildRecord):
    """A record whose relative paths ``rooted`` made absolute, carrying the map {absolute: as recorded} (never
    stored: ``to_dict`` is the record's), so ``rebuild`` compares a report with what the rooted rebuild writes on
    every route that roots (the CLI's --root, MCP, the GUI's save)."""
    rooted_paths: Tuple[Tuple[str, str], ...] = dataclasses.field(default=(), compare=False)


def rooted(rec: BuildRecord, root: Optional[Path], reg) -> Tuple[BuildRecord, Dict[str, str]]:
    """§1.5: a record's relative paths resolved against ``root`` (default: the current folder, as ``record.rebuild``
    reads them), and the map {absolute: as recorded} that writes them back in the answer."""
    if root is None:
        return rec, {}
    paths = {}
    for rel in _recorded_paths(rec, reg):
        if not Path(rel).is_absolute():
            paths[rel] = str((Path(root) / rel).resolve())
    back = {v: k for k, v in paths.items()}
    out = with_paths(rec, paths)
    fields = {f.name: getattr(out, f.name) for f in dataclasses.fields(BuildRecord)}
    return RootedRecord(**fields, rooted_paths=tuple(sorted(back.items()))), back


def _unmap(text: str, paths: Mapping[str, str]) -> str:
    for a, r in sorted(paths.items(), key=lambda kv: -len(kv[0])):
        text = text.replace(a, r)
    return text


# ---------------------------------------------------------------- rebuild and the edit rule (shared)
def rebuild_source(rec: BuildRecord, reader, reg: Any = None) -> Optional[Structure]:
    """The structure of the record's first input (a file, or a material in ``reader``'s database), read for the
    record's kind as the build read it (a bio kind's residue names, BK110), or None when it cannot be read
    (``record.rebuild``'s input check then says why)."""
    recipe = rec.recipe_dict()
    first = (recipe.get("inputs") or [{}])[0]
    try:
        kind = (reg if reg is not None else registry()).get(str(recipe.get("kind", "")))
    except KeyError:
        kind = None
    try:
        if first.get("material_id") and reader is not None:
            return material_structure(reader, first["material_id"], kind)
        if first.get("path") and Path(first["path"]).is_file():
            return read_structure(Path(first["path"]), first.get("frame"), kind, first.get("cif_setting"))
    except Refused:
        return None
    return None


_READ = object()


def material_inputs(rec: BuildRecord, reg) -> List[str]:
    """The material ids the record builds from: its first input's and its ``material``/``refs`` parameters'."""
    recipe = rec.recipe_dict()
    out = [str(e["material_id"]) for e in recipe.get("inputs") or () if e.get("material_id")]
    try:
        specs = {s.key: s for s in reg.specs(reg.get(str(recipe.get("kind", ""))))}
    except KeyError:
        specs = {}
    for key, value in (recipe.get("params") or {}).items():
        t = specs[key].type if key in specs else ""
        items = value if t == "refs" and isinstance(value, list) else [value] if t == "material" else []
        out += [str(i["material_id"]) for i in items if isinstance(i, dict) and i.get("material_id")]
    return out


def _reference(ref: Any) -> Any:
    """A reference given as a path is read as a structure (MACE's one reader); a Structure is itself."""
    return ref if isinstance(ref, Structure) else read_structure(Path(ref))


def _rooted_report(report: Any, paths: Optional[Mapping[str, str]]) -> Any:
    """A report as its kind writes it when the record is rebuilt rooted (``rooted``'s ``paths``, {absolute: as
    recorded}): a string that is a recorded relative path, or a path inside the folder of one, is written as the
    absolute path the rebuild reads (a screen report names its job, run and index from the job path it was given:
    relative in the build, absolute in a rebuild with --root, BK40). Every other value is kept."""
    if not paths:
        return report
    subs: Dict[str, str] = {}
    for absolute, rel in paths.items():
        a, r = Path(absolute), Path(rel)
        while r.parts and not r.is_absolute():
            subs.setdefault(r.as_posix(), str(a))
            a, r = a.parent, r.parent

    def walk(x: Any) -> Any:
        if isinstance(x, str):
            for r in sorted(subs, key=len, reverse=True):
                if x == r or x.startswith(r + "/"):
                    return subs[r] + x[len(r):]
            return x
        if isinstance(x, Mapping):
            return {k: walk(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [walk(v) for v in x]
        return x
    return walk(report)


def rebuild(rec: BuildRecord, *, reg, reader=None, compare: Any = None, ctx: Any = None, reference: Any = None,
            source: Any = _READ, db_how: str = REBUILD_DB_HOW, paths: Optional[Mapping[str, str]] = None):
    """``record.rebuild`` with the record's input read as its source (BK37-BK40); ``source`` given (the GUI's
    document read in its own way) is used instead. ``compare`` (a structure file, a Structure, or a report kind's
    report JSON) is the reference to compare with. Without it, ``reference`` (the saved file, or the open document:
    BUILDER §4.3) is compared with only when the rebuilt structure's fingerprint is not the record's: an ``exact``
    kind is then ``same (float noise)`` within ``record.EXACT_TOL``, a ``tolerance`` kind ``within_tolerance`` by its
    replay tolerance. A 0D-2D reference is compared after ``aligned`` (the box of a written file is a translation,
    not a change). A material input without a database to read it from is refused with ``db_how``. ``paths``: a
    rooted record's map (``rooted``; by default the one a ``RootedRecord`` carries), so a report is compared with
    what the rooted rebuild writes."""
    from . import record
    from .base import NOCTX
    ctx = NOCTX if ctx is None else ctx
    paths = dict(getattr(rec, "rooted_paths", ())) if paths is None else paths
    first_input = (rec.recipe_dict().get("inputs") or [{}])[0]
    if first_input.get("material_id") and reader is None:
        raise Refused([REBUILD_NEEDS_DB.format(id=first_input["material_id"], how=db_how)])
    if source is _READ:
        source = rebuild_source(rec, reader)
    kw = dict(ctx=ctx, source=source, db=reader, registry=reg)
    try:
        kind = reg.get(rec.recipe_dict().get("kind", ""))
    except KeyError:
        return record.rebuild(rec, **kw)            # rebuild refuses the unknown kind itself
    if compare is None:
        first = record.rebuild(rec, **kw)
        if (reference is None or first.verdict != "different" or first.structure is None or not kind.produces
                or kind.replay == "stored"):
            return first
        return _compared(rec, kind, _reference(reference), kw, first)
    if not kind.produces:                            # a report kind: its report JSON (BK40)
        if isinstance(compare, Mapping):
            return record.rebuild(rec, compare_with=_rooted_report(compare, paths), **kw)
        try:
            report = json.loads(Path(compare).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise Refused([f"{compare}: not a report JSON ({exc})"]) from None
        return record.rebuild(rec, compare_with=_rooted_report(report, paths), **kw)
    if kind.replay == "stored":
        return record.rebuild(rec, compare_with=Path(compare), **kw)
    return _compared(rec, kind, _reference(compare), kw, None)


def _compared(rec: BuildRecord, kind, ref: Structure, kw: Mapping[str, Any], first: Any):
    """The rebuild compared with ``ref`` once ``aligned`` with the rebuilt structure (a 0D-2D file's box, a 3D
    CIF's turned cell and wrapped atoms)."""
    from . import record
    if first is None:
        first = record.rebuild(rec, **kw)
    if first.verdict == "refused" or first.structure is None:
        return first
    return record.rebuild(rec, compare_with=aligned(ref, first.structure), **kw)


def _stored_file(structure: Structure, path: Optional[Path], sha: str) -> bool:
    """A stored kind's job candidate is its job index's file (F456-216 D8): the bytes of the file it was read from
    are the index line's (its sha256), or the structure written again by the job's one writer (``jobs._file_bytes``,
    BK36) gives them (a format whose numbers survive the round trip; a CIF's fractional coordinates can move in their
    last digit, so the file itself is the test there)."""
    import hashlib
    try:
        if path is not None and hashlib.sha256(Path(path).read_bytes()).hexdigest() == sha:
            return True
    except OSError:
        pass
    from .jobs import _file_bytes
    try:
        return hashlib.sha256(_file_bytes(structure)[0]).hexdigest() == sha
    except Exception:  # boundary: a structure the writer refuses is not the stored file
        return False


def edit_state(structure: Structure, rec: BuildRecord, *, reg, reader=None,
               path: Optional[Path] = None) -> Tuple[str, str]:
    """§1.4 on the terminal (PB-A5b's rule without the GUI's build memory): ``("unedited", "")`` when (i) the
    structure's fingerprint is the record's, or (ii) the record rebuilds (``same`` or ``within_tolerance``) to a
    structure equal to it within ``record.EXACT_TOL`` once its vacuum box or a CIF's turned cell is undone
    (``aligned``); ``("edited", "")`` when it rebuilds and the structure differs; else ``("unchecked", why)``: the
    rebuild was refused, different or stored, so the record cannot tell (REVIEW-P1-A M3: never called edited).
    The structure is the rebuild's reference, as for ``mace build rebuild <file>`` (BUILDER §4.3): where this
    machine does not rebuild the record's fingerprint bit for bit (F456-198: another OpenBLAS kernel family), the
    verdict is the rebuilt structure against this one by the kind's replay class, so the save says what the rebuild
    says: unedited only within ``record.EXACT_TOL``; a tolerance kind's structure further from the rebuild but within
    the kind's tolerance is unchecked (``TOL_ONLY``: an edit below the tolerance cannot be told here; RF456-R3-1).
    A stored kind's job candidate (its record names the index line's file, ``stored_artifact``) is unedited when
    the file ``structure`` was read from (``path``) is that file, edited when it is not; without the file, unedited
    when ``structure`` writes that file again, else unchecked as before (F456-216 D8)."""
    prov = dict(rec.provenance)
    fp = prov.get("fingerprint")
    if fp and structure_fingerprint(structure) == fp:
        return "unedited", ""
    if prov.get("stored_artifact"):
        if _stored_file(structure, path, prov["stored_artifact"]):
            return "unedited", ""
        if path is not None:
            return "edited", ""
    try:
        rep = rebuild(rec, reg=reg, reader=reader, reference=structure)
    except Refused as exc:
        return "unchecked", f"refused: {exc.reasons[0]}" if exc.reasons else "refused"
    if rep.verdict not in ("same", "within_tolerance") or rep.structure is None:
        first = next((r.reason for r in rep.refusals), "")
        return "unchecked", f"{rep.verdict}: {first}" if first else rep.verdict
    equal = same_structure(aligned(structure, rep.structure), rep.structure)
    if structure_fingerprint(rep.structure) != fp:     # the verdict compared this structure itself
        if rep.verdict == "same" or equal:              # an exact kind's "same" is within EXACT_TOL already
            return "unedited", ""
        try:
            tol = reg.get(rec.recipe_dict().get("kind", "")).replay_tol
        except KeyError:
            tol = None
        return "unchecked", TOL_ONLY.format(tol=tol) if tol else rep.verdict
    if equal:
        return "unedited", ""
    return "edited", ""


def unedited(structure: Structure, rec: BuildRecord, *, reg, reader=None) -> bool:
    """``edit_state(...)`` is ``unedited``."""
    return edit_state(structure, rec, reg=reg, reader=reader)[0] == "unedited"


def save_file(path: Path, *, name: Optional[str], db: Path, folder: Optional[Path], reg,
              root: Optional[Path] = None, hint: str = SAVE_HINT) -> Any:
    """``mace build save`` / MCP ``builder_save`` (BK47-BK49, §1.4): the file's record (its sidecar, or a job
    candidate's), the edit rule (the record's relative inputs read under ``root``, default the current folder),
    then ``store.save`` with no lock (a terminal writer is covered by SQLite's locking and the commit retry).
    ``store.SaveResult``; ``Refused`` before anything is written: EDITED for a changed structure, UNCHECKED (with
    ``hint``, the surface's way to point at the inputs) for a record that cannot be rebuilt here."""
    from . import store
    path = Path(path)
    if not path.is_file():
        raise Refused([NOT_A_FILE.format(path=path)])
    rec, _ = record_of(str(path))
    structure = read_structure(path)
    state, why = edit_state(structure, rooted(rec, root, reg)[0], reg=reg, reader=reader_for(db), path=path)
    if state == "edited":
        raise Refused([EDITED])
    if state == "unchecked":
        raise Refused([UNCHECKED.format(why=why, hint=hint)])
    res = store.save(structure, rec, name=name or None, db=db, folder=folder if folder is not None else path.parent)
    if res.refusals:
        raise Refused(res.refusals)
    return res


# ------------------------------------------------------------------------------------------- the CLI context
class CliCtx:
    """The ``ctx`` of a terminal run (BK64, PB-A7 §1.1-§1.2): never canceled, ``progress`` prints a forced message
    to stderr, ``confirm_large`` is ``--yes`` and ``ask_large`` a y/N question on a terminal (else None);
    ``work_dir``, the current folder, holds a kind's work files while it runs (Packmol's)."""
    canceled = False

    def __init__(self, *, yes: bool = False, ask: bool = False):
        self.confirm_large = bool(yes)
        self.ask_large = self._ask if ask else None
        self.work_dir = Path.cwd()

    def check(self) -> None:
        pass

    def progress(self, fraction: float, message: str = "", force: bool = False) -> None:
        if force and message:
            sys.stderr.write(message.rstrip() + "\n")

    @staticmethod
    def _ask(text: str) -> bool:
        try:
            return input(f"{text.rstrip()} Start it? [y/N] ").strip().lower() in ("y", "yes")
        except EOFError:
            return False


def _terminal() -> bool:
    try:
        return sys.stdin.isatty() and sys.stdout.isatty()
    except (AttributeError, ValueError):
        return False


def _jobs_run():
    from . import classes
    try:
        return classes._jobs_run()
    except RefusedError as exc:
        raise Refused(exc.refusals) from None


# ------------------------------------------------------------------------------------------- output
def _err(sub: str, reasons: Sequence[str]) -> None:
    for r in reasons:
        sys.stderr.write(f"{PROG} {sub}: {r}\n")


def _rows_text(rows: Sequence[Tuple[str, str]]) -> str:
    width = max((len(k) for k, _ in rows), default=0)
    return "\n".join(f"{k:<{width}}  {v}" for k, v in rows)


def finish_line(fin: Mapping[str, Any], db: Any) -> str:
    """The line every route shows for a kind's ``on_finish`` answer (BK58): what was saved into ``db``, or the
    kind's note when it saved nothing (Save survivors: No). The CLI prints it; the GUI and MCP send it as
    ``on_finish["line"]``."""
    saved, refused, already = fin.get("saved") or [], fin.get("refused") or [], fin.get("already") or []
    if fin.get("db") is None:                          # the kind saved nothing (Save survivors: No)
        return str(fin.get("note") or "Nothing saved")
    return (f"Saved {len(saved)} result{'' if len(saved) == 1 else 's'} to {db} as runs"
            + (f"; {len(already)} already saved" if already else "")
            + (f"; {len(refused)} refused: {refused[0]['reason']}" if refused else ""))


def _summary_lines(kind, rec: BuildRecord, specs) -> List[str]:
    """The run summary (decision 58): each visible parameter as the Build tab labels and shows it, with its
    origin; a value the kind chose for an unset one is shown as the build's."""
    from . import record as R
    options = {}
    for key, value in rec.provenance:
        if key == "options":
            try:
                options = json.loads(value)
            except ValueError:
                options = {}
    params = rec.recipe_dict().get("params") or {}
    lines = [_titled(kind)]
    for spec in specs:
        o = options.get(spec.key)
        if not isinstance(o, dict):
            continue
        value, origin = o.get("value"), o.get("origin")
        if value is None and spec.key in params:
            text, words = R._value_text(spec, params[spec.key]), "set by the build"
        elif value is None:
            text, words = "-", ORIGIN_WORDS["none"]
        else:
            text = R._value_text(spec, value)
            words = o.get("note") if origin == "policy" and o.get("note") else ORIGIN_WORDS.get(origin, origin)
        lines.append(f"  {R._param_label(spec)}: {text} ({words})")
    return lines


def _dim(structure: Structure) -> str:
    from . import deps
    return deps.period_label(structure.periodicity)


# ------------------------------------------------------------------------------------------- list
def _list(args) -> int:
    reg = registry()
    man = listed_manifest(reg.manifest(include_hidden=test_hooks()))
    if args.json:
        print(json.dumps(man, indent=1, ensure_ascii=False))
        return 0
    labels = {g["id"]: g["label"] for g in man["groups"]}
    order = [g["id"] for g in man["groups"]]
    kinds = [k for k in man["kinds"] if args.all or k["available"]]
    hidden = len(man["kinds"]) - len(kinds)
    width = max((len(k["id"]) for k in kinds), default=0)
    print("Builder kinds (mace build run KIND --help lists a kind's settings):")
    for g in order:
        group = [k for k in kinds if k["group"] == g]
        if not group:
            continue
        print(f"\n{labels[g]}")
        for k in group:
            line = f"  {k['id']:<{width}}  {k['title']}"
            if k.get("alias"):
                line += f" (also: {k['alias']})"
            if not k["available"]:
                line += " - not available: " + "; ".join(r["reason"] for r in k["refusals"])
            print(line)
    if hidden:                           # counted by what each kind needs: its hardest route (deps.how)
        from . import deps
        needs = {"pip": 0, "program": 0, "setup": 0, "key": 0}
        for k in man["kinds"]:
            if not k["available"]:
                top = max(((r.get("how") or {}).get("route", "") for r in k["refusals"]),
                          key=lambda t: deps.ROUTE_RANK.get(t, -1), default="")
                needs[{"julia": "program", "acknowledge": "key"}.get(top, top if top in needs else "pip")] += 1
        words = [f"{c} {w}" for c, w in zip(needs.values(), ("a Python package", "a program", "a Builder setup",
                                                               "a key or an acknowledgment")) if c]
        words[0] = words[0].replace(" ", " needs " if words[0].startswith("1 ") else " need ", 1)
        print(f"\n{hidden} kind{'s are' if hidden != 1 else ' is'} not available here (use --all): {', '.join(words)}")
    return 0


# ------------------------------------------------------------------------------------------- run
class _Settings:
    """The container ``schema.add_arguments`` fills: the kind's settings in one help group, its advanced ones in a
    second top-level group (argparse does not list a group nested in a group)."""

    def __init__(self, parser: argparse.ArgumentParser, title: str):
        self._parser, self._title = parser, title
        self._group = parser.add_argument_group(f"{title} settings")

    def add_argument(self, *args: Any, **kwargs: Any) -> Any:
        return self._group.add_argument(*args, **kwargs)

    def add_argument_group(self, title: str) -> Any:
        return self._parser.add_argument_group(f"{self._title} {title.lower()}")


#: BK70 (PB-X1b fix X1b-02): the model list a kind's setting takes, and the same list without the academic-only models,
#: which ``build run`` lists (``--help``, the prompt) unless ``--academic`` is given; validation never reads the flag
MODEL_CHOICES = "mace.builder.licenses:model_choices"
LISTED_CHOICES = "mace.builder.cli:listed_model_choices"
ACADEMIC_HELP = "also list the academic-only (non-commercial) models; one you acknowledged runs without this flag"


#: an academic-only model's label ends so (``mace.preopt.registry.tag``)
ACADEMIC_TAG = "(academic license)"


def listed_manifest(man: Dict[str, Any], academic: bool = False) -> Dict[str, Any]:
    """BK70 (X1b-02): the kind manifest as a listing gives it, without the forms' academic-only choices unless
    ``academic`` (an acknowledged one runs without it); the one filter of ``mace build list``, the GUI's Builder
    manifest and MCP's ``builder_list``."""
    if academic:
        return man
    out = dict(man, kinds=[dict(k) for k in man["kinds"]])      # a new manifest: the one given is not changed
    for kind in out["kinds"]:
        if kind.get("form"):
            kind["form"] = dict(kind["form"], fields=[dict(f) for f in kind["form"].get("fields", ())])
            for f in kind["form"]["fields"]:
                if f.get("choices"):
                    f["choices"] = listed_choices(f["choices"])
    return out


def is_academic_label(label: Any) -> bool:
    """A choice label of an academic-only or non-commercial entry (``ACADEMIC_TAG``, or a component's license tag):
    the one test of the listing filter (``listed_manifest``) and the GUI's form route (EFG-7)."""
    from . import licenses
    tags = (ACADEMIC_TAG,) + tuple(c.tag for c in licenses.COMPONENTS.values() if c.tag)
    return any(str(label).endswith(t) for t in tags)


def listed_choices(choices: Sequence[Mapping[str, Any]]) -> List[Mapping[str, Any]]:
    """A form field's choices without the academic-only and non-commercial ones."""
    return [c for c in choices if not is_academic_label(c.get("label", ""))]


def listed_model_choices(values: Mapping[str, Any], ctx: Any = None) -> List[Any]:
    """``licenses.model_choices`` without the academic-only models (what ``build run`` lists without --academic)."""
    from mace.preopt import registry as models
    from . import licenses
    return [c for c in licenses.model_choices(values, ctx) if not models.is_academic(models.get(c.value))]


def _listed(specs, academic: bool) -> tuple:
    """The specs ``build run`` lists from: a model setting's choices without the academic-only models unless
    ``academic`` (the prompt's list only; the run validates with the kind's own specs)."""
    if academic:
        return tuple(specs)
    return tuple(dataclasses.replace(s, choices_fn=LISTED_CHOICES) if s.choices_fn == MODEL_CHOICES else s
                 for s in specs)


#: the help of a default-on setting's --no-X flag says what off does; a help that starts with its verb reads "Do not"
#: and the rest, these say it in their own words
OFF_HELP = {
    "screen.save": "Do not save the screened candidates into materials.db (they stay in the run's index.jsonl)",
    "perceive.orders": "Do not assign bond orders: every bond is single",
    "carve.symmetric": "Do not take each facet for its whole form {hkl}: only the facets given are cut",
}


def off_help(spec) -> str:
    """The help of a default-on setting's --no-X flag: "Do not ..." (U-065)."""
    if spec.key in OFF_HELP:
        return OFF_HELP[spec.key]
    text = spec.help or spec.label or spec.key
    return "Do not " + text[0].lower() + text[1:]


def _run_parser(kind=None, specs=(), academic: bool = False) -> argparse.ArgumentParser:
    from mace.utils import helpfmt                     # imported when a parser is built, not when mace.builder.cli is
    prog = f"{PROG} run" + (f" {kind.id}" if kind is not None else "")
    desc = (f"{_titled(kind)}: MACE's Builder writes the result with its build record."
            if kind is not None else
            "Build one structure through MACE's Builder and write it with its build record (FILE.build.json "
            "beside it). Give the KIND first; mace build run KIND --help lists its settings.")
    p = argparse.ArgumentParser(prog=prog, description=desc, formatter_class=helpfmt.MaceHelpFormatter)
    if kind is None:
        p.add_argument("kind", nargs="?", metavar="KIND", help="a kind id or alias (mace build list)")
    if kind is None or kind.accepts:                 # MCP's path/frame rule: only a kind that takes a structure
        src = p.add_mutually_exclusive_group()
        src.add_argument("--input", metavar="PATH", help="the structure to build from (any file MACE reads)")
        src.add_argument("--material", metavar="ID", help="build from a material saved in --db")
        p.add_argument("--frame", type=int, metavar="N",
                       help="with --input: the frame of a CRYSTAL output or trajectory")
        p.add_argument("--cif-setting", dest="cif_setting", metavar="SETTING",
                       help="with --input: read a CIF without symmetry operators in this setting of its space group "
                            "(standard, a choice code such as cab, origin1, origin2, hexagonal, rhombohedral)")
    p.add_argument("--db", metavar="PATH", help=f"the materials.db of --material and --save (default: {DEFAULT_DB})")
    p.add_argument("--db-path", dest="db", help=argparse.SUPPRESS)   # the spelling of mace database
    p.add_argument("--out", metavar="PATH",
                   help="the file to write (default: <formula>_<kind>.cif for 3D, .extxyz for 0D-2D, here, as the "
                        "GUI names it; a report kind's report as .json), or the job folder of an enumerating kind")
    p.add_argument("--save", action="store_true", help="save the result into --db (as mace build save) instead")
    p.add_argument("--name", metavar="NAME", help="with --save: the material id (default: one made from the kind)")
    p.add_argument("--yes", action="store_true", help="replace an existing --out; start a large enumeration")
    ask = p.add_mutually_exclusive_group()
    ask.add_argument("--interactive", action="store_true", help="ask every setting, even with settings given")
    ask.add_argument("--no-input", action="store_true", help="never ask (a required setting without a flag is refused)")
    p.add_argument("--resume", metavar="OUT", help="resume the enumeration job in OUT (no KIND, no settings)"
                   if kind is None else argparse.SUPPRESS)     # a kind's own help: --resume takes no KIND
    if kind is not None:
        from mace.codes import labels, schema
        # the usage and the option line list a model setting's choices as --help's text does (BK70: no academic-only
        # model without --academic); the run still validates with the kind's own specs
        schema.add_arguments(_Settings(p, kind.title), _listed(specs, academic))
        by_key = {s.key: s for s in specs}
        for action in p._actions:                    # a value flag's metavar is its label's last word (R2)
            spec = by_key.get(action.dest)
            if spec is not None and action.metavar is None and action.nargs != 0:
                action.metavar = labels.metavar(spec)
                unit = (spec.units or "").split()
                if spec.type == "int" and unit and unit[-1].endswith("s"):
                    # a count of units reads as the unit (labels.metavar's count-unit rule): --tube-length CELLS
                    action.metavar = unit[-1].upper()
                    tail = f" ({spec.units})"
                    if action.help and action.help.endswith(tail) and spec.units.lower() in action.help[:-len(tail)].lower():
                        action.help = action.help[:-len(tail)]
            elif spec is not None and spec.type == "bool" and spec.default is True and \
                    any(o.startswith("--no-") for o in action.option_strings):
                action.help = off_help(spec).replace("%", "%%")
        if any(s.choices_fn == MODEL_CHOICES for s in specs):
            p.add_argument("--academic", action="store_true", help=ACADEMIC_HELP)
            for action in p._actions:
                spec = by_key.get(action.dest)
                if spec is not None and spec.choices_fn == MODEL_CHOICES:
                    shown = (_import(MODEL_CHOICES) if academic else listed_model_choices)({}, None)
                    names = [c.value + ("" if c.offered else " (not available)") for c in shown]
                    action.help = f"{action.help or ''}; models: {', '.join(names)}".replace("%", "%%")
    return p


def _import(target: str) -> Callable[..., Any]:
    module, _, name = target.partition(":")
    return getattr(importlib.import_module(module), name)


def _kind_index(argv: Sequence[str], name: str, parser: argparse.ArgumentParser) -> int:
    """The index of the KIND ``name`` in ``argv`` (options first): the first word that is not an option or an
    option's value (``--name supercell --save supercell``: the second)."""
    takes = {s for a in parser._actions if a.option_strings and a.nargs != 0 for s in a.option_strings}
    i = 0
    while i < len(argv):
        a = argv[i]
        if a in takes:
            i += 2
            continue
        if a == name:
            return i
        i += 1
    return list(argv).index(name)


def _source_of(args, reader, kind: Any = None) -> Tuple[Optional[Structure], Optional[Dict[str, Any]]]:
    if getattr(args, "frame", None) is not None and not getattr(args, "input", None):
        raise Refused([FRAME_NEEDS_INPUT])
    if not hasattr(args, "input"):                   # a kind that takes no structure has no source flags
        return None, None
    from . import bio
    if args.input:
        path = Path(args.input)
        s = read_structure(path, args.frame, kind, getattr(args, "cif_setting", None))
        ref: Dict[str, Any] = {"path": args.input, "sha256": _sha(path)}
        if args.frame is not None:
            ref["frame"] = int(args.frame)
        if getattr(args, "cif_setting", None):
            ref["cif_setting"] = str(args.cif_setting)
    elif args.material:
        if reader is None:
            raise Refused([NEEDS_DB])
        s, ref = material_structure(reader, args.material, kind), {"material_id": args.material}
    else:
        return None, None
    problem = bio.input_problem(kind, s)            # a source without names: that cause alone, before the settings
    if problem is not None:
        raise Refused([problem])
    return s, ref


def _surface_values(specs, typed: Mapping[str, Any]) -> Dict[str, Any]:
    """Canonical values as the CLI surface types them (``registry.run(surface="cli")`` coerces them once)."""
    from mace.codes import schema
    by_key = {s.key: s for s in specs}
    return {k: schema._surface(by_key[k], v, "cli") for k, v in typed.items()}


def _tube_suffix(v: Mapping[str, Any]) -> str:
    t, n = v.get("tube.kind") or "armchair", v.get("tube.n", 6)
    return f"tube_{n}-{n if t == 'armchair' else 0 if t == 'zigzag' else v.get('tube.m', 0)}"


#: the GUI's name prefill (lazy/builder_preview.js ``nameOf``, BUILDER_UX_AUDIT B11): a kind's suffix from its values;
#: a kind not listed takes its name after the dot, an empty suffix leaves the formula alone (C9H8O4)
NAME_SUFFIX: Dict[str, Callable[[Mapping[str, Any]], str]] = {
    "nano.tube": _tube_suffix,
    "nano.ribbon": lambda v: f"ribbon_{v.get('ribbon.edge') or 'zigzag'}",
    "nano.wire": lambda v: "wire_" + "".join(str(x) for x in (v.get("wire.direction") or [0, 0, 1])),
    "nano.wulff": lambda v: "wulff",
    "nano.cluster": lambda v: v.get("cluster.shape") or "icosahedron",
    "molecule.from_smiles": lambda v: "",
    "molecule.from_file": lambda v: "",
    "molecule.perceive": lambda v: "bonds",
}


def hill_formula(numbers: Sequence[int]) -> str:
    """The Hill formula of the atoms (C, then H, then the others alphabetically; every element alphabetically
    without C), a count of 1 left out: the formula the GUI's readout and name prefill show."""
    from ase.data import chemical_symbols
    counts: Dict[str, int] = {}
    for z in numbers:
        e = chemical_symbols[int(z)]
        counts[e] = counts.get(e, 0) + 1
    order = (["C", "H"] if "C" in counts else []) + sorted(e for e in counts if "C" not in counts or e not in ("C", "H"))
    return "".join(f"{e}{counts[e] if counts[e] > 1 else ''}" for e in order if e in counts)


def name_of(kind_id: str, formula: str, values: Mapping[str, Any]) -> str:
    """``<formula>_<kind suffix>`` (C24_tube_6-6, Au85_wulff, C9H8O4), the GUI's rule character for character: any
    run of characters other than letters, digits, ``_``, ``.`` and ``-`` is one ``_``, at most 61 characters."""
    import re
    fn = NAME_SUFFIX.get(kind_id)
    s = fn(values or {}) if fn is not None else kind_id.split(".")[-1]
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{formula}_{s}" if s else formula)[:61]


def default_name(kind, structure: Structure, values: Mapping[str, Any]) -> str:
    """The stem of a build's file when none is given: the GUI's name prefill (``name_of``) of the result's formula and
    the build's values (the record's params). A name with ``_`` is never a material id's form, so ``mace build save``
    of the file does not collide with it (BK45's file-stem check)."""
    return name_of(kind.id, hill_formula(structure.numbers), values)


def _titled(kind) -> str:
    """``Nanotube (nano.tube)``; a title with its own parentheses keeps one pair (``Cluster (icosahedron, ...;
    nano.cluster)``)."""
    t = kind.title
    return f"{t[:-1]}; {kind.id})" if t.endswith(")") else f"{t} ({kind.id})"


def _result_periodicity(kind, source: Optional[Structure]) -> Optional[int]:
    """The periodicity of the kind's result, when it is known before the build: the one it produces, or the
    source's when the kind takes it and can give it back (a supercell, a fragment edit); None otherwise."""
    if len(kind.produces) == 1:
        return kind.produces[0]
    if source is not None and source.periodicity in kind.produces and source.periodicity in kind.accepts:
        return source.periodicity
    return None


def _check_target(target: Path, ext: Optional[str], what: str, yes: bool) -> None:
    """REVIEW-P1-A finding 8: the suffix and an existing file (without --yes), refused before anything is built."""
    from . import record
    if ext is not None and target.suffix.lower() != ext:
        raise Refused([WRONG_SUFFIX.format(what=what, ext=ext)])
    for p in (target, record.sidecar_path(target)):
        if p.exists() and not yes:
            raise Refused([EXISTS.format(path=p)])


def _write_built(built, kind, out: Optional[str], yes: bool) -> Tuple[Path, Path]:
    from . import record, store
    s, rec = built.structure, built.info["record"]
    data, ext, _ = store._structure_bytes(s)
    target = Path(out) if out else Path(default_name(kind, s, rec.recipe_dict().get("params") or {}) + ext)
    _check_target(target, ext, f"a {_dim(s)} result", yes)
    side = record.sidecar_path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    record.write_sidecar(target, rec)
    return target, side


def _write_report(built, out: str, yes: bool) -> Tuple[Path, Path]:
    """A report kind's ``--out``: the report as JSON (what ``rebuild --compare`` reads, BK40) and its sidecar."""
    from . import record
    target = Path(out)
    _check_target(target, ".json", "a report", yes)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(built.report or {}, indent=1, ensure_ascii=False, default=str) + "\n",
                      encoding="utf-8")
    return target, record.write_sidecar(target, built.info["record"])


def _run(argv: List[str]) -> int:
    from mace.builder.base import UnknownKind
    if not argv or argv[0].startswith("-"):
        args, rest = _run_parser().parse_known_args(argv)
        if args.resume:
            if args.kind or rest:
                raise Refused([RESUME_NO_KIND])
            run = _jobs_run()
            try:
                res = run(None, out=Path(args.resume), resume=True, ctx=CliCtx(yes=args.yes, ask=_terminal()),
                          surface="cli", registry=registry())
            except RefusedError as exc:
                raise Refused(exc.refusals) from None
            print(json.dumps(dict(res or {}), indent=1, default=str))
            return 0
        if args.kind:                                  # options first, then the KIND: parse again with its flags
            i = _kind_index(argv, args.kind, _run_parser())
            return _run([args.kind] + argv[:i] + argv[i + 1:])
        if rest:
            _run_parser().parse_args(argv)             # argparse's own error for what it does not know (exit 2)
        raise Refused([NO_KIND])
    reg = registry()
    try:
        kind = get_kind(reg, argv[0])
    except UnknownKind as exc:
        raise Refused([f"{exc} mace build list shows all."]) from None
    specs = reg.specs(kind)
    args = _run_parser(kind, specs, academic="--academic" in argv[1:]).parse_args(argv[1:])
    if args.resume:
        raise Refused([RESUME_NO_KIND])
    if args.save and args.out and not kind.enumerates:
        raise Refused([OUT_OR_SAVE])
    if args.name and not args.save:
        raise Refused([NAME_NEEDS_SAVE])
    from mace.codes import schema
    from mace.core.selection import OfferContext, PartialSelection
    try:
        typed = schema.values_from_namespace(args, specs)
    except (ValueError, OSError) as exc:
        raise Refused([str(exc)]) from None
    db = Path(args.db or DEFAULT_DB)
    reader = reader_for(db)
    source, ref = _source_of(args, reader, kind)
    if kind.accepts and source is None:              # BUILDER_UX_AUDIT B9: the flags to give, not the GUI's words
        raise Refused([NEEDS_SOURCE.format(kind=kind.title)])
    if args.interactive or (not args.no_input and not typed and _terminal()):
        selection = PartialSelection(extra={"kind": kind.id})
        typed.update(schema.ask(_listed(specs, getattr(args, "academic", False)), selection, label="Builder",
                                values=typed,
                                ctx=OfferContext(structure=source) if source is not None else None))
    values = _surface_values(specs, typed)
    ctx = CliCtx(yes=args.yes, ask=_terminal() and not args.no_input)
    if kind.enumerates:
        if not args.out:
            raise Refused([NEEDS_OUT.format(kind=kind.title)])
        run = _jobs_run()
        try:
            res = run(kind, out=Path(args.out), source=source, values=values, source_ref=ref, ctx=ctx,
                      db=args.db, surface="cli", registry=reg)
        except RefusedError as exc:
            raise Refused(exc.refusals) from None
        print(json.dumps(dict(res or {}), indent=1, default=str))
        return 0
    if args.out and not args.save:                   # before the build: nothing is built to be thrown away
        if not kind.produces:
            _check_target(Path(args.out), ".json", "a report", args.yes)
        else:
            from . import deps
            # a structure kind keeps its source's names (BK110), and a result with names is written as .extxyz; an
            # arrays kind keeps them only when its result is the source's atoms repeated (a supercell), and a fetch
            # may bring names: their suffix is checked once the result is known
            named = source is not None and bool(source.labels) and bool(source.groups)
            d = (None if kind.group == "fetch" or (named and kind.calling == "arrays")
                 else _result_periodicity(kind, source))
            _check_target(Path(args.out), None if d is None else ".cif" if d == 3 and not named else ".extxyz",
                          f"a {deps.period_label(d)} result" if d is not None else "the result", args.yes)
    try:
        built = reg.run(kind, source=source, values=values, source_ref=ref, ctx=ctx, surface="cli", db=reader)
    except RefusedError as exc:
        raise Refused(exc.refusals) from None
    rec = built.info["record"]
    for line in _summary_lines(kind, rec, specs):
        print(line)
    if built.summary:
        print(f"  {built.summary}")
    if kind.on_finish:                                 # BK58: the GUI route's hook, with no lock
        from . import resolve
        fin = dict(resolve(kind.on_finish)({"report": built.report, "summary": built.summary}, rec, db=str(db),
                                           lock=None) or {})
        print(f"  {finish_line(fin, db)}")
    if built.structure is None:                        # a report kind (BK40): MCP's object, or --out's report file
        if args.out:
            target, side = _write_report(built, args.out, args.yes)
            print(f"Wrote {target} (the report) and its build record {side}")
            return 0
        print(json.dumps({"report": built.report, "summary": built.summary, "record": rec.to_dict()}, indent=1,
                         ensure_ascii=False, default=str))
        return 0
    n = len(built.structure.numbers)
    if args.save:
        from . import store
        res = store.save(built.structure, rec, name=args.name, db=db, folder=Path("."))
        if res.refusals:
            raise Refused(res.refusals)
        print(f"Saved {res.material_id} to {db}: {res.path} ({n} atoms, {_dim(built.structure)}) and {res.sidecar}")
        return 0
    target, side = _write_built(built, kind, args.out, args.yes)
    print(f"Wrote {target} ({n} atoms, {_dim(built.structure)}) and its build record {side}")
    return 0


# ------------------------------------------------------------------------------------------- save, show, rebuild
def _save(args) -> int:
    res = save_file(Path(args.file), name=args.name, db=Path(args.db or DEFAULT_DB),
                    folder=Path(args.folder) if args.folder else None, reg=registry(),
                    root=Path(args.root) if args.root else None)
    print(f"Saved {res.material_id} to {args.db or DEFAULT_DB}: {res.path} and {res.sidecar}")
    return 0


def _show(args) -> int:
    from . import record
    rec, _ = record_of(args.target, db=Path(args.db or DEFAULT_DB))
    rows = record.display_rows(rec)
    if args.json:
        print(json.dumps([[k, v] for k, v in rows], indent=1, ensure_ascii=False))
    else:
        print(_rows_text(rows))
    return 0


def saved_reference(subject: Mapping[str, Any], reader) -> Optional[Path]:
    """BUILDER §4.3's reference when none is given ("the saved file, or --compare"): a material's saved file
    (``record.source_path``), or the built structure file the target names; None for a record JSON."""
    from . import record
    if subject.get("material_id") and reader is not None:
        row = reader.get_material(subject["material_id"])
        p = record.source_path(reader, row) if row else None
        return p if p is not None and p.is_file() else None
    p = subject.get("path")
    return p if p is not None and not p.name.endswith(".json") and p.is_file() else None


def _rebuild(args) -> int:
    from . import record
    reg = registry()
    db = Path(args.db or DEFAULT_DB)
    rec, subject = record_of(args.target, db=db)
    rec, paths = rooted(rec, Path(args.root) if args.root else None, reg)
    reader = subject.get("reader") or reader_for(db)
    rep = rebuild(rec, reg=reg, reader=reader, compare=Path(args.compare) if args.compare else None,
                  reference=None if args.compare else saved_reference(subject, reader))
    print(f"Rebuild: {rep.verdict}")
    for line in list(rep.notes) + [f"drift: {d}" for d in rep.drift]:
        print(f"  {_unmap(line, paths)}")
    _err("rebuild", [_unmap(r.reason, paths) for r in rep.refusals])
    return record.exit_code(rep.verdict)


def _jobs(args) -> int:
    from . import jobs
    try:
        listing = jobs.listing(args.out, offset=args.offset, limit=args.limit)
    except FileNotFoundError:
        raise Refused([NO_JOB.format(out=args.out)]) from None
    except ValueError as exc:
        raise Refused([str(exc)]) from None
    print(json.dumps(listing, indent=1, ensure_ascii=False))
    return 0


# ------------------------------------------------------------------------------------------- class
def _find_class(text: str, root: Path, db: Optional[Path]):
    from . import classes
    p = Path(text)
    if p.is_file():
        try:
            return classes.load_class(p)
        except RefusedError as exc:
            raise Refused(exc.refusals) from None
    listing = classes.list_classes(root, db=db if db is not None and db.is_file() else None)
    for e in listing.entries:
        if e.cls.tag == text:
            return e.cls
    raise Refused([CLASS_NOT_FOUND.format(tag=text)])


def _json_arg(text: Optional[str], flag: str, empty: Any) -> Any:
    if text is None:
        return empty
    try:
        return json.loads(text)
    except ValueError as exc:
        raise Refused([f"{flag}: not JSON ({exc})"]) from None


def _class(args) -> int:
    from . import classes
    root = Path(args.root or ".")
    db = Path(args.db) if args.db else (Path(DEFAULT_DB) if Path(DEFAULT_DB).is_file() else None)
    if args.class_action == "list":
        listing = classes.list_classes(root, db=db if db is not None and db.is_file() else None)
        rows = [(e.cls.tag, e.source, ", ".join(e.location), e.cls.notes) for e in listing.entries]
        if not rows:
            print("No class is saved yet.")
        else:
            w = [max(len(r[i]) for r in rows + [("Class", "Library", "Location", "")]) for i in range(3)]
            print(f"{'Class':<{w[0]}}  {'Library':<{w[1]}}  {'Location':<{w[2]}}  Notes")
            for r in rows:
                print(f"{r[0]:<{w[0]}}  {r[1]:<{w[1]}}  {r[2]:<{w[2]}}  {r[3]}".rstrip())
        _err("class list", [p.reason for p in listing.problems])
        return 0
    if args.class_action == "show":
        print(json.dumps(_find_class(args.target, root, db).to_dict(), indent=1, ensure_ascii=False))
        return 0
    if args.class_action == "apply":
        cls = _find_class(args.target, root, db)
        ctx = CliCtx(yes=args.yes, ask=_terminal())
        try:
            res = classes.apply(cls, project=root, out=Path(args.out), db=db, ctx=ctx, registry=registry())
        except RefusedError as exc:
            raise Refused(exc.refusals) from None
        print(json.dumps(dict(res or {}), indent=1, default=str))
        return 0
    return _class_save(args, root, db)


def _class_save(args, root: Path, db: Optional[Path]) -> int:
    """``class save TARGET``: the class dialog's fields (name, version, base, notes, sites, allowed modifications,
    enumerate, library; PB-A5b §1.7) with the base taken from TARGET (a built file, its record or a material)."""
    from . import classes
    rec, subject = record_of(args.target, db=db)
    base_kind = args.base or ("material" if "material_id" in subject else "file")
    if base_kind == "material":
        if "material_id" not in subject:
            raise Refused(["--base material needs TARGET to be a material id (with --db)"])
        base: Dict[str, Any] = {"material_id": subject["material_id"]}
    elif base_kind == "file":
        path = subject.get("path")
        if path is None or path.name.endswith(".json"):
            raise Refused(["--base file needs TARGET to be a structure file"])
        rel = os.path.relpath(path.resolve(), root.resolve())
        shown = path.resolve().as_posix() if rel.startswith("..") else Path(rel).as_posix()
        base = {"path": shown, "sha256": _sha(path)}
    else:
        base = {"recipe": rec.recipe}
    stem = "".join(c if c.isalnum() or c == "-" else "-" for c in
                   (subject.get("material_id") or str(rec.recipe_dict().get("kind") or "class"))).strip("-")[:48]
    name = args.name or stem or "class"
    if args.version is not None:
        version = args.version
    else:
        listing = classes.list_classes(root, db=db if db is not None and db.is_file() else None)
        version = 1 + max([e.cls.version for e in listing.entries if e.cls.name == name] or [0])
    doc = {"schema": classes.SCHEMA, "name": name, "version": version, "base": base, "notes": args.notes or "",
           "sites": _json_arg(args.sites, "--sites", []),
           "allowed_modifications": _json_arg(args.allowed_modifications, "--allowed-modifications", []),
           "enumerate": _json_arg(args.enumerate, "--enumerate", None)}
    try:
        cls = classes.MaterialClass.from_dict(doc, what="this class")
        lib = classes.user_library() if args.library == "user" else classes.project_library(root)
        path = classes.save_class(cls, lib)
    except RefusedError as exc:
        raise Refused(exc.refusals) from None
    print(f"Saved the class {cls.tag} to {path}")
    return 0


# ------------------------------------------------------------------------------------------- setup
def _setup(args) -> int:
    from . import deps
    hooks = registry().setup_hooks()
    if args.tool not in hooks:
        known = ", ".join(sorted(hooks))
        raise Refused([NO_SETUP.format(tool=args.tool) + (f" (tools with a setup: {known})" if known
                                                           else " (no Builder tool needs a setup in this MACE)")])
    from . import resolve
    hook = resolve(hooks[args.tool])
    rc = hook(yes=bool(args.yes), accept_academic=bool(args.accept_academic_license), tty=_terminal(), ask=input,
              out=lambda text: (sys.stdout.write(str(text)), sys.stdout.flush()))
    deps.reset()                                     # what the setup installed is probed again
    return int(rc or 0)


# ------------------------------------------------------------------------------------------- the parser
def parser() -> argparse.ArgumentParser:
    from mace.utils import helpfmt                     # imported when a parser is built, not when mace.builder.cli is
    p = argparse.ArgumentParser(prog=PROG, description="Build structures with MACE's Builder (mace build --help "
                                                        "lists every subcommand).",
                                formatter_class=helpfmt.MaceHelpFormatter)
    sub = p.add_subparsers(dest="action", metavar="SUBCOMMAND", required=True)
    s = sub.add_parser("list", help="the kinds", description="The Builder's kinds, grouped as in the GUI's Build "
                       "menu; the kinds that are not available here are counted in one line, by what they need.")
    s.add_argument("--all", action="store_true", help="also list the kinds that are not available, with the reason")
    s.add_argument("--json", action="store_true", help="the manifest as JSON (every kind, its form and its state)")
    sub.add_parser("run", help="build one structure (mace build run --help)", add_help=False)
    s = sub.add_parser("save", help="save a built file into materials.db",
                       description="Save a built file with its build record into materials.db (the Build tab's "
                                   "Save to materials.db): <material id>.cif or .extxyz and its sidecar in --folder.")
    s.add_argument("file", metavar="FILE", help="a file mace build run (or the GUI) wrote, with its .build.json")
    s.add_argument("--name", metavar="NAME", help="the material id (default: one made from the kind and its numbers)")
    s.add_argument("--db", metavar="PATH", help=f"the materials.db (default: {DEFAULT_DB})")
    s.add_argument("--db-path", dest="db", help=argparse.SUPPRESS)
    s.add_argument("--folder", metavar="DIR", help="where the saved file goes (default: FILE's folder)")
    s.add_argument("--root", metavar="DIR", help="the folder the record's relative input paths are in (default: "
                   "here; a GUI build: the folder the GUI served)")
    s = sub.add_parser("show", help="print a build record", description="Print a build record as the GUI's Build "
                       "tab shows it.")
    s.add_argument("target", metavar="FILE|MATERIAL", help="a built file, its .build.json, a record .json, or a "
                   "material id in --db")
    s.add_argument("--db", metavar="PATH", help=f"the materials.db of a material id (default: {DEFAULT_DB})")
    s.add_argument("--db-path", dest="db", help=argparse.SUPPRESS)
    s.add_argument("--json", action="store_true", help="the rows as JSON pairs")
    s = sub.add_parser("rebuild", help="rebuild a record and compare",
                       description="Rebuild a build record and compare: exit 0 same, within tolerance or stored; "
                                   "1 different; 2 refused.")
    s.add_argument("target", metavar="RECORD|FILE|MATERIAL", help="a .build.json, a record .json, a built file, or a "
                   "material id in --db")
    s.add_argument("--compare", metavar="FILE", help="compare with this structure (or report JSON); default: the "
                   "record's fingerprint, then the saved file (a material's, or the FILE named) when the fingerprint "
                   "differs")
    s.add_argument("--db", metavar="PATH", help=f"the materials.db of a material id or input (default: {DEFAULT_DB})")
    s.add_argument("--db-path", dest="db", help=argparse.SUPPRESS)
    s.add_argument("--root", metavar="DIR", help="the folder the record's relative input paths are in (default: "
                   "here; a GUI build: the folder the GUI served)")
    s = sub.add_parser("jobs", help="list an enumeration job", description="An enumeration job folder's listing "
                       "(job.json and its index lines) as JSON.")
    s.add_argument("out", metavar="OUT", help="the job folder")
    s.add_argument("--offset", type=int, default=0, metavar="N", help="the first index line (default: 0)")
    s.add_argument("--limit", type=int, default=100, metavar="N", help="index lines to list (default: 100, at most 500)")
    s = sub.add_parser("class", help="material classes", description="Material classes: list, show, save, apply "
                       "(mace build --help shows each one's options).")
    csub = s.add_subparsers(dest="class_action", metavar="ACTION", required=True)
    c = csub.add_parser("list", help="the classes of the project and user libraries and the database")
    c.add_argument("--root", metavar="DIR", help="the project folder (default: here)")
    c.add_argument("--db", metavar="PATH", help=f"the materials.db (default: {DEFAULT_DB} when it exists)")
    c.add_argument("--db-path", dest="db", help=argparse.SUPPRESS)
    c = csub.add_parser("show", help="one class as JSON")
    c.add_argument("target", metavar="NAME@VERSION|FILE")
    c.add_argument("--root", metavar="DIR", help="the project folder (default: here)")
    c.add_argument("--db", metavar="PATH", help=f"the materials.db (default: {DEFAULT_DB} when it exists)")
    c.add_argument("--db-path", dest="db", help=argparse.SUPPRESS)
    c = csub.add_parser("save", help="save a class based on a built file, its record or a material")
    c.add_argument("target", metavar="FILE|MATERIAL", help="a built file, its record, or a material id in --db")
    c.add_argument("--name", metavar="NAME", help="the class name (default: from the material id or the kind)")
    c.add_argument("--version", type=int, metavar="N", help="the version (default: the next free one)")
    c.add_argument("--base", choices=("material", "file", "recipe"),
                   help="what the class is based on (default: the material, else the file)")
    c.add_argument("--notes", metavar="TEXT", help="notes")
    c.add_argument("--sites", metavar="JSON", help="the sites, a JSON list (default: [])")
    c.add_argument("--allowed-modifications", metavar="JSON", help="the allowed modifications, a JSON list "
                   "(default: [])")
    c.add_argument("--enumerate", metavar="JSON", help='the enumeration, a JSON object {"kind", "params", "seed"}')
    c.add_argument("--library", choices=("project", "user"), default="project",
                   help="the project library (.mace/builder/classes, default) or your user library")
    c.add_argument("--root", metavar="DIR", help="the project folder (default: here)")
    c.add_argument("--db", metavar="PATH", help=f"the materials.db (default: {DEFAULT_DB} when it exists)")
    c.add_argument("--db-path", dest="db", help=argparse.SUPPRESS)
    c = csub.add_parser("apply", help="enumerate a class into a job folder")
    c.add_argument("target", metavar="NAME@VERSION|FILE")
    c.add_argument("--out", metavar="DIR", required=True, help="the job folder")
    c.add_argument("--root", metavar="DIR", help="the project folder (default: here)")
    c.add_argument("--db", metavar="PATH", help=f"the materials.db (default: {DEFAULT_DB} when it exists)")
    c.add_argument("--db-path", dest="db", help=argparse.SUPPRESS)
    c.add_argument("--yes", action="store_true", help="start a large enumeration")
    s = sub.add_parser("setup", help="set up a tool a kind needs", description="Set up a tool a Builder kind needs "
                       "(a download or an environment), showing its license first.")
    s.add_argument("tool", metavar="TOOL")
    s.add_argument("--yes", action="store_true", help="answer yes (the license of a default tool; with "
                   "--accept-academic-license off a terminal)")
    s.add_argument("--accept-academic-license", action="store_true",
                   help="acknowledge an academic, non-commercial license (on a terminal you also type ACADEMIC)")
    for q in (*sub.choices.values(), *csub.choices.values()):
        q.formatter_class = helpfmt.MaceHelpFormatter    # a subcommand's page in the parser's form
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    sub = argv[0] if argv else ""
    if not argv:
        # `mace build --no-banner`: mace_cli hands the words after `build` here without the flag; the answer is the
        # bare command's static help, exit 2 (mace_cli's own `mace build`), never argparse's "SUBCOMMAND required"
        show = getattr(sys.modules.get("__main__"), "show_command_help", None)
        if callable(show):
            show("build")
            return 2
    try:
        if sub == "run":
            return _run(argv[1:])
        args = parser().parse_args(argv)
        fn = {"list": _list, "save": _save, "show": _show, "rebuild": _rebuild, "jobs": _jobs, "class": _class,
              "setup": _setup}[args.action]
        return fn(args)
    except Refused as exc:
        _err(sub or "", exc.reasons)
        return 2
    except RefusedError as exc:                       # a job run's, a class apply's or a setup hook's own refusal
        _err(sub or "", [r.reason for r in exc.refusals])
        return 2


if __name__ == "__main__":
    sys.exit(main())
