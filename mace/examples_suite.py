"""The bundled example suite: five material archetypes across the CRYSTAL calculation types.

The suite lives in ``examples/suite/`` (built by ``examples/gui/build_examples.py
--suite``). Large text files (outputs, wavefunction-derived grids, spectra) are
stored xz-compressed next to a ``MANIFEST.json`` that records every file's
SHA-256, so the repository stays small. This module restores ("hydrates") them
on first use: ``mace examples hydrate``, ``mace examples copy DEST``, and the
GUI does it by itself the first time its Explorer lists a suite folder.

Manifest schema 2 adds, to schema 1's keys (which keep their names, places and values), the code of the
archetype cells (``code``), ``sections`` (other codes' example cells and the Builder recipes, each in its own
folder next to the archetype folders) and a ``codes`` map per entry. A code cell's files lie under
``<section folder>/<archetype folder>/<entry>/<kind>/`` (a variant in ``<kind>-<variant slug>/``), a recipe's under
``<section folder>/<family>/<recipe>/``; ``files`` stays one list, so hydration and copying need no change.
A magnetic-order study (MAG-SPEC §8.3) is one structure written in several starting orderings and each ordering
run, under ``<entry folder>/MAGNETIC/`` (the entry folder of the code's cells): the structure, the study file
``<material>/magnetic_orderings.json`` and one folder per ordering, ``<material>/<ordering id>/``, as ``mace convert
--magnetic-order`` writes them. An entry's ``magnetic`` is its study of the archetype cells' code, a section code's
block ``codes[<code>].magnetic`` that code's.
This module names no code or section: the section table is written by ``examples/gui/build_suite.py``.

Standard library only; nothing here imports an optional package.
"""
from __future__ import annotations

import copy
import hashlib
import json
import lzma
import os
import re
import shutil
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional

from mace.core.calc_types import kinds as _kinds
from mace.utils import helpfmt

KIND = "mace-example-suite"
MANIFEST = "MANIFEST.json"
_ELECTRONIC = _kinds(domains={"electronic"})
CALC_TYPES = (tuple(k.name for k in _ELECTRONIC if k.stage in ("scf", "properties"))
              + ("PHONON_BAND", "PHONON_DOS") + tuple(k.name for k in _ELECTRONIC if k.stage == "module"))
STATUS_WORDS = {"real": "output", "failed": "failed run", "pending": "deck only", "n/a": "n/a"}

SCHEMAS = (1, 2)                       # the manifest schemas this MACE reads
SECTION_KINDS = ("code", "recipes")    # a section holds one code's example cells, or Builder recipes
CODE_SECTION, RECIPE_SECTION = SECTION_KINDS
ORIGINS = ("mace", "hand-written")     # a cell's input was written by MACE, or by hand (B13)
REAL, FAILED, PENDING, NA = STATUS_WORDS
_SCHEMA1_CODE = "crystal"              # a schema-1 manifest holds only the archetype cells, all of this code
# the example-suite law: every calc type on at least one 3D, 2D, 1D and 0D material, n/a only with a citation
DIMENSIONALITIES = (3, 2, 1, 0)
ARCHETYPE_OUTPUTS = (".out", ".dat", ".DAT")
ARCHETYPE_CITATION = re.compile(r"CRYSTAL23 manual.*p\.\d+")
SECTION_CITATION = re.compile(r"manual.*(p\.\s*\d+|§\s*\d|section\s+\d)|decision\s+\d+", re.I)
_LAW = "the example-suite law: every calculation type on at least one 3D, 2D, 1D and 0D material"
#: an entry's folder of magnetic-order studies, and the study file in it (``mace.magnetic.study.STUDY_FILE``)
MAGNETIC = "MAGNETIC"
STUDY_FILE = "magnetic_orderings.json"

_DONE: set = set()          # suite folders already hydrated (or found writable-less) this process


def default_suite_dir() -> Path:
    """examples/suite of this MACE checkout."""
    return Path(__file__).resolve().parents[1] / "examples" / "suite"


def load_manifest(root: Optional[Path] = None) -> Dict[str, Any]:
    root = Path(root) if root else default_suite_dir()
    data = json.loads((root / MANIFEST).read_text(encoding="utf-8"))
    if data.get("kind") != KIND:
        raise ValueError(f"{root / MANIFEST} is not a MACE example-suite manifest")
    return data


def find_suite(path: Path) -> Optional[Path]:
    """The suite folder that is ``path``, holds it (up to 5 levels up) or sits directly inside it."""
    p = Path(path)
    for c in [p, p / "suite", *list(p.parents)[:5]]:
        try:
            m = c / MANIFEST
            if m.is_file() and json.loads(m.read_text(encoding="utf-8")).get("kind") == KIND:
                return c
        except (OSError, ValueError):
            continue
    return None


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def files(manifest: Dict[str, Any]) -> List[Dict[str, Any]]:
    return list(manifest.get("files", []))


def hydrate(root: Optional[Path] = None, *, force: bool = False,
            only: Optional[Iterable[str]] = None) -> Dict[str, List[str]]:
    """Decompress every stored ``.xz`` of the suite next to itself.

    Returns {"written": [...], "present": [...], "errors": [...]} (paths relative
    to the suite). A present file with the right SHA-256 is left alone; one with
    the wrong hash is rewritten. ``only`` limits it to paths starting with one of
    the given prefixes.
    """
    root = Path(root) if root else default_suite_dir()
    man = load_manifest(root)
    prefixes = tuple(only or ())
    out: Dict[str, List[str]] = {"written": [], "present": [], "errors": []}
    for f in files(man):
        rel, stored = f["path"], f.get("stored")
        if not stored or stored == rel:
            continue
        if prefixes and not rel.startswith(prefixes):
            continue
        dst, src = root / rel, root / stored
        try:
            if dst.is_file() and not force and _sha256(dst) == f["sha256"]:
                out["present"].append(rel)
                continue
            if not src.is_file():
                out["errors"].append(f"{rel}: {stored} is missing")
                continue
            tmp = dst.with_name(dst.name + ".part")
            with lzma.open(src, "rb") as zin, open(tmp, "wb") as fh:
                shutil.copyfileobj(zin, fh)
            if _sha256(tmp) != f["sha256"]:
                tmp.unlink(missing_ok=True)
                out["errors"].append(f"{rel}: checksum differs from the manifest")
                continue
            os.replace(tmp, dst)
            out["written"].append(rel)
        except (OSError, EOFError, lzma.LZMAError) as exc:
            dst.with_name(dst.name + ".part").unlink(missing_ok=True)
            out["errors"].append(f"{rel}: {exc}")
    return out


def hydrate_for_root(served_root: Path, build: Optional[Callable[[Path], Any]] = None
                     ) -> Optional[Dict[str, List[str]]]:
    """GUI hook: hydrate the suite the first time a folder in or around one is listed.

    A read-only install (no write permission) is left as is; ``mace examples copy``
    makes a writable copy. ``build(suite)``: run after unpacking (the GUI's pool task that
    builds the example database, ``build_db``); the folder listing passes none, so listing
    a folder never starts a build. Never raises.
    """
    try:
        suite = find_suite(Path(served_root))
        if suite is None:
            return None
        key = str(suite.resolve())
        if key in _DONE and build is None:
            return None
        _DONE.add(key)
        res = hydrate(suite)
        if build is not None and not res["errors"]:
            build(suite)
        return res
    except Exception:
        return None


# ---------------------------------------------------------------- the example database (built on first use)
DB_NAME = "materials.db"
#: the one row that says what the example database was built from: the suite's MANIFEST.json checksum and the
#: MACE version that built it (a different one rebuilds it)
BUILD_TABLE = "example_suite_build"
DB_STATES = ("current", "missing", "stale")


def manifest_sha256(root: Path) -> str:
    return _sha256(Path(root) / MANIFEST)


def _mace_version() -> str:
    from mace import __version__
    return __version__


def _writable(folder: Path) -> bool:
    return os.access(folder, os.W_OK | os.X_OK)


def user_data_dir() -> Path:
    """MACE's examples folder in the user's data folder (``$XDG_DATA_HOME``, else ``~/.local/share``): the example
    database of a read-only install."""
    base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(base) / "mace" / "examples"


def db_location(root: Optional[Path] = None) -> Path:
    """Where the example database of the suite ``root`` is: ``<suite>/materials.db``, or in the user's data folder
    for a read-only install (``user_data_dir``)."""
    root = Path(root) if root else default_suite_dir()
    return root / DB_NAME if _writable(root) else user_data_dir() / DB_NAME


def db_state(root: Optional[Path] = None, db: Optional[Path] = None) -> Dict[str, Any]:
    """``{"db", "state", "reason"}``: "current" when the database's build row names this suite's MANIFEST checksum
    and the installed MACE version, else "stale" (with the reason) or "missing"."""
    import sqlite3
    root = Path(root) if root else default_suite_dir()
    db = Path(db) if db else db_location(root)
    if not db.is_file():
        return {"db": db, "state": "missing", "reason": "not built yet"}
    try:
        conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        try:
            row = conn.execute(f"SELECT manifest_sha256, mace_version FROM {BUILD_TABLE}").fetchone()
        finally:
            conn.close()
    except sqlite3.Error:
        row = None
    if row is None:
        return {"db": db, "state": "stale", "reason": "it records no build (an unfinished or older build)"}
    if row[0] != manifest_sha256(root):
        return {"db": db, "state": "stale", "reason": "the example suite changed"}
    if row[1] != _mace_version():
        return {"db": db, "state": "stale", "reason": f"built by MACE {row[1]}, this is {_mace_version()}"}
    return {"db": db, "state": "current", "reason": ""}


def build_argv(root: Path, db: Path) -> List[str]:
    """``mace`` arguments of the example database's build: the GUI's Update from Folder command, the paths relative
    to the database's folder when the database is in the suite (a copy keeps every file)."""
    args = ["analyze", "--extract-properties", str(root), "--db-path", str(db), "--register", "--skip-unchanged"]
    if Path(db).parent.resolve() == Path(root).resolve():
        args.append("--relative-paths")
    return args


def _run_cli(argv: List[str], cwd: Path, on_line: Optional[Callable[[str], None]]) -> int:
    import subprocess
    import sys
    cli = Path(__file__).resolve().parents[1] / "mace_cli"
    cmd = [sys.executable, str(cli), "--no-banner", *argv]
    with subprocess.Popen(cmd, cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                          errors="replace") as p:
        for line in p.stdout:
            if on_line is not None:
                on_line(line)
    return p.returncode


def build_db(root: Optional[Path] = None, *, rebuild: bool = False, progress: bool = False,
             on_line: Optional[Callable[[str], None]] = None,
             run: Optional[Callable[[List[str], Path, Optional[Callable[[str], None]]], int]] = None
             ) -> Dict[str, Any]:
    """Build the example database with MACE's own folder build (``build_argv``) when it is missing or stale (or
    ``rebuild``): the old database is removed first, then its build row is written. ``progress``: the build prints
    one JSON line per file (``--progress-json``) to ``on_line``; ``run(argv, cwd, on_line) -> returncode`` runs
    the ``mace`` command (default: ``mace_cli`` of this install as a subprocess). Returns ``{"db", "built",
    "state", "reason"}``; RuntimeError when the build fails."""
    import sqlite3
    from datetime import datetime
    root = Path(root) if root else default_suite_dir()
    db = db_location(root)
    st = db_state(root, db)
    if st["state"] == "current" and not rebuild:
        return {"db": db, "built": False, "state": "current", "reason": ""}
    db.parent.mkdir(parents=True, exist_ok=True)
    for p in (db, Path(str(db) + "-wal"), Path(str(db) + "-shm"), Path(str(db) + "-journal"),
              db.parent / "structures.db"):
        if p.is_file():
            p.unlink()
    argv = build_argv(root, db) + (["--progress-json"] if progress else [])
    rc = (run or _run_cli)(argv, db.parent, on_line)
    if rc != 0 or not db.is_file():
        raise RuntimeError(f"the example database was not built (mace {' '.join(argv[:2])} exited {rc})")
    conn = sqlite3.connect(str(db))
    try:
        with conn:
            conn.execute(f"CREATE TABLE IF NOT EXISTS {BUILD_TABLE} (manifest_sha256 TEXT, mace_version TEXT, "
                         f"built_at TEXT)")
            conn.execute(f"DELETE FROM {BUILD_TABLE}")
            conn.execute(f"INSERT INTO {BUILD_TABLE} VALUES (?, ?, ?)",
                         (manifest_sha256(root), _mace_version(), datetime.now().isoformat(timespec="seconds")))
    finally:
        conn.close()
    return {"db": db, "built": True, "state": st["state"], "reason": "rebuild asked" if rebuild else st["reason"]}


def copy_suite(dest: Path, *, hydrated: bool = True) -> Path:
    """Copy the suite to DEST (which must not exist or be empty).

    hydrated=True unpacks the compressed files in DEST and leaves the .xz copies out;
    the suite in the install itself is not touched.
    """
    src = default_suite_dir()
    dest = Path(dest)
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError(f"{dest} exists and is not empty")
    man = load_manifest(src)
    dest.mkdir(parents=True, exist_ok=True)
    names = {MANIFEST, "README.md"}
    for f in files(man):
        names.add(f.get("stored") or f["path"])
    for rel in sorted(names):
        if (src / rel).is_file():
            (dest / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src / rel, dest / rel)
    if hydrated:
        res = hydrate(dest)
        if res["errors"]:
            raise OSError("; ".join(res["errors"]))
        for f in files(man):
            if f.get("stored") and f["stored"] != f["path"]:
                (dest / f["stored"]).unlink(missing_ok=True)
    return dest


def _after(d: Dict[str, Any], after: str, key: str, value: Any) -> Dict[str, Any]:
    """A copy of ``d`` with ``key`` placed right after ``after`` (at the end if ``after`` is missing)."""
    out: Dict[str, Any] = {}
    for k, v in d.items():
        out[k] = v
        if k == after:
            out[key] = value
    out.setdefault(key, value)
    return out


def view(manifest: Dict[str, Any]) -> Dict[str, Any]:
    """A normalized copy of a schema-1 or schema-2 manifest, in schema 2's shape.

    Schema 1 gets the archetype cells' ``code``, empty ``sections`` and an empty ``codes`` per entry, each where
    schema 2 puts it; schema 2 is copied as is. Any other schema, or a schema-2 manifest without ``code``,
    ``sections`` or an entry's ``codes``, raises ``ValueError``.
    """
    schema = manifest.get("schema")
    if schema not in SCHEMAS or isinstance(schema, bool):
        if isinstance(schema, int) and not isinstance(schema, bool) and schema > max(SCHEMAS):
            raise ValueError(f"this example suite was written by a newer MACE (schema {schema}); "
                             "this MACE reads schemas 1 and 2")
        raise ValueError(f"this example suite has an unknown manifest schema ({schema!r}); "
                         "this MACE reads schemas 1 and 2")
    if schema == SCHEMAS[1]:
        lacks = [k for k in ("code", "sections") if k not in manifest]
        if not lacks and any(isinstance(ent, dict) and "codes" not in ent for arch in manifest.get("archetypes", [])
                             if isinstance(arch, dict) for ent in arch.get("entries", [])):
            lacks = ["codes"]
        if lacks:
            raise ValueError(f"this example suite's manifest (schema 2) lacks {lacks[0]!r}")
    out = copy.deepcopy(manifest)
    if schema == SCHEMAS[0]:
        out = _after(out, "title", "code", _SCHEMA1_CODE)
        out = _after(out, "archetypes", "sections", {})
        for arch in out["archetypes"]:
            arch["entries"] = [_after(ent, "cells", "codes", {}) for ent in arch["entries"]]
    return out


def variant_slug(variant: str) -> str:
    """The folder of a variant: "cell and atoms" -> "cell-and-atoms"."""
    return variant.lower().replace(" ", "-")


def _code_section(v: Dict[str, Any], code: str) -> Dict[str, Any]:
    sec = v["sections"].get(code)
    if not isinstance(sec, dict) or sec.get("kind") != CODE_SECTION:
        raise ValueError(f"the example suite has no section of {code!r} example cells")
    return sec


def _cell_rows(arch, ent, cells, base) -> List[Dict[str, Any]]:
    rows = []
    for kind, cell in cells.items():
        if isinstance(cell, dict) and isinstance(cell.get("variants"), dict) and "status" not in cell:
            for var, vc in cell["variants"].items():
                rows.append({"archetype": arch["id"], "entry": ent["id"], "dimensionality": ent.get("dimensionality"),
                             "kind": kind, "variant": var, "folder": f"{base}/{kind}-{variant_slug(var)}", "cell": vc})
        else:
            rows.append({"archetype": arch["id"], "entry": ent["id"], "dimensionality": ent.get("dimensionality"),
                         "kind": kind, "variant": None, "folder": f"{base}/{kind}", "cell": cell})
    return rows


def code_cells(manifest: Dict[str, Any], code: str) -> List[Dict[str, Any]]:
    """Every example cell of ``code``: {archetype, entry, dimensionality, kind, variant, folder, cell}.

    The archetype cells for the manifest's own code, a section's ``entries[*].codes[code].cells`` for another.
    """
    v = view(manifest)
    rows: List[Dict[str, Any]] = []
    if code == v["code"]:
        for arch in v["archetypes"]:
            for ent in arch["entries"]:
                rows += _cell_rows(arch, ent, ent["cells"], f"{arch['folder']}/{ent['id']}")
        return rows
    sec = _code_section(v, code)
    for arch in v["archetypes"]:
        for ent in arch["entries"]:
            block = ent.get("codes", {}).get(code)
            if block:
                rows += _cell_rows(arch, ent, block.get("cells", {}), f"{sec['folder']}/{arch['folder']}/{ent['id']}")
    return rows


def _magnetic_blocks(v: Dict[str, Any], arch: Dict[str, Any], ent: Dict[str, Any]) -> List[tuple]:
    """(code, study block, ``<entry folder>/MAGNETIC``) of an entry: its own ``magnetic`` for the archetype cells'
    code, ``codes[<code>].magnetic`` for a code section (another name's block is left to the codes check)."""
    out = []
    if "magnetic" in ent:
        out.append((v["code"], ent["magnetic"], f"{arch.get('folder')}/{ent.get('id')}/{MAGNETIC}"))
    for name, block in (ent.get("codes") or {}).items():
        sec = v["sections"].get(name)
        if isinstance(block, dict) and "magnetic" in block and isinstance(sec, dict) \
                and sec.get("kind") == CODE_SECTION:
            out.append((name, block["magnetic"], f"{sec.get('folder')}/{arch.get('folder')}/{ent.get('id')}/{MAGNETIC}"))
    return out


def magnetic_material(block: Dict[str, Any]) -> str:
    """The material of a study: the stem of its structure file (``inputs[0]``), the name its files start with."""
    name = str((block.get("inputs") or [""])[0]).rsplit("/", 1)[-1]
    return name.rsplit(".", 1)[0] if "." in name else name


def magnetic_studies(manifest: Dict[str, Any], code: Optional[str] = None) -> List[Dict[str, Any]]:
    """Every magnetic-order study (of ``code``): {archetype, entry, dimensionality, code, folder, material, block};
    ``folder`` is the study's ``<entry folder>/MAGNETIC``."""
    v = view(manifest)
    rows = []
    for arch in v["archetypes"]:
        for ent in arch["entries"]:
            for name, block, folder in _magnetic_blocks(v, arch, ent):
                if (code is None or name == code) and isinstance(block, dict):
                    rows.append({"archetype": arch["id"], "entry": ent["id"], "dimensionality": ent.get("dimensionality"),
                                 "code": name, "folder": folder, "material": magnetic_material(block), "block": block})
    return rows


def magnetic_runs(manifest: Dict[str, Any], code: Optional[str] = None) -> List[Dict[str, Any]]:
    """Every ordering of the magnetic-order studies (of ``code``): {archetype, entry, code, ordering, folder, cell};
    ``folder`` is ``<entry folder>/MAGNETIC/<material>/<ordering id>``."""
    rows = []
    for s in magnetic_studies(manifest, code):
        for oid, cell in (s["block"].get("orderings") or {}).items():
            rows.append({"archetype": s["archetype"], "entry": s["entry"], "code": s["code"], "ordering": oid,
                         "folder": f"{s['folder']}/{s['material']}/{oid}", "cell": cell})
    return rows


def recipes(manifest: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Every recipe of the recipe sections: {section, family, recipe, folder, record}."""
    rows = []
    for name, sec in view(manifest)["sections"].items():
        if isinstance(sec, dict) and sec.get("kind") == RECIPE_SECTION:
            for fam in sec.get("families", []):
                for rec in fam.get("recipes", []):
                    rows.append({"section": name, "family": fam["id"], "recipe": rec["id"],
                                 "folder": f"{sec['folder']}/{fam['id']}/{rec['id']}", "record": rec})
    return rows


def columns(manifest: Dict[str, Any], code: Optional[str] = None) -> List[tuple]:
    """The (kind, variant) columns of a code's table: CALC_TYPES for the archetype cells, else the section's
    calc_types, each followed by its variants."""
    v = view(manifest)
    if code is None or code == v["code"]:
        return [(ct, None) for ct in CALC_TYPES]
    sec = _code_section(v, code)
    out = []
    for kind in sec["calc_types"]:
        out.append((kind, None))
        out += [(kind, var) for var in sec.get("variants", {}).get(kind, [])]
    return out


def _status(cells: Dict[str, Any], kind: str, variant: Optional[str]) -> str:
    c = cells.get(kind, {})
    if variant is not None:
        c = c.get("variants", {}).get(variant, {})
    return c.get("status", "-")


def matrix(manifest: Dict[str, Any], code: Optional[str] = None) -> List[List[str]]:
    """Rows [archetype, entry, status per calc type...] for ``mace examples list``.

    ``code``: the manifest's own code (default; every entry, one column per CALC_TYPES) or a section's code
    (the entries holding its cells, one column per ``columns``).
    """
    v = view(manifest)
    rows = []
    if code is None or code == v["code"]:
        for arch in v["archetypes"]:
            for ent in arch["entries"]:
                rows.append([arch["id"], ent["id"]] + [ent["cells"].get(ct, {}).get("status", "-") for ct in CALC_TYPES])
        return rows
    cols = columns(v, code)
    for arch in v["archetypes"]:
        for ent in arch["entries"]:
            block = ent.get("codes", {}).get(code)
            if block:
                rows.append([arch["id"], ent["id"]] + [_status(block.get("cells", {}), k, var) for k, var in cols])
    return rows


def pending(manifest: Dict[str, Any], code: Optional[str] = None) -> List[Dict[str, Any]]:
    """The deck-only cells of a code (default: the manifest's own); a variant's row names its ``variant``."""
    v = view(manifest)
    out = []
    if code is None or code == v["code"]:
        for arch in v["archetypes"]:
            for ent in arch["entries"]:
                for ct in CALC_TYPES:
                    c = ent["cells"].get(ct, {})
                    if c.get("status") == PENDING:
                        out.append({"archetype": arch["id"], "entry": ent["id"], "calc": ct, **c})
        return out
    for r in code_cells(v, code):
        if r["cell"].get("status") == PENDING:
            row = {"archetype": r["archetype"], "entry": r["entry"], "calc": r["kind"], **r["cell"]}
            if r["variant"] is not None:
                row["variant"] = r["variant"]
            out.append(row)
    return out


# ------------------------------------------------------------------------------------------------ checks

def _one_segment(folder: Any) -> bool:
    return isinstance(folder, str) and bool(folder) and "/" not in folder and "\\" not in folder \
        and folder not in (".", "..")


def _check_cell(where: str, cell: Any, folder: str, known: set, outputs, citation) -> List[str]:
    """The rules of one cell (status words, files under the cell's folder, an output, n/a with a citation)."""
    if not isinstance(cell, dict):
        return [f"{where}: a cell is a JSON object"]
    out = []
    status = cell.get("status")
    if status not in STATUS_WORDS:
        return [f"{where}: status {status!r} is not one of {', '.join(STATUS_WORDS)}"]
    if status in (REAL, FAILED):
        names = cell.get("files") or []
        if not names:
            out.append(f"{where}: a {status} cell names no files")
        for f in names:
            if f not in known:
                out.append(f"{where}: {f} is not a file record of the manifest")
            elif not f.startswith(folder + "/"):
                out.append(f"{where}: {f} is outside the cell's folder {folder}/")
        if names and not any(f.endswith(tuple(outputs)) for f in names):
            out.append(f"{where}: no output file ({', '.join(outputs)})")
    if status == FAILED and not cell.get("note"):
        out.append(f"{where}: a failed cell needs a note (the line the run stopped with)")
    if status == NA:
        reason = cell.get("reason")
        if not reason:
            out.append(f"{where}: an n/a cell needs a reason")
        elif not citation.search(reason):
            out.append(f"{where}: n/a without a citation ({_LAW}; n/a only with a manual page, "
                       f"a manual section or a decision): {reason}")
    if status == PENDING:
        decks = cell.get("decks") or []
        out += [f"{where}: deck {d} is not a file record of the manifest" for d in decks if d not in known]
        if not decks and not cell.get("requires"):
            out.append(f"{where}: a pending cell ships its decks or says what to run first (requires)")
    if "record" in cell and not isinstance(cell["record"], dict):
        out.append(f"{where}: record is a JSON object (the pseudopotential family, version and checksums)")
    if "origin" in cell and cell["origin"] not in ORIGINS:
        out.append(f"{where}: origin {cell['origin']!r} is not one of {', '.join(ORIGINS)}")
    return out


def _coverage(label: str, kinds, entries) -> List[str]:
    """The example-suite law on one code's cells: for each dimensionality, an entry holding every kind."""
    out = []
    for dim in DIMENSIONALITIES:
        if not any(e.get("dimensionality") == dim and set(kinds) <= set(cells) for e, cells in entries):
            out.append(f"{label}: no {dim}D entry has every calculation type of {label} ({_LAW})")
    return out


def problems(manifest: Dict[str, Any]) -> List[str]:
    """Every broken rule of the manifest, one line each; empty when it is sound.

    Kind and schema; sections (a known kind, one folder segment apart from the archetype folders, B13:
    "sperated from the crystal ones"); each cell (its kind and variant, the status words, real and failed
    cells' files under the cell's folder with an output, a failed cell's note, an n/a cell's cited reason, a
    pending cell's decks, the optional ``record`` and ``origin``); recipes' files under their folders; the
    example-suite law on every code that holds a cell; and each entry's magnetic-order studies.
    """
    if manifest.get("kind") != KIND:
        return [f"the manifest's kind is not {KIND}"]
    try:
        v = view(manifest)
    except ValueError as exc:
        return [str(exc)]
    out: List[str] = []
    known = {f.get("path") for f in v.get("files", [])}
    arch_folders = [a.get("folder", "") for a in v["archetypes"]]
    folders: Dict[str, str] = {}
    code_secs: Dict[str, Dict[str, Any]] = {}
    for name, sec in v["sections"].items():
        label = f"section {name}"
        if not isinstance(sec, dict) or sec.get("kind") not in SECTION_KINDS:
            kind = sec.get("kind") if isinstance(sec, dict) else None
            out.append(f"{label}: unknown section kind {kind!r} (one of {', '.join(SECTION_KINDS)})")
            continue
        if name == v["code"]:
            out.append(f"{label}: the archetype cells are already {name}'s")
        folder = sec.get("folder")
        if not _one_segment(folder):
            out.append(f"{label}: folder {folder!r} is not one path segment")
            continue
        clash = [a for a in arch_folders if a.startswith(folder) or folder.startswith(a)]
        if clash:
            out.append(f"{label}: folder {folder!r} overlaps the archetype folder {clash[0]} (its examples sit in "
                       "their own folder, separated from the archetype cells)")
        if folder in folders:
            out.append(f"{label}: folder {folder!r} is also section {folders[folder]}'s")
        folders[folder] = name
        if sec["kind"] == CODE_SECTION:
            kinds = sec.get("calc_types")
            if not kinds or not isinstance(kinds, list):
                out.append(f"{label}: calc_types lists the calculation types of its cells")
                continue
            bad = [k for k in sec.get("variants", {}) if k not in kinds]
            out += [f"{label}: variants of {k}, which is not one of its calc_types" for k in bad]
            if not sec.get("outputs"):
                out.append(f"{label}: outputs lists the suffixes of its output files")
            code_secs[name] = sec
        else:
            out += _recipe_problems(label, sec, folder, known)
    # the archetype cells
    entries = []
    for arch in v["archetypes"]:
        for ent in arch["entries"]:
            entries.append((ent, ent.get("cells", {})))
            for r in _cell_rows(arch, ent, ent.get("cells", {}), f"{arch.get('folder')}/{ent.get('id')}"):
                where = f"{arch.get('folder')}/{r['entry']} {r['kind']}"
                if r["variant"] is not None:
                    out.append(f"{where}: the archetype cells have no variants")
                    continue
                if r["kind"] not in v.get("calc_types", []):
                    out.append(f"{where}: {r['kind']} is not one of the manifest's calc_types")
                    continue
                out += _check_cell(where, r["cell"], r["folder"], known, ARCHETYPE_OUTPUTS, ARCHETYPE_CITATION)
    if any(cells for _, cells in entries):
        out += _coverage(v["code"], v.get("calc_types", []), entries)
    # the code sections' cells
    held: Dict[str, list] = {name: [] for name in code_secs}
    for arch in v["archetypes"]:
        for ent in arch["entries"]:
            for name, block in ent.get("codes", {}).items():
                if name not in code_secs:
                    out.append(f"{arch.get('folder')}/{ent.get('id')}: codes.{name} is not a code section")
                    continue
                sec = code_secs[name]
                cells = block.get("cells", {}) if isinstance(block, dict) else {}
                held[name].append((ent, cells))
                base = f"{sec['folder']}/{arch.get('folder')}/{ent.get('id')}"
                for r in _cell_rows(arch, ent, cells, base):
                    where = f"section {name} {arch.get('folder')}/{r['entry']} {r['kind']}" + \
                            (f" {r['variant']}" if r["variant"] is not None else "")
                    if r["kind"] not in sec["calc_types"]:
                        out.append(f"{where}: {r['kind']} is not a calculation type of section {name}")
                        continue
                    if r["variant"] is not None and r["variant"] not in sec.get("variants", {}).get(r["kind"], []):
                        out.append(f"{where}: {r['variant']!r} is not an {r['kind']} variant of section {name}")
                        continue
                    out += _check_cell(where, r["cell"], r["folder"], known, sec.get("outputs") or (),
                                       SECTION_CITATION)
    for name, ents in held.items():
        if any(cells for _, cells in ents):
            out += _coverage(f"section {name}", code_secs[name]["calc_types"], ents)
    # the magnetic-order studies (outside the coverage law: their runs are SP and OPT cells of no calculation type)
    for arch in v["archetypes"]:
        for ent in arch["entries"]:
            out += _magnetic_problems(v, arch, ent, known, code_secs)
    return out


def _magnetic_problems(v: Dict[str, Any], arch: Dict[str, Any], ent: Dict[str, Any], known: set,
                       code_secs: Dict[str, Dict[str, Any]]) -> List[str]:
    """The rules of an entry's magnetic-order studies: the structure the command reads and the study file are file
    records; each ordering a cell in ``<material>/<ordering id>/`` (the cell rules) that names its input, a file whose
    name starts with the study's material (MAG-SPEC §5.2: every file of a study is named on the structure's stem; the
    ordering id is the folder)."""
    out: List[str] = []
    for name, block, folder in _magnetic_blocks(v, arch, ent):
        where = f"{arch.get('folder')}/{ent.get('id')} magnetic" + ("" if name == v["code"] else f" of {name}")
        if not isinstance(block, dict):
            out.append(f"{where}: a study is a JSON object")
            continue
        outputs = ARCHETYPE_OUTPUTS if name == v["code"] else ((code_secs.get(name) or {}).get("outputs") or ())
        citation = ARCHETYPE_CITATION if name == v["code"] else SECTION_CITATION
        command, inputs = block.get("command"), block.get("inputs")
        if not isinstance(command, list) or not command or not all(isinstance(a, str) for a in command):
            out.append(f"{where}: command is the `mace` arguments that write the study (a list of words)")
        if not isinstance(inputs, list) or not inputs:
            out.append(f"{where}: inputs lists the files the command reads (the structure first)")
            continue
        for f in inputs:
            if f not in known:
                out.append(f"{where}: {f} is not a file record of the manifest")
            elif f.rsplit("/", 1)[0] != folder:
                out.append(f"{where}: {f} is not in the study's folder {folder}/")
        material = magnetic_material(block)
        study = f"{folder}/{material}/{STUDY_FILE}"
        if block.get("study") != study:
            out.append(f"{where}: study is {study}")
        elif study not in known:
            out.append(f"{where}: {study} is not a file record of the manifest")
        orderings = block.get("orderings")
        if not isinstance(orderings, dict) or not orderings:
            out.append(f"{where}: orderings maps each ordering id to its run")
            continue
        for oid, cell in orderings.items():
            at = f"{where} {oid}"
            if not _one_segment(oid):
                out.append(f"{at}: an ordering id is one path segment")
                continue
            base = f"{folder}/{material}/{oid}"
            out += _check_cell(at, cell, base, known, outputs, citation)
            if not isinstance(cell, dict) or cell.get("status") == NA:
                continue
            inp = cell.get("input")
            names = (cell.get("files") or []) + (cell.get("decks") or [])
            if not isinstance(inp, str) or f"{base}/{inp}" not in names:
                out.append(f"{at}: input names the ordering's input, one of its files")
                continue
            if not inp.startswith(material + "_"):
                out.append(f"{at}: {inp} does not start with the material's name {material}_ (MAG-SPEC §5.2)")
            res = cell.get("result") if cell.get("status") == REAL else None
            # a finished ordering reached the order it was asked for (a run that ended in another state is no
            # result of that ordering: its cell ships the input only)
            if isinstance(res, dict) and res.get("asked") is not None and \
                    (res.get("state") != res.get("asked") or res.get("kept") is False):
                out.append(f"{at}: the run reached {res.get('state')}, not the {res.get('asked')} order it was "
                           f"asked for; it is no finished result of {oid}")
    return out


def _recipe_problems(label: str, sec: Dict[str, Any], folder: str, known: set) -> List[str]:
    out = []
    fams = sec.get("families")
    if not isinstance(fams, list):
        return [f"{label}: families is a list"]
    seen = set()
    for fam in fams:
        fid = fam.get("id") if isinstance(fam, dict) else None
        if not _one_segment(fid) or fid in seen:
            out.append(f"{label}: family id {fid!r} is not one unique path segment")
            continue
        seen.add(fid)
        rids = set()
        for rec in fam.get("recipes", []):
            rid = rec.get("id") if isinstance(rec, dict) else None
            if not _one_segment(rid) or rid in rids:
                out.append(f"{label} {fid}: recipe id {rid!r} is not one unique path segment")
                continue
            rids.add(rid)
            where, base = f"{label} {fid}/{rid}", f"{folder}/{fid}/{rid}"
            for f in rec.get("files", []):
                if f not in known:
                    out.append(f"{where}: {f} is not a file record of the manifest")
                elif not f.startswith(base + "/"):
                    out.append(f"{where}: {f} is outside the recipe's folder {base}/")
    return out


# ------------------------------------------------------------------------------------------------ list

_WORD = {"real": "output", "failed": "failed", "pending": "deck", "n/a": "n/a"}
#: the legend of the tables: one line per word, printed once (only the words the tables use)
LEGEND = (("output", "a real output is included"),
          ("failed", "its run stopped early (the manifest note says why)"),
          ("deck", "the input deck only; its output is added when it has been run"),
          ("n/a", "not run for this system (the manifest says why)"),
          ("-", "no example"))


def _table(rows: List[List[str]], labels: List[str], width: int) -> List[str]:
    """One column per entry that has a cell, one row per calculation type that has one: 14 types do not fit
    across a terminal."""
    rows = [r for r in rows if any(s != "-" for s in r[2:])]
    keep = [i for i in range(len(labels)) if any(r[2 + i] != "-" for r in rows)]
    ws = [max(len(r[0]), len(r[1]), 6) + 2 for r in rows]
    lines = [f"{'':<{width}}" + "".join(f"{r[0]:<{w}}" for r, w in zip(rows, ws)),
             f"{'':<{width}}" + "".join(f"{r[1]:<{w}}" for r, w in zip(rows, ws))]
    for i in keep:
        lines.append(f"{labels[i]:<{width}}" + "".join(f"{_WORD.get(r[2 + i], r[2 + i]):<{w}}"
                                                       for r, w in zip(rows, ws)))
    return [ln.rstrip() for ln in lines]


def _wrapped(head: str, text: str, column: int) -> str:
    """``head`` in a column of ``column`` characters, then ``text``; on a terminal ``text`` is wrapped under its
    first word (mace.utils.ui.wrap)."""
    from mace.utils import ui
    return f"{head:<{column}}" + ui.wrap(text, indent=column)


def parts(manifest: Dict[str, Any]) -> List[str]:
    """The parts of the suite, as the manifest names them: the archetype cells' code, then each section's title."""
    v = view(manifest)
    return [v["code"].upper()] + [sec["title"] for sec in v["sections"].values() if isinstance(sec, dict)]


def _and(words: List[str]) -> str:
    return words[0] if len(words) < 2 else ", ".join(words[:-1]) + " and " + words[-1]


def list_lines(manifest: Dict[str, Any], root: Optional[Path] = None) -> List[str]:
    """The lines ``mace examples list`` prints: the archetype table, then a table per section that holds a cell,
    the legend once, then the recipes. A table has a column only for an entry that has a cell and a row only for
    a calculation type that has one."""
    from mace.utils import ui
    v = view(manifest)
    root = root if root is not None else default_suite_dir()
    lines = [ui.wrap("MACE example suite: " + ", ".join(parts(v)), indent=2), f"Folder: {root}", ""]
    lines += [v["code"].upper(), ""] + _table(matrix(v), list(CALC_TYPES), 18)
    used = {s for r in matrix(v) for s in r[2:]}
    tail: List[str] = []
    for name, sec in v["sections"].items():
        if not isinstance(sec, dict):
            continue
        if sec.get("kind") == CODE_SECTION:
            rows = matrix(v, name)
            if not any(s != "-" for r in rows for s in r[2:]):
                continue
            used |= {s for r in rows if any(x != "-" for x in r[2:]) for s in r[2:]}
            labels = [k if var is None else f"{k} {var}" for k, var in columns(v, name)]
            lines += ["", f"{sec['title']} ({sec['folder']}/)", ""]
            lines += _table(rows, labels, max([18] + [len(lb) + 2 for lb in labels]))
        elif sec.get("kind") == RECIPE_SECTION:
            recs = [r for r in recipes(v) if r["section"] == name]
            if recs:
                ids = [f"{r['family']}/{r['recipe']}" for r in recs]
                col = max(len(i) for i in ids) + 4
                tail += ["", f"{sec['title']} ({sec['folder']}/)", ""]
                tail += [_wrapped(f"  {i}", r["record"].get("title", ""), col).rstrip() for i, r in zip(ids, recs)]
    words = {_WORD.get(s, s) for s in used}
    lines += [""] + [_wrapped(w, text, 8) for w, text in LEGEND if w in words]
    return lines + tail


def main(argv: Optional[List[str]] = None) -> int:
    """``mace examples [list | hydrate | copy DEST | path]``."""
    import argparse
    try:
        named = ": " + _and(parts(load_manifest(default_suite_dir())))
    except (OSError, ValueError, KeyError, TypeError):
        named = ""
    ap = argparse.ArgumentParser(
        prog="mace examples",
        description="Example inputs and outputs" + named,
        epilog="Examples:\n  mace examples                   the coverage table\n"
               "  mace examples hydrate           unpack the compressed files in place and\n"
               "                                  build the example database\n"
               "  mace examples copy ~/mace_examples\n  mace examples hydrate ~/mace_examples --rebuild-db\n"
               "  mace gui --dir $(mace examples path) --open",
        formatter_class=helpfmt.MaceHelpFormatter)
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("list", help="the archetype x calculation-type table (default)",
                   formatter_class=helpfmt.MaceHelpFormatter)
    h = sub.add_parser("hydrate", help="unpack the compressed files next to themselves and build the example "
                                       "database (materials.db) with MACE's own folder build",
                       formatter_class=helpfmt.MaceHelpFormatter)
    h.add_argument("dir", nargs="?", metavar="DIR", help="a copy of the suite (mace examples copy); default: this install's")
    h.add_argument("--force", action="store_true", help="rewrite files that are already there")
    h.add_argument("--rebuild-db", action="store_true",
                   help="build the example database again even when it matches this suite and this MACE version")
    h.add_argument("--no-db", action="store_true", help="unpack only; leave the example database as it is")
    c = sub.add_parser("copy", help="copy the unpacked suite to a new folder",
                       formatter_class=helpfmt.MaceHelpFormatter)
    c.add_argument("dest", metavar="DIR", help="the new folder")
    sub.add_parser("path", help="print the suite folder (unpacked first)",
                   formatter_class=helpfmt.MaceHelpFormatter)
    args = ap.parse_args(argv)
    cmd = args.cmd or "list"
    root = Path(args.dir).expanduser().resolve() if cmd == "hydrate" and args.dir else default_suite_dir()
    try:
        man = load_manifest(root)
    except (OSError, ValueError) as exc:
        print(f"mace examples: the example suite is not available here ({exc}).")
        return 1
    if cmd == "list":
        try:
            print("\n".join(list_lines(man, root)))
        except ValueError as exc:
            print(f"mace examples: {exc}")
            return 1
        return 0
    if cmd == "hydrate":
        packed = [f for f in files(man) if f.get("stored") and f["stored"] != f["path"]]
        if args.force and packed and not any((root / f["stored"]).is_file() for f in packed):
            print("mace examples: this copy holds no .xz files to unpack (it was made by mace examples copy); "
                  "nothing to rewrite.")
            return 0
        res = hydrate(root, force=args.force)
        print(f"unpacked {len(res['written'])} file(s), {len(res['present'])} already present")
        for e in res["errors"]:
            print(f"  error: {e}")
        if res["errors"] or args.no_db:
            return 1 if res["errors"] else 0
        db = db_location(root)
        st = db_state(root, db)
        if st["state"] == "current" and not args.rebuild_db:
            print(f"example database {db}: up to date")
            return 0
        print(f"building the example database {db} ({'asked' if args.rebuild_db else st['reason']})")
        try:
            got = build_db(root, rebuild=args.rebuild_db)
        except (OSError, RuntimeError) as exc:
            print(f"mace examples: {exc}")
            return 1
        print(f"example database {got['db']}: built")
        return 0
    if cmd == "copy":
        try:
            dest = copy_suite(Path(args.dest).expanduser())
        except (OSError, ValueError) as exc:
            print(f"mace examples: {exc}")
            return 1
        print(f"copied to {dest}")
        print(f"its example database: mace examples hydrate {dest}")
        return 0
    if cmd == "path":
        res = hydrate(root)
        for e in res["errors"]:
            print(f"error: {e}")
        print(root)
        return 1 if res["errors"] else 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
