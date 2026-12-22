"""The parent a follow-up's input is written from, as its sidecar records it (FC3 #5; "the database is the complete
record"): ``run.parent`` = ``{"path", "sha256", "calc_id"}`` and ``run.geometry_source_calc_id``.

``handle`` is the ``RunHandle`` ``mace convert --code <code> <finished run>`` passes to ``write_input``; ``entry`` is
what each writer records of it. The calc id is the handle's when its caller knows it (a workflow step), else the one
the queue's database records for the parent's output (``db_build.calc_for_output``, the lookup the Properties tab
uses), else null. Every import is lazy: nothing here runs at ``mace`` startup."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

#: the database the queue writes beside a run's folder (``mace submit``'s materials.db)
DB_NAME = "materials.db"


def handle(path: Path, material: str, code: str) -> Any:
    """The finished run ``path`` (its output) as a ``RunHandle``: its folder, its stem as the job name, no calc id
    (``entry`` looks it up)."""
    from mace.core.run import RunHandle
    path = Path(path).resolve()
    return RunHandle(material_id=material or path.stem, code=code, work_dir=str(path.parent), job_name=path.stem)


def entry(parent: Any, backend: Any, input_suffix: str, work_dir: Path
          ) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """``(run.parent, geometry_source_calc_id)`` of a child written into ``work_dir`` from ``parent`` (a
    ``RunHandle`` of ``backend``'s code, whose output is ``backend.output_for(<work_dir>/<job><input_suffix>)``, or of
    another code, whose output is the file its own code claims);
    ``(None, None)`` without a parent (a CIF source: the sidecar is unchanged). ``path`` is relative to the child's
    folder, ``sha256`` that of the output as read (null when it cannot be read)."""
    if parent is None:
        return None, None
    found = _entry_of(parent_output(parent, backend, input_suffix), work_dir, getattr(parent, "calc_id", None))
    return found, found["calc_id"]


def _foreign_output(parent: Any) -> Optional[Path]:
    """The output of a parent of another code than the child's: the file ``<work_dir>/<job_name>.*`` its own code
    claims (``codes.handoff``'s reading by content); None when its code cannot be loaded or claims none."""
    from mace import codes
    from mace.codes.handoff import _run_files
    try:
        return _run_files(codes.get(parent.code), parent)[0]
    except (codes.UnknownCode, codes.CodeUnavailable):
        return None


def _device(path: Path) -> Optional[int]:
    """The filesystem (``st_dev``) ``path`` is on; None when it cannot be read."""
    import os
    try:
        return os.stat(path).st_dev
    except OSError:
        return None


def _queued_calc_id(output: Path) -> Optional[str]:
    """The calc id the queue's database records for ``output``: the first ``materials.db`` in the output's folder or
    a folder above it that knows the run, up to ``$HOME`` (a run under it) and on the output's filesystem only;
    None when none does."""
    import sqlite3
    from mace.utils.db_build import calc_for_output
    output = Path(output).resolve()
    try:
        home = Path.home().resolve()
    except (RuntimeError, OSError):
        home = None
    folders = [output.parent, *output.parent.parents]
    if home in folders:                          # never a database above the user's home
        folders = folders[:folders.index(home) + 1]
    device = _device(output.parent)
    for folder in folders:
        if _device(folder) != device:            # another filesystem: a mount above the run is not its project
            break
        db = folder / DB_NAME
        if not db.is_file():
            continue
        try:
            conn = sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)
        except sqlite3.Error:
            continue
        try:
            found = calc_for_output(conn, output, folder)
        except sqlite3.Error:
            found = None
        finally:
            conn.close()
        if found:
            return str(found)
    return None


def parent_output(parent: Any, backend: Any, input_suffix: str) -> Path:
    """The output of the finished run ``parent`` (a ``RunHandle``): for a run of ``backend``'s code
    ``backend.output_for(<work_dir>/<job><input_suffix>)``, for another code's run (a cross-code follow-up) the
    file its own code claims."""
    output = Path(backend.output_for(Path(parent.work_dir) / (parent.job_name + input_suffix)))
    if parent.code != backend.name:              # another code's run (a cross-code follow-up): its own output
        output = _foreign_output(parent) or output
    return output


def _entry_of(output: Path, work_dir: Path, calc_id: Optional[str] = None) -> Dict[str, Any]:
    """The parent entry ``{"path", "sha256", "calc_id"}`` of a child written into ``work_dir`` from the finished run
    whose output is ``output``, for every code: ``path`` relative to ``work_dir`` (POSIX; absolute when no relative
    path joins them, another drive), ``sha256`` of the output as read (null when it cannot be read), ``calc_id`` the
    caller's, else the one the queue's database records for the output (``_queued_calc_id``), else null."""
    import os
    from mace.core.trajectory import sha256_file
    output = Path(output)
    try:
        digest = sha256_file(output)
    except OSError:
        digest = None
    calc_id = calc_id or _queued_calc_id(output)
    try:
        rel = Path(os.path.relpath(str(output.resolve()), str(Path(work_dir).resolve()))).as_posix()
    except ValueError:                           # another drive: no relative path
        rel = output.resolve().as_posix()
    return {"path": rel, "sha256": digest, "calc_id": calc_id}


# --- the parent record of a CRYSTAL deck, and the one reader of every parent record ---------------------------------

from collections import namedtuple  # noqa: E402  (standard library)

#: the folder beside a CRYSTAL deck that holds its parent record (``<deck stem>.handoff/``) and the record's name
RECORD_FOLDER = ".handoff"
RECORD_NAME = "handoff.json"
#: the column of a child's edge: a CRYSTAL properties input's parent is its prerequisite, any other input's its
#: geometry source
PREREQUISITE, GEOMETRY_SOURCE = "prerequisite_calc_id", "geometry_source_calc_id"

#: the parent a record names, found in the database a row is stored in: ``calc_id`` (that database's id),
#: ``column`` (``PREREQUISITE`` or ``GEOMETRY_SOURCE``) and ``parent`` (``settings_json.parent``: the record's
#: entry with that calc id)
Edge = namedtuple("Edge", "calc_id column parent")


def record_path(deck: Path) -> Path:
    """``<deck stem>.handoff/handoff.json`` in the deck's folder."""
    deck = Path(deck)
    return deck.parent / (deck.stem + RECORD_FOLDER) / RECORD_NAME


def write_record(deck: Path, output: Optional[Path], *, calc_id: Optional[str] = None,
                 handoff: Optional[Dict[str, Any]] = None, flags: Optional[Dict[str, Any]] = None,
                 frame: Any = None) -> Path:
    """Write the parent record of the CRYSTAL deck ``deck`` (written from the finished run whose output is
    ``output``) as ``<deck stem>.handoff/handoff.json``: ``parent`` (``_entry_of``: the output's path from the deck's
    folder, its sha256 and ``calc_id``, a hint), ``geometry_source_calc_id`` (the same hint), ``handoff`` and
    ``flags`` (``{}`` for a CRYSTAL parent), and an MD frame's ``geometry_frame``, ``frame_rule``,
    ``frame_method``. One line of canonical JSON, written whole (a temporary file in the folder, then replaced); a
    record written before is overwritten. Returns the record's path."""
    import os
    import tempfile
    from mace.core.identity import canonical_json
    deck = Path(deck)
    found = _entry_of(output, deck.parent, calc_id) if output is not None else None
    data = {"parent": found, "geometry_source_calc_id": found["calc_id"] if found else None,
            "handoff": handoff or {}, "flags": flags or {}}
    if frame is not None:
        data.update(geometry_frame=frame.to_dict(), frame_rule=frame.rule.text(), frame_method=frame.method)
    path = record_path(deck)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".handoff-", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(canonical_json(data) + "\n")
        os.replace(tmp, path)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise
    return path


def load_record(deck: Path) -> Optional[Dict[str, Any]]:
    """The parent record beside the CRYSTAL deck ``deck`` (``record_path``) as a dict; None when there is none or
    it cannot be read. The one parse of the file."""
    import json
    try:
        data = json.loads(record_path(deck).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def edge_column(child: Optional[Path]) -> str:
    """The column of the edge of the row whose input is ``child``: a CRYSTAL properties input (``.d3``) takes its
    parent as ``prerequisite_calc_id``, every other input as ``geometry_source_calc_id``."""
    return PREREQUISITE if child is not None and Path(child).suffix.lower() == ".d3" else GEOMETRY_SOURCE


def _parent_of(record: Any) -> Optional[Dict[str, Any]]:
    parent = record.get("parent") if isinstance(record, dict) else None
    return parent if isinstance(parent, dict) and isinstance(parent.get("path"), str) else None


def _output_of(parent: Dict[str, Any], base: Path) -> Path:
    out = Path(parent["path"])
    return out if out.is_absolute() else Path(base) / out


def _db_folder(conn) -> Optional[Path]:
    """The folder of the database file ``conn`` is open on (paths may be recorded relative to it)."""
    try:
        for row in conn.execute("PRAGMA database_list"):
            if row[1] == "main" and row[2]:
                return Path(row[2]).parent
    except Exception:  # boundary: a connection that cannot say its file
        return None
    return None


def resolve(record: Any, base: Path, *, conn, exclude: Optional[str] = None,
            child: Optional[Path] = None) -> Optional[Edge]:
    """The edge a parent record gives the row whose input is ``child`` (``exclude``: that row's calc id, when it
    exists), in the database ``conn`` is open on: the record of either form (a CRYSTAL deck's ``handoff.json``, or
    another code's sidecar ``run``: both hold ``parent = {"path", "sha256", "calc_id"}``), ``parent.path``
    relative to ``base``. The recorded calc id is taken only when this database holds that row with the parent's
    output as its ``output_file`` (any spelling) and, when the recorded sha256 is not null and the output can be
    read, the output's sha256 is the recorded one (calc ids are minted per database). Otherwise the parent is
    looked up in this database by its output's path and the deck-stem match only (``calc_for_output(...,
    named_only=True)``). None when the record names no parent, this database holds none, or it is the row
    itself."""
    from mace.utils.db_build import _relative_spellings, calc_for_output, spellings
    parent = _parent_of(record)
    if parent is None or conn is None:
        return None
    out = _output_of(parent, base)
    folder = _db_folder(conn)
    recorded = parent.get("calc_id") or record.get("geometry_source_calc_id")
    found = None
    if isinstance(recorded, str) and recorded and recorded != exclude:
        row = conn.execute("SELECT output_file FROM calculations WHERE calc_id = ?", (recorded,)).fetchone()
        if row and row[0] and row[0] in set(spellings(out) + _relative_spellings(out, folder)) \
                and _same_digest(out, parent.get("sha256")):
            found = recorded
    if found is None:
        try:
            found = calc_for_output(conn, out, folder, named_only=True)
        except Exception:  # boundary: an older database without the columns the lookup reads
            found = None
    if not found or found == exclude:
        return None
    return Edge(found, edge_column(child), dict(parent, calc_id=found))


def _same_digest(out: Path, digest: Any) -> bool:
    """Whether the output's sha256 is ``digest``: true when no digest was recorded or the output cannot be read."""
    if not digest:
        return True
    from mace.core.trajectory import sha256_file
    from mace.properties.reference import may_compare
    try:
        return not may_compare(out) or sha256_file(out) == digest
    except OSError:
        return True


def usable(record: Any, base: Path, conn, *, exclude: Optional[str] = None, child: Optional[Path] = None) -> bool:
    """Whether a parent record is to be followed rather than inferred: this database holds its parent
    (``resolve``), or ``parent.path`` is a file whose sha256 is the recorded one (or none was recorded): the parent
    exists and may be stored later. A record whose parent is in neither (a deck moved with its folder to another
    depth, a parent output deleted, a calc id of another database and no matching file) is not."""
    if resolve(record, base, conn=conn, exclude=exclude, child=child) is not None:
        return True
    parent = _parent_of(record)
    if parent is None:
        return False
    out = _output_of(parent, base)
    from mace.properties.reference import may_compare
    if not out.is_file() or not may_compare(out):
        return False
    digest = parent.get("sha256")
    if not digest:
        return True
    from mace.core.trajectory import sha256_file
    try:
        return sha256_file(out) == digest
    except OSError:
        return False


def copy_record(deck: Path, new_deck: Path) -> Optional[Path]:
    """The parent record of ``deck`` written beside ``new_deck`` (a staged deck moved into its folder, a deck copied
    under another stem): ``<new stem>.handoff/handoff.json`` with ``parent.path`` naming the same output from the new
    deck's folder (an absolute path stays as it is; another drive: absolute POSIX), every other key as it was. One
    line of canonical JSON, written whole; a record there before is overwritten. Returns its path; None (nothing
    written) when ``deck`` has no record."""
    import os
    data = load_record(deck)
    if data is None:
        return None
    deck, new_deck = Path(deck), Path(new_deck)
    parent = _parent_of(data)
    if parent is not None and not Path(parent["path"]).is_absolute():
        target = os.path.normpath(os.path.join(str(deck.parent.resolve()), parent["path"]))
        try:
            rel = Path(os.path.relpath(target, str(new_deck.parent.resolve()))).as_posix()
        except ValueError:                       # another drive: no relative path
            rel = Path(target).as_posix()
        data["parent"] = dict(parent, path=rel)
    path = record_path(new_deck)
    _write_whole(path, data)
    return path


def _write_whole(path: Path, data: Dict[str, Any]) -> None:
    """``data`` as one line of canonical JSON at ``path`` (its folder made): a temporary file there, then replaced."""
    import os
    import tempfile
    from mace.core.identity import canonical_json
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".handoff-", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(canonical_json(data) + "\n")
        os.replace(tmp, path)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise
