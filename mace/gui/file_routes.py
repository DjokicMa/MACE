"""The Explorer's file operations and the Trash (Marcus, 2026-11-05: "do it in 1.1.7"; the trash: trash.py).

GET  files/dirs                     the served folder's folders (Move to…'s picker, the Explorer's empty folders)
GET  files/trash                    the user's trash: its items (id, name, rel, root, original, here, kind,
                                    bytes, files, trashed_utc, host, complete), its folder and retention with
                                    where each comes from, and whether running jobs can be checked here
POST files/mkdir {dir, name}        a new folder in dir ("" = the served folder)
POST files/rename {path, name}      one file or folder, renamed in place
POST files/move {paths, to}         into the folder to ("" = the served folder)
POST files/trash {paths}            -> {ids}: Move to Trash
POST files/restore {ids, as?}       back where they were; as: a new name (one item)
POST files/trash/empty {ids?}       delete for good (every item of the user's trash without ids)

Every write carries the page's root_gen (body or X-Mace-Root-Gen). Sources and targets go through the
served folder's rules: inside it, through no link that leads out, never a hidden or credential path. A
link is moved as a link, never followed. A destination that exists is refused, a folder is never moved
into itself, and a file a queued or running job uses is refused with the job named. A CRYSTAL deck's
parent record (``<stem>.handoff/``) goes with the deck under its new stem; a record already there refuses it. The trash folder is
the server's own (trash.py): a request names its items by id, never by a path.
"""
from __future__ import annotations

import os
import posixpath
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

GET_ROUTES = {"files/dirs", "files/trash"}
POST_ROUTES = {"files/mkdir", "files/rename", "files/move", "files/trash", "files/restore", "files/trash/empty"}

# Design constants (the 2026-11-05/06 file-operations design; no independent source): a move across filesystems above
# 100 MB runs as a task with progress; an in-use refusal names at most five paths.
LARGE_BYTES = 100 * 1024 * 1024
SHOW_LINES = 5
MAX_PATHS = 2000
MAX_DIRS = 4000
MAX_DB_SCAN = 5000
NO_JOBS_NOTE = "Running jobs could not be checked here"


class InUse(Exception):
    """Files a queued or running job uses (HTTP 409): one line per path."""

    def __init__(self, lines: List[str]):
        self.lines = lines
        shown = lines[:SHOW_LINES]
        if len(lines) > SHOW_LINES:
            shown = shown + [f"… and {len(lines) - SHOW_LINES} more"]
        self.shown = shown
        super().__init__("\n".join(shown))


class Stale(Exception):
    """The page shows another folder than the one served now (HTTP 409)."""


# ------------------------------------------------------------------ paths
def _where(st, d: Path) -> str:
    return "this folder" if d == st.root else st.rel(d)


def _name(name: Any) -> str:
    from . import roots as gui_roots
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Type a name")
    if any(c in name for c in "/\\\x00") or name.startswith("."):
        raise ValueError(f"{name}: a name cannot contain / or \\ or start with a dot")
    if name != name.strip():
        raise ValueError(f"“{name}”: a name cannot start or end with a space")
    if len(name.encode("utf-8", "surrogatepass")) > 255:
        raise ValueError("That name is too long (255 bytes at most)")
    found = gui_roots.credential_component((name,))
    if found:
        raise PermissionError(gui_roots.secret_refusal(found))
    return name


def _inside(real: str, root: Path) -> bool:
    r = str(root)
    return real == r or real.startswith(r.rstrip(os.sep) + os.sep)


def source(st, rel: Any) -> Tuple[Path, str]:
    """An existing file, folder or link inside the served folder, not followed: (its path, its relative path).
    A link is the link itself; one that leads out of the folder is refused, as every route refuses it."""
    from . import roots as gui_roots
    if not isinstance(rel, str) or not rel.strip():
        raise PermissionError("no path given")
    root = st.root
    st.resolve(rel, must_exist=False)              # inside, through no link out, no credential path
    lex = Path(os.path.normpath(os.path.join(str(root), rel)))
    if lex == root:
        raise ValueError("The served folder itself cannot be moved, renamed or trashed")
    if root not in lex.parents:
        raise PermissionError("outside the served directory")
    hidden = gui_roots.hidden_component(lex.relative_to(root).parts)
    if hidden:
        # a workflow's own database, listed by its workflow's name, is read-only in the GUI (U-059)
        from .dbbuild import workflow_db_refusal
        raise PermissionError(workflow_db_refusal(lex)
                              or f"{hidden} is a hidden folder or file; MACE GUI does not write there")
    parent = os.path.realpath(str(lex.parent))
    if not _inside(parent, root):
        raise PermissionError("outside the served directory")
    item = Path(parent) / lex.name
    if not os.path.lexists(item):
        raise FileNotFoundError(rel)
    return item, item.relative_to(root).as_posix()


def dest_dir(st, rel: Any) -> Path:
    """An existing folder inside the served folder to write into (its links resolved; not hidden)."""
    if rel is not None and not isinstance(rel, str):
        raise ValueError("the folder must be a path inside the served folder")
    real = st.out_dir(Path(rel or "."))
    if not real.is_dir():
        raise FileNotFoundError(rel or ".")
    return real


def restore_target(st, rel: str, name: Optional[str] = None) -> Path:
    """Where a trash item goes back to: its old place (or a new name there) inside the served folder."""
    from . import roots as gui_roots
    root = st.root
    if not isinstance(rel, str) or not rel or os.path.isabs(rel) or "\x00" in rel:
        raise PermissionError("outside the served directory")
    parts = Path(os.path.normpath(rel)).parts
    if not parts or ".." in parts or parts == (".",):
        raise PermissionError("outside the served directory")
    if name is not None:
        parts = parts[:-1] + (_name(name),)
    hidden = gui_roots.hidden_component(parts)
    if hidden:
        raise PermissionError(f"{hidden} is a hidden folder or file; MACE GUI does not write there")
    found = gui_roots.credential_component(parts)
    if found:
        raise PermissionError(gui_roots.secret_refusal(found))
    lex = root.joinpath(*parts)
    a = lex.parent
    while not os.path.lexists(a):
        a = a.parent
    if not _inside(os.path.realpath(str(a)), root):
        raise PermissionError("outside the served directory")
    if not os.path.isdir(a):
        raise ValueError(f"{st.rel(Path(os.path.realpath(str(a))))} is a file; {lex.name} cannot go back into it")
    if os.path.lexists(lex.parent):
        target = Path(os.path.realpath(str(lex.parent))) / lex.name
    else:
        target = lex
    if os.path.lexists(target):
        raise ValueError(f"{target.name} already exists in {_where(st, target.parent)}")
    return target


def _trash_guard(item: Path, cfg) -> None:
    """The trash folder itself (when it lies inside the served folder) is never moved or trashed."""
    try:
        t = os.path.realpath(str(cfg.dir))
    except (OSError, ValueError):
        return
    real = os.path.realpath(str(item)) if not os.path.islink(item) else str(item)
    if real == t or t.startswith(real.rstrip(os.sep) + os.sep) or real.startswith(t.rstrip(os.sep) + os.sep):
        raise ValueError(f"{item.name} holds MACE's trash folder; it is not moved")


def _outer(items: Sequence[Tuple[Path, str]]) -> List[Tuple[Path, str]]:
    """Drop the items inside another selected folder (moving the folder moves them) and repeats."""
    seen, out = set(), []
    folders = [str(p) for p, _ in items if os.path.isdir(p) and not os.path.islink(p)]
    for p, r in items:
        s = str(p)
        if s in seen or any(s.startswith(f.rstrip(os.sep) + os.sep) for f in folders):
            continue
        seen.add(s)
        out.append((p, r))
    return out


def _sources(st, paths: Any) -> List[Tuple[Path, str]]:
    if isinstance(paths, str):
        paths = [paths]
    if not isinstance(paths, list) or not paths:
        raise ValueError("Pick files or folders in the Explorer")
    if len(paths) > MAX_PATHS:
        raise ValueError(f"At most {MAX_PATHS} items at a time")
    return _outer([source(st, p) for p in paths])


# ------------------------------------------------------------------ in use
def _active_jobs(st) -> Tuple[List[Dict[str, Any]], bool]:
    """This folder's queued and running jobs (the Jobs panel's rows: SLURM or MACE's local queue), and
    whether the list could be read here. Read only: the shared own-jobs answer, at most a minute old."""
    jobs = getattr(st, "jobs", None)
    if jobs is None:
        return [], False
    from . import jobs as gui_jobs
    try:
        if not jobs.own.available():
            return [], False
        rows, _ = jobs.own.get(max_age=gui_jobs.POLL_DEFAULT_S)
        if not jobs.own.ok:
            return [], False
        desc = gui_jobs.describe(st.root, rows, "folder", [], gui_jobs.manifests_in(st.root, [x.get("workdir") for x in rows]))
    except Exception:  # boundary: a job list that cannot be read is "not checked here", said so
        return [], False
    return [r for r in desc if r.get("state") in gui_jobs.ACTIVE and r.get("workdir_rel") is not None], True


def jobs_readable(st) -> bool:
    jobs = getattr(st, "jobs", None)
    try:
        return bool(jobs is not None and jobs.own.available())
    except Exception:  # boundary: a scheduler check that fails counts as not available
        return False


def _stem_files(d: str, stem: str) -> bool:
    try:
        return any(n == stem or n.startswith(stem + ".") for n in os.listdir(d))
    except OSError:
        return False


def _files_under(p: Path, limit: int) -> List[Path]:
    if not os.path.isdir(p) or os.path.islink(p):
        return [p]
    out: List[Path] = []
    for dirpath, dirnames, filenames in os.walk(p, followlinks=False):
        dirnames[:] = [d for d in dirnames if not d.startswith(".")]
        for n in filenames:
            out.append(Path(dirpath) / n)
            if len(out) >= limit:
                return out
    return out


def in_use(st, items: Sequence[Tuple[Path, str]]) -> Tuple[List[str], bool]:
    """(one line per item a queued or running job uses, whether the job list could be read). An item is in
    use when it is, or holds, a job's working folder that has files of the job's name, when it is one of
    those files (<job>, <job>.*, its log), or when it is (or holds) the input of a queued or running row of
    the folder's databases."""
    root = st.root
    jobs, readable = _active_jobs(st)
    lines: List[str] = []
    hit = set()

    def word(state: Any) -> str:
        return str(state or "").strip().lower() or "queued"
    stems: Dict[str, bool] = {}
    for item, rel in items:
        p = str(item) if os.path.islink(item) else os.path.realpath(str(item))
        for j in jobs:
            w = os.path.realpath(str(root / j["workdir_rel"])) if j["workdir_rel"] else str(root)
            name = str(j.get("name") or "")
            if not name:
                continue
            key = f"{w}\x00{name}"
            if key not in stems:
                stems[key] = _stem_files(w, name)
            if not stems[key]:
                continue
            holds = p == w or w.startswith(p.rstrip(os.sep) + os.sep)
            base = os.path.basename(p)
            own = os.path.dirname(p) == w and (base == name or base.startswith(name + ".")
                                                or base.startswith(f"{name}-{j['id']}"))
            if holds or own:
                lines.append(f"{item.name} is used by job {j['id']} ({word(j.get('state'))}); wait until it ends or "
                             "cancel it")
                hit.add(rel)
                break
    # the folder's databases: inputs of rows still submitted, pending, running or held
    try:
        from .submit import context_dbs, queued_rows
        left = [(i, r) for i, r in items if r not in hit]
        decks: List[Path] = []
        owner: Dict[str, Tuple[Path, str]] = {}
        folders = {root}
        for item, rel in left:
            for f in _files_under(item, MAX_DB_SCAN):
                decks.append(f)
                owner[os.path.realpath(str(f))] = (item, rel)
                owner[str(f)] = (item, rel)
            a = item.parent
            while a != root and root in a.parents:
                folders.add(a)
                a = a.parent
            if os.path.isdir(item) and not os.path.islink(item):
                folders.add(item)
                for k, (dirpath, dirnames, filenames) in enumerate(os.walk(item, followlinks=False)):
                    if k >= MAX_DB_SCAN:
                        break
                    dirnames[:] = [d for d in dirnames if not d.startswith(".")]
                    if "materials.db" in filenames:
                        folders.add(Path(dirpath))
        for r in queued_rows(context_dbs(sorted(folders)), decks) if decks else []:
            inp = r["input"]
            o = owner.get(inp) or owner.get(os.path.realpath(inp))
            if o is None or o[1] in hit:
                continue
            hit.add(o[1])
            lines.append(f"{o[0].name} is used by job {r.get('job_id') or r.get('calc_id')} ({word(r.get('status'))}); "
                         "wait until it ends or cancel it")
    except Exception:  # boundary: a database that cannot be read adds no refusal (sqlite3 reads only)
        pass
    return lines, readable


def _holds_job_files(items: Sequence[Tuple[Path, str]]) -> bool:
    """Whether an item is, or holds, a file a job uses: a job input (a CRYSTAL deck, another code's input suffix,
    ``capabilities.input_suffixes``), a job script, or a job record (a run's ``.mace.json``, a ``materials.db``)."""
    from mace import codes
    from . import filekind
    suffixes = {".d12", ".d3"}
    for name in codes.names():
        try:
            suffixes.update(codes.get(name).capabilities.input_suffixes.values())
        except (codes.UnknownCode, codes.CodeUnavailable):
            continue
    for item, _ in items:
        for f in _files_under(item, MAX_DB_SCAN):
            low = f.name.lower()
            if (f.suffix.lower() in suffixes or filekind.kind_by_name(f.name) == "script" or low.endswith(".mace.json")
                    or low == "materials.db"):
                return True
    return False


def _check_free(st, items: Sequence[Tuple[Path, str]]) -> Optional[str]:
    lines, readable = in_use(st, items)
    if lines:
        raise InUse(lines)
    # the note only where it matters: a moved or trashed item that holds a job's input, script or record
    return None if readable or not _holds_job_files(items) else NO_JOBS_NOTE


# ------------------------------------------------------------------ operations
def list_dirs(st) -> Dict[str, Any]:
    """The served folder's folders as the Explorer walks it: not hidden, not a link, at most its depth."""
    from . import roots as gui_roots
    from .server import MAX_DEPTH, _SKIP_DIRS
    out: List[str] = []
    truncated = False

    def walk(d: str, rel: str, depth: int):
        nonlocal truncated
        try:
            with os.scandir(d) as it:
                entries = sorted((e for e in it), key=lambda e: e.name.lower())
        except OSError:
            return
        for e in entries:
            if len(out) >= MAX_DIRS:
                truncated = True
                return
            name = e.name
            if name.startswith(".") or name in _SKIP_DIRS or gui_roots.credential_component((name,)):
                continue
            try:
                if e.is_symlink() or not e.is_dir(follow_symlinks=False):
                    continue
            except OSError:
                continue
            out.append(rel + name)
            if depth + 1 < MAX_DEPTH:
                walk(e.path, rel + name + "/", depth + 1)
    walk(str(st.root), "", 0)
    return {"dirs": out, "truncated": truncated}


def mkdir(st, dir_rel: Any, name: Any) -> Dict[str, Any]:
    d = dest_dir(st, dir_rel)
    n = _name(name)
    target = d / n
    if os.path.lexists(target):
        raise ValueError(f"{n} already exists in {_where(st, d)}")
    os.mkdir(target)
    return {"created": st.rel(target)}


# ------------------------------------------------------------------ a deck's parent record
def _record_dir(item: Path) -> Optional[Path]:
    """The ``<stem>.handoff`` folder beside the CRYSTAL deck ``item`` when it holds the deck's parent record
    (``parent_run.record_path``; not through a link), else None."""
    from mace.codes import parent_run
    from .code_setup import RECORD_DECKS
    if item.is_symlink() or not item.is_file() or item.suffix.lower() not in RECORD_DECKS:
        return None
    rec = parent_run.record_path(item)
    return rec.parent if not rec.parent.is_symlink() and rec.is_file() else None


def _record_target(st, rec: Optional[Path], target: Path) -> Optional[Path]:
    """Where the parent record folder ``rec`` goes when its deck becomes ``target`` (None: no record, or it stays
    where it is). Refused when that place is taken."""
    from mace.codes import parent_run
    if rec is None:
        return None
    dest = parent_run.record_path(target).parent
    if dest == rec:
        return None
    if os.path.lexists(dest):
        if dest.parent == rec.parent and dest.name.lower() == rec.name.lower() and os.path.samefile(dest, rec):
            return None                    # a change of case only, on a filesystem that ignores case
        raise ValueError(f"{dest.name} already exists in {_where(st, dest.parent)}: it would hold the parent record "
                         f"of {target.name}")
    return dest


def _carry_record(old_deck: Path, new_deck: Path, rel: str, new: str, moved: Dict[str, str]) -> Optional[str]:
    """The parent record of a moved deck written beside it under its new stem (``code_setup.move_records``'s form:
    ``parent_run.copy_record`` names ``parent.path`` from the new folder), the old record removed, and its folder
    when the record was all it held (then named in ``moved``). Returns why it did not move, or None."""
    from mace.codes import parent_run
    src = parent_run.record_path(old_deck)
    try:
        if parent_run.copy_record(old_deck, new_deck) is None:
            return None
        src.unlink()
    except OSError as exc:
        return f"{src.parent.name}: {exc.strerror or exc}"
    try:
        src.parent.rmdir()
    except OSError:
        return None
    moved[posixpath.join(posixpath.dirname(rel), src.parent.name)] = posixpath.join(
        posixpath.dirname(new), parent_run.record_path(new_deck).parent.name)
    return None


def rename(st, path: Any, name: Any) -> Dict[str, Any]:
    from . import trash
    item, rel = source(st, path)
    n = _name(name)
    if n == item.name:
        return {"moved": {}, "note": None}
    _trash_guard(item, trash.config())
    target = item.parent / n
    if os.path.lexists(target) and not (n.lower() == item.name.lower() and os.path.samefile(target, item)):
        raise ValueError(f"{n} already exists in {_where(st, item.parent)}")
    rec = _record_dir(item)
    carry = _record_target(st, rec, target) is not None
    note = _check_free(st, [(item, rel)])
    if os.path.lexists(target):            # a change of case only, on a filesystem that ignores case
        os.rename(item, target)
    else:
        trash.move_path(item, target)
    new = target.relative_to(st.root).as_posix()
    moved = {rel: new}
    why = _carry_record(item, target, rel, new, moved) if carry else None
    if why:
        note = "; ".join(x for x in (note, f"the parent record did not follow ({why})") if x)
    return {"moved": moved, "note": note}


def plan_move(st, paths: Any, to: Any) -> Tuple[List[Tuple[Path, Path, str, str]], Optional[str], int]:
    """Checked moves: ([(source, target, rel, new rel)], the jobs note, bytes crossing a filesystem)."""
    from . import trash
    dest = dest_dir(st, to)
    cfg = trash.config()
    items = _sources(st, paths)
    picked = {item for item, _ in items}
    plans, names, cross = [], set(), 0
    for item, rel in items:
        if item.parent == dest:
            continue                                    # already there (dropped on its own folder)
        _trash_guard(item, cfg)
        if os.path.isdir(item) and not os.path.islink(item):
            real = os.path.realpath(str(item))
            if dest == Path(real) or real in [str(x) for x in dest.parents]:
                raise ValueError(f"{item.name} cannot be moved into itself")
        target = dest / item.name
        if os.path.lexists(target) or item.name in names:
            raise ValueError(f"{item.name} already exists in {_where(st, dest)}")
        names.add(item.name)
        rec = _record_dir(item)
        rec_to = None if rec in picked else _record_target(st, rec, target)
        if rec_to is not None:              # the deck's parent record goes with it
            if rec_to.name in names:
                raise ValueError(f"{rec_to.name} already exists in {_where(st, dest)}: it would hold the parent "
                                 f"record of {target.name}")
            names.add(rec_to.name)
        if not trash.same_filesystem(item, dest):
            cross += trash.measure(item)[0]
        plans.append((item, target, rel, target.relative_to(st.root).as_posix()))
    note = _check_free(st, [(p, r) for p, _, r, _ in plans]) if plans else None
    return plans, note, cross


def carry_with(st, result: Dict[str, Any]) -> Dict[str, Any]:
    """What goes with a renamed or moved file (Rename and Move, one place): its per-document view options
    (docprefs; a folder's files too). Never fails the move it follows. Returns the move's result."""
    if result.get("moved"):
        from . import docprefs
        try:
            docprefs.carry(st.dir_hash, result["moved"])
        except Exception as exc:  # boundary: a locked or unreadable gui-docprefs.json never fails the move it follows
            print(f"mace gui: the view options did not follow the move ({exc})", file=sys.stderr, flush=True)
    return result


def do_move(plans, progress=None) -> Dict[str, Any]:
    from . import trash
    moved, failed = {}, []
    picked = {item for item, _, _, _ in plans}
    for k, (item, target, rel, new) in enumerate(plans):
        rec = _record_dir(item)
        try:
            trash.move_path(item, target, progress=(lambda b, k=k: progress(k, b)) if progress else None)
            moved[rel] = new
        except OSError as exc:
            failed.append({"path": rel, "error": f"{item.name}: {exc.strerror or exc}"})
            continue
        why = _carry_record(item, target, rel, new, moved) if rec is not None and rec not in picked else None
        if why:
            failed.append({"path": posixpath.join(posixpath.dirname(rel), rec.name), "error": why})
    return {"moved": moved, "failed": failed}


def plan_trash(st, paths: Any):
    """Checked items for Move to Trash: ([(item, rel)], the config, the jobs note, bytes crossing a filesystem)."""
    from . import trash
    cfg = trash.config()
    items = _sources(st, paths)
    for item, _ in items:
        _trash_guard(item, cfg)
    note = _check_free(st, items)
    cross = 0
    base = cfg.dir if os.path.isdir(cfg.dir) else next((a for a in cfg.dir.parents if os.path.isdir(a)), cfg.dir)
    for item, _ in items:
        if not trash.same_filesystem(item, base):
            cross += trash.measure(item)[0]
    return items, cfg, note, cross


def do_trash(st, items, cfg, progress=None) -> Dict[str, Any]:
    from . import trash
    ids, trashed, failed = [], [], []
    for k, (item, rel) in enumerate(items):
        try:
            ids.append(trash.put(cfg, item, st.root, rel, progress=(lambda b, k=k: progress(k, b)) if progress else None))
            trashed.append(rel)
        except (OSError, trash.TrashError) as exc:
            failed.append({"path": rel, "error": f"{item.name}: {getattr(exc, 'strerror', None) or exc}"})
    return {"ids": ids, "trashed": trashed, "failed": failed}


def plan_restore(st, ids: Any, as_name: Any = None):
    """Checked restores: ([(id, target, rel)], the config)."""
    from . import trash
    if isinstance(ids, str):
        ids = [ids]
    if not isinstance(ids, list) or not ids:
        raise ValueError("Pick items in the Trash")
    if as_name is not None and len(ids) != 1:
        raise ValueError("Restore one item at a time under a new name")
    cfg = trash.config()
    here = os.path.realpath(str(st.root))
    plans, seen = [], set()
    for iid in ids:
        d = trash.item_dir(cfg, iid)
        m = trash._read_meta(d) or {}
        name = m.get("name") or iid
        if os.path.realpath(str(m.get("root") or "")) != here:
            raise ValueError(f"{name} was trashed from {m.get('root') or 'another folder'}; open that folder "
                             "(File › Open Folder…) to restore it")
        if not os.path.lexists(d / trash.ITEM):
            raise ValueError(f"{name} is not complete (its move was cut short); its original was never removed")
        target = restore_target(st, str(m.get("rel") or ""), as_name)
        if str(target) in seen:
            raise ValueError(f"{target.name} already exists in {_where(st, target.parent)}")
        seen.add(str(target))
        plans.append((iid, target, target.relative_to(st.root).as_posix()))
    return plans, cfg


def do_restore(st, plans, cfg, progress=None) -> Dict[str, Any]:
    from . import trash
    restored, failed = [], []
    for iid, target, rel in plans:
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            trash.take_back(cfg, iid, target, progress=progress)
            restored.append({"id": iid, "path": rel})
        except (OSError, trash.TrashError) as exc:
            failed.append({"id": iid, "error": f"{target.name}: {getattr(exc, 'strerror', None) or exc}"})
    return {"restored": restored, "failed": failed}


def trash_view(st) -> Dict[str, Any]:
    from . import roots as gui_roots
    from . import trash
    cfg = trash.config()
    here = os.path.realpath(str(st.root))
    rows = []
    for m in trash.items(cfg):
        rel = str(m.get("rel") or "")
        if gui_roots.credential_component(Path(rel).parts):
            continue
        rows.append({"id": m["id"], "name": m.get("name") or Path(rel).name, "rel": rel, "root": m.get("root"),
                     "original": m.get("original"), "here": os.path.realpath(str(m.get("root") or "")) == here,
                     "kind": m.get("kind"), "bytes": m.get("bytes"), "files": m.get("files"),
                     "trashed_utc": m.get("trashed_utc"), "host": m.get("host"), "complete": bool(m.get("complete"))})
    return {"items": rows, **cfg.view(), "count": len(rows), "files_total": sum(int(r["files"] or 0) for r in rows),
            "bytes_total": sum(int(r["bytes"] or 0) for r in rows), "jobs_checked": jobs_readable(st),
            "root": str(st.root)}


def empty(st, ids: Any = None) -> Dict[str, Any]:
    from . import trash
    cfg = trash.config()
    if ids is not None and (not isinstance(ids, list) or not ids):
        raise ValueError("Pick items in the Trash")
    return {"deleted": trash.delete(cfg, ids)}


# ------------------------------------------------------------------ the route
def _gen(handler, body: Dict[str, Any]) -> None:
    want = body.get("root_gen", handler.headers.get("X-Mace-Root-Gen"))
    if want is None:
        raise ValueError("root_gen is required (reload the page)")
    if str(want) != str(getattr(handler.state, "root_gen", 0)):
        raise Stale("The folder changed; reload")


def _task(handler, title: str, total: int, job, body):
    from . import tasks as gui_tasks
    st = handler.state

    def run(ctx):
        def progress(k, done):
            ctx.progress(min(0.99, done / max(1, total)), f"{title}: {done / 1048576:.0f} of {total / 1048576:.0f} MB")
        return job(progress)
    t = st.tasks.submit("files", title, "", {}, client=handler.headers.get("X-Mace-Client"), inline=run)
    return gui_tasks.answer(handler, st.tasks, t, gui_tasks.clamp_wait(body.get("wait", 0.3)))


def handle(handler, method: str, route: str, data):
    st = handler.state
    if method == "GET":
        if route == "files/dirs":
            return handler._json(list_dirs(st))
        if route == "files/trash":
            return handler._json(trash_view(st))
        return handler._error(404, f"unknown API route {route}")
    body = data if isinstance(data, dict) else {}
    if route not in POST_ROUTES:
        return handler._error(404, f"unknown API route {route}")
    from . import trash
    try:
        _gen(handler, body)
        if route == "files/mkdir":
            return handler._json(mkdir(st, body.get("dir", ""), body.get("name")))
        if route == "files/rename":
            return handler._json(carry_with(st, rename(st, body.get("path"), body.get("name"))))
        if route == "files/move":
            plans, note, cross = plan_move(st, body.get("paths"), body.get("to", ""))
            if cross > LARGE_BYTES:
                return _task(handler, f"Moving {len(plans)} item{'' if len(plans) == 1 else 's'}", cross,
                             lambda p: carry_with(st, {**do_move(plans, p), "note": note}), body)
            return handler._json(carry_with(st, {**do_move(plans), "note": note}))
        if route == "files/trash" and body.get("measure") is True:
            # Move to Trash's question: what the items hold, nothing moved (links not followed; at most 100,000 files)
            n, size = 0, 0
            for item, _ in _sources(st, body.get("paths")):
                walk = os.walk(item) if item.is_dir() and not item.is_symlink() else [(str(item.parent), [], [item.name])]
                for top, _dirs, names in walk:
                    for name in names:
                        try:
                            size += os.lstat(os.path.join(top, name)).st_size
                        except OSError:
                            continue
                        n += 1
                        if n >= 100_000:
                            return handler._json({"files": n, "bytes": size, "capped": True})
            return handler._json({"files": n, "bytes": size, "capped": False})
        if route == "files/trash":
            items, cfg, note, cross = plan_trash(st, body.get("paths"))
            if cross > LARGE_BYTES:
                return _task(handler, f"Moving {len(items)} item{'' if len(items) == 1 else 's'} to Trash", cross,
                             lambda p: {**do_trash(st, items, cfg, p), "note": note}, body)
            return handler._json({**do_trash(st, items, cfg), "note": note})
        if route == "files/restore":
            plans, cfg = plan_restore(st, body.get("ids"), body.get("as"))
            return handler._json(do_restore(st, plans, cfg))
        if route == "files/trash/empty":
            return handler._json(empty(st, body.get("ids")))
    except InUse as exc:
        return handler._json({"error": str(exc), "in_use": exc.lines, "shown": exc.shown}, 409)
    except Stale as exc:
        return handler._error(409, str(exc))
    except trash.TrashError as exc:
        return handler._error(400, str(exc))
    return handler._error(404, f"unknown API route {route}")
