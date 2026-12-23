"""The databases whose jobs MACE continues by itself.

A ``materials.db`` can come with a folder from anyone. Its rows name job scripts, failed runs to submit again and
workflows whose plan and scripts lie beside it, so MACE continues them by itself (a drain, a recovery, the next
workflow step) only in a database on this user's own list: one this user's MACE created, one that was in the user's
queue registry when the list was first made, or one the user allowed (a question in a terminal, ``mace queue trust``).
Elsewhere the user's own jobs are submitted and recorded, and nothing else happens.

An entry holds the workflows this user started in the database: a plan that came with a folder is not followed because
MACE made a new database beside it. It also holds the file's inode and a random number that MACE wrote into the
database (``mark``), so another file put at the same path, or copied over it, is asked about again; a link to a
database is not that database. A no is kept for the folder. Beside them stand the digests of the plans and templates
MACE wrote for the user in such a folder (``wrote``) and of the plans the user allowed.
Job scripts (``<input>.sh``) are known by their content (``SCRIPTS``, beside the list): ``unwritten_scripts``.
The list is ``trusted_databases.json`` in MACE's config folder (``MACE_QUEUE_STATE_DIR`` when that is set), and
only the user can read or write it; a list that cannot be read, or that others can write, trusts nothing.
"""
from __future__ import annotations

import contextlib
import contextvars
import hashlib
import json
import os
import secrets
import shlex
import sqlite3
import stat
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from mace.utils import links
from mace.utils.links import CONTEXT

NAME = "trusted_databases.json"
SCRIPTS = "job_scripts.txt"      # one digest a line: a job script MACE wrote, or one it named in a folder
#: said when workflow_scripts/ holds scripts of a workflow this user did not start (also in the GUI's Submit preview)
TEMPLATES_LINE = ("MACE writes the job scripts with its own templates: the ones in {} are not from a workflow you "
                  "started.")
# a preview's own list (``preview_list``): the GUI's Submit and workflow previews run MACE on a copy of the folder
PREVIEW_ENV = "MACE_PREVIEW_TRUST"


class Unusable(Exception):
    """The list cannot be read or written; the text says why."""


def list_path(env=None) -> Path:
    env = os.environ if env is None else env
    if env.get(PREVIEW_ENV):
        return Path(env[PREVIEW_ENV])
    base = (env.get("MACE_QUEUE_STATE_DIR") or env.get("MACE_CONFIG_DIR") or os.path.join(
        env.get("XDG_CONFIG_HOME") or os.path.join(env.get("HOME") or str(Path.home()), ".config"), "mace"))
    return Path(base) / NAME


def _key(db) -> str:
    return str(links.in_folder(db))


def _inode(path) -> Optional[int]:
    try:
        return os.stat(path).st_ino
    except OSError:
        return None


def shown(path) -> str:
    """A path as one printable line (a folder's name can hold control characters)."""
    return "".join(c if c.isprintable() else "?" for c in str(path))


# ------------------------------------------------------------------ the list
def _read(path: Path) -> Optional[Dict[str, Any]]:
    """The list's entries; None when there is no list yet."""
    try:
        fd = os.open(path, os.O_RDONLY)
    except FileNotFoundError:
        return None
    except OSError as e:
        raise Unusable(f"it cannot be read: {e.strerror}")
    with os.fdopen(fd) as f:
        st = os.fstat(f.fileno())
        if st.st_uid != os.getuid() or st.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
            raise Unusable("other users can write it")
        try:
            dbs = json.load(f)["dbs"]
            return {k: e for k, e in dbs.items() if isinstance(e, dict)}
        except (ValueError, KeyError, TypeError, AttributeError, OSError):
            raise Unusable("it is damaged")


def _change(fn: Callable[[Dict[str, Any]], Any], env=None) -> None:
    """Change the list under its lock; the first change makes it, from the queue registry."""
    from mace.queue import budget
    path = list_path(env)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with budget._file_lock(path):
            dbs = _read(path)
            if dbs is None:
                dbs = _taken_over(env)
            fn(dbs)
            for k in [k for k in dbs if not os.path.exists(k) and (dbs[k].get("inode") or dbs[k].get("sha256"))]:
                if os.path.isdir(os.path.dirname(os.path.dirname(k))):      # (a file system that is away keeps its own)
                    del dbs[k]
            tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w") as f:
                json.dump({"dbs": dbs}, f, indent=1, sort_keys=True)
            os.replace(tmp, path)
    except OSError as e:
        raise Unusable(f"it cannot be written: {e.strerror}")


def _entries(env=None) -> Dict[str, Any]:
    dbs = _read(list_path(env))
    if dbs is None:
        _change(lambda d: None, env)
        dbs = _read(list_path(env)) or {}
    return dbs


def _taken_over(env=None) -> Dict[str, Any]:
    """The first list: the databases of the queue registry, which an earlier MACE continued by itself."""
    from mace.queue import budget
    out = {}
    for k, e in (budget._registry(env).get("dbs") or {}).items():
        if _inode(k) is not None:
            out[k] = dict(_entry(k, "in use before the list was made",
                                 (e.get("workflows") if isinstance(e, dict) else ()) or ()), unsaid=True)
    return out


def _entry(db: str, why: str, workflows: Iterable[str] = ()) -> Dict[str, Any]:
    return {"inode": _inode(db), "since": datetime.now().isoformat(timespec="seconds"), "why": why,
            "workflows": sorted(set(map(str, workflows)) | _workflows_here(db))}


def _workflows_here(db: str) -> set:
    """The workflows a database holds rows of, and those whose plan lies beside it."""
    found, folder = set(), Path(db).parent
    if folder.name.startswith(CONTEXT):
        found.add(folder.name[len(CONTEXT):])
        folder = folder.parent
    else:
        found |= {"workflow_" + p.stem[len("workflow_plan_"):]
                  for p in folder.glob("workflow_configs/workflow_plan_*.json")}
    try:
        with contextlib.closing(sqlite3.connect(f"{Path(db).as_uri()}?mode=ro", uri=True, timeout=10)) as conn:
            for (text,) in conn.execute("SELECT settings_json FROM calculations WHERE settings_json LIKE '%workflow_id%'"):
                with contextlib.suppress(ValueError, AttributeError):
                    wid = json.loads(text).get("workflow_id")
                    if isinstance(wid, str) and wid:
                        found.add(wid)
    except (sqlite3.Error, ValueError):
        pass
    return found


# ------------------------------------------------------------------ questions of the code
def trusted(db, workflow_id: Optional[str] = None, env=None) -> bool:
    """MACE may continue the jobs of ``db`` by itself (with ``workflow_id``: those of that workflow)."""
    key = _key(db)
    try:
        e = _entries(env).get(key)
    except Unusable:
        return False
    return bool(e and not e.get("refused") and e.get("inode") and e["inode"] == _inode(key)
                and (not workflow_id or workflow_id in (e.get("workflows") or ()))
                and (not e.get("id") or _id_in(key) in (e["id"], None)))


_IDS: Dict[str, Tuple] = {}


def _id_in(db: str) -> Optional[int]:
    """The number in the database's header (``PRAGMA application_id``; 0: none); None when it cannot be read now."""
    def stamp():
        return tuple((s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns) for p in (db, f"{db}-wal")
                     if os.path.exists(p) for s in [os.stat(p)])
    try:
        now = stamp()
        if _IDS.get(db, (None,))[0] == now:
            return _IDS[db][1]
        with contextlib.closing(sqlite3.connect(f"{Path(db).as_uri()}?mode=ro", uri=True, timeout=10)) as conn:
            found = conn.execute("PRAGMA application_id").fetchone()[0]
    except (sqlite3.Error, OSError, ValueError):
        try:            # (a folder that cannot be written: SQLite opens no WAL database there)
            with open(db, "rb") as f:
                head = f.read(72)
        except OSError:
            return None
        if os.path.exists(f"{db}-wal") or len(head) < 72 or not head.startswith(b"SQLite format 3\0"):
            return None
        return int.from_bytes(head[68:72], "big", signed=True)
    _IDS[db] = (now, found)
    return found


def mark(db, env=None) -> None:
    """Give a trusted database a random number of its own, once, and keep it on the list: another database copied over
    the file keeps the file's inode, but not this number. A database that has one keeps it (users can share it); one
    that cannot be written now is marked at a later open. An older MACE does not look at the number."""
    key = _key(db)
    try:
        if (_entries(env).get(key) or {}).get("id") or not trusted(key, env=env):
            return
    except Unusable:
        return
    found = _id_in(key)
    if found == 0 and os.access(key, os.W_OK):
        from mace.database import dbsafety
        try:
            with dbsafety.write_guard(key), contextlib.closing(dbsafety.connect_rw(key, timeout=2)) as conn:
                with dbsafety.immediate(conn):
                    found = conn.execute("PRAGMA application_id").fetchone()[0]
                    if not found:
                        found = secrets.randbelow(2**31 - 1) + 1
                        conn.execute(f"PRAGMA application_id = {found}")
        except (sqlite3.Error, OSError):
            return
    if found:
        here = _inode(key)

        def put(dbs):
            if (dbs.get(key) or {}).get("inode") == here:
                dbs[key]["id"] = found
        _quietly(put, env)


def _said_no(root, env=None) -> bool:
    """The user said no in this folder, for any database of it. Asked again when another file took the database's place,
    or another folder this one's."""
    root = Path(root).resolve()
    try:
        mine = {k: e for k, e in _entries(env).items() if e.get("refused") and _root(k) == root}
    except Unusable:
        return False
    return any(e["inode"] == _inode(k) if e.get("inode") else e.get("folder") == _inode(root) for k, e in mine.items())


def own_workflow_folder(root, env=None) -> bool:
    """This user started or planned a workflow in ``root``: its ``workflow_scripts/`` are MACE's own copies."""
    root = Path(root).resolve()
    try:
        entries = _entries(env)
    except Unusable:
        return False
    here = _inode(root)
    return any((e.get("workflows") and trusted(k, env=env)) or (here and e.get("planned") == here)
               for k, e in entries.items() if root in (Path(k).parent, _root(k)))


def command(db) -> str:
    """The command that allows ``db``, with its folder filled in."""
    p = Path(_key(db))
    where = p.parent.parent if p.parent.name.startswith(CONTEXT) else p.parent if p.name == "materials.db" else p
    return f"mace queue trust {shlex.quote(str(where))}"


def why_not(env=None) -> Optional[str]:
    """Why the list itself cannot be used, or None."""
    try:
        _entries(env)
    except Unusable as e:
        return str(e)
    return None


def line(db, env=None, workflow_id: Optional[str] = None) -> str:
    """The one line of every command and view for a database that is not on the list, or for a workflow in it that
    this user did not start."""
    bad = why_not(env)
    if bad:
        return (f"MACE does not continue jobs by itself: your list of trusted databases cannot be used ({bad}). Repair or "
                f"delete {shown(list_path(env))}, and MACE asks again.")
    if workflow_id and trusted(db, env=env):
        return (f"MACE does not continue {shown(workflow_id)} by itself: you did not start this workflow. To allow it: "
                f"{shown(command(db))}")
    return (f"MACE does not continue the jobs of {shown(_key(db))} by itself: it is not on your list of trusted "
            f"databases. To allow it: {shown(command(db))}")


# ------------------------------------------------------------------ asked where a job is submitted
_ASKED: contextvars.ContextVar = contextvars.ContextVar("mace_user_asked", default=False)
_FOR: contextvars.ContextVar = contextvars.ContextVar("mace_acting_for", default=None)


@contextlib.contextmanager
def user_asked():
    """The jobs submitted inside are the user's own request of this moment (``mace submit``, a workflow started). Never
    set by a step MACE takes by itself: without it a job of a database goes out only when the database is trusted."""
    tok = _ASKED.set(True)
    try:
        yield
    finally:
        _ASKED.reset(tok)


@contextlib.contextmanager
def acting_for(db, workflow_id: Optional[str] = None):
    """What happens inside comes from a row of ``db`` (a submission that has no ``budget.row`` of its own)."""
    tok = _FOR.set((str(db), workflow_id))
    try:
        yield
    finally:
        _FOR.reset(tok)


def refusal(env=None) -> Optional[str]:
    """Why the submission about to be made is not allowed, or None: asked by every function of MACE that runs sbatch or
    a backend's submit. A submission outside every database is the user's own command."""
    if _ASKED.get():
        return None
    from mace.queue import budget
    ref = budget.current_row()
    db, wid = (ref.db_path, budget.workflow_of(ref)) if ref is not None else _FOR.get() or (None, None)
    return None if db is None or trusted(db, wid, env) else line(db, env, wid)


_WROTE: Dict[str, str] = {}


def _digest(path) -> Optional[str]:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


def wrote(paths: Iterable, root=None, env=None) -> None:
    """This MACE just wrote a workflow's plan and job script templates in ``root``. In a folder that holds files of a
    workflow this user did not start, the list keeps their digests, so the command that launches the plan later knows
    them from the ones that came with the folder. Without ``root``: a file of this command only."""
    new = {_key(p): d for p in paths for d in [_digest(p)] if d}
    _WROTE.update(new)
    if new and root is not None and not own_workflow_folder(root, env):
        when = datetime.now().isoformat(timespec="seconds")
        _quietly(lambda dbs: dbs.update({k: {"sha256": d, "since": when, "why": "written by your MACE"}
                                         for k, d in new.items()}), env)


def written_here(path, env=None, data: Optional[bytes] = None) -> bool:
    """``path`` (or ``data``, what the caller read there) is, byte for byte, a plan or template that this user's MACE
    wrote there, or a plan the user allowed."""
    key, now = _key(path), _digest(path) if data is None else hashlib.sha256(data).hexdigest()
    if now is None or _WROTE.get(key) == now:
        return now is not None
    try:
        return (_entries(env).get(key) or {}).get("sha256") == now
    except Unusable:
        return False


def plan_refusal(plan_file, db, env=None) -> str:
    path = links.in_folder(plan_file)
    how = command(db) if path.parent.name == "workflow_configs" else f"mace queue trust {shlex.quote(str(path))}"
    return (f"MACE does not run {shown(path)}: your MACE did not write it, an earlier MACE wrote it, or it changed since; "
            f"a plan names programs and job scripts. To allow it: {shown(how)}")


def plan_problem(plan_file, root, db, data: Optional[bytes] = None, *, out=print, ask=input, env=None) -> Optional[str]:
    """Why the plan does not start in the folder ``root``, or None. Asked before anything of the plan is used, written
    or recorded: its copy in ``workflow_configs/`` would pass for the user's own. A plan starts when this user's MACE
    wrote it, when it lies in the ``workflow_configs/`` of a folder where this user started or allowed a workflow, or
    after a yes: for the folder when the plan lies in its ``workflow_configs/``, else for this file as it is now."""
    if written_here(plan_file, env, data):
        return None
    path, root = links.in_folder(plan_file), Path(root).resolve()
    came = path.parent == root / "workflow_configs"
    if path.parent.name == "workflow_configs" and own_workflow_folder(path.parent.parent, env):
        return None         # (also started from another folder)
    if came and not trusted(root / "materials.db", env=env):
        if consent(root / "materials.db", out=out, ask=ask, env=env, say=False) and own_workflow_folder(root, env):
            return None
    elif ask_first():       # (a database of the user's own beside a plan that came: MACE may have made it just now)
        out(f"Your MACE did not write this plan: {shown(path)}")
        out("  A plan names programs and job scripts, which then run under your account.")
        with contextlib.suppress(EOFError, Unusable):
            if ask("  Run it? [y/N] ").strip().lower() in ("y", "yes"):
                allow_plan(path, env, data)
                return None
    return plan_refusal(path, db, env)


def allow_plan(plan_file, env=None, data: Optional[bytes] = None) -> None:
    """The user allows this plan as it is now; a changed one is asked about again."""
    key, now = _key(plan_file), _digest(plan_file) if data is None else hashlib.sha256(data).hexdigest()
    _change(lambda dbs: dbs.__setitem__(key, {"sha256": now, "why": "allowed by you",
                                              "since": datetime.now().isoformat(timespec="seconds")}), env)


def may_run(script, db, env=None) -> bool:
    """``script`` may run on this machine as a job script generator: MACE's own template, one it wrote for a plan of this
    user, or one of a folder where this user started or allowed a workflow, in a database MACE continues by itself. A
    database alone is no reason: MACE makes one beside whatever scripts a folder came with. A job script beside an input
    never runs here: it goes to the scheduler."""
    path = links.in_folder(script)
    if path.resolve().is_relative_to(Path(__file__).resolve().parents[1] / "submission") or written_here(path, env):
        return True
    ok = trusted(db, env=env) and not path.is_symlink() and any(own_workflow_folder(p, env) for p in path.parents)
    if not ok:
        from mace.queue import budget
        why = (f"MACE does not run {shown(path)}: your MACE did not write it, or an earlier MACE wrote it. To allow it: "
               f"{shown(command(db))}")
        print(why)
        budget._set_last(budget.Outcome("failed", message=why, returncode=1))      # (mace submit names it)
    return ok


# ------------------------------------------------------------------ the job scripts beside the inputs
def _scripts_path(env=None) -> Path:
    return list_path(env).with_name(SCRIPTS)


_READ: Dict[Tuple, frozenset] = {}


def _known_scripts(env=None) -> frozenset:
    """The digests MACE noted; empty when there are none, or when another user can write the file."""
    try:
        with open(_scripts_path(env)) as f:
            st = os.fstat(f.fileno())
            if st.st_uid != os.getuid() or st.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
                return frozenset()
            now = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)
            if now not in _READ:
                _READ.clear()
                _READ[now] = frozenset(f.read().split())
            return _READ[now]
    except (OSError, ValueError):
        return frozenset()


def _note(marks: Iterable[str], env=None) -> None:
    from mace.queue import budget
    path = _scripts_path(env)
    new = sorted(set(marks) - _known_scripts(env))
    if not new:
        return
    with contextlib.suppress(OSError):
        path.parent.mkdir(parents=True, exist_ok=True)
        with budget._file_lock(path):
            if os.path.exists(path) and os.path.getsize(path) > SCRIPTS_MAX:       # the older half goes
                kept = path.read_text().split()
                tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
                with os.fdopen(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
                    f.write("\n".join(kept[len(kept) // 2:]) + "\n")
                os.replace(tmp, path)
            with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600), "w") as f:
                f.write("\n".join(new) + "\n")


SCRIPTS_MAX = 8 << 20


def _named(digest: str, folder) -> str:
    """The mark of a script that MACE named in ``folder``."""
    return hashlib.sha256(f"{digest} {Path(folder).resolve()}".encode()).hexdigest()


def wrote_script(path, env=None) -> None:
    """This MACE just wrote the job script at ``path``. Known by its content, so also in a folder renamed or copied."""
    digest = _digest(path)
    if digest:
        _note([digest], env)


@contextlib.contextmanager
def editing(path, env=None):
    """MACE changes some lines of an existing job script inside: it stays as known as it was."""
    before, known = _digest(path), _known_scripts(env)
    yield
    after = _digest(path)
    if before and after and after != before:
        folder = Path(path).parent
        if _named(before, folder) in _NAMED:
            _NAMED.add(_named(after, folder))
        _note(([after] if before in known else [])
              + ([_named(after, folder)] if _named(before, folder) in known else []), env)


def _project_above(folder: Path, env=None) -> Optional[Path]:
    """The project of someone else that ``folder`` lies in: the nearest folder above it with a database or a workflow's
    files, when they are not known as this user's. Not looked for in the home folder, in one that everyone can write to
    (a scratch root: anyone could put a database there), or above these."""
    home = Path(os.path.expanduser("~")).resolve()
    for above in folder.parents:
        with contextlib.suppress(OSError):
            if above in (home, Path(above.anchor)) or os.stat(above).st_mode & stat.S_IWOTH:
                return None
        if unknown_folder(above, env):
            return above
        if os.path.lexists(above / "materials.db") or own_workflow_folder(above, env):
            return None
    return None


def standing(folder, cwd=None, env=None) -> Tuple[str, Path]:
    """What the user's list says of a folder, and the folder that decides: ``own`` (this user's), ``refused`` (a no is
    kept, here or for a folder above), ``unknown`` (a database or a workflow's files MACE does not know as this user's,
    here or in the project that the folder lies in) or ``unmarked`` (nothing marks it, nor ``cwd``, the folder of the
    command; an own ``cwd`` counts for the folders below it). A project of the user's own above does not vouch for the folder."""
    folder = Path(folder).resolve()
    if trusted(folder / "materials.db", env=env):
        return "own", folder
    unknown = unknown_folder(folder, env)
    if not unknown and own_workflow_folder(folder, env):
        return "own", folder
    if unknown or _said_no(folder, env):
        return "refused" if _said_no(folder, env) else "unknown", folder
    for above in folder.parents:
        if _said_no(above, env) and not trusted(above / "materials.db", env=env):
            return "refused", above
    above = _project_above(folder, env)
    if above:
        return "unknown", above
    if cwd is not None and Path(cwd).resolve() != folder:
        kind, where = standing(cwd, env=env)
        if kind != "own" or Path(cwd).resolve() in folder.parents:      # (an own folder says nothing of one elsewhere)
            return kind, where
    return "unmarked", folder


def unwritten_scripts(scripts: Iterable, cwd=None, env=None) -> Dict[str, Any]:
    """The job scripts that would go out as they are and that MACE did not write for this user, by what becomes of
    them: ``ask`` ({folder: [script]}, a folder whose own question covers them), ``refused`` (the same, after a no) and
    ``named`` ([script]: submitted, and named once per folder and content)."""
    out: Dict[str, Any] = {"ask": {}, "refused": {}, "named": []}
    known, seen = _known_scripts(env), {}
    for script in map(Path, scripts):
        digest = _digest(script)
        if digest is None or digest in known:
            continue
        folder = script.parent.resolve()
        if folder not in seen:
            seen[folder] = standing(folder, cwd, env)
        kind, where = seen[folder]
        if kind in ("refused", "unknown"):
            out["ask" if kind == "unknown" else "refused"].setdefault(where, []).append(script)
        elif kind == "unmarked" and _named(digest, folder) not in known:
            out["named"].append(script)
    return out


def _few(scripts) -> str:
    names = [shown(Path(s).name) for s in scripts]
    return ", ".join(names[:3]) + (f" and {len(names) - 3} more" if len(names) > 3 else "")


def named_line(scripts) -> str:
    one = len(scripts) == 1
    return (f"Your MACE did not write {_few(scripts)}: submitted as {'it is' if one else 'they are'} "
            f"(--overwrite-sh writes {'a new one' if one else 'new ones'}).")


def scripts_refusal(folder, scripts, env=None) -> str:
    one = len(scripts) == 1
    if why_not(env):
        return f"MACE does not submit {_few(scripts)}. {line(Path(folder) / 'materials.db', env)}"
    return (f"MACE does not submit {_few(scripts)}: your MACE did not write {'it' if one else 'them'}, and you have not "
            f"allowed the folder {shown(folder)}. Nothing was submitted. To let MACE write its own: "
            f"add --overwrite-sh. To allow the folder: {shown(command(Path(folder) / 'materials.db'))}")


def scripts_problem(scripts: Iterable, cwd=None, *, out=print, ask=input, env=None) -> Optional[str]:
    """Before anything is written, recorded or submitted: why the job scripts beside the inputs do not go out as they
    are, or None. In a folder that came from someone else its own question covers them (``consent``)."""
    found = unwritten_scripts(scripts, cwd, env)
    for folder, those in found["ask"].items():
        if found["refused"] or not ask_first() or not consent(folder / "materials.db", out=out, ask=ask, env=env,
                                                              say=False, scripts=those):
            return scripts_refusal(folder, those, env)
    for folder, those in found["refused"].items():
        return scripts_refusal(folder, those, env)
    if found["named"]:
        out(named_line(found["named"]))
        _NAMED.update(_named(_digest(s), s.parent) for s in found["named"])
    return None


_NAMED: set = set()


def went_out(env=None) -> None:
    """A job was submitted: the scripts this command named are not named again. (One that stopped names them again.)"""
    if _NAMED:
        marks = list(_NAMED)
        _NAMED.clear()
        _note(marks, env)


#: the files beside an input that its job reads; a link at any other of its names would be written through
_READ_BY_A_JOB = (".d12", ".d3", ".sh", ".f20", ".ext", ".f28", ".f29", ".gui", ".cif")


def linked_outputs(inputs: Iterable, cwd=None, env=None) -> Optional[str]:
    """Why the inputs are not run, or None: in a folder that is not known as the user's own, a file that the job writes
    beside its input (``<name>.out``, ...) is a link. A .d3's ``.f9`` is its input, often a link the user made."""
    seen: Dict[Path, List[str]] = {}         # the links of each folder that is not the user's own
    for inp in map(Path, inputs):
        folder = inp.parent
        if folder not in seen:
            seen[folder] = []
            with contextlib.suppress(OSError):
                seen[folder] = sorted(e.name for e in os.scandir(folder) if e.is_symlink())
            if seen[folder] and standing(folder, cwd, env)[0] == "own":
                seen[folder] = []
        if not seen[folder]:
            continue
        from mace import codes
        name = inp.stem
        if inp.suffix in (".d12", ".d3"):
            reads = _READ_BY_A_JOB + ((".f9",) if inp.suffix == ".d3" else ())
            for link in seen[folder]:
                if not link.endswith(reads) and (link.startswith(f"{name}.") or link == f".{name}.scratch"
                                                 or (link.startswith(f"{name}_") and link.endswith(".DAT"))):
                    return f"{links.refusal(folder / link)}. Nothing was submitted."
        else:
            backend = codes.for_input(inp)
            why = backend is not None and links.refusal(backend.output_for(inp))
            if why:
                return f"{why}. Nothing was submitted."
    return None


def linked_folders(root, *, out=print, ask=input, env=None) -> Optional[str]:
    """Why MACE makes no workflow in ``root``, or None: one of a workflow's folders there is a link (a user's own
    ``workflow_outputs`` on another disk, or one that came with the folder), and the user has not allowed the folder.
    Never asks with ``ask`` None (the GUI's server)."""
    linked = [p for p in Path(root).glob("*") if p.is_symlink() and p.name.startswith("workflow_")] \
        + [p for p in Path(root).glob(CONTEXT + "*") if p.is_symlink()]
    if not linked or own_workflow_folder(root, env):
        return None
    db = Path(root) / "materials.db"
    if ask and ask_first() and trusted(db, env=env):
        out(f"{shown(linked[0])} is a symbolic link to {shown(os.path.realpath(linked[0]))}")
        with contextlib.suppress(EOFError, Unusable):
            if ask("  Write the workflow's files there? [y/N] ").strip().lower() in ("y", "yes"):
                grant(db, env)
                return None
    elif ask and ask_first() and consent(db, out=out, ask=ask, env=env, say=False):
        return None
    return f"{links.refusal(linked[0])}. To allow the folder: {shown(command(db))}"


def linked_db(db, env=None) -> Optional[str]:
    """Why MACE does not record in ``db``, or None: it is a link that this user has not allowed."""
    if not os.path.islink(_key(db)) or trusted(db, env=env):
        return None
    return f"{links.refusal(_key(db))}. To allow it: {shown(command(db))}"


def unknown_folder(folder, env=None) -> bool:
    """What lies in ``folder`` came with it: a database MACE does not continue by itself, or a workflow's files of
    another user or place."""
    db = Path(folder) / "materials.db"
    return not (_mine(db, env) if is_new(db) else trusted(db, env=env))


_SAID = set()


def may_continue(db, workflow_id: Optional[str] = None, out=print, env=None) -> bool:
    """``trusted``, for a step that MACE takes by itself: the first no of this process per database prints ``line``."""
    if trusted(db, workflow_id, env):
        return True
    key = (_key(db), workflow_id if trusted(db, env=env) else None)
    if key not in _SAID:
        _SAID.add(key)
        out(line(db, env, workflow_id))
    return False


# ------------------------------------------------------------------ changes
def _quietly(fn, env=None) -> None:
    with contextlib.suppress(Unusable):
        _change(fn, env)


def is_new(db) -> bool:
    """No database at ``db`` yet, nor the files SQLite would read into a new one, nor a link to one elsewhere."""
    if os.path.islink(db):
        return False
    try:
        if os.stat(db).st_size:
            return False
    except OSError:
        pass
    return not any(os.path.exists(f"{db}{x}") for x in ("-wal", "-journal"))


def _root(db) -> Path:
    """The project folder of a database: the one that holds its ``.mace_context_*`` folder, for a workflow's own."""
    folder = Path(_key(db)).parent
    return folder.parent if folder.name.startswith(CONTEXT) else folder


def holds_workflow(root) -> bool:
    """A workflow's files lie in the folder: its plans, scripts, runs or database, or a link in their place."""
    with contextlib.suppress(OSError):
        for p in Path(root).iterdir():
            if p.name.startswith(CONTEXT) or (p.name.startswith("workflow_")
                                              and (p.is_symlink() or (p.is_dir() and any(p.iterdir())))):
                return True
    return False


def _mine(db, env=None) -> bool:
    """A database MACE makes at ``db`` is this user's own: nothing of a workflow came with the folder."""
    root = _root(db)
    return own_workflow_folder(root, env) or not holds_workflow(root)


def planned(root, env=None) -> None:
    """MACE is about to write a workflow's folders in ``root``. Noted when none are there: the databases it makes for
    them later are then this user's own, as long as it is the same folder (``planned`` is its inode)."""
    key, here = _key(Path(root) / "materials.db"), _inode(root)
    if holds_workflow(root) or own_workflow_folder(root, env):
        return
    if is_new(key):
        _quietly(lambda dbs: dbs.setdefault(key, {"inode": None, "planned": here, "why": "made by your MACE",
                                                  "workflows": []}), env)
    elif trusted(key, env=env):
        _quietly(lambda dbs: dbs[key].__setitem__("planned", here), env)


def created(db, env=None) -> None:
    """This MACE just made the file at ``db`` (``is_new`` and ``_mine`` were true before)."""
    key = _key(db)

    # a workflow in shared mode was started in the folder's materials.db; its first job makes the context's database
    wid = Path(key).parent.name[len(CONTEXT):] if Path(key).parent.name.startswith(CONTEXT) else None

    def put(dbs):
        old = dbs.get(key) or {}
        wids = set(() if old.get("inode") else old.get("workflows") or ())
        if wid and trusted(_root(key) / "materials.db", wid, env):
            wids.add(wid)
        dbs[key] = {"inode": _inode(key), "since": datetime.now().isoformat(timespec="seconds"),
                    "why": "made by your MACE", "workflows": sorted(wids)}
        if old.get("planned"):
            dbs[key]["planned"] = old["planned"]
    _quietly(put, env)


def make(db, env=None) -> None:
    """Create the empty file of a database that is not there yet; it is this user's own when ``_mine`` says so."""
    if is_new(db):
        mine = _mine(db, env)
        Path(db).touch()
        if mine:
            created(db, env)


def started(db, workflow_id: str, env=None) -> None:
    """This user starts ``workflow_id``, which records in ``db`` (a database made a moment later counts too)."""
    key = _key(db)
    if is_new(key):
        if _mine(key, env):
            _quietly(lambda dbs: dbs.__setitem__(key, dict(dbs.get(key) or {}, inode=None, planned=_inode(_root(key)),
                                                           why="made by your MACE", workflows=[workflow_id])), env)
    elif trusted(key, env=env) and not trusted(key, workflow_id, env):
        _quietly(lambda dbs: dbs[key].__setitem__("workflows", sorted({*(dbs[key].get("workflows") or ()), workflow_id})),
                 env)


def grant(db, env=None) -> None:
    key, root = _key(db), _root(_key(db))
    if os.path.islink(key) and not os.path.exists(key):         # a link to a database that is still to be made
        with contextlib.suppress(OSError):
            Path(key).touch()

    def yes(dbs, entry):
        for k in [k for k, e in dbs.items() if e.get("refused") and _root(k) == root]:      # the folder's no is over
            del dbs[k]
        dbs[key] = entry
        real = str(Path(key).resolve())
        if real != key:             # its jobs are kept in the queue by the file the link leads to
            dbs[real] = _entry(real, "allowed by you", (dbs.get(real) or {}).get("workflows") or ())
    if is_new(key):         # asked before MACE makes it (a workflow's own database): the folder is allowed until then
        here = _inode(_root(key))
        _change(lambda dbs: yes(dbs, {"inode": None, "planned": here, "why": "allowed by you", "workflows": []}), env)
        return
    _IDS.pop(key, None)
    more = {"planned": _inode(_root(key))} if holds_workflow(_root(key)) else {}      # (its scripts too: the question says so)
    _change(lambda dbs: yes(dbs, {**_entry(key, "allowed by you", (dbs.get(key) or {}).get("workflows") or ()), **more}),
            env)
    mark(key, env)


def preview_list(root, copy, path) -> Dict[str, str]:
    """The variables of a preview that runs MACE on ``copy``, a copy of the folder ``root``: a list of its own at
    ``path``, where a copied database is as trusted as its original. A folder where this user started or planned a
    workflow stays that when its database was not copied."""
    root, copy = Path(root).resolve(), Path(copy).resolve()
    dbs = {}
    with contextlib.suppress(Unusable):
        for k, e in _entries().items():
            if not Path(k).is_relative_to(root):
                continue
            there = copy / Path(k).relative_to(root)
            if e.get("refused"):
                if _said_no(_root(k)):
                    dbs[str(there)] = dict(e, inode=_inode(there), folder=_inode(_root(there)))
                continue
            own = own_workflow_folder(_root(k)) and {"planned": _inode(_root(there))}
            if there.is_file() and trusted(k):
                dbs[str(there)] = dict(e, inode=_inode(there), id=None, **(own or {}))
            elif own and not there.exists():
                dbs[str(there)] = dict(e, inode=None, **own)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump({"dbs": dbs}, f)
    marks = sorted(_known_scripts())
    with os.fdopen(os.open(Path(path).with_name(SCRIPTS), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
        f.write("\n".join(marks) + "\n")
    return {PREVIEW_ENV: str(path)}


def _refuse(db, env=None) -> None:
    key = _key(db)
    _quietly(lambda dbs: dbs.__setitem__(key, {"inode": _inode(key), "refused": True, "folder": _inode(_root(key)),
                                               "since": datetime.now().isoformat(timespec="seconds")}), env)


def ask_first() -> bool:
    """There is a terminal to ask in."""
    return all(f is not None and f.isatty() for f in (sys.stdin, sys.stdout))


def consent(db, workflow_id: Optional[str] = None, *, out=print, ask=input, env=None, say: bool = True,
            scripts: Iterable = ()) -> bool:
    """Before a tracked action of the user in ``db``: True when MACE may continue its jobs. In a terminal the user is
    asked once per folder; otherwise, and after a no, the line of ``line`` is printed (not without ``say``). ``scripts``:
    the job scripts beside the inputs that the answer decides about now."""
    key = _key(db)
    say_taken_over(out, env)
    if trusted(key, workflow_id, env) or (is_new(key) and _mine(key, env)):
        return True
    try:
        if ask_first() and not _said_no(_root(key), env):
            owner = _owner(key)
            out(f"MACE has not worked in this database for you before: {shown(key)}" + (f" (owner: {owner})" if owner else ""))
            out("  If you allow it, MACE continues its jobs by itself, under your account: it submits held jobs, submits "
                "failed ones again and runs the next workflow steps, with the job scripts in the folder. Anyone who can "
                "write to this database could then start jobs under your account.")
            if scripts:
                out(f"  Your MACE did not write {_few(scripts)}: if you allow it, submitted as "
                    + ("it is." if len(scripts) == 1 else "they are."))
            out("  If not, the jobs you submit yourself still run and are recorded, with job scripts that MACE writes. You "
                "can allow it later: " + shown(command(key)))
            try:
                yes = ask("  Allow it? [y/N] ").strip().lower() in ("y", "yes")
            except EOFError:
                yes = False
            if yes:
                grant(key, env)
                return True
            _refuse(key, env)
    except Unusable:
        pass
    if say:
        out(line(key, env, workflow_id))
    return False


def say_taken_over(out=print, env=None) -> None:
    """Once, in a terminal: the databases put on the first list because an earlier MACE worked in them."""
    if not ask_first():
        return
    try:
        new = sorted(k for k, e in _entries(env).items() if e.get("unsaid"))
        if not new:
            return
        _change(lambda dbs: [e.pop("unsaid", None) for e in dbs.values()], env)
    except Unusable:
        return
    out(f"MACE goes on with the jobs of {len(new)} database{'' if len(new) == 1 else 's'} it already worked in for you:")
    for k in new[:5]:
        out(f"  {shown(k)}")
    if len(new) > 5:
        out(f"  and {len(new) - 5} more: mace queue trust --list")
    out("  To take one off this list: mace queue trust --remove DIR")


def _owner(path) -> str:
    try:
        import pwd
        uid = os.stat(path).st_uid
        return "you" if uid == os.getuid() else pwd.getpwuid(uid).pw_name
    except (OSError, KeyError, ImportError):
        return ""


# ------------------------------------------------------------------ mace queue trust
def databases(where) -> List[str]:
    """The databases of a folder (its own and its workflows'), or the one named."""
    p = Path(where).expanduser()
    if p.is_file():
        return [_key(p)]
    return [_key(d) for d in [p / "materials.db", *sorted(p.glob(CONTEXT + "*/materials.db"))] if d.is_file()]


def run(args) -> int:
    """``mace queue trust [DIR] [--list | --remove]``"""
    try:
        if args.list:
            entries = {k: e for k, e in sorted(_entries().items()) if trusted(k)}
            if args.json:
                print(json.dumps(entries, indent=1))
            else:
                print(f"{len(entries)} trusted database(s): MACE continues their jobs by itself")
                for k, e in entries.items():
                    print(f"  {shown(k)} ({e.get('why')}, {str(e.get('since'))[:10]})")
            return 0
        dbs = databases(args.dir)
        plan = bool(dbs) and dbs[0].endswith(".json")
        if args.remove:
            folder = str(Path(args.dir).expanduser().resolve())
            gone = [k for k in _entries() if k in dbs or k == folder or str(Path(k).parent) == folder
                    or (Path(k).parent.name.startswith(CONTEXT) and str(Path(k).parent.parent) == folder)]
            _change(lambda d: [d.pop(k, None) for k in gone])
            done, words = gone, "MACE no longer continues the jobs of {} by itself"
        else:
            here = Path(args.dir).expanduser()
            if not dbs and here.is_dir() and (holds_workflow(here) or standing(here)[0] in ("unknown", "refused")):
                # (a plan and scripts, no database yet; or one's own folder in someone else's project: that folder alone)
                dbs = [_key(here / "materials.db")]
            for db in dbs:
                allow_plan(db) if plan else grant(db)
            done = dbs
            words = "MACE runs the plan {} as it is now" if plan else "MACE continues the jobs of {} by itself"
        if args.json:
            print(json.dumps({"ok": bool(done), "databases": done}, indent=1))
        for k in done if not args.json else ():
            print(words.format(shown(k)))
        if not done:
            print(f"mace queue trust: no MACE database in {shown(args.dir)}"
                  + (" on the list" if args.remove else ""), file=sys.stderr)
        return 0 if done else 2
    except Unusable as e:
        print(f"mace queue trust: your list of trusted databases cannot be used ({e}): {shown(list_path())}", file=sys.stderr)
        return 1
