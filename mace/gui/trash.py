"""The Explorer's Trash: where Move to Trash puts files and folders, and when it
empties (Settings › Files and data; ``[gui] trash_dir`` and ``trash_retention``
in site.toml).

* **Where:** one trash per user, never one per served folder, so a folder
  switched to mid-session never meets another folder's trash. The folder is
  the GUI setting ``files.trashDir``, else site.toml's ``[gui] trash_dir``,
  else ``$SCRATCH/.mace-trash`` when ``$SCRATCH`` names a folder, else
  ``<user data folder>/trash`` (``$XDG_DATA_HOME/mace-tool/trash``, by default
  ``~/.local/share/mace-tool/trash``). It is made with mode 0700 on the first
  Move to Trash, never by a purge.
* **Items:** ``<UTC stamp>-<6 hex>/`` holding ``item`` (the file, folder or
  link, moved) and ``meta.json`` (``original``, ``root``, ``rel``, ``name``,
  ``kind``, ``bytes``, ``files``, ``trashed_utc``, ``host``). A request names
  an item by its id only, never by a path. Only the user's own item folders
  are listed.
* **Moves:** a rename where the trash is on the same filesystem; across
  filesystems the item is copied to ``item.partial`` first and renamed to
  ``item`` once the copy is whole, and only then is the original removed. So
  a server killed mid-move never loses data: ``item`` exists only when it is
  complete, and a leftover ``item.partial`` (its original untouched) is
  removed by the next purge.
* **When it empties:** ``files.trashRetention`` (``days`` with
  ``files.trashDays``, ``on-stop``, ``manual``), else site.toml's
  ``trash_retention`` (``"days:N"``, ``"on-stop"``, ``"manual"``), else kept
  7 days and purged when a ``mace gui`` server starts (also one that
  ``mace gui connect`` starts; a reconnect to a running server starts none).
  Empty Trash and Delete from Trash work whatever the choice.
"""
from __future__ import annotations

import errno
import json
import os
import re
import secrets
import shutil
import socket
import stat
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Tuple

# The trash design's constants (the trash design of 2026-11-06; no independent source): items are kept 7 days by
# default, a custom number of days is 1 to 365, and a partial copy left by a killed server is removed
# by the first purge a day after it was made.
DEFAULT_DAYS = 7
DAYS_RANGE = (1, 365)
PARTIAL_AGE_S = 86400

SETTING_DIR, SETTING_RETENTION, SETTING_DAYS = "files.trashDir", "files.trashRetention", "files.trashDays"
SITE_DIR, SITE_RETENTION = "trash_dir", "trash_retention"
KINDS = ("days", "on-stop", "manual")
META, ITEM, PARTIAL = "meta.json", "item", "item.partial"
ID_RE = re.compile(r"^[0-9]{8}T[0-9]{6}Z-[0-9a-f]{6}$")
_lock = threading.Lock()


class TrashError(ValueError):
    """A trash request that cannot be done as asked (HTTP 400, its message for the user)."""


@dataclass
class Config:
    """The trash's folder and retention as they apply now, and where each comes from
    ("settings", "site.toml" or "MACE"); ``fallback_*`` is what applies when the GUI
    setting is blank (the Settings rows' default lines)."""
    dir: Path
    dir_source: str
    kind: str
    days: int
    retention_source: str
    fallback_dir: Path
    fallback_dir_source: str
    fallback_kind: str
    fallback_days: int
    fallback_retention_source: str
    in_scratch: bool
    warnings: List[str] = field(default_factory=list)

    @property
    def retention(self) -> str:
        return f"days:{self.days}" if self.kind == "days" else self.kind

    def view(self) -> Dict[str, Any]:
        return {"dir": str(self.dir), "dir_source": self.dir_source, "retention": self.retention,
                "retention_text": retention_text(self.kind, self.days), "retention_source": self.retention_source,
                "fallback": {"dir": str(self.fallback_dir), "dir_source": self.fallback_dir_source,
                             "retention": f"days:{self.fallback_days}" if self.fallback_kind == "days" else self.fallback_kind,
                             "retention_text": retention_text(self.fallback_kind, self.fallback_days),
                             "retention_source": self.fallback_retention_source},
                "in_scratch": self.in_scratch, "warnings": list(self.warnings)}


def retention_text(kind: str, days: int) -> str:
    if kind == "days":
        return f"After {days} day{'' if days == 1 else 's'}, at start"
    return "When the server stops" if kind == "on-stop" else "Only by hand"


def parse_retention(text: Any) -> Optional[Tuple[str, int]]:
    """site.toml's ``trash_retention``: ("days", N) for "days:N", ("on-stop", 0), ("manual", 0); None otherwise."""
    if not isinstance(text, str):
        return None
    t = text.strip().lower()
    if t in ("on-stop", "manual"):
        return t, 0
    m = re.fullmatch(r"days:\s*([0-9]{1,4})", t)
    if m and DAYS_RANGE[0] <= int(m.group(1)) <= DAYS_RANGE[1]:
        return "days", int(m.group(1))
    return None


def user_data_dir(env: Mapping[str, str]) -> Path:
    base = (env.get("XDG_DATA_HOME") or "").strip() or os.path.join(os.path.expanduser("~"), ".local", "share")
    return Path(base) / "mace-tool"


def default_dir(env: Mapping[str, str]) -> Path:
    """MACE's own default: $SCRATCH/.mace-trash when $SCRATCH is a folder, else the user data folder's trash."""
    scratch = (env.get("SCRATCH") or "").strip()
    if scratch and os.path.isdir(scratch):
        return Path(scratch) / ".mace-trash"
    return user_data_dir(env) / "trash"


def _expand(text: str, env: Mapping[str, str]) -> Optional[Path]:
    t = text.strip()
    if not t or "\x00" in t:
        return None
    if t.startswith("~"):
        t = os.path.expanduser(t)
    t = re.sub(r"\$\{?([A-Za-z_][A-Za-z0-9_]*)\}?", lambda m: env.get(m.group(1), m.group(0)), t)
    return Path(t) if os.path.isabs(t) else None


def _site_gui(env: Mapping[str, str], warnings: List[str]) -> Dict[str, Any]:
    """site.toml's [gui] table (a table other parts of MACE own: read as `mace gui --open` reads it)."""
    try:
        from mace.submission import site
        tables, _, _ = site.load_tables(dict(env))
        gui = tables.get("gui") or {}
        return gui if isinstance(gui, dict) else {}
    except Exception as exc:  # boundary: a site file that cannot be read leaves the trash on its defaults, said so
        warnings.append(f"site.toml could not be read for the trash settings: {exc}")
        return {}


def _gui_settings() -> Dict[str, Any]:
    try:
        from . import settings as gui_settings
        return gui_settings.load()
    except Exception:  # boundary: an unreadable gui.json leaves the trash on site.toml or its defaults
        return {}


def config(env: Optional[Mapping[str, str]] = None, gui: Optional[Mapping[str, Any]] = None) -> Config:
    """The trash's folder and retention: the GUI setting, else site.toml's [gui], else MACE's default."""
    env = os.environ if env is None else env
    gui = _gui_settings() if gui is None else gui
    warnings: List[str] = []
    site_gui = _site_gui(env, warnings)
    fdir, fsrc = default_dir(env), "MACE"
    raw = site_gui.get(SITE_DIR)
    if isinstance(raw, str) and raw.strip():
        p = _expand(raw, env)
        if p is None:
            warnings.append(f"site.toml [gui] {SITE_DIR} = {raw!r} is not an absolute folder; using {fdir}")
        else:
            fdir, fsrc = p, "site.toml"
    fkind, fdays, frsrc = "days", DEFAULT_DAYS, "MACE"
    raw = site_gui.get(SITE_RETENTION)
    if raw is not None:
        r = parse_retention(raw)
        if r is None:
            warnings.append(f'site.toml [gui] {SITE_RETENTION} = {raw!r} is not "days:N" (N from {DAYS_RANGE[0]} to '
                            f'{DAYS_RANGE[1]}), "on-stop" or "manual"; using after {DEFAULT_DAYS} days')
        else:
            fkind, fdays = r[0], (r[1] or DEFAULT_DAYS)
            frsrc = "site.toml"
    d, dsrc = fdir, fsrc
    raw = gui.get(SETTING_DIR)
    if isinstance(raw, str) and raw.strip():
        p = _expand(raw, env)
        if p is not None:
            d, dsrc = p, "settings"
    kind, days, rsrc = fkind, fdays, frsrc
    raw = gui.get(SETTING_RETENTION)
    if raw in KINDS:
        kind, rsrc = raw, "settings"
        if raw == "days":
            n = gui.get(SETTING_DAYS, DEFAULT_DAYS)
            days = n if isinstance(n, int) and not isinstance(n, bool) and DAYS_RANGE[0] <= n <= DAYS_RANGE[1] else DEFAULT_DAYS
    scratch = (env.get("SCRATCH") or "").strip()
    in_scratch = False
    if scratch and os.path.isdir(scratch):
        try:
            real, rs = os.path.realpath(str(d)), os.path.realpath(scratch)
            in_scratch = real == rs or real.startswith(rs.rstrip(os.sep) + os.sep)
        except (OSError, ValueError):
            in_scratch = False
    return Config(d, dsrc, kind, days if kind == "days" else 0, rsrc, fdir, fsrc, fkind, fdays, frsrc, in_scratch, warnings)


# ------------------------------------------------------------------ moving
def measure(path: Path) -> Tuple[int, int]:
    """(bytes, files) of a file, a link (its own size) or a folder (links not followed)."""
    try:
        st = os.lstat(path)
    except OSError:
        return 0, 0
    if not stat.S_ISDIR(st.st_mode):
        return st.st_size, 1
    total, n = 0, 0
    for dirpath, dirnames, filenames in os.walk(path, followlinks=False):
        for name in filenames + [d for d in dirnames if os.path.islink(os.path.join(dirpath, d))]:
            try:
                total += os.lstat(os.path.join(dirpath, name)).st_size
                n += 1
            except OSError:
                pass
    return total, n


def same_filesystem(src: Path, dest_dir: Path) -> bool:
    try:
        return os.lstat(src).st_dev == os.stat(dest_dir).st_dev
    except OSError:
        return True


def _remove(path: Path) -> None:
    if os.path.islink(path) or not os.path.isdir(path):
        os.unlink(path)
    else:
        shutil.rmtree(path)


SQLITE_SIDECARS = ("-wal", "-shm", "-journal")


def _is_sqlite(path) -> bool:
    try:
        with open(path, "rb") as fh:
            return fh.read(16) == b"SQLite format 3\x00"
    except OSError:
        return False


def _sqlite_sidecars(folder, names) -> set:
    """copytree's ignore: a database's -wal, -shm and -journal, which its copy (_copy_sqlite) holds."""
    have = set(names)
    return {n for n in names for s in SQLITE_SIDECARS
            if n.endswith(s) and n[:-len(s)] in have and _is_sqlite(os.path.join(folder, n[:-len(s)]))}


def _copy_sqlite(a, b):
    """A database copied through SQLite's backup (F456-167): the rows still in its write-ahead log are in
    the copy, and a log that goes while the folder is copied (its last connection closed) is no error. A
    file SQLite cannot read is copied as it is."""
    import sqlite3
    try:
        s = sqlite3.connect(str(a), timeout=30)
        try:
            d = sqlite3.connect(str(b))
            try:
                s.backup(d)
            finally:
                d.close()
        finally:
            s.close()
    except sqlite3.Error:
        for side in ("",) + SQLITE_SIDECARS:
            if os.path.lexists(str(b) + side):
                os.unlink(str(b) + side)
        return shutil.copy2(a, b)
    shutil.copystat(a, b)
    return b


def move_path(src: Path, dst: Path, partial: Optional[Path] = None,
              progress: Optional[Callable[[int], None]] = None) -> None:
    """Move src (a file, a folder or a link, never followed) to dst, which must not exist. A rename on
    one filesystem; across filesystems a copy to ``partial`` (default: a hidden name beside dst), a
    rename of the whole copy to dst, and only then the removal of src."""
    if os.path.lexists(dst):
        raise FileExistsError(errno.EEXIST, f"{dst.name} already exists", str(dst))
    try:
        os.rename(src, dst)
        return
    except OSError as exc:
        if exc.errno != errno.EXDEV:
            raise
    tmp = partial or dst.with_name(f".{dst.name}.mace-partial-{secrets.token_hex(3)}")
    done = [0]

    def copy2(a, b, *, follow_symlinks=True):
        if not os.path.islink(a) and _is_sqlite(a):
            out = _copy_sqlite(a, b)
        else:
            out = shutil.copy2(a, b, follow_symlinks=follow_symlinks)
        if progress is not None:
            try:
                done[0] += os.lstat(b).st_size
                progress(done[0])
            except OSError:
                pass
        return out
    try:
        if os.path.islink(src):
            os.symlink(os.readlink(src), tmp)
        elif os.path.isdir(src):
            shutil.copytree(src, tmp, symlinks=True, copy_function=copy2, ignore=_sqlite_sidecars)
        else:
            copy2(src, tmp, follow_symlinks=False)
        if os.path.lexists(dst):
            raise FileExistsError(errno.EEXIST, f"{dst.name} already exists", str(dst))
        os.rename(tmp, dst)
    except BaseException:
        try:
            if os.path.lexists(tmp):
                _remove(tmp)
        except OSError:
            pass
        raise
    try:
        _remove(src)
    except OSError as exc:
        raise OSError(exc.errno, f"copied to {dst.parent.name or dst}, but the original could not be removed "
                                 f"completely ({exc.strerror or exc})") from None


# ------------------------------------------------------------------ the store
def _stamp(now: Optional[float] = None) -> str:
    return datetime.fromtimestamp(time.time() if now is None else now, timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _item_dirs(base: Path) -> Iterable[Path]:
    try:
        names = sorted(os.listdir(base))
    except OSError:
        return []
    uid = os.getuid() if hasattr(os, "getuid") else None
    out = []
    for n in names:
        if not ID_RE.match(n):
            continue
        p = base / n
        try:
            st = os.lstat(p)
        except OSError:
            continue
        if not stat.S_ISDIR(st.st_mode) or (uid is not None and st.st_uid != uid):
            continue                      # a link, a file, or someone else's: never listed, never touched
        out.append(p)
    return out


def _read_meta(d: Path) -> Optional[Dict[str, Any]]:
    try:
        m = json.loads((d / META).read_text())
    except (OSError, ValueError):
        return None
    return m if isinstance(m, dict) else None


def _write_meta(d: Path, meta: Dict[str, Any]) -> None:
    tmp = d / f".{META}.{secrets.token_hex(3)}"
    tmp.write_text(json.dumps(meta, indent=1) + "\n")
    os.chmod(tmp, 0o600)
    os.replace(tmp, d / META)


def _ensure_base(cfg: Config) -> Path:
    base = cfg.dir
    try:
        base.mkdir(parents=True, exist_ok=True, mode=0o700)
    except OSError as exc:
        raise TrashError(f"The trash folder {base} cannot be made: {exc.strerror or exc}. Pick another in "
                         "Settings › Files and data › Trash folder") from None
    if os.path.islink(base) and not os.path.isdir(base):
        raise TrashError(f"The trash folder {base} is a broken link")
    return base


def put(cfg: Config, src: Path, root: Path, rel: str, progress: Optional[Callable[[int], None]] = None) -> str:
    """Move one checked item into the trash; its id."""
    base = _ensure_base(cfg)
    with _lock:
        for _ in range(20):
            iid = f"{_stamp()}-{secrets.token_hex(3)}"
            d = base / iid
            try:
                d.mkdir(mode=0o700)
                break
            except FileExistsError:
                continue
        else:
            raise TrashError("No free trash item name; try again")
    nbytes, nfiles = measure(src)
    kind = "link" if os.path.islink(src) else "folder" if os.path.isdir(src) else "file"
    meta = {"version": 1, "id": iid, "original": str(src), "root": str(root), "rel": rel, "name": src.name,
            "kind": kind, "bytes": nbytes, "files": nfiles,
            "trashed_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "host": socket.gethostname().split(".")[0]}
    _write_meta(d, meta)
    try:
        move_path(src, d / ITEM, partial=d / PARTIAL, progress=progress)
    except BaseException:
        # a whole copy is kept even when the original could not be removed after it (nothing is lost)
        if not os.path.lexists(d / ITEM):
            shutil.rmtree(d, ignore_errors=True)
        raise
    return iid


def item_dir(cfg: Config, iid: Any) -> Path:
    if not isinstance(iid, str) or not ID_RE.match(iid):
        raise TrashError("not a trash item id")
    d = cfg.dir / iid
    if d not in _item_dirs(cfg.dir):
        raise FileNotFoundError(f"trash item {iid}")
    return d


def items(cfg: Config) -> List[Dict[str, Any]]:
    """The user's trash items, newest first: their meta and whether each is whole (``complete``)."""
    out = []
    for d in _item_dirs(cfg.dir):
        m = _read_meta(d)
        if m is None:
            continue
        m = dict(m, id=d.name, complete=os.path.lexists(d / ITEM))
        out.append(m)
    out.sort(key=lambda m: m["id"], reverse=True)
    return out


def take_back(cfg: Config, iid: str, target: Path, progress: Optional[Callable[[int], None]] = None) -> None:
    """Move an item to a checked target (which must not exist), then forget it."""
    d = item_dir(cfg, iid)
    src = d / ITEM
    if not os.path.lexists(src):
        raise TrashError("This item is not complete (its move was cut short); its original was never removed")
    move_path(src, target, progress=progress)
    shutil.rmtree(d, ignore_errors=True)


def delete(cfg: Config, ids: Optional[Iterable[str]] = None) -> int:
    """Delete these items for good (all of the user's with ids None); how many."""
    n = 0
    dirs = [item_dir(cfg, i) for i in ids] if ids is not None else list(_item_dirs(cfg.dir))
    for d in dirs:
        try:
            shutil.rmtree(d)
            n += 1
        except FileNotFoundError:
            continue
    return n


def _trashed_at(m: Dict[str, Any], d: Path) -> float:
    """When the item was trashed: its meta.json, else the UTC stamp its id begins with."""
    for text, fmt in ((m.get("trashed_utc"), "%Y-%m-%dT%H:%M:%SZ"), (d.name[:16], "%Y%m%dT%H%M%SZ")):
        try:
            return datetime.strptime(str(text), fmt).replace(tzinfo=timezone.utc).timestamp()
        except (TypeError, ValueError):
            continue
    return time.time()


def purge(cfg: Config, now: Optional[float] = None) -> int:
    """Remove the items older than the retention's days (only for "days"), and partial copies a day old."""
    now = time.time() if now is None else now
    n = 0
    for d in _item_dirs(cfg.dir):
        m = _read_meta(d) or {}
        age = now - _trashed_at(m, d)
        whole = os.path.lexists(d / ITEM)
        if (cfg.kind == "days" and whole and age > cfg.days * 86400) or (not whole and age > PARTIAL_AGE_S):
            try:
                shutil.rmtree(d)
                n += 1
            except OSError:
                pass
    return n


def purge_expired(now: Optional[float] = None, env: Optional[Mapping[str, str]] = None,
                  gui: Optional[Mapping[str, Any]] = None, wait: bool = False) -> Optional[threading.Thread]:
    """At `mace gui` start: purge in the background (a large trash on a slow filesystem never holds up the
    start). Never raises, and never makes the trash folder."""
    def job():
        try:
            purge(config(env, gui), now)
        except Exception:  # boundary: the start-time purge never stops a server from starting
            pass
    if wait:
        job()
        return None
    t = threading.Thread(target=job, name="mace-trash-purge", daemon=True)
    t.start()
    return t


def empty_on_stop(env: Optional[Mapping[str, str]] = None, gui: Optional[Mapping[str, Any]] = None) -> int:
    """At `mace gui` stop: empty the trash when its retention is "on-stop". Never raises."""
    try:
        cfg = config(env, gui)
        return delete(cfg) if cfg.kind == "on-stop" else 0
    except Exception:  # boundary: the stop-time empty never stops a server from stopping
        return 0
