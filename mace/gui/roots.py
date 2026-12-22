"""The folders MACE GUI may serve (File > Open Folder) and the user's scratch
folder: one function for both, so the window title's "Scratch" abbreviation
and Open Folder's "Scratch" chip agree (/api/info.scratch).

* ``home_aliases()``: ``$HOME`` as written and its real path.
* ``scratch_roots()``: ``$SCRATCH``, ``$WORK``, ``$PSCRATCH`` when set,
  non-empty and existing; then the first existing directory owned by you
  among common patterns (``/scratch/$USER``, ``/mnt/scratch/$USER``,
  ``/global/scratch/$USER``, ``/work/$USER``): many clusters set no
  ``$SCRATCH`` (MSU's HPCC is one). No site names.
* ``allowed_roots(cli_roots, env)``: ``--root DIR`` (repeatable) or
  ``MACE_GUI_ROOTS`` (os.pathsep list) replace the defaults; ``--root none``
  or ``MACE_GUI_ROOTS=`` (set, empty) turn Open Folder off (returns None).
  The defaults are your home folder, the scratch roots and the research
  spaces you can use (``research_roots``: your groups' folders under /mnt/research on
  MSU's HPCC).

Standard library only.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import List, Mapping, Optional, Sequence, Tuple

SCRATCH_VARS = ("SCRATCH", "WORK", "PSCRATCH")
SCRATCH_PATTERNS = ("/scratch/{user}", "/mnt/scratch/{user}", "/global/scratch/{user}", "/work/{user}")
# Their presence marks a home folder (holds_credentials), and they are never read.
CREDENTIAL_NAMES = (".ssh", ".gnupg", ".aws", ".kube", ".docker", ".netrc", ".git-credentials", ".pgpass")
CREDENTIAL_PAIRS = ((".config", "gh"),)
# Never read either, wherever they are (.docker/ and .kube/ are whole above),
# but they do not mark a home folder: a project's .env or .npmrc is common.
# Package-index and registry tokens, cloud logins, .env files, shell and
# interpreter histories, ssh private keys.
SECRET_NAMES = CREDENTIAL_NAMES + (".pypirc", ".npmrc", ".vault-token", ".azure", ".env",
                                   ".histfile", ".lesshst")
SECRET_PAIRS = CREDENTIAL_PAIRS + ((".config", "gcloud"),)
# .env.local, .bash_history/.zsh_history/.python_history/.Rhistory and the
# like, and ssh private keys by their key type (id_rsa, id_ed25519_work);
# id_*.pub is public. Only dot names for histories, so a "run_history"
# folder of outputs still lists.
SECRET_RE = re.compile(r"^(\.env\..+|\..*history|id_(rsa|dsa|ecdsa|ed25519|xmss)[A-Za-z0-9_-]*)$")


def _env(env):
    return os.environ if env is None else env


def _user(env: Mapping[str, str]) -> str:
    u = env.get("USER") or env.get("LOGNAME") or ""
    if not u:
        try:
            import getpass
            u = getpass.getuser()
        except Exception:
            u = ""
    return u


def home_aliases(env: Optional[Mapping[str, str]] = None) -> List[str]:
    e = _env(env)
    home = e.get("HOME") or os.path.expanduser("~")
    out: List[str] = []
    for p in (home, os.path.realpath(home)):
        p = p.rstrip("/") or "/"
        if p and p not in out:
            out.append(p)
    return out


def _owned_dir(p: Path) -> bool:
    try:
        st = p.stat()
    except OSError:
        return False
    if not p.is_dir():
        return False
    return not hasattr(os, "getuid") or st.st_uid == os.getuid()


def scratch_roots(env: Optional[Mapping[str, str]] = None,
                  patterns: Sequence[str] = SCRATCH_PATTERNS) -> List[Path]:
    e = _env(env)
    out: List[Path] = []

    def add(p: Path):
        r = Path(os.path.realpath(str(p)))
        if r not in out:
            out.append(r)
    for var in SCRATCH_VARS:
        v = (e.get(var) or "").strip()
        if v and os.path.isdir(v):
            add(Path(v))
    user = _user(e)
    if user:
        for pat in patterns:
            p = Path(pat.format(user=user))
            if _owned_dir(p):
                add(p)
                break
    return out


def research_roots(env: Optional[Mapping[str, str]] = None) -> List[Path]:
    """The shared research spaces you can enter (mace.cluster.research): a
    folder per group you belong to under /mnt/research, plus [quota]
    research_paths. Empty where there are none; never raises."""
    try:
        from mace.cluster import config as cluster_config
        from mace.cluster import research
        cfg = cluster_config.load()
        return [Path(s["real"]) for s in research.usable_spaces(cfg)]
    except Exception:
        return []


def parse_roots(value: str) -> List[str]:
    return [x for x in value.split(os.pathsep) if x.strip()]


def allowed_roots(cli_roots: Optional[Sequence[str]] = None,
                  env: Optional[Mapping[str, str]] = None) -> Optional[List[Path]]:
    """The roots Open Folder may switch within, or None when it is off."""
    e = _env(env)
    if cli_roots:
        if any(str(r).strip().lower() == "none" for r in cli_roots):
            return None
        raw = list(cli_roots)
    elif "MACE_GUI_ROOTS" in e:
        raw = parse_roots(e["MACE_GUI_ROOTS"])
        if not raw:
            return None
    else:
        home = e.get("HOME") or os.path.expanduser("~")
        return _dedupe([Path(home)] + scratch_roots(e) + research_roots(e))
    return _dedupe([Path(os.path.expanduser(str(r))) for r in raw])


def _dedupe(paths: Sequence[Path]) -> List[Path]:
    out: List[Path] = []
    for p in paths:
        try:
            r = Path(os.path.realpath(str(p)))
        except OSError:
            continue
        if r.is_dir() and r not in out:
            out.append(r)
    return out


def root_label(p: Path, env: Optional[Mapping[str, str]] = None) -> str:
    e = _env(env)
    if str(p) in home_aliases(e):
        return "Home"
    if p in scratch_roots(e):
        return "Scratch"
    if p in research_roots(e):
        return f"Research: {p.name}"
    return p.name or str(p)


def credential_component(parts: Sequence[str]) -> Optional[str]:
    """The credential or secret folder or file named among these path
    components, if any: SECRET_NAMES, SECRET_PAIRS and SECRET_RE (``.env.*``,
    dot histories, ssh private keys).
    The one list for reads, the file listing and every download or export."""
    for i, name in enumerate(parts):
        if name in SECRET_NAMES or SECRET_RE.match(name):
            return name
        for a, b in SECRET_PAIRS:
            if name == a and i + 1 < len(parts) and parts[i + 1] == b:
                return f"{a}/{b}"
    return None


def secret_refusal(found: str) -> str:
    """What a read of a credential or secret file answers."""
    return (f"{found} is hidden for safety (it may hold credentials or other secrets); "
            "MACE GUI never opens it")


def holds_credentials(folder: Path) -> bool:
    """A folder with credential folders or files directly in it (a home folder)."""
    for name in CREDENTIAL_NAMES:
        if (folder / name).exists():
            return True
    return any((folder / a / b).exists() for a, b in CREDENTIAL_PAIRS)


def hidden_component(parts: Sequence[str]) -> Optional[str]:
    for name in parts:
        if name.startswith(".") and name not in (".", ".."):
            return name
    return None


SQLITE_HEADER = b"SQLite format 3\x00"


def hidden_refusal(found: str) -> str:
    """What a read of a hidden (dot) folder or file answers."""
    return f"{found} is a hidden folder or file; MACE GUI does not open it."


def _sqlite_file(p: Path) -> bool:
    try:
        with open(p, "rb") as fh:
            return fh.read(16) == SQLITE_HEADER
    except OSError:
        return False


def _example_db_parts(root: Path):
    """The parts of the example database of a read-only install relative to ``root`` (as written and as
    resolved), or none when it lies outside."""
    from mace import examples_suite
    db = examples_suite.user_data_dir() / examples_suite.DB_NAME
    out = []
    for p in (Path(os.path.normpath(str(db))), db.resolve()):
        try:
            out.append(p.relative_to(root).parts)
        except ValueError:
            pass
    return out


def mace_entry(root: Path, parts: Sequence[str]) -> bool:
    """True when ``parts`` (relative to the served folder ``root``) name one of the hidden entries MACE itself
    writes and the page reads by a path; the one table for reads (as ``credential_component`` is the one list for
    secrets). A row matches with exactly one hidden component, anchored there, with the row's number of trailing
    components, and the file is of the row's kind:
    T1 ``<dirs>/.mace_context_<id>/materials.db``, a workflow's own database (``dbbuild.workflow_db``), an
    SQLite file; T2 ``<dirs>/.mace_arrays/<tag>/logs/<tag>-<A>_<T>.o`` or ``.e``, a job array task's log;
    T3 ``.mace/builder/classes`` directly in the root and the ``.json`` classes in it, the project's class library;
    T4 the example database of a read-only install (``examples_suite.user_data_dir()``), an SQLite file."""
    parts = tuple(parts)
    hidden = [i for i, name in enumerate(parts) if name.startswith(".") and name not in (".", "..")]
    if len(hidden) != 1 or ".." in parts:
        return False
    h = hidden[0]
    name, tail = parts[h], parts[h + 1:]
    path = Path(root, *parts)
    if len(tail) == 1 and tail[0] == "materials.db" and name.startswith(".mace_context_"):
        from . import dbbuild
        if dbbuild.workflow_db(path):
            return _sqlite_file(path)
    if name == ".mace_arrays" and len(tail) == 3 and tail[1] == "logs":
        return re.fullmatch(re.escape(tail[0]) + r"-\d+_\d+\.[oe]", tail[2]) is not None
    if name == ".mace" and h == 0 and tail[:2] == ("builder", "classes"):
        if len(tail) == 2:
            return not path.exists() or path.is_dir()
        return len(tail) == 3 and tail[2].endswith(".json")
    if parts in _example_db_parts(Path(root)):
        return _sqlite_file(path)
    return False


#: why ``recorded`` refuses a path, as the Calculation page's Files table says it
OUTSIDE_WHY, HIDDEN_WHY = "outside the folder MACE has open", "a hidden folder or file"


def recorded(root: Path, path) -> Tuple[Optional[Path], str]:
    """A path that a database, not the user, names (a calculation's output, a file it lists): ``(the path with its
    links followed, "")`` when it passes the rules of a path the page asks for (``State.resolve``: inside the served
    folder, no credential, nothing hidden but MACE's own entries), else ``(None, why)``. The file need not exist, and
    ``why`` does not say whether it does."""
    try:
        target, asked = Path(path).resolve(), Path(os.path.normpath(str(path)))
    except (OSError, RuntimeError, ValueError):
        return None, OUTSIDE_WHY
    if target != root and root not in target.parents:
        return None, OUTSIDE_WHY
    sides = [target.relative_to(root).parts]
    if asked == root or root in asked.parents:
        sides.append(asked.relative_to(root).parts)
    if any(credential_component(s) for s in sides) or hidden_read(root, *sides):
        return None, HIDDEN_WHY
    return target, ""


def hidden_read(root: Path, *sides: Sequence[str]) -> Optional[str]:
    """The hidden component a read of these parts (the asked ones and the resolved ones, each relative to the
    served folder) is refused for, or None: each side holds no hidden component or is a MACE entry (``mace_entry``).
    The credential check (``credential_component``) runs before this one."""
    for parts in sides:
        found = hidden_component(parts)
        if found and not mace_entry(root, parts):
            return found
    return None
