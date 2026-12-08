"""Which version of each code a site runs (contracts/CODES.md §15 "detection plumbing", CORE §10.1; PV-A).

A version is read from a run's output banner, from the code's own help screen (``PROBES``: LAMMPS's ``lmp -h``,
which also lists the build's packages and styles) or from a module name, in that order (CORE R3: the banner wins
over the module), each through the code's own functions (``detect_version``, ``PROBES``' parser, ``BUILDS``), so
nothing here names a code. A module counts only when this site has it: the module system lists it, or the user's
site file names it; a built-in default name is MACE's, not the site's.

``mace site check`` stores what it finds in ``site_detected.json`` beside the user's site.toml (``record_path``):
``{"schema", "detected_at", "host", "codes": {code: {"version", "source", "module", "build", "features"}},
"pinned", "accounts"}`` (``accounts``: the SLURM accounts per ``"<ClusterName>/<login>"``, written by
``mace.submission.site`` through ``store_section``; each writer keeps the other's sections). ``"pinned": {code: "<version>"}`` is the user's: the check never rewrites it, and a pinned version
wins over every detection (decision 58). ``offer_context`` turns the record into ``OfferContext.versions`` and
``site_features``, which every listing, ``mace convert --code``, ``mace next``, Setup, the MCP tools and the handoff
checks pass to ``offer()``; the code's generated table (``load_table``) gives the verdicts.

``MACE_VERSION_PROBE=0`` turns the help-screen probe off; ``MACE_VERSION_PROBE_TIMEOUT`` (seconds, default 60)
bounds it.

Imports: the standard library at module level; ``mace.codes``, ``mace.core``, ``mace.submission.site`` and
``mace.utils.envmodules`` inside the functions (importing this module loads no backend).
"""
import contextlib
import dataclasses
import datetime
import glob
import importlib
import json
import logging
import math
import os
import shutil
import socket
import subprocess
import tempfile
from collections import namedtuple
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

#: a help screen that prints the version without a job: the binary's ``Runtime.binaries`` key, its arguments and
#: the parser ("module:function", returning ``(version, build, features)``)
Probe = namedtuple("Probe", "binary args parse")
PROBES = {"lammps": Probe(binary="lmp", args=("-h",), parse="mace.codes.lammps.capabilities:parse_help")}
#: the function that names a code's build from a module name (and, for a probed code, its help text)
BUILDS = {"crystal": "mace.codes.crystal.backend:build_of", "lammps": "mace.codes.lammps.capabilities:build_of"}
PROBE_TIMEOUT_S = 60
RECORD = "site_detected.json"
SCHEMA = "mace.site_detected/1"
PENDING = "version table pending feature checks"
#: ``mace codes``' installed version when the record has none: the version MACE assumes (the code's reference) and
#: the two ways to give it
NOT_DETECTED = "unknown (MACE assumes {reference}). mace site check detects it; docs/versions.md says how to pin it."
NOT_DETECTED_NO_REFERENCE = "unknown. mace site check detects it; docs/versions.md says how to pin it."
#: ``mace site check``'s words for a code it found no version of (the module route)
NOT_FOUND = "not found here"
NO_MODULE_SYSTEM = "not found (no module system here)"
NOT_LISTED = "not found (the module system does not list {modules})"
NO_VERSION_IN_NAME = "not found ({modules} names no version MACE reads)"
HEAD_BYTES = 64 * 1024                   # what a parent output's banner is read from (the failed-row path's size)
TABLE = "versions.json"                  # a code's generated version table, beside its package (load_table)
TABLE_SCHEMA = "mace.code_versions/1"
TABLE_FEATURE_KEYS = ("min_version", "status", "status_at", "requires", "note", "evidence")
_WARNED = set()                          # codes whose table could not be read (one warning each)

#: one code's detection: its ``CodeVersion``, its build features (probed codes only) and what answered
Detected = namedtuple("Detected", "version features detail")


def _target(spec: str):
    module, _, name = spec.partition(":")
    return getattr(importlib.import_module(module), name)


def _env(env: Optional[Mapping[str, str]]) -> Dict[str, str]:
    return dict(os.environ if env is None else env)


def _detect(backend: Any, text: Optional[str]) -> Optional[str]:
    if not text:
        return None
    try:
        return backend.detect_version(text)
    except (NotImplementedError, ValueError):
        return None


def _build(code: str, module: Optional[str], help_text: Optional[str] = None) -> Optional[str]:
    if code not in BUILDS:
        return None
    fn = _target(BUILDS[code])
    return fn(module) if help_text is None else fn(module, help_text=help_text)


def code_version(code: str, *, output_text: Optional[str] = None, help_text: Optional[str] = None,
                 module: Optional[str] = None):
    """The ``CodeVersion`` of ``code`` from what is known: an output's banner, the probe's help text, a module
    name (in that order; the module and build are kept whichever wins). ``source="unknown"`` and
    ``version=None`` when nothing parses."""
    from mace import codes
    from mace.core.run import CodeVersion
    backend = codes.get(code)
    version, source = _detect(backend, output_text), "banner"
    if version is None and help_text and code in PROBES:
        version, source = _target(PROBES[code].parse)(help_text)[0], "binary"
    if version is None and module:
        version, source = _detect(backend, module), "module"
    return CodeVersion(code=code, version=version, source=source if version else "unknown", module=module,
                       build=_build(code, module, help_text))


def probe_enabled(env: Optional[Mapping[str, str]] = None) -> bool:
    return _env(env).get("MACE_VERSION_PROBE", "").strip() != "0"


def probe_timeout(env: Optional[Mapping[str, str]] = None) -> Tuple[float, str]:
    """(seconds, a note): ``MACE_VERSION_PROBE_TIMEOUT`` or ``PROBE_TIMEOUT_S``; a value that is not a positive
    number gives the default and a note saying so."""
    raw = _env(env).get("MACE_VERSION_PROBE_TIMEOUT", "").strip()
    if not raw:
        return float(PROBE_TIMEOUT_S), ""
    try:
        value = float(raw)
    except ValueError:
        value = 0.0
    if math.isfinite(value) and value > 0:
        return value, ""
    return float(PROBE_TIMEOUT_S), "MACE_VERSION_PROBE_TIMEOUT=%s is not a number of seconds: %d s used" % (
        raw, PROBE_TIMEOUT_S)


def _named_module(code: str, site: Any) -> bool:
    """The user's site file sets ``[modules] <code>``: its sources key is ``"modules.<code>"`` for a section a
    registered code claims, the ``Site`` attribute (named after the code) for CRYSTAL's core key (site.py)."""
    is_set = getattr(site, "is_set", None)
    return bool(is_set and (is_set("modules." + code) or is_set(code)))


def module_hint(code: str, site: Any, env: Optional[Mapping[str, str]] = None) -> Optional[str]:
    """The first module of ``code``'s runtime this site has (the module system lists it, or the user's site file
    names it) whose name ``detect_version`` parses; None otherwise (a built-in default name without a module
    system, or one the module system does not list, is no detection)."""
    from mace import codes
    from mace.utils import envmodules
    env = _env(env)
    named = _named_module(code, site)
    if not named and envmodules.module_system(env) is None:
        return None
    try:
        backend = codes.get(code)
        modules = tuple(backend.runtime(site).modules)
    except (NotImplementedError, codes.CodeUnavailable, ValueError):
        return None
    for m in modules:
        if not named and m not in (envmodules.avail(m, env=env) or ()):
            continue
        if _detect(backend, m):
            return m
    return None


def _probe(code: str, site: Any, env: Dict[str, str]) -> Tuple[Optional[Detected], str, bool]:
    """(detection or None, why not, whether the binary or module was missing)."""
    from mace import codes
    from mace.core.run import CodeVersion
    from mace.utils import envmodules
    spec = PROBES[code]
    timeout, _ = probe_timeout(env)
    try:
        backend = codes.get(code)
        rt = backend.runtime(site)
    except (NotImplementedError, codes.CodeUnavailable, ValueError) as exc:
        return None, str(exc), True
    binary = rt.binaries.get(spec.binary, spec.binary)
    run_env, module = dict(env), None
    if rt.modules and envmodules.module_system(env) is not None:
        added = envmodules.load_modules_env(list(rt.modules), env, purge=True)
        if added is None:
            return None, "module load %s failed here" % " ".join(rt.modules), True
        run_env.update(added)
        module = next((m for m in rt.modules if _detect(backend, m)), rt.modules[0])
    exe = binary if os.path.isabs(binary) else shutil.which(binary, path=run_env.get("PATH"))
    if not exe or not os.access(exe, os.X_OK):
        return None, "%s not found here" % binary, True
    shown = " ".join([os.path.basename(exe)] + list(spec.args))
    with tempfile.TemporaryDirectory(prefix="mace-version-") as cwd:       # lmp -h may write log.lammps
        try:
            r = subprocess.run([exe] + list(spec.args), env=run_env, cwd=cwd, stdin=subprocess.DEVNULL,
                               capture_output=True, text=True, errors="replace", timeout=timeout)
        except subprocess.TimeoutExpired:
            return None, "%s gave no answer in %g s" % (shown, timeout), False
        except (OSError, subprocess.SubprocessError) as exc:
            return None, "%s did not run: %s" % (shown, exc), False
    text = (r.stdout or "") + (r.stderr or "")
    version, _, features = _target(spec.parse)(text)
    if not version:
        return None, "%s printed no version" % shown, False
    found = CodeVersion(code=code, version=version, source="binary", module=module,
                        build=_build(code, module, text))
    return Detected(found, frozenset(features), exe), "", False


def probe(code: str, site: Any, env: Optional[Mapping[str, str]] = None) -> Optional[Detected]:
    """The detection of a code in ``PROBES`` by running its help screen (its runtime's modules loaded first where
    a module system exists, in a temporary folder that is removed), or None."""
    return _probe(code, site, _env(env))[0]


def _from_module(code: str, site: Any, env: Dict[str, str]) -> Optional[Detected]:
    from mace.core.run import CodeVersion
    m = module_hint(code, site, env)
    if m is None:
        return None
    from mace import codes
    version = _detect(codes.get(code), m)
    return Detected(CodeVersion(code=code, version=version, source="module", module=m, build=_build(code, m)),
                    frozenset(), m)


def _detect_all(site: Any, env: Dict[str, str]):
    """(found, failed): found ``{code: Detected}``; failed ``{code: (why, missing)}`` for probed codes."""
    from mace import codes
    found: Dict[str, Detected] = {}
    failed: Dict[str, Tuple[str, bool]] = {}
    on = probe_enabled(env)
    for code in codes.names():
        if code in PROBES and on:
            hit, why, missing = _probe(code, site, env)
            if hit is None:
                failed[code] = (why, missing)
        else:
            hit = _from_module(code, site, env)
        if hit is not None:
            found[code] = hit
    return found, failed


def detect_site(site: Any, env: Optional[Mapping[str, str]] = None) -> Dict[str, Detected]:
    """What this site runs, per registered code (``codes.names()``; dev fakes only when registered): the probe for
    a code in ``PROBES`` (unless ``MACE_VERSION_PROBE=0``), else the module hint; a code that answers nothing is
    absent."""
    return _detect_all(site, _env(env))[0]


# ---------------------------------------------------------------- the record
def record_path(env: Optional[Mapping[str, str]] = None) -> Optional[Path]:
    """``site_detected.json`` beside the user's site.toml; None for ``MACE_SITE_CONFIG=none``."""
    from mace.submission import site
    p = site.config_path(_env(env))
    return None if p is None else p.with_name(RECORD)


def stored(env: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """The record as read; ``{}`` when it is absent or unreadable (never raises)."""
    p = record_path(env)
    if p is None:
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


@contextlib.contextmanager
def _record_lock(p: Path):
    """A short POSIX lock beside the record (``site_detected.json.lock``, the pattern of mace/queue/budget.py's
    ``_file_lock``) for one read-modify-write: two writers (the code versions, the accounts) never lose each
    other's section. Where no lock can be taken (no fcntl, a file system without locks) the writer still re-reads
    the file right before it replaces it."""
    fd = None
    try:
        import fcntl
        p.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(p) + ".lock", os.O_RDWR | os.O_CREAT, 0o600)
        fcntl.lockf(fd, fcntl.LOCK_EX)
    except (ImportError, OSError):     # no POSIX lock here: the re-read below still narrows the window
        pass
    try:
        yield
    finally:
        if fd is not None:
            try:
                import fcntl
                fcntl.lockf(fd, fcntl.LOCK_UN)
            except (ImportError, OSError):
                pass
            os.close(fd)


def _write_record(p: Path, data: Mapping[str, Any]) -> Tuple[Optional[Path], str]:
    tmp = p.with_name(".%s.%d.tmp" % (p.name, os.getpid()))
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
        os.replace(tmp, p)
    except OSError as exc:
        try:
            tmp.unlink()
        except OSError:
            pass
        return None, "not stored: %s" % (exc.strerror or exc)
    return p, "stored in %s" % p


# a preview or a dry run (the GUI's preview_env, mace submit --nosubmit) reads the record and never writes it
# (brief PX-ACCT section 8.2): set in its environment, both writers below store nothing
READ_ONLY_ENV = "MACE_SITE_RECORD_READ_ONLY"
READ_ONLY_TEXT = "not stored: a preview or dry run (MACE_SITE_RECORD_READ_ONLY)"


def read_only(env: Optional[Mapping[str, str]] = None) -> bool:
    """The record is read only here (READ_ONLY_ENV set to anything but "", "0" or "false")."""
    return (_env(env).get(READ_ONLY_ENV) or "").strip().lower() not in ("", "0", "false")


def store(found: Mapping[str, Detected], env: Optional[Mapping[str, str]] = None) -> Tuple[Optional[Path], str]:
    """Write ``found`` as the record's code versions (atomically: a temporary file in the same folder, then
    ``os.replace``, under the record's lock), keeping the user's ``pinned`` entries and every other top-level
    section (``accounts``: store_section) as read. (path or None, "stored in <path>" or "not stored: <why>")."""
    p = record_path(env)
    if p is None:
        return None, "not stored: MACE_SITE_CONFIG=none"
    if read_only(env):
        return None, READ_ONLY_TEXT
    entries = {}
    for code, d in found.items():
        v = d.version
        entries[code] = {"version": v.version, "source": v.source, "module": v.module, "build": v.build}
        if code in PROBES and d.features:
            entries[code]["features"] = sorted(d.features)
    with _record_lock(p):
        old = stored(env)
        data = {k: v for k, v in old.items() if k not in ("schema", "detected_at", "host", "codes", "pinned")}
        data = {"schema": SCHEMA,
                "detected_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                "host": socket.gethostname(), "codes": entries, "pinned": old.get("pinned", {}), **data}
        return _write_record(p, data)


def store_section(section: str, key: str, entry: Optional[Mapping[str, Any]],
                  env: Optional[Mapping[str, str]] = None) -> Tuple[Optional[Path], str]:
    """Replace one entry of a top-level section of the record (``accounts``: ``"<ClusterName>/<login>"``; None
    drops it), under the record's lock with a re-read, keeping everything else. ``MACE_SITE_CONFIG=none``: nothing
    is stored. (path or None, "stored in <path>" or "not stored: <why>")."""
    p = record_path(env)
    if p is None:
        return None, "not stored: MACE_SITE_CONFIG=none"
    if read_only(env):
        return None, READ_ONLY_TEXT
    if entry is None and not p.is_file():
        return p, "nothing to drop"
    with _record_lock(p):
        data = dict(stored(env))
        data.setdefault("schema", SCHEMA)
        part = data.get(section)
        part = dict(part) if isinstance(part, dict) else {}
        if entry is None:
            if key not in part:
                return p, "nothing to drop"
            part.pop(key)
        else:
            part[key] = dict(entry)
        data[section] = part
        return _write_record(p, data)


def _entry(data: Mapping[str, Any], code: str) -> Optional[Mapping[str, Any]]:
    entries = data.get("codes")
    entry = entries.get(code) if isinstance(entries, dict) else None
    return entry if isinstance(entry, dict) else None


def _installed(data: Mapping[str, Any], code: str):
    from mace.core.run import CodeVersion
    pinned = data.get("pinned")
    pin = pinned.get(code) if isinstance(pinned, dict) else None
    if isinstance(pin, str) and pin.strip():
        return CodeVersion(code=code, version=pin.strip(), source="reported")
    entry = _entry(data, code)
    if entry is None or not isinstance(entry.get("version"), str):
        return None
    try:
        return CodeVersion(code=code, version=entry["version"], source=entry.get("source", "unknown"),
                           module=entry.get("module"), build=entry.get("build"))
    except ValueError:
        return None


def installed(code: str, env: Optional[Mapping[str, str]] = None):
    """The ``CodeVersion`` the record gives ``code``: the user's pinned version (``source="reported"``) over the
    stored detection; None when the record has neither."""
    return _installed(stored(env), code)


def _features(data: Mapping[str, Any], code: str) -> Optional[frozenset]:
    entry = _entry(data, code)
    feats = entry.get("features") if entry is not None else None
    if not isinstance(feats, list):
        return None
    return frozenset(f for f in feats if isinstance(f, str))


def _parent_version(code: str, path: Any) -> Optional[str]:
    from mace import codes
    if hasattr(path, "work_dir") and hasattr(path, "job_name"):     # a RunHandle: its files <work_dir>/<job_name>.*
        if not path.work_dir or not path.job_name:
            return None
        try:
            files = sorted(f for f in Path(path.work_dir).glob(glob.escape(path.job_name) + ".*") if f.is_file())
        except OSError:
            return None
        return next((v for v in (_parent_version(code, f) for f in files) if v is not None), None)
    p = Path(path)
    try:
        if p.suffix == ".xz":
            import lzma                          # here, not at module level: a Python without lzma loads the tables
            try:
                with lzma.open(p, "rb") as fh:
                    head = fh.read(HEAD_BYTES)
            except lzma.LZMAError:
                return None
        else:
            with open(p, "rb") as fh:
                head = fh.read(HEAD_BYTES)
    except (OSError, ImportError):
        return None
    return _detect(codes.get(code), head.decode("utf-8", errors="replace"))


def run_parents(code: Optional[str], paths: Any) -> Dict[str, Any]:
    """``{code: path}`` for the first of ``paths`` whose banner ``code``'s ``detect_version`` reads (a finished run
    of ``code``): ``offer_context``'s ``parents``; ``{}`` when none is (a CIF, another code's run, an options file)."""
    for p in paths or ():
        if code and p is not None and Path(p).is_file() and _parent_version(code, p) is not None:
            return {code: p}
    return {}


#: the generic setting whose value is a run's spin mode ("collinear spin-polarized calculation")
SPIN_KEY = "spin.polarized"


def selection_notes(sel: Any, ctx: Any, *, values: Optional[Mapping[str, Any]] = None,
                    unknown: bool = True) -> Tuple[str, ...]:
    """The version notes ``offer()`` gives the selection being set up in ``ctx``: the unknown-version note (CODES §17
    Q6) when its table is live and no version is known, else one per version check of an axis the selection sets
    (calculation type, method, dimensionality, ensemble, spin mode) whose feature is not validated on the installed
    version, in ``base.CHECKS`` order. ``values``: the run's resolved values; when ``ctx`` has no spin mode, their
    ``spin.polarized`` gives it (false: closed, true: collinear) for a code that offers that mode (F3-V1-1). The one
    text of Setup's line under the Code row, ``mace convert --code``'s ``Note:`` lines and MCP's ``note``
    (F-PVH-CAP-1); ``unknown=False`` leaves Q6's note out (the CLI prints it only in a plan check and a follow-up's
    banner)."""
    if sel is None or not sel.code:
        return ()
    from mace.codes import base
    polarized = (values or {}).get(SPIN_KEY)
    if ctx is not None and ctx.spin_mode is None and isinstance(polarized, bool):
        mode = "collinear" if polarized else "closed"
        try:
            from mace import codes
            offered = codes.get(sel.code).capabilities.spin_modes
        except Exception:  # boundary: an unknown or unloadable code is refused by evaluate itself
            offered = frozenset()
        if mode in offered:
            ctx = dataclasses.replace(ctx, spin_mode=mode)
    out: List[str] = []
    for check, refusal, note in base._trace(sel, ctx):
        if refusal is None and note is not None and check.id.startswith("version.") \
                and (unknown or check.id != "version.floor") and note[1] not in out:
            out.append(note[1])
    return tuple(out)


def offer_context(base: Any = None, *, env: Optional[Mapping[str, str]] = None,
                  parents: Optional[Mapping[str, Any]] = None):
    """``base`` (or a new ``OfferContext``) with ``versions`` and ``site_features`` filled from the record, per
    code: the pinned version > the parent output's banner (``parents``: code -> output path or ``RunHandle``, the
    first 64 KiB of the output, or of the first of the run's files whose banner names a version) >
    the stored detection (CODES §15 "Installed version"); ``site_features`` only for a code whose stored entry
    lists features (none: the build checks are skipped). Entries ``base`` already has are kept."""
    from mace.core.selection import OfferContext
    ctx = base if base is not None else OfferContext()
    data = stored(env)
    parents = dict(parents or {})
    pinned = data.get("pinned") if isinstance(data.get("pinned"), dict) else {}
    entries = data.get("codes") if isinstance(data.get("codes"), dict) else {}
    versions, feats = dict(ctx.versions), dict(ctx.site_features)
    for code in sorted(set(pinned) | set(entries) | set(parents)):
        inst = _installed(data, code)
        version = inst.version if inst is not None and inst.source == "reported" else None
        if version is None and code in parents:
            version = _parent_version(code, parents[code])
        if version is None and inst is not None:
            version = inst.version
        if version is not None:
            versions.setdefault(code, version)
        f = _features(data, code)
        if f is not None:
            feats.setdefault(code, f)
    return dataclasses.replace(ctx, versions=versions, site_features=feats)


def installed_text(code: str, env: Optional[Mapping[str, str]] = None) -> str:
    """``mace codes``' installed column: "<version> (<source>[, <module>])", with "; <PENDING>" while the code's table
    is the built-in pending one (its ``versions.json`` could not be read), or ``NOT_DETECTED`` (the reference MACE
    assumes, and how to give the version)."""
    from mace import codes
    inst = installed(code, env)
    try:
        table = codes.get(code).capabilities.versions
    except (codes.UnknownCode, codes.CodeUnavailable):
        table = None
    if inst is None:
        return NOT_DETECTED.format(reference=table.reference) if table is not None else NOT_DETECTED_NO_REFERENCE
    pending = "; " + PENDING if table is not None and table.pending else ""
    return "%s (%s%s%s)" % (inst.version, inst.source, ", " + inst.module if inst.module else "", pending)


# ---------------------------------------------------------------- what this build runs, feature by feature
#: the groups of ``feature_rows``, in their order, and the group of each feature axis (round 229: three groups)
FEATURE_GROUPS = ("Calculation types", "Methods", "Keywords")
GROUP_OF_AXIS = {"calc_type": "Calculation types", "method": "Methods", "keyword": "Keywords",
                 "spin_mode": "Keywords", "dimensionality": "Keywords", "ensemble": "Keywords"}
#: a ``keyword:`` row's name in the input's own words, by feature id (every ``keyword:`` id of a table has one)
KEYWORD_NAMES = {
    "keyword:diagonalization=ppcg": "diagonalization = 'ppcg'",
    "keyword:starting_magnetization>=1": "starting_magnetization of 1 or more",
    "keyword:thermo_colname": "thermo_modify colname",
}
#: the status of a row whose requirement the recorded build lacks
NOT_IN_BUILD = "not in this build"


def _refusal_tail(template: str) -> str:
    """A refusal template of ``mace.core.refusal`` after its feature and before its "; this site runs ..." clause:
    "needs {code} {min}", "needs a {code} build with {feature}" (the words ``offer()`` refuses with)."""
    return template.partition(";")[0].replace("{what} ", "", 1)


def feature_rows(code: str, ctx: Any = None) -> List[Dict[str, Any]]:
    """What the installed build of ``code`` runs: one dict per row of its version table,
    ``{"id", "group", "feature", "status", "note"}``, grouped in ``FEATURE_GROUPS`` order, table order within a
    group. ``ctx``: an ``OfferContext`` from ``offer_context()`` (the default), whose ``versions`` and
    ``site_features`` say what is installed.

    The status, by the checks ``offer()`` runs, in their order: "needs <code> <version>" when the row's
    ``min_version`` is above the installed version (the version check's refusal); ``NOT_IN_BUILD`` when the recorded
    build lacks what the row requires (the build check's; no record: the reference build is assumed), the note
    saying what; else ``base.feature_status``' word on the installed version, "validated" when no version is known
    or the installed version is the reference. A ``keyword:`` row is never refused (``offer()`` reads none). The
    note is the table's own, or what the build lacks. A code without a version table, or with the built-in pending
    one, has no rows. ``codes.UnknownCode`` for an unknown code."""
    from mace import codes
    from mace.codes import base
    from mace.core.refusal import NEEDS_BUILD, NEEDS_VERSION
    backend = codes.get(code)
    t = backend.capabilities.versions
    if t is None or t.pending:
        return []
    ctx = offer_context() if ctx is None else ctx
    inst = ctx.versions.get(code)
    ki = None if inst is None else base._key(backend, inst)
    at_reference = ki is None or ki == base._key(backend, t.reference)
    feats = ctx.site_features.get(code)
    out = []
    for fid, f in t.features.items():
        axis, _, value = fid.partition(":")
        if axis == "keyword":
            label = KEYWORD_NAMES.get(fid, value)
        else:
            label = base._what(axis, int(value) if axis == "dimensionality" else value)
        status, note = None, f.note
        if axis != "keyword":
            km = None if f.min_version is None or ki is None else base._key(backend, f.min_version)
            missing = f.requires - feats if f.requires and feats is not None else frozenset()
            if km is not None and ki < km:
                status = _refusal_tail(NEEDS_VERSION).format(code=base._product(backend), min=f.min_version)
            elif missing:
                status = NOT_IN_BUILD
                note = _refusal_tail(NEEDS_BUILD).format(code=base._product(backend), feature=", ".join(sorted(missing)))
        if status is None:
            status = "validated" if at_reference else base.feature_status(backend, f, ki)
        out.append({"id": fid, "group": GROUP_OF_AXIS[axis], "feature": label, "status": status, "note": note})
    return sorted(out, key=lambda r: FEATURE_GROUPS.index(r["group"]))


def feature_counts(rows: Sequence[Mapping[str, Any]]) -> Dict[str, int]:
    """The counts of ``feature_rows``' statuses: validated, checked, untested, needs_version, not_in_build."""
    out = {s: 0 for s in ("validated", "checked", "untested", "needs_version", "not_in_build")}
    for r in rows:
        s = r["status"]
        out[s if s in out else "not_in_build" if s == NOT_IN_BUILD else "needs_version"] += 1
    return out


# ---------------------------------------------------------------- the generated version tables
def table_path(code: str) -> Path:
    """``mace/codes/<code>/versions.json``: the table ``tests/tools/gen_version_tables.py`` writes."""
    return Path(__file__).resolve().parent / code / TABLE


def _table(code: str, data: Any):
    """The ``VersionTable`` (``pending=False``) a parsed ``versions.json`` gives; ValueError naming what is wrong."""
    from mace.codes.base import _FEATURE_AXES, FEATURE_STATUS, FeatureSupport, VersionTable
    if not isinstance(data, dict) or data.get("schema") != TABLE_SCHEMA:
        raise ValueError("the schema is not %s" % TABLE_SCHEMA)
    if data.get("code") != code:
        raise ValueError("the table is %r's, not %r's" % (data.get("code"), code))
    reference, floor, rows = data.get("reference"), data.get("floor"), data.get("features")
    if not isinstance(reference, str) or not reference or not (floor is None or isinstance(floor, str)):
        raise ValueError("the reference must be a version and the floor a version or null")
    if not isinstance(rows, dict):
        raise ValueError("features must be an object")
    features = {}
    for fid, row in rows.items():
        axis, sep, value = fid.partition(":")
        if not sep or not value or axis not in _FEATURE_AXES + ("keyword",):       # C1, as validate_capabilities
            raise ValueError("C1: feature %r must be '<axis>:<value>'" % fid)
        if not isinstance(row, dict) or set(row) - set(TABLE_FEATURE_KEYS):
            raise ValueError("feature %r has keys outside %s" % (fid, ", ".join(TABLE_FEATURE_KEYS)))
        status, at = row.get("status", "validated"), row.get("status_at", {})
        least, note, requires = row.get("min_version"), row.get("note", ""), row.get("requires", [])
        if status not in FEATURE_STATUS or not isinstance(at, dict) or any(s not in FEATURE_STATUS
                                                                           for s in at.values()):
            raise ValueError("feature %r: every status must be one of %s" % (fid, ", ".join(FEATURE_STATUS)))
        if not (least is None or isinstance(least, str)) or not isinstance(note, str) or not (
                isinstance(requires, list) and all(isinstance(r, str) for r in requires)):
            raise ValueError("feature %r: min_version, note or requires has the wrong type" % fid)
        features[fid] = FeatureSupport(min_version=least, status=status, requires=frozenset(requires), note=note,
                                       status_at=tuple(at.items()))
    return VersionTable(reference=reference, floor=floor, features=features, pending=False)


def load_table(code: str, *, path: Optional[Any] = None, fallback: Optional[Any] = None):
    """``code``'s generated version table (``table_path``, or ``path``) as a ``VersionTable`` with
    ``pending=False``. A missing or broken file logs one warning per code and gives ``fallback()`` (the code's
    built-in rows), or None without one; it never raises."""
    p = table_path(code) if path is None else Path(path)
    try:
        return _table(code, json.loads(p.read_text(encoding="utf-8")))
    except (OSError, ValueError, TypeError) as exc:    # boundary: a bad table must not stop mace; built-in rows
        why = exc.strerror if isinstance(exc, OSError) and exc.strerror else str(exc)
    if code not in _WARNED:
        _WARNED.add(code)
        logging.getLogger(__name__).warning("%s: %s; MACE uses its built-in version rows for %s", p, why, code)
    return None if fallback is None else fallback()


# ---------------------------------------------------------------- mace site check
def _user_keys(code: str, site: Any) -> list:
    """The keys of the user's site file that say where ``code`` is: its own table and ``[modules] <code>``."""
    sources = getattr(site, "sources", None) or {}
    out = []
    for k in sorted(sources):
        if not site.is_set(k):
            continue
        if k.startswith(code + ".") or k == "modules." + code:
            section, _, key = k.partition(".")
            out.append("[%s] %s" % (section, key))
        elif k == code:
            out.append("[modules] %s" % code)
    return out


def _not_found(code: str, site: Any, env: Dict[str, str]) -> str:
    """Why the module route (``module_hint``) found no version of ``code`` here: no module system (and no module the
    user's site file names), the module system does not list the runtime's modules, or their names give no
    version."""
    from mace import codes
    from mace.utils import envmodules
    try:
        backend = codes.get(code)
        modules = tuple(backend.runtime(site).modules)
    except (NotImplementedError, codes.CodeUnavailable, ValueError):
        modules = ()
    if not modules:
        return NOT_FOUND
    if not _named_module(code, site) and envmodules.module_system(env) is None:
        return NO_MODULE_SYSTEM
    if any(m in (envmodules.avail(m, env=env) or ()) for m in modules):
        return NO_VERSION_IN_NAME.format(modules=" ".join(modules))
    return NOT_LISTED.format(modules=" ".join(modules))


def site_item(site: Any, env: Optional[Mapping[str, str]] = None, only: Optional[Sequence[str]] = None
              ) -> Tuple[str, str, str]:
    """``mace site check``'s "Code versions" item as (status, detail, fix): detects (``detect_site``), stores the
    record and says what it found. ok when anything was found; skip when nothing was; warn only for a probed code
    whose keys the user's site file sets and that could not be run (so a site without these codes, or with the
    built-in values only, keeps its exit code). Every registered code is named, with what was found or why not
    (``_not_found``); ``only`` (``mace site check --code``) names just those codes, all are still detected and
    stored."""
    from mace import codes
    env = _env(env)
    found, failed = _detect_all(site, env)
    parts = []
    warn, fixes = [], []
    for code in codes.names():
        if only is not None and code not in only:
            continue
        label = codes.entry(code).label
        if code in found:
            d = found[code]
            v = d.version
            text = "%s %s (%s%s)" % (label, v.version, v.source, ": " + v.module if v.module else "")
            if d.features:
                pkgs = sum(1 for f in d.features if f.startswith("pkg:"))
                styles = sum(1 for f in d.features if ":" in f and not f.startswith("pkg:"))
                text += ", %d packages, %d styles" % (pkgs, styles)
            parts.append(text)
        elif code in failed:
            why = failed[code][0]
            keys = _user_keys(code, site)
            if keys:
                warn.append("%s: %s" % (label, why))
                fixes.extend(keys)
            else:
                parts.append("%s: %s" % (label, why))
        else:
            parts.append("%s: %s" % (label, _not_found(code, site, env)))
    _, stored_text = store(found, env)
    note = probe_timeout(env)[1] if any(c in PROBES for c in codes.names()) and probe_enabled(env) else ""
    detail = "; ".join(warn + parts + [stored_text] + ([note] if note else []))
    if warn:
        from mace.submission import site as site_mod
        where = str(site_mod.config_path(env) or "~/.config/mace/site.toml")
        return "warn", detail, "%s in %s" % (", ".join(fixes), where)
    return ("ok" if found else "skip"), detail, ""
