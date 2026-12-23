"""Install the optional Python packages of Settings > Install and set up > Python packages (``mace setup install
python`` and the GUI's ``install/python/`` routes): one plan, then the very line it shows.

Only the optional-only lines of requirements-optional.txt can be installed (``allowed``: the page's row ids, read
from the file, never typed here); any other name, path, URL, specifier or option is refused by name before any
command exists (``check``). ``command`` builds the argument lists from ``deps._pip`` for the Python that runs MACE
(no other Python: a package for this MACE must land where it runs); ``make_plan`` asks pip what it would do (its
dry run: that argument list plus ``DRY_RUN``, with pip's own index configuration and nothing added by MACE) and checks
everything before anything happens: the size, the files against the quota (``files_of`` over every distribution of
pip's report), the free space, a compiler for a build from source, a change to a distribution MACE itself needs, the
GPU and the licenses. ``install`` plans again, refuses a plan that changed since it was shown, runs the argument
list, imports each package once in a child process, and on a failure or a cancel removes exactly the distributions
this run added. MACE runs no conda command: conda-forge's builds in a conda environment are lines to copy.

Standard library only at import; the owners are imported inside the functions that ask them.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import shlex
import shutil
import subprocess
import sys
import sysconfig
import zipfile
from pathlib import Path
from statistics import median
from types import MappingProxyType
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from mace.utils.own_programs import NEUTRAL

from . import status

#: what pip's dry run adds to the install's argument list (its report on stdout, nothing else)
DRY_RUN = ("--dry-run", "--report", "-", "--quiet")
#: installed size = download size times this (``MACE_SETUP_SPACE_FACTOR``); the free-space check and the quota line
SPACE_FACTOR = 3.0
SPACE_FACTOR_ENV = "MACE_SETUP_SPACE_FACTOR"
TIMEOUT_ENV = "MACE_SETUP_TIMEOUT"
#: distributions a plan may not change (MACE's own requirements.txt is read too)
PROTECTED = frozenset({"numpy"})
#: a distribution whose files could not be counted adds at least these (its dist-info folder, METADATA, RECORD,
#: WHEEL and INSTALLER)
MIN_FILES = 5
#: sdists of the table that hold no compiled code (no compiler needed to build them)
PURE_SDISTS = frozenset({"pdbfixer", "bibtexparser"})

#: the files of each distribution of the 16 rows' closures as pip 26.2.2 resolved them for CPython 3.12 on Linux
#: (2026-12-03), ``files_of`` over its wheel's RECORD (an sdist's: the wheel pip built from it), with its download
#: in MB: {normalized name: (version, files, MB)}
FILES: Mapping[str, Tuple[str, int, float]] = MappingProxyType({
    "phonopy": ("4.13.0", 345, 0.65),
    "openpyxl": ("3.1.5", 428, 0.25),
    "scikit-image": ("0.26.0", 546, 13.56),
    "mcp": ("2.3.0", 300, 0.37),
    "mcp-types": ("2.3.0", 30, 0.07),
    "rdkit": ("2026.9.3", 1473, 29.67),
    "pymatgen": ("2026.10.24", 417, 0.83),
    "bsym": ("2.2.0", 41, 0.03),
    "icet": ("4.0", 181, 0.61),  # sdist (MB: the built wheel's; the sdist's download did not end in 900 s)
    "pyxtal": ("1.1.5", 260, 4.23),
    "packmol": ("21.2.3", 26, 1.22),
    "pdbfixer": ("1.12.0", 92, 0.67),  # sdist
    "openmm": ("8.6.1", 663, 14.41),
    "peptidebuilder": ("1.1.0", 16, 0.01),
    "biopython": ("1.88", 1082, 3.25),
    "pdb2pqr": ("3.8.0", 99, 0.21),
    "propka": ("3.5.1", 93, 0.10),
    "anyio": ("4.16.0", 112, 0.13),
    "ase": ("3.30.0", 2860, 3.07),
    "h5py": ("3.16.0", 180, 5.41),
    "httpx2": ("2.17.0", 79, 0.10),
    "httpcore2": ("2.17.0", 80, 0.09),
    "h11": ("0.16.0", 33, 0.04),
    "idna": ("3.20", 33, 0.07),
    "imageio": ("2.38.2", 129, 0.33),
    "importlib-metadata": ("10.2.0", 47, 0.03),
    "jsonschema": ("4.26.0", 94, 0.09),
    "attrs": ("26.1.0", 61, 0.07),
    "jsonschema-specifications": ("2025.9.1", 48, 0.02),
    "lazy-importer": ("0.1.0", 16, 0.01),
    "lazy-loader": ("0.6", 12, 0.01),
    "matplotlib": ("3.11.2", 943, 9.86),
    "contourpy": ("1.4.0", 48, 0.38),
    "cycler": ("0.12.1", 12, 0.01),
    "fonttools": ("4.69.1", 816, 6.74),
    "kiwisolver": ("1.5.1", 17, 1.48),
    "mmcif-pdbx": ("2.1.0", 22, 0.02),
    "networkx": ("3.7", 1291, 2.14),
    "numba": ("0.68.1", 1667, 3.89),
    "llvmlite": ("0.50.0", 94, 59.70),
    "numpy": ("2.5.5", 1495, 15.72),
    "opentelemetry-api": ("1.45.3", 113, 0.06),
    "packaging": ("26.4", 58, 0.14),
    "pandas": ("3.1.2", 3317, 12.03),
    "phonors": ("0.9.0", 14, 1.59),
    "pillow": ("13.0.0", 243, 7.14),
    "pydantic": ("2.14.4", 233, 0.49),
    "pydantic-core": ("2.50.5", 20, 2.26),
    "annotated-types": ("0.8.0", 14, 0.01),
    "pyjwt": ("2.15.1", 36, 0.03),
    "cryptography": ("51.0.0", 237, 4.92),
    "cffi": ("2.1.1", 58, 0.22),
    "pymatgen-core": ("2026.10.31", 565, 4.68),
    "bibtexparser": ("1.4.4", 24, 0.06),  # sdist
    "orjson": ("3.13.0", 18, 0.13),
    "joblib": ("1.6.0", 227, 0.31),
    "cloudpickle": ("3.1.3", 15, 0.02),
    "lxml": ("6.2.1", 226, 5.27),
    "monty": ("2026.10.21", 67, 0.06),
    "palettable": ("3.3.3", 381, 0.33),
    "plotly": ("7.2.0", 3880, 9.70),
    "narwhals": ("2.30.0", 380, 0.51),
    "pyocse": ("0.1.6", 82, 0.12),
    "pyparsing": ("3.3.3", 53, 0.13),
    "python-dateutil": ("4.0.0", 58, 0.09),
    "python-multipart": ("0.0.34", 28, 0.03),
    "pyyaml": ("6.0.4", 49, 0.85),
    "referencing": ("0.37.0", 39, 0.03),
    "requests": ("2.34.2", 50, 0.07),
    "charset-normalizer": ("3.5.3", 42, 0.26),
    "urllib3": ("2.8.0", 91, 0.14),
    "certifi": ("2026.11.20", 24, 0.13),
    "rpds-py": ("2026.9.1", 16, 0.37),
    "scipy": ("1.18.1", 2649, 35.34),
    "spglib": ("2.8.0", 53, 0.98),
    "sse-starlette": ("3.7.1", 20, 0.02),
    "starlette": ("1.10.0", 84, 0.08),
    "symfc": ("1.9.0", 152, 0.12),
    "sympy": ("1.14.0", 3440, 6.30),
    "mpmath": ("1.3.0", 193, 0.54),
    "tabulate": ("0.10.0", 15, 0.04),
    "tifffile": ("2026.11.26", 37, 0.28),
    "tqdm": ("4.70.1", 79, 0.08),
    "trainstation": ("1.2", 30, 0.03),
    "truststore": ("0.10.5", 22, 0.02),
    "typing-extensions": ("4.16.0", 10, 0.05),
    "typing-inspection": ("0.4.5", 17, 0.01),
    "uncertainties": ("3.2.3", 34, 0.06),
    "uvicorn": ("0.55.0", 119, 0.09),
    "click": ("8.5.1", 44, 0.13),
    "vasprun-xml": ("1.0.4", 16, 0.01),
    "zipp": ("4.1.2", 26, 0.01),
    "et-xmlfile": ("2.0.0", 17, 0.02),
    "psutil": ("7.2.2", 30, 0.16),
    "pycparser": ("3.12", 25, 0.06),
    "ruamel-yaml": ("0.19.1", 80, 0.12),
    "scikit-learn": ("1.9.1", 1915, 9.17),
    "threadpoolctl": ("3.8.0", 10, 0.03),
    "toml": ("0.10.2", 19, 0.02),
    "tzdata": ("2026.6", 703, 0.35),
    "xmltodict": ("1.0.5", 11, 0.01),
})
#: files per MB of download for a distribution outside the table: the median of ``FILES`` (the same formula)
FILES_PER_MB = round(median(f / mb for _, f, mb in FILES.values() if mb))

NOT_LISTED = "{name} is not an optional package MACE lists (mace setup list --page python)"
RUNS = "MACE runs: {line}"
SIZE = "About {down} MB to download and about {inst} MB and {about} {files:,} files once installed."
STALE = "The plan changed since it was shown ({what}): look at it again."
WOULD_CHANGE = "Would change {name} {old} -> {new}."
NO_INDEX = ("No package index answers from this machine ({last}): on a compute node without the internet, run it on "
            "a node that has it (a dev node).")
NO_COMPILER = "{name} is built from its source here, which needs a C++ compiler; none was found on the PATH."
GPU = "OpenMM runs on the CPU here; its CUDA platform needs an NVIDIA GPU and its CUDA build."
INSTALLED = "Installed: {names}."
CANCELED = "Canceled. MACE removed what this run had added: {names}."
FAILED = "The install failed: {reason}. MACE removed what this run had added: {names}. The log shows each step."
NO_IMPORT = "{name} is installed but does not import: {error}."
NOT_DEFAULT = "{name} is not a default component ({verdict}): MACE does not install it"
NOTHING = "nothing"


class PlanChanged(RuntimeError):
    """The plan made again before the install is not the one the user saw (409, exit 2)."""


class PlanRefused(RuntimeError):
    """The plan has problems: nothing starts (400, exit 2)."""


# ---------------------------------------------------------------- the allow-list
def allowed() -> Dict[str, Dict[str, Any]]:
    """The installable items, by row id: the optional-only lines of requirements-optional.txt
    (``status.python_items``), in file order; none when the file is not in this MACE."""
    return {it["id"]: it for it in status.python_items() or []}


def __getattr__(name: str):
    if name == "ITEMS":                       # read from the file when asked, never typed twice
        return tuple(allowed())
    raise AttributeError(name)


def _find(name: Any, known: Mapping[str, Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not isinstance(name, str):
        return None
    return known.get(name) or next((it for it in known.values() if it["dist"] == name), None)


def refused(items: Iterable[Any]) -> List[str]:
    """Each name of ``items`` that is not an item, in its sentence (``NOT_LISTED``)."""
    known = allowed()
    return [NOT_LISTED.format(name=n if isinstance(n, str) else json.dumps(n)) for n in items if _find(n, known) is None]


def check(items: Iterable[Any]) -> List[Dict[str, Any]]:
    """The items of ``items``, each a row id (or its distribution's own name) compared as a whole string; anything
    else is refused by name (ValueError) before any command exists."""
    known = allowed()
    out: List[Dict[str, Any]] = []
    for name in items:
        it = _find(name, known)
        if it is None:
            raise ValueError(NOT_LISTED.format(name=name if isinstance(name, str) else json.dumps(name)))
        if it not in out:
            out.append(it)
    return out


def _component(item: Mapping[str, Any]) -> Optional[str]:
    from mace.builder import deps
    return next((name for name, p in deps.COMPONENTS.items()
                 if p.dist and p.kind in ("python", "program") and status.normalized(p.dist) == item["id"]), None)


def _license(item: Mapping[str, Any]) -> Tuple[str, str]:
    from mace.builder import licenses
    comp = _component(item)
    lic = licenses.COMPONENTS.get(comp) if comp else None
    return (lic.license, lic.verdict) if lic else (item["license"], "default")


# ---------------------------------------------------------------- the command
def command(items: Iterable[Any]) -> List[List[str]]:
    """The argument lists that install ``items`` into the Python that runs MACE (``deps._pip`` with each line's
    specifier). In a writable conda environment conda-forge's builds are left out: MACE runs no conda command."""
    from mace.builder import deps
    chosen = check(items)
    conda = deps._conda_env()
    names = [it["dist"] for it in chosen if not (conda and it["dist"].lower() in deps.CONDA_FORGE)]
    if not names:
        return []
    return deps._pip(names, {it["dist"]: it["spec"] for it in chosen if it["spec"]}, argv=True)[2]


def _hooked(argv: Sequence[str]) -> List[str]:
    """``argv`` as it runs; with MACE_TEST_HOOKS=1 a test's fake pip (MACE_TEST_SETUP_PIP) runs in front of it and
    is given the whole list."""
    fake = os.environ.get("MACE_TEST_SETUP_PIP") if os.environ.get("MACE_TEST_HOOKS") == "1" else None
    return ([fake] if fake else []) + list(argv)


def _run(argv: Sequence[str], log: Callable[[str], None], canceled: Callable[[], bool], timeout: float) -> int:
    from mace.preopt import mlip_install
    return mlip_install.run_step(_hooked(argv), log, canceled, timeout=timeout)


def timeout_s(value: Optional[float] = None) -> float:
    """One step's limit: ``value``, else MACE_SETUP_TIMEOUT, else ``mlip_install.STEP_TIMEOUT``."""
    from mace.preopt import mlip_install
    for v in (value, os.environ.get(TIMEOUT_ENV)):
        try:
            if v is not None and float(v) > 0:
                return float(v)
        except ValueError:
            pass
    return mlip_install.STEP_TIMEOUT


def space_factor() -> float:
    try:
        v = float(os.environ.get(SPACE_FACTOR_ENV, ""))
        return v if v > 0 else SPACE_FACTOR
    except ValueError:
        return SPACE_FACTOR


# ---------------------------------------------------------------- the files a distribution adds
def _placed(path: str) -> str:
    """A RECORD path where it lands: a wheel's ``<name>.data/purelib|platlib/`` beside the packages, its scripts and
    data outside them."""
    p = path.replace("\\", "/")
    while p.startswith("./"):
        p = p[2:]
    head, _, rest = p.partition("/")
    if head.endswith(".data") and rest:
        scheme, _, tail = rest.partition("/")
        if scheme in ("purelib", "platlib"):
            return tail
        return "../" + ("bin" if scheme == "scripts" else scheme) + "/" + tail
    return p


def files_of(paths: Iterable[str]) -> int:
    """The files and folders the file quota counts for a distribution whose RECORD lists ``paths``: the lines that
    are not ``.pyc``, one ``.pyc`` per ``.py`` (pip compiles each at install), each distinct folder, and one
    ``__pycache__`` per folder that holds a ``.py``. The same number from a wheel's RECORD (with what pip adds,
    ``wheel_paths``) and from an installed one."""
    files, py, folders, pyfolders = set(), set(), set(), set()
    for raw in paths:
        p = _placed(str(raw))
        if not p or p.endswith("/") or p.endswith(".pyc"):
            continue
        files.add(p)
        parts = p.split("/")
        if p.endswith(".py") and not p.startswith("../"):
            py.add(p)
            pyfolders.add("/".join(parts[:-1]))
        for i in range(1, len(parts)):
            d = "/".join(parts[:i])
            if d.strip("./"):
                folders.add(d)
    return len(files) + len(py) + len(folders) + len(pyfolders)


def wheel_paths(wheel: Any, requested: bool = False) -> List[str]:
    """A wheel's RECORD paths and what pip writes beside them at install: INSTALLER, REQUESTED for a requested
    distribution, and one script per console or GUI entry point."""
    with zipfile.ZipFile(wheel) as z:
        names = z.namelist()
        rec = next(n for n in names if n.endswith(".dist-info/RECORD") and n.count("/") == 1)
        info = rec.rsplit("/", 1)[0]
        paths = [r[0] for r in csv.reader(io.StringIO(z.read(rec).decode("utf-8"))) if r]
        paths += [info + "/INSTALLER"] + ([info + "/REQUESTED"] if requested else [])
        ep = info + "/entry_points.txt"
        if ep in names:
            section = None
            for line in z.read(ep).decode("utf-8").splitlines():
                line = line.strip()
                if line.startswith("["):
                    section = line.strip("[]").strip()
                elif "=" in line and section in ("console_scripts", "gui_scripts"):
                    paths.append("../bin/" + line.split("=", 1)[0].strip())
    return paths


def _local(url: str) -> Optional[Path]:
    if not url.startswith("file:"):
        return None
    from urllib.parse import unquote, urlparse
    p = Path(unquote(urlparse(url).path))
    return p if p.is_file() else None


def _counted(entry: Mapping[str, Any]) -> Dict[str, Any]:
    """One distribution of pip's report: its name, version, whether it is built from source, its download MB and
    its files, with how they were counted (``formula`` from a wheel at hand, ``table``, ``per-mb``, or ``floor``)."""
    meta = entry.get("metadata") or {}
    name, version = str(meta.get("name") or "?"), str(meta.get("version") or "?")
    url = str((entry.get("download_info") or {}).get("url") or "")
    sdist = not url.split("#")[0].split("?")[0].endswith(".whl")
    out = {"name": name, "version": version, "requested": bool(entry.get("requested")), "sdist": sdist,
           "download_mb": None, "files": MIN_FILES, "counted": "floor"}
    local = _local(url)
    row = FILES.get(status.normalized(name))
    if local is not None:
        out["download_mb"] = local.stat().st_size / 1e6
        if not sdist:
            try:
                out.update(files=files_of(wheel_paths(local, out["requested"])), counted="formula")
            except (OSError, KeyError, StopIteration, zipfile.BadZipFile, UnicodeDecodeError):
                pass
    if out["counted"] == "floor" and row is not None:
        out.update(files=row[1], counted="table")
        if out["download_mb"] is None:
            out["download_mb"] = row[2]
    if out["counted"] == "floor" and out["download_mb"]:
        out.update(files=max(MIN_FILES, round(FILES_PER_MB * out["download_mb"])), counted="per-mb")
    return out


# ---------------------------------------------------------------- the plan
def _report(text: str) -> Optional[Dict[str, Any]]:
    """pip's JSON report from its output (``--report -``; a warning may stand before it)."""
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if line.strip() == "{":
            try:
                data, _ = json.JSONDecoder().raw_decode("\n".join(lines[i:]))
            except ValueError:
                continue
            if isinstance(data, dict) and isinstance(data.get("install"), list):
                return data
    return None


def _dry_run(argv: Sequence[str], timeout: float) -> Tuple[int, str]:
    """pip's dry run: its exit code and what it printed."""
    from mace.preopt import mlip_install
    out: List[str] = []

    def keep(line: str) -> None:
        if not line.startswith("$ "):
            out.append(line[2:] if line.startswith("  ") else line)
    try:
        rc = _run(argv, keep, lambda: False, timeout)
    except mlip_install.InstallError as exc:
        return 1, "\n".join(out + [str(exc)])
    return rc, "\n".join(out)


def _installed() -> Dict[str, str]:
    from importlib import metadata
    out: Dict[str, str] = {}
    for d in metadata.distributions():
        try:
            name = d.metadata["Name"]
        except (KeyError, TypeError):
            continue
        if name:
            out.setdefault(status.normalized(name), d.version)
    return out


def _required() -> set:
    try:
        return status._names(status.REQUIRED.read_text(encoding="utf-8")) | PROTECTED
    except OSError:
        return set(PROTECTED)


def _mb(n: float) -> str:
    return f"{n:,.1f}" if n < 10 else f"{n:,.0f}"


def _gb(n: float) -> str:
    return f"{n / 1e12:.0f} TB free" if n >= 1e13 else f"{n / 1e9:.0f} GB free"


def make_plan(items: Iterable[Any], *, index_runner: Optional[Callable[[Sequence[str]], Tuple[int, str]]] = None,
              quota_runner: Optional[Callable[[], Optional[str]]] = None,
              timeout: Optional[float] = None) -> Dict[str, Any]:
    """What ``install`` would do, every check made first: ``problems`` (it would not start) and ``warnings`` (it
    would). ``index_runner(argv) -> (exit code, output)`` runs pip's dry run (a test passes its own); ``digest``
    names the distributions and versions it would install, so a changed plan is refused at the start."""
    from mace.preopt import mlip_install
    chosen = check(items)
    problems: List[str] = []
    warnings: List[str] = []
    rows, ids = [], []
    for it in chosen:
        state, kind, cmd, where = status._python_route(it["dist"])
        license, verdict = _license(it)
        rows.append({"id": it["id"], "dist": it["dist"], "spec": it["spec"], "license": license, "verdict": verdict,
                     "route": kind, "state": state, "command": "" if kind == "install" else cmd,
                     "where": "" if kind == "install" else where})
        if verdict != "default":
            problems.append(NOT_DEFAULT.format(name=it["dist"], verdict=verdict))
        elif kind == "install":
            ids.append(it["id"])
    if not chosen:
        problems.append("Choose at least one package.")
    elif not ids and not problems:
        problems += list(dict.fromkeys(r["where"] for r in rows if r["where"]))
    argvs = command(ids) if ids and not problems else []
    limit = timeout_s(timeout)
    dists: List[Dict[str, Any]] = []
    report = None
    for argv in argvs:
        rc, text = (index_runner or (lambda a: _dry_run(a, limit)))(list(argv) + list(DRY_RUN))
        text = status.redact(text)
        report = _report(text) if rc == 0 else None
        if report is None:
            last = next((ln.strip() for ln in reversed(text.splitlines()) if ln.strip()), f"exit code {rc}")
            problems.append(NO_INDEX.format(last=last[:300]))
            break
        dists += [_counted(e) for e in report["install"]]
    have = _installed() if dists else {}
    need = _required()
    changes = []
    for d in dists:
        old = have.get(status.normalized(d["name"]))
        if old is not None and old != d["version"]:
            sentence = WOULD_CHANGE.format(name=d["name"], old=old, new=d["version"])
            changes.append({"name": d["name"], "old": old, "new": d["version"]})
            (problems if status.normalized(d["name"]) in need else warnings).append(sentence)
    if any(d["sdist"] and status.normalized(d["name"]) not in PURE_SDISTS for d in dists) \
            and not (shutil.which("c++") or shutil.which("g++")):
        problems += [NO_COMPILER.format(name=d["name"]) for d in dists
                     if d["sdist"] and status.normalized(d["name"]) not in PURE_SDISTS]
    if "openmm" in ids and not mlip_install.gpu_present():
        warnings.append(GPU)
    down = sum(d["download_mb"] or 0.0 for d in dists)
    inst = down * space_factor()
    files = sum(d["files"] for d in dists)
    exact = all(d["counted"] != "floor" for d in dists)
    target = Path(sysconfig.get_paths()["purelib"])
    quota = mlip_install.quota_lines(target, round(inst, 1), files, runner=quota_runner) if argvs else []
    free = mlip_install.free_bytes(target)
    if argvs and free is not None and free < inst * 1e6:
        problems.append(f"only {free / 1e9:.1f} GB free under {target}; about {inst / 1000:.1f} GB is needed")
    digest = hashlib.sha256(json.dumps({"argv": argvs, "dists": sorted((status.normalized(d["name"]), d["version"])
                                                                       for d in dists)}).encode()).hexdigest()[:16]
    return {"items": [it["id"] for it in chosen], "rows": rows, "install": ids, "argv": argvs,
            "lines": [RUNS.format(line=shlex.join(a)) for a in argvs], "python": sys.executable,
            "target": str(target), "dists": dists, "changes": changes, "download_mb": round(down, 1),
            "installed_mb": round(inst, 1), "files": files, "files_exact": exact,
            "size": SIZE.format(down=_mb(down), inst=_mb(inst), about="about" if exact else "at least", files=files)
            if dists else "", "quota": quota, "free_bytes": free, "free": _gb(free) if free is not None else "",
            "space_factor": space_factor(), "timeout": limit, "problems": problems, "warnings": warnings,
            "digest": digest}


# ---------------------------------------------------------------- the install
def log_path() -> Path:
    """The last install's log, beside attempts.json (a failed row names it)."""
    return status.attempts_path().with_name("install-python.log")


def _pip_list(timeout: float) -> Dict[str, str]:
    """What pip says is installed now, ``{normalized name: version}``."""
    from mace.preopt import proc
    try:
        r = subprocess.run(_hooked([sys.executable, "-m", "pip", "list", "--format", "json"]), capture_output=True,
                           text=True, timeout=min(timeout, 300), cwd=NEUTRAL, stdin=subprocess.DEVNULL, env=proc.child_env(
                               PIP_DISABLE_PIP_VERSION_CHECK="1", PIP_NO_INPUT="1"))
        rows = json.loads(r.stdout or "[]")
    except (OSError, subprocess.SubprocessError, ValueError):
        return {}
    return {status.normalized(str(x.get("name"))): str(x.get("version")) for x in rows if isinstance(x, dict)}


def _imports(item: Mapping[str, Any]) -> Optional[str]:
    """None when ``item`` imports in a child process of this Python (a program: when it is found), else the error."""
    from mace.builder import deps
    comp = _component(item)
    probe = deps.COMPONENTS.get(comp) if comp else None
    if probe is not None and probe.kind == "program":
        deps.reset()
        ok, why = deps.status(comp)
        return None if ok else why
    module = probe.target if probe is not None else status.PY_IMPORT.get(item["id"], item["id"])
    try:
        r = subprocess.run([sys.executable, "-c", f"import {module}"], capture_output=True, text=True, timeout=300,
                           cwd=NEUTRAL, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError) as exc:
        return str(exc)
    if r.returncode == 0:
        return None
    return next((ln.strip() for ln in reversed(r.stderr.splitlines()) if ln.strip()), f"exit code {r.returncode}")


def install(plan: Mapping[str, Any], digest: str, *, log: Callable[[str], None] = print,
            canceled: Callable[[], bool] = lambda: False, progress: Optional[Callable[[float, str], None]] = None,
            index_runner=None, quota_runner=None, timeout: Optional[float] = None) -> Dict[str, Any]:
    """Plan again and run it when it is the plan the user saw (``digest``): the argument lists of ``command``, then
    each package imported once in a child process. On a failure or a cancel the distributions this run added are
    uninstalled (one that was there before is never touched). Returns ``{installed, changed, failed_imports, text}``;
    raises PlanChanged, PlanRefused, or mlip_install's InstallError and InstallCanceled after the rollback."""
    import importlib
    from mace.builder import deps
    from mace.preopt import mlip_install
    limit = timeout_s(timeout if timeout is not None else plan.get("timeout"))
    fresh = make_plan(plan.get("items") or [], index_runner=index_runner, quota_runner=quota_runner, timeout=limit)
    if fresh["digest"] != digest:
        seen = {(d["name"], d["version"]) for d in plan.get("dists") or []}
        now = {(d["name"], d["version"]) for d in fresh["dists"]}
        what = ", ".join([f"now {n} {v}" for n, v in sorted(now - seen)] + [f"not {n} {v}" for n, v in
                                                                             sorted(seen - now)]) or "its command"
        raise PlanChanged(STALE.format(what=what))
    if fresh["problems"]:
        raise PlanRefused("; ".join(fresh["problems"]))
    for argv in fresh["argv"]:                # the button runs pip into this Python only: never conda, never --user
        if list(argv[:4]) != [sys.executable, "-m", "pip", "install"] or "--user" in argv:
            raise PlanRefused(f"MACE runs only {sys.executable} -m pip install here, not {shlex.join(argv)}")
    path = log_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(path, "w", encoding="utf-8")

    def say(text: str) -> None:
        for line in status.redact(text).splitlines() or [""]:
            fh.write(line + "\n")
            fh.flush()
            log(line)

    def step(frac: float, text: str) -> None:
        say(f"== {text}")
        if progress:
            progress(frac, text)
    ids = list(fresh["install"])
    try:
        try:
            with status.attempt(ids, log=str(path)):
                step(0.02, "What is installed now (pip list)")
                before = _pip_list(limit)
                try:
                    step(0.05, "Installing " + ", ".join(fresh["install"]))
                    for argv in fresh["argv"]:
                        rc = _run(argv, say, canceled, limit)
                        if rc != 0:
                            raise mlip_install.InstallError(f"pip install stopped with exit code {rc}")
                except (mlip_install.InstallError, mlip_install.InstallCanceled) as exc:
                    added = sorted(set(_pip_list(limit)) - set(before))
                    if added:
                        say("== Removing what this run added: " + ", ".join(added))
                        _run([sys.executable, "-m", "pip", "uninstall", "-y", *added], say, lambda: False, limit)
                    names = ", ".join(added) or NOTHING
                    if isinstance(exc, mlip_install.InstallCanceled):
                        raise mlip_install.InstallCanceled(CANCELED.format(names=names)) from exc
                    raise mlip_install.InstallError(FAILED.format(reason=str(exc).rstrip("."), names=names)) from exc
        except mlip_install.InstallCanceled:
            for item in ids:                  # a cancel is no failure: the row goes back to what the probe finds
                status.record_attempt(item, None)
            raise
        after = _pip_list(limit)
        deps.reset()
        importlib.invalidate_caches()
        step(0.9, "Each package imports (a child process of this Python)")
        failed: Dict[str, str] = {}
        for it in check(ids):
            err = _imports(it)
            if err is not None:
                failed[it["id"]] = NO_IMPORT.format(name=it["dist"], error=err)
                status.record_attempt(it["id"], "failed", reason=failed[it["id"]], log=str(path))
                say(failed[it["id"]])
        added = sorted(set(after) - set(before))
        changed = sorted(n for n in set(after) & set(before) if after[n] != before[n])
        text = INSTALLED.format(names=", ".join(added) or NOTHING)
        say(text)
        return {"installed": added, "changed": changed, "failed_imports": failed, "text": text, "log": str(path)}
    finally:
        fh.close()
