"""Component probes, the reason templates and the one GPU rule (BUILDER §11, BK73, BK80-BK84).

A probe never imports the component (BK80). A missing component grays only its kinds, with one
reason per case (BK81); the run-time import goes through ``require`` (or, for a plain import, ``load``)
so a broken install gives the same reason the manifest shows (BK82). Guarded (BK3): standard library
and ``mace.core`` only; ``mace.gui`` is imported inside ``gpu_device``.
"""
from __future__ import annotations

import contextlib
import importlib
import importlib.util
import logging
import os
import shlex
import shutil
import site
import subprocess
import sys
import sysconfig
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType, ModuleType
from typing import Dict, Iterator, List, Mapping, Optional, Sequence, Set, Tuple

from mace.core.refusal import Refusal, RefusedError

__all__ = ["Probe", "COMPONENTS", "TEMPLATES", "MISSING_PACKAGE", "MISSING_PROGRAM", "MISSING_ENV",
           "MISSING_ASSET", "WRONG_INPUT", "NO_SOURCE", "NEEDS_KEY", "MISSING_JULIA_PACKAGE", "status", "refusal",
           "require", "load", "lost", "reset", "gpu_device", "period_label", "how", "ROUTE_RANK"]

log = logging.getLogger(__name__)

# BK81: one reason per case (R-1); the Builder's capability data (CODES R-2)
MISSING_PACKAGE = "{kind} needs the Python package {package} ({hint})"
MISSING_PROGRAM = "{kind} needs the program {program} on PATH ({hint})"
MISSING_ENV = "{kind} runs in its own environment: run mace build setup {tool} first"
MISSING_ASSET = "{kind} needs {tool}, downloaded once with its license shown: run mace build setup {tool}"
WRONG_INPUT = "{kind} builds from {accepted} structures; this one is {actual}"
NO_SOURCE = "{kind} needs an open structure"
NEEDS_KEY = "{kind} needs a Materials Project API key in the MP_API_KEY environment variable"
#: R456-F-5: julia is on PATH but cannot find the package (not one of BK81's cases: the contract has no Julia package)
MISSING_JULIA_PACKAGE = "{kind} needs the Julia package {package} ({hint})"

TEMPLATES: Mapping[str, str] = MappingProxyType({
    "MISSING_PACKAGE": MISSING_PACKAGE, "MISSING_PROGRAM": MISSING_PROGRAM, "MISSING_ENV": MISSING_ENV,
    "MISSING_ASSET": MISSING_ASSET, "WRONG_INPUT": WRONG_INPUT, "NO_SOURCE": NO_SOURCE, "NEEDS_KEY": NEEDS_KEY})

PROBE_KINDS = ("python", "program", "env", "asset", "julia", "data")


@dataclass(frozen=True)
class Probe:
    name: str                        # the component name
    kind: str                        # in PROBE_KINDS
    target: str                      # module / executable / env / asset / Julia package / host
    dist: str = ""                   # the pip distribution (install hint and version)
    hint: str = ""                   # "pip install rdkit", "mace build setup pormake", ...

    def __post_init__(self):
        if self.kind not in PROBE_KINDS:
            raise ValueError(f"Probe {self.name}: kind {self.kind!r} is not one of {', '.join(PROBE_KINDS)}")


def _py(name, target=None, dist=None, hint=None):
    target = target or name
    dist = dist or name
    return Probe(name, "python", target, dist, hint or f"pip install {dist}")


#: BK106: one probe per BUILDER_LICENSES.md component a kind may declare (excluded and kind-less
#: rows, e.g. DSSR, have a license row in licenses.py but no probe, so no kind can name them)
COMPONENTS: Mapping[str, Probe] = MappingProxyType({p.name: p for p in (
    _py("ase"), _py("spglib"), _py("rdkit"),
    Probe("ketcher", "asset", "ketcher", hint="mace build setup ketcher"),
    _py("pymatgen"), _py("bsym"),
    Probe("enumlib", "program", "enum.x",
          hint="conda install -c conda-forge enumlib, or build enumlib from github.com/msg-byu/enumlib"),
    _py("icet"), _py("pyxtal"),
    Probe("mattergen", "env", "mattergen", hint="mace build setup mattergen"),
    Probe("packmol", "program", "packmol", dist="packmol", hint="pip install packmol"),
    Probe("pormake", "env", "pormake", hint="mace build setup pormake"),
    Probe("crystalnets", "julia", "CrystalNets",
          hint="install Julia (conda install -c conda-forge julia, or julialang.org) and the CrystalNets.jl package"),
    Probe("rcsr", "data", "mace/analysis/rcsr_data"),
    Probe("epinet", "asset", "epinet", hint="mace build setup epinet"),
    Probe("cod", "data", "www.crystallography.net"), Probe("rcsb", "data", "files.rcsb.org"),
    Probe("afdb", "data", "alphafold.ebi.ac.uk"), Probe("oqmd", "data", "oqmd.org"),
    Probe("materials-project", "data", "api.materialsproject.org"),
    Probe("materials-project-nc", "data", "api.materialsproject.org"),
    _py("pdbfixer"), _py("openmm"), _py("pdb2pqr"), _py("propka"),
    _py("peptidebuilder", target="PeptideBuilder", dist="PeptideBuilder"),
    _py("biopython", target="Bio", dist="biopython"),
    Probe("3dna", "program", "fiber",
          hint="install 3DNA v2.4.9 or later, BSD-3-Clause, from github.com/x3dna-dssr/x3dna-v2.4"),
)})

#: R456-F-5: the Julia package probe asks julia where the package is (``Base.find_package``: nothing is loaded, so it
#: takes julia's start only), bounded by JULIA_PROBE_S seconds (``MACE_JULIA_PROBE_TIMEOUT``, decision 58); a probe
#: that does not answer in time grays nothing (the run then says what julia found). Cached per julia and Julia
#: environment until ``reset()``.
JULIA_PROBE_S = 20.0
JULIA_PROBE_ENV = "MACE_JULIA_PROBE_TIMEOUT"
_JULIA_VARS = ("JULIA_PROJECT", "JULIA_LOAD_PATH", "JULIA_DEPOT_PATH")
_JULIA: Dict[Tuple[str, ...], bool] = {}

_CACHE: Dict[str, Tuple[bool, str]] = {}
#: components whose import failed inside ``require``: grayed until ``reset()`` though a probe finds them (BK82)
_BROKEN: Set[str] = set()


def reset() -> None:
    """Forget the cached probe results (tests; a setup step that installed something)."""
    _CACHE.clear()
    _BROKEN.clear()
    _JULIA.clear()


def _data_dir() -> Path:
    base = os.environ.get("XDG_DATA_HOME") or os.path.join(os.path.expanduser("~"), ".local", "share")
    return Path(base) / "mace-tool" / "builder"


def _missing(p: Probe) -> str:
    """The reason for a missing component, with ``{kind}`` left for the kind's title."""
    if p.kind == "python":
        return MISSING_PACKAGE.format(kind="{kind}", package=p.dist, hint=p.hint)
    if p.kind == "julia" and shutil.which("julia") is not None:
        return MISSING_JULIA_PACKAGE.format(kind="{kind}", package=p.target, hint=p.hint)
    if p.kind in ("program", "julia"):
        return MISSING_PROGRAM.format(kind="{kind}", program=p.target if p.kind == "program" else "julia",
                                      hint=p.hint)
    if p.kind == "env":
        return MISSING_ENV.format(kind="{kind}", tool=p.name)
    return MISSING_ASSET.format(kind="{kind}", tool=p.name)


def _probe(p: Probe) -> bool:
    if p.kind == "python":
        try:
            return importlib.util.find_spec(p.target) is not None
        except (ImportError, ValueError):
            return False
    if p.kind == "program":
        return shutil.which(p.target) is not None
    if p.kind == "julia":
        return _julia_has(p.target)
    if p.kind == "env":
        try:                                             # envs.py (PB-E1) owns the environments
            if importlib.util.find_spec("mace.builder.envs") is None:
                return False
        except (ImportError, ValueError):
            return False
        import mace.builder.envs as envs
        return bool(envs.ready(p.name))
    if p.kind == "asset":
        return (_data_dir() / p.target / "manifest.json").is_file()
    return True                                          # data endpoints: network errors are run-time refusals


def _julia_timeout() -> float:
    raw = os.environ.get(JULIA_PROBE_ENV, "").strip()
    try:
        t = float(raw) if raw else JULIA_PROBE_S
    except ValueError:
        t = JULIA_PROBE_S
    return t if 0 < t < float("inf") else JULIA_PROBE_S


def _julia_has(package: str) -> bool:
    """Whether the julia on PATH finds ``package`` (R456-F-5), once per julia and Julia environment."""
    exe = shutil.which("julia")
    if exe is None:
        return False
    key = (os.path.realpath(exe), package) + tuple(os.environ.get(v, "") for v in _JULIA_VARS)
    if key not in _JULIA:
        program = f'exit(Base.find_package("{package}") === nothing ? 3 : 0)'
        try:
            proc = subprocess.run([exe, "--startup-file=no", "--history-file=no", "-e", program], capture_output=True,
                                  text=True, timeout=_julia_timeout(), stdin=subprocess.DEVNULL)
            _JULIA[key] = proc.returncode == 0
        except subprocess.TimeoutExpired:
            log.warning("julia did not say within %g s whether it has %s; the kind stays offered", _julia_timeout(),
                        package)
            _JULIA[key] = True
        except OSError as exc:
            log.warning("julia could not be started to look for %s: %s", package, exc)
            _JULIA[key] = False
    return _JULIA[key]


def status(name: str) -> Tuple[bool, str]:
    """``(ok, reason)`` of a component; the reason holds ``{kind}`` for the kind's title ("" when ok). A found
    component is cached per process; a missing one is probed again on the next call, so a package installed
    while ``mace gui`` runs is offered without a restart (the probes are cheap, BK80), unless its import failed
    inside ``require``."""
    hit = _CACHE.get(name)
    if hit is not None and (hit[0] or name in _BROKEN):
        return hit
    p = COMPONENTS[name]
    if hit is not None and p.kind == "python":
        importlib.invalidate_caches()                    # the finders' directory listings may predate the install
    ok = _probe(p)
    _CACHE[name] = (ok, "" if ok else _missing(p))
    return _CACHE[name]


def refusal(name: str, kind_title: str) -> Optional[Refusal]:
    """The refusal a missing component gives a kind, or None."""
    ok, reason = status(name)
    if ok:
        return None
    return Refusal(reason.replace("{kind}", kind_title), axis="component", value=name, category="build")


#: what removes a refusal (``how``): a pip install into the Python that runs MACE, a program, Julia, a Builder setup
#: (``mace build setup``), the dated acknowledgment, or the user's own key. ``mace build list`` counts a kind under
#: its hardest route (the highest rank).
ROUTE_RANK: Mapping[str, int] = MappingProxyType({"pip": 0, "program": 1, "julia": 1, "setup": 2, "acknowledge": 3,
                                                  "key": 3})
#: the packages and programs conda-forge builds (enumlib and julia name it in their hints): in a conda environment
#: its line comes first, so pip does not replace conda's own builds
CONDA_FORGE = frozenset({"icet", "pdbfixer", "openmm", "packmol"})
WHERE_PIP = "Run it in a terminal on the computer that runs MACE: it installs into the Python that runs MACE."
WHERE_CONDA = " This Python is a conda environment: conda-forge's builds come first, pip installs the rest."
WHERE_USER = ("This Python's own folder cannot be written from your account, so the command installs into your user "
              "folder; start mace gui again afterwards.")
WHERE_NONE = ("This Python's packages cannot be changed from your account: make a Python environment of your own "
              "(python -m venv), install MACE into it and start mace gui from it.")
WHERE_COMPILER = " PyPI has no ready-made build of icet: pip builds it, which needs a C++ compiler."
WHERE_SCRIPTS = " The packmol program lands in {folder}, which must be on the PATH mace gui starts with"
WHERE_PROGRAM = "Run it in a terminal on the computer that runs MACE: {what}; then start mace gui again."
CN_ADD = 'using Pkg; Pkg.add("CrystalNets")'
#: a program or Julia package with no single install line here: the steps in words, and the upstream page
STEPS: Mapping[str, str] = MappingProxyType({
    "enumlib": ("No single command installs enumlib here (conda-forge builds it for a conda environment on Linux and "
                "macOS: conda install -c conda-forge enumlib): build it from its source on the page below and put "
                "enum.x on the PATH mace gui starts with."),
    "crystalnets": ("No single command installs Julia here: install it from the page below, then run julia -e "
                    "'using Pkg; Pkg.add(\"CrystalNets\")' and start mace gui again."),
    "3dna": ("No single command installs 3DNA here: download v2.4.9 or later (BSD-3-Clause) from the page below, set "
             "X3DNA to its folder and put its bin folder on the PATH mace gui starts with.")})
UPSTREAM: Mapping[str, str] = MappingProxyType({"enumlib": "https://github.com/msg-byu/enumlib",
                                                "crystalnets": "https://julialang.org/downloads/",
                                                "3dna": "https://github.com/x3dna-dssr/x3dna-v2.4"})
WHERE_KEY = ("Set MP_API_KEY to your own Materials Project API key in the environment mace gui starts from, then "
             "start mace gui again. MACE never stores the key.")


def _route(r: Refusal) -> str:
    if r.category == "license":
        return "acknowledge" if r.fix == "acknowledge" else "key"
    p = COMPONENTS.get(r.value) if r.category == "build" else None
    if p is None:
        return ""
    if p.kind == "python" or (p.kind == "program" and p.dist):      # packmol: its wheel ships the program
        return "pip"
    return {"program": "program", "julia": "julia"}.get(p.kind, "setup")


def _quoted(path: str) -> str:
    return shlex.quote(path) if os.name != "nt" else subprocess.list2cmdline([path])


def _windows() -> bool:
    return os.name == "nt"


def _conda_env() -> bool:
    """The Python that runs MACE is a conda environment whose own folder this account can write."""
    return (os.access(sysconfig.get_paths()["purelib"], os.W_OK)
            and os.path.isdir(os.path.join(sys.prefix, "conda-meta")))


def _program(name: str) -> Tuple[str, str, str]:
    """``(command, where, link)`` for a missing program or Julia package: one runnable line per step for this
    environment (conda-forge's build in a writable conda environment, Julia's own package manager where julia runs),
    or, where no single line installs it here, no command: the steps in words and the upstream page."""
    conda = _conda_env() and not _windows()          # conda-forge builds neither enumlib nor julia for Windows
    forge = f"conda install -p {_quoted(sys.prefix)} -c conda-forge "
    if name == "enumlib" and conda:
        return forge + "enumlib", WHERE_PROGRAM.format(what="conda-forge's enumlib puts enum.x in this environment"), ""
    julia = shutil.which("julia") is not None
    if name == "crystalnets" and (conda or julia):
        add = (subprocess.list2cmdline if _windows() else shlex.join)(["julia", "-e", CN_ADD])
        what = ("" if julia else "conda-forge's julia lands in this environment, then ") + "Julia adds CrystalNets.jl"
        return "\n".join(([] if julia else [forge + "julia"]) + [add]), WHERE_PROGRAM.format(what=what), ""
    return "", STEPS.get(name, COMPONENTS[name].hint), UPSTREAM.get(name, "")


def _pip(names: Sequence[str], specs: Optional[Mapping[str, str]] = None, argv: bool = False) -> Tuple:
    """The command lines that install ``names`` into the Python that runs MACE, and where they apply: conda-forge's
    builds first in a conda environment, the user folder when this Python's own folder cannot be written, no command
    when neither can be written. ``specs`` maps a name to its version specifier (``pymatgen`` -> ``<2027``), each
    argument quoted in the line; ``argv`` also returns each line as its argument list, ``(lines, where, argvs)``, so a
    caller runs the very line it shows and never splits one."""
    writable = os.access(sysconfig.get_paths()["purelib"], os.W_OK)
    conda = _conda_env()
    forge = [n for n in names if conda and n.lower() in CONDA_FORGE]
    rest = [n for n in names if n not in forge]
    specs = specs or {}
    argvs = [["conda", "install", "-p", sys.prefix, "-c", "conda-forge"] + [n + specs.get(n, "") for n in forge]] \
        if forge else []
    if rest and (writable or site.ENABLE_USER_SITE):
        argvs.append([sys.executable, "-m", "pip", "install"] + ([] if writable else ["--user"])
                     + [n + specs.get(n, "") for n in rest])
    lines = [" ".join(_quoted(a) for a in args) for args in argvs]
    where = (WHERE_PIP + (WHERE_CONDA if forge else "")) if writable else WHERE_USER if lines else WHERE_NONE
    if "icet" in rest and lines:
        where += WHERE_COMPILER
    if "packmol" in names and lines:
        folder = sysconfig.get_path("scripts")
        on_path = os.path.normcase(os.path.abspath(folder)) in {
            os.path.normcase(os.path.abspath(d)) for d in os.environ.get("PATH", "").split(os.pathsep) if d}
        where += WHERE_SCRIPTS.format(folder=folder) + ("." if on_path else ": add it and start mace gui again.")
    return ("\n".join(lines), where, argvs) if argv else ("\n".join(lines), where)


def how(refusals: Sequence[Refusal]) -> List[Dict[str, str]]:
    """For each refusal of one kind, what removes it: ``{"route", "command", "where", "tool", "link"}`` (``route`` ""
    for a refusal no setup removes; ``link`` the upstream page of a program with no single install line here). The
    kind's missing Python packages share one command. Computed here only: the manifest carries it, and the GUI's Needs
    Setup dialog, ``mace build list`` and MCP ``builder_list`` read it there."""
    routes = [_route(r) for r in refusals]
    pip = _pip([COMPONENTS[r.value].dist for r, t in zip(refusals, routes) if t == "pip"]) if "pip" in routes else None
    out = []
    for r, t in zip(refusals, routes):
        command, where, tool, link = "", "", r.value if t in ("setup", "acknowledge") else "", ""
        if t == "pip":
            command, where = pip
        elif t in ("program", "julia"):
            command, where, link = _program(r.value)
        elif t == "setup":
            command = f"mace build setup {tool}"
        elif t == "acknowledge":
            command = f"mace build setup {tool} --accept-academic-license"
        elif t == "key":
            where = WHERE_KEY
        out.append({"route": t, "command": command, "where": where, "tool": tool, "link": link})
    return out


@contextlib.contextmanager
def require(name: str, kind_title: str) -> Iterator[None]:
    """Wrap the heavy import of ``name``: an ``ImportError`` becomes a ``RefusedError`` with the reason
    the manifest shows (BK82), and the negative is kept (``_BROKEN``) so the kind is grayed until ``reset()``.
    The import error's own message goes to the log, never into the reason."""
    try:
        yield
    except ImportError as exc:
        log.warning("%s: importing %s failed: %s", kind_title, name, exc)
        _CACHE[name] = (False, _missing(COMPONENTS[name]))
        _BROKEN.add(name)
        raise RefusedError([refusal(name, kind_title)]) from None


def lost(name: str, kind_title: str) -> RefusedError:
    """A component its probe found but its run did not (a Julia package julia cannot load, R456-F-5): kept missing
    until ``reset()``, and the refusal the manifest now shows."""
    _CACHE[name] = (False, _missing(COMPONENTS[name]))
    _BROKEN.add(name)
    return RefusedError([refusal(name, kind_title)])


def retitled(exc: RefusedError, kind_title: str) -> RefusedError:
    """``exc`` with each missing or broken component's refusal under ``kind_title`` (BK82): a kind that builds through
    another kind's code (Molecule from SMILES) names itself, not that helper (F456-54, F456-182)."""
    return RefusedError([(refusal(r.value, kind_title) if r.axis == "component" and r.value in COMPONENTS else None)
                         or r for r in exc.refusals])


def load(name: str, kind_title: str) -> ModuleType:
    """The module ``name`` (a component's package, or one of its modules: ``"ase.build"``) for a kind's plain
    heavy import (BK82): an ``ImportError`` of that import (the package missing or broken, or a package it
    needs) becomes the ``RefusedError`` with the reason the manifest shows, and the component is grayed until
    ``reset()``, as ``require`` does. Only the import is inside: any other exception it raises, and everything
    the kind does with the module, stays as it is."""
    component = name.partition(".")[0]
    try:
        return importlib.import_module(name)
    except ImportError as exc:
        log.warning("%s: importing %s failed: %s", kind_title, name, exc)
        _CACHE[component] = (False, _missing(COMPONENTS[component]))
        _BROKEN.add(component)
        raise RefusedError([refusal(component, kind_title)]) from None


def period_label(n: int) -> str:
    """The neutral periodicity label (decision 7): 3D, 2D, 1D, 0D."""
    return f"{n}D"


def gpu_device() -> str:
    """BK73 (decision 48, GMB-Q1 (a)): the device for ``gpu=True`` kinds and the MLIP screen, the same
    in the GUI, the pool worker and the CLI: ``MACE_GUI_GPU``, else the stored GUI ``gpu_device``,
    else "0"; "none" in a SLURM job with no GPU. The stored value is read once through the GUI
    settings loader (read-only) and passed to ``mace.gui.resources.gpu_device``, which does not open
    gui.json itself."""
    from mace.gui import resources, settings
    stored = settings.load().get("gpu_device")
    return resources.gpu_device(stored=stored)
