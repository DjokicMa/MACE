"""The golden harness: records what MACE produces, per case, so a change can
show that only its listed cases differ.

Each golden item is a module tests/corpus_golden/item_NN.py:

    ITEM = NN; TITLE = "..."
    MASKS = ()            # names from normalize.MASKS (path placeholders are always on)
    ENV = {}              # extra child variables (a pinned key raises UsageError)
    TIMEOUT = 600         # seconds per case
    CORPUS = False        # True when cases() reads test/: the first capture then needs it
    def cases(ctx): ...   # -> Case objects; cheap, deterministic, no product imports
    def produce(case, ctx): ...  # in a clean child process -> {artifact: text or JSON-able}
    def normalize(name, text, ctx): ...   # optional, after the generic pass

The harness runs every case in its own interpreter, folder and allowlisted
environment, normalizes what it produced, hashes it, and compares it with the
committed manifest tests/data/corpus_golden/item_NN.jsonl (one line per case),
or regenerates the listed case ids only (MACE_REGEN_GOLDEN=1 with --case or
--case-file; --case ALL is the first capture of an item). Normalized texts go
to --out or $MACE_GOLDEN_OUT (never committed, never under /tmp or the
repository); timing, error tails and module versions to <out>.timing.json
beside it. An item with
CORPUS = True refuses its first capture (exit 2, nothing written) when test/
is absent: a manifest of only the repo cases would make the corpus cases look
like additions later.

    run.py [--only 1,2] [--case ID[,ID...]] [--case-file F] [--workers N]
           [--out DIR] [--manifest-dir DIR] [--keep-work] [--list]

Each item adds tests/corpus_golden/test_item_NN.py:

    @pytest.mark.parametrize("case_id", golden_params(NN))
    def test_item_NN(case_id, golden):
        golden.check(NN, case_id)

Corpus cases (test/) run in pytest only with MACE_GOLDEN_CORPUS=1; the full
corpus is this script's job.

Rule for G1-G13: before committing a manifest, run its repo cases under CI's
environments: `env -u PYTHONPATH <mirror>/v-p311/bin/python -m pytest -q -p
no:cacheprovider tests/corpus_golden/test_item_NN.py` and the same with
`<mirror>/v-opt` (the CI-mirror venvs of the Python 3.11 and optional-deps
jobs; the default suite runs only repo cases). A case that differs, or
errors, there gets a `requires` entry when it truly needs the package (or the
numerics it was captured with: "numpy<2", "numpy+mkl", see REQUIRE_RE), or the
item pins the representation that differs (for example, its `produce` formats
numbers itself, `f"{float(x):.12g}"`, instead of relying on numpy's `repr`).
Never a looser comparison (tolerances, broad number masks).
"""
import argparse
import concurrent.futures
import functools
import hashlib
import importlib
import importlib.util
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

RUN_PY = Path(__file__).resolve()
PACKAGE_DIR = RUN_PY.parent
TESTS_DIR = PACKAGE_DIR.parent
REPO_ROOT = TESTS_DIR.parent
MANIFEST_DIR = REPO_ROOT / "tests" / "data" / "corpus_golden"
REFUSE_ROOTS = (Path("/tmp"), Path("/dev/shm"))
OUT_ENV = "MACE_GOLDEN_OUT"            # the default --out (no built-in default)

# Like tests/conftest.py: no bytecode written, the repo and the two deck
# generator folders (bare sibling imports) importable, and tests/ for the
# corpus_golden package itself (script mode starts with only this folder).
sys.dont_write_bytecode = True
for _p in (TESTS_DIR, REPO_ROOT, REPO_ROOT / "Crystal_d12", REPO_ROOT / "Crystal_d3"):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from corpus_golden import normalize as N  # noqa: E402

CASE_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+=@~-]{0,199}")
ARTIFACT_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}")
SOURCES = ("repo", "corpus")
STATUSES = ("same", "changed", "new", "missing", "error", "skipped", "written", "removed")
FAILING = ("changed", "new", "missing", "error")
_ID_BAD = re.compile(r"[^A-Za-z0-9._+=@-]")      # "~" is reserved for shortened ids
_AUTO = object()

# The child environment is an allowlist built from {}: nothing of the caller's
# shell (PYTHONPATH, TERM, NO_COLOR, MACE_*, SLURM_*, TMPDIR, ...) reaches a case.
_WORK_DIRS = {
    "HOME": "home", "XDG_CONFIG_HOME": "xdg_config", "XDG_CACHE_HOME": "xdg_cache",
    "XDG_STATE_HOME": "xdg_state", "XDG_DATA_HOME": "xdg_data", "TMPDIR": "tmp",
    "MACE_QUEUE_STATE_DIR": "queue_state", "MACE_GUI_HISTORY_DIR": "gui_history",
}
_FIXED_ENV = {
    "MACE_SITE_GROUP_CONFIG": "none", "MACE_GUI_UPDATE_CHECK": "0", "MACE_NO_BANNER": "1",
    "MACE_MODULES_NO_PROFILE": "1", "COLORTERM": "truecolor", "COLUMNS": "80", "LINES": "24",
    "MPLBACKEND": "Agg", "QT_QPA_PLATFORM": "offscreen", "PYTHONDONTWRITEBYTECODE": "1",
    "PYTHONHASHSEED": "0", "TZ": "UTC", "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8",
    "USER": "tester", "LOGNAME": "tester",
    # one BLAS/OpenMP thread in every case: with every core, a PHONOPY case's CPU time passes a dev
    # node's `ulimit -t` under load (F456-211)
    "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1",
}
CHILD_ENV_KEYS = tuple(sorted(["PATH", "MPLCONFIGDIR", *_WORK_DIRS, *_FIXED_ENV]))


class UsageError(Exception):
    """A bad item, case id, mode or --out; main() exits 2."""


class CasesError(UsageError):
    """An item's cases() raised or yielded something invalid."""


@dataclass(frozen=True)
class Case:
    id: str
    source: str
    params: Mapping[str, Any]
    requires: Tuple[str, ...] = ()


@dataclass(frozen=True)
class Context:
    repo: Path
    corpus: Optional[Path]


@dataclass(frozen=True)
class CaseContext(Context):
    case: Case
    workdir: Path
    home: Path
    env: Dict[str, str]

    def mace(self, *args, cwd: Optional[Path] = None, stdin: Optional[str] = "",
             timeout: float = 600) -> subprocess.CompletedProcess:
        """Run mace_cli in this case's environment (cwd: the work folder)."""
        return subprocess.run([sys.executable, str(self.repo / "mace_cli"), "--no-banner", *map(str, args)],
                              env=self.env, cwd=str(cwd or self.workdir), input=stdin,
                              capture_output=True, text=True, timeout=timeout)


@dataclass
class CaseStatus:
    status: str
    reason: str = ""
    diffs: List[Tuple[str, Optional[str], Optional[str]]] = field(default_factory=list)
    seconds: float = 0.0


@dataclass
class RunResult:
    statuses: Dict[Tuple[int, str], CaseStatus]
    exit_code: int
    lines: List[str]
    out: Optional[Path] = None
    timing: Optional[Path] = None


# ---------------------------------------------------------------- a child's exit

def check_child(proc, what: str = "the child process"):
    """``proc`` (a finished subprocess.run), unless a signal ended it: a child killed from outside (rc -9 on a
    loaded node) raises, so its case is an error, never a "changed" case whose missing files look like a
    product change, and regen never writes it as the golden. An item calls it on each child whose exit code
    it records."""
    rc = getattr(proc, "returncode", None)
    if rc is not None and rc < 0:
        raise RuntimeError("%s killed by signal %d" % (what, -rc))
    return proc


# ---------------------------------------------------------------- case ids

def case_id_from_path(rel: str, variant: str = "") -> str:
    """"SP/a b.out", "sp" -> "SP__a_b.out@sp". "/" becomes "__", any other
    character outside [A-Za-z0-9._+=@-] becomes "_", a leading character
    other than a letter or digit gets an "x" in front, and an id over 200
    characters becomes id[:183] + "~" + 16 hex digits of its sha256 (exactly
    200). Fixed rule: changing it would rewrite every committed id."""
    s = str(rel).replace("/", "__")
    if variant:
        s += "@" + str(variant)
    s = _ID_BAD.sub("_", s)
    if not s:
        raise ValueError("empty case id")
    if not s[0].isalnum():
        s = "x" + s
    if len(s) > 200:
        s = s[:183] + "~" + hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]
    return s


# ---------------------------------------------------------------- items

def discover_items() -> List[int]:
    return sorted(int(p.stem[5:]) for p in PACKAGE_DIR.glob("item_[0-9][0-9].py"))


def load_item(n: int) -> ModuleType:
    if not isinstance(n, int) or not 1 <= n <= 99:
        raise UsageError("not an item number: %r" % (n,))
    name = "corpus_golden.item_%02d" % n
    try:
        mod = importlib.import_module(name)
    except ModuleNotFoundError as exc:
        if exc.name == name:
            raise UsageError("no golden item %d (tests/corpus_golden/item_%02d.py)" % (n, n)) from None
        raise
    if getattr(mod, "ITEM", None) != n:
        raise UsageError("%s: ITEM is %r, not %d" % (name, getattr(mod, "ITEM", None), n))
    return mod


def _check_module(mod) -> None:
    name = getattr(mod, "__name__", repr(mod))
    if not isinstance(getattr(mod, "ITEM", None), int):
        raise UsageError("%s has no integer ITEM" % name)
    for fn in ("cases", "produce"):
        if not callable(getattr(mod, fn, None)):
            raise UsageError("%s has no %s()" % (name, fn))
    for mask in getattr(mod, "MASKS", ()):
        if mask not in N.MASKS:
            raise UsageError("%s: unknown mask %r" % (name, mask))
    if not isinstance(getattr(mod, "CORPUS", False), bool):
        raise UsageError("%s: CORPUS must be True or False" % name)
    pinned = sorted(set(getattr(mod, "ENV", {}) or {}) & set(CHILD_ENV_KEYS))
    if pinned:
        raise UsageError("%s: ENV sets pinned keys %s" % (name, ", ".join(pinned)))


def _resolve_items(items) -> List[ModuleType]:
    mods, seen = [], set()
    for it in items:
        mod = load_item(it) if isinstance(it, int) else it
        _check_module(mod)
        if mod.ITEM in seen:
            raise UsageError("item %d given twice" % mod.ITEM)
        seen.add(mod.ITEM)
        mods.append(mod)
    return mods


def default_corpus() -> Optional[Path]:
    corpus = REPO_ROOT / "test"
    return corpus if corpus.is_dir() else None


@functools.lru_cache(maxsize=None)
def _cases_cached(mod, corpus: Optional[str]) -> Tuple[Case, ...]:
    tag = "item_%02d" % mod.ITEM
    try:
        got = list(mod.cases(Context(REPO_ROOT, Path(corpus) if corpus else None)))
    except Exception as exc:
        raise CasesError("%s: cases() raised %s: %s" % (tag, type(exc).__name__, exc)) from exc
    seen = {}
    for case in got:
        if not isinstance(case, Case):
            raise CasesError("%s: cases() yielded %r, not a Case" % (tag, type(case).__name__))
        if not isinstance(case.id, str) or not CASE_ID_RE.fullmatch(case.id) or case.id == "ALL":
            raise CasesError("%s: invalid case id %r" % (tag, case.id))
        if case.id in seen:
            raise CasesError("%s: two cases have the id %s" % (tag, case.id))
        if case.source not in SOURCES:
            raise CasesError("%s %s: source %r is not repo or corpus" % (tag, case.id, case.source))
        if isinstance(case.requires, str) or not all(isinstance(r, str) and _require_ok(r) for r in case.requires):
            raise CasesError("%s %s: requires must be a tuple of module names, name<N, name>=N or numpy+mkl"
                             % (tag, case.id))
        try:
            json.dumps(dict(case.params), sort_keys=True)
        except (TypeError, ValueError) as exc:
            raise CasesError("%s %s: params are not JSON-serializable (%s)" % (tag, case.id, exc)) from None
        seen[case.id] = Case(case.id, case.source, case.params, tuple(case.requires))
    return tuple(seen[k] for k in sorted(seen))


def item_cases(mod, corpus: Optional[Path]) -> Tuple[Case, ...]:
    """An item's cases, cached per (module, corpus) in this process."""
    return _cases_cached(mod, str(corpus) if corpus else None)


def cases_cache_clear() -> None:
    _cases_cached.cache_clear()


# A `requires` entry: a module name (importable here), a module name with a
# major-version bound ("numpy<2", "numpy>=2": the installed version's first
# number), or "numpy+mkl" (numpy is built against MKL, from its build
# configuration). The last two name the numerics a manifest was captured with,
# so a numpy upgrade or a different BLAS skips those cases by name instead of
# failing them.
REQUIRE_RE = re.compile(r"([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)(?:(<|>=)(\d+)|(\+mkl))?")


def _require_ok(token: str) -> bool:
    m = REQUIRE_RE.fullmatch(token)
    return bool(m) and (not m.group(4) or m.group(1) == "numpy")


def _proc_maps() -> str:
    """This process's memory map (Linux), "" elsewhere."""
    try:
        with open("/proc/self/maps", encoding="utf-8", errors="replace") as fh:
            return fh.read()
    except OSError:
        return ""


def _threadpool_apis() -> List[str]:
    """The BLAS libraries threadpoolctl finds loaded ([] without it)."""
    try:
        from threadpoolctl import threadpool_info
        return [str(i.get("internal_api", "")).lower() for i in threadpool_info() if i.get("user_api") == "blas"]
    except Exception:
        return []


@functools.lru_cache(maxsize=None)
def _numpy_blas() -> str:
    """The BLAS numpy was built against, lower case ("" when unknown); "mkl"
    when that names no MKL but MKL is loaded at run time (conda-forge's BLAS
    switch: a numpy built on the generic libblas runs on libmkl_rt)."""
    try:
        import numpy                       # this process only: a case's child imports its own
    except Exception:
        return ""
    try:
        name = str(numpy.show_config(mode="dicts")["Build Dependencies"]["blas"]["name"]).lower()
    except Exception:
        name = ""
    if "mkl" not in name and ("mkl" in _threadpool_apis() or "libmkl_rt" in _proc_maps()):
        return "mkl"
    return name


@functools.lru_cache(maxsize=None)
def _major(name: str) -> Optional[int]:
    m = re.match(r"\d+", _module_version(name) or "")
    return int(m.group(0)) if m else None


def missing_modules(requires: Iterable[str]) -> List[str]:
    """The `requires` entries this environment does not meet."""
    out = []
    for token in requires:
        m = REQUIRE_RE.fullmatch(token)
        name = m.group(1) if m else token
        try:
            found = importlib.util.find_spec(name) is not None
        except (ImportError, ValueError):
            found = False
        if found and m and m.group(2):
            major = _major(name)
            found = major is not None and (major < int(m.group(3)) if m.group(2) == "<" else major >= int(m.group(3)))
        elif found and m and m.group(4):
            found = "mkl" in _numpy_blas()
        if not found:
            out.append(token)
    return out


def _unsatisfied(case: Case, corpus: Optional[Path]) -> str:
    if case.source == "corpus" and corpus is None:
        return "corpus case, no test/ corpus"
    missing = missing_modules(case.requires)
    return "needs %s" % ", ".join(missing) if missing else ""


# ---------------------------------------------------------------- manifests

def manifest_path(item: int, manifest_dir: Path = MANIFEST_DIR) -> Path:
    return Path(manifest_dir) / ("item_%02d.jsonl" % item)


def manifest_line(case_id: str, source: str, requires, artifacts: Dict[str, str], sizes: Dict[str, int]) -> str:
    return json.dumps({"case": case_id, "source": source, "requires": sorted(requires),
                       "artifacts": artifacts, "bytes": sizes}, sort_keys=True, separators=(",", ":"))


def read_manifest(path: Path) -> Dict[str, Tuple[str, dict]]:
    """case id -> (the line without its newline, the parsed line)."""
    path = Path(path)
    if not path.exists():
        return {}
    out = {}
    for no, line in enumerate(path.read_text(encoding="utf-8").split("\n"), 1):
        if not line:
            continue
        try:
            obj = json.loads(line)
            cid = obj["case"]
            ok = (CASE_ID_RE.fullmatch(cid) and obj["source"] in SOURCES
                  and isinstance(obj["requires"], list) and isinstance(obj["artifacts"], dict))
        except (ValueError, KeyError, TypeError):
            ok = False
        if not ok:
            raise UsageError("%s:%d is not a manifest line" % (path, no))
        if cid in out:
            raise UsageError("%s: case %s appears twice" % (path, cid))
        out[cid] = (line, obj)
    return out


def write_manifest(path: Path, lines: Dict[str, str]) -> None:
    """Sorted by case id, newline-terminated, replaced atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(".%s.%d.tmp" % (path.name, os.getpid()))
    with open(tmp, "w", encoding="utf-8", newline="") as fh:
        fh.write("".join(lines[k] + "\n" for k in sorted(lines)))
    os.replace(tmp, path)


# ---------------------------------------------------------------- environment and versions

def _child_env(workdir: Path, mplconfig: Path, extra: Optional[Mapping[str, str]]) -> Dict[str, str]:
    env = {"PATH": os.path.dirname(sys.executable) + ":/usr/local/bin:/usr/bin:/bin"}
    for key, sub in _WORK_DIRS.items():
        (workdir / sub).mkdir(parents=True, exist_ok=True)
        env[key] = str(workdir / sub)
    env["MPLCONFIGDIR"] = str(mplconfig)
    env.update(_FIXED_ENV)
    for key, value in (extra or {}).items():
        if key in env:
            raise UsageError("ENV may not set the pinned key %s" % key)
        env[key] = str(value)
    return env


def _warm_mplconfig(mplconfig: Path) -> None:
    """Build matplotlib's font cache once per run, not once per case."""
    marker = mplconfig / ".golden-warm"
    if marker.exists() or importlib.util.find_spec("matplotlib") is None:
        return
    mplconfig.mkdir(parents=True, exist_ok=True)
    scratch = mplconfig.parent / ("." + mplconfig.name + ".warm")
    env = _child_env(scratch, mplconfig, None)
    proc = subprocess.run([sys.executable, "-c", "import matplotlib.font_manager"], env=env, cwd=str(scratch),
                          stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    shutil.rmtree(scratch, ignore_errors=True)
    if proc.returncode == 0:
        marker.write_text("")


@functools.lru_cache(maxsize=None)
def _module_version(name: str) -> Optional[str]:
    if missing_modules([name]):
        return None
    try:
        from importlib import metadata
        dists = metadata.packages_distributions().get(name)
        if dists:
            return metadata.version(dists[0])
    except Exception:
        pass
    try:
        return str(getattr(importlib.import_module(name), "__version__", "unknown"))
    except Exception:
        return "unknown"


def _sibling(out: Path, suffix: str) -> Path:
    return out.parent / (out.name + suffix)


def refuse_out(path: Path, roots: Sequence[Path] = REFUSE_ROOTS) -> Optional[str]:
    """Why --out may not be ``path`` (under one of ``roots``, RAM on this
    workstation, or inside the repository), else None."""
    real = Path(os.path.realpath(os.path.expanduser(str(path))))
    for root, why in [(r, "RAM on this workstation") for r in roots] + [(REPO_ROOT, "the repository")]:
        r = Path(os.path.realpath(str(root)))
        if real == r or r in real.parents:
            return "%s is under %s (%s)" % (path, root, why)
    return None


def clamp_workers(n: int, cpu_count: Optional[int]) -> Tuple[int, Optional[str]]:
    cap = min(8, max(1, (cpu_count or 2) // 2))
    got = min(max(1, int(n)), cap)
    if got == n:
        return got, None
    return got, "workers: %d -> %d (at most half of %s CPUs, at most 8)" % (n, got, cpu_count or "unknown (2 assumed)")


# ---------------------------------------------------------------- running

@dataclass
class _Plan:
    item: int
    mod: ModuleType
    path: Path
    manifest: Dict[str, Tuple[str, dict]]
    whole: bool
    listed: List[str] = field(default_factory=list)
    remove: List[str] = field(default_factory=list)
    new_lines: Dict[str, str] = field(default_factory=dict)


@dataclass
class _Outcome:
    ok: bool
    raw: Optional[dict]
    reason: str
    stderr_tail: str
    seconds: float
    workdir: Path
    env: Dict[str, str]


def _killpg(pid: int) -> None:
    try:
        os.killpg(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def _run_case(plan: _Plan, case: Case, work_root: Path, corpus: Optional[Path], mplconfig: Path,
              timeout: Optional[float]) -> _Outcome:
    case_dir = work_root / ("item_%02d" % plan.item) / case.id
    if case_dir.exists():
        shutil.rmtree(case_dir)
    workdir = case_dir / "work"
    workdir.mkdir(parents=True)
    env = _child_env(workdir, mplconfig, getattr(plan.mod, "ENV", None))
    case_json = case_dir / "case.json"
    case_json.write_text(json.dumps({"id": case.id, "source": case.source, "params": dict(case.params),
                                     "requires": list(case.requires),
                                     "corpus": str(corpus) if corpus else None}, sort_keys=True),
                         encoding="utf-8")
    limit = float(timeout if timeout is not None else getattr(plan.mod, "TIMEOUT", 600))
    start = time.monotonic()
    proc = subprocess.Popen([sys.executable, str(RUN_PY), "--_child", plan.mod.__name__, str(case_json), str(workdir)],
                            env=env, cwd=str(workdir), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                            stderr=subprocess.PIPE, start_new_session=True)
    reason, err = "", b""
    try:
        _, err = proc.communicate(timeout=limit)
    except subprocess.TimeoutExpired:
        # the whole session: a mace_cli grandchild must not keep writing into
        # a work folder that is about to be deleted
        _killpg(proc.pid)
        try:
            _, err = proc.communicate(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        reason = "timed out after %gs" % limit
    finally:
        _killpg(proc.pid)                 # strays left behind by a case that exited
    seconds = time.monotonic() - start
    tail = (err or b"").decode("utf-8", "replace")[-4000:]
    if not reason and proc.returncode != 0:
        reason = "exit %d (stderr tail in the timing file)" % proc.returncode
    raw = None
    if not reason:
        try:
            raw = json.loads((case_dir / "artifacts.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            reason = "no artifacts (%s)" % type(exc).__name__
    return _Outcome(not reason, raw, reason, tail, seconds, workdir, env)


def _normalize_artifacts(plan: _Plan, case: Case, oc: _Outcome, corpus: Optional[Path],
                         mplconfig: Path) -> Dict[str, str]:
    table = N.path_table(corpus=corpus, workdir=oc.workdir, repo=REPO_ROOT, python=os.path.abspath(sys.executable),
                         home=oc.workdir / "home", mplconfig=mplconfig,
                         prefixes=(sys.prefix, sys.base_prefix))
    masks = tuple(getattr(plan.mod, "MASKS", ()))
    item_norm = getattr(plan.mod, "normalize", None)
    ctx = CaseContext(REPO_ROOT, corpus, case, oc.workdir, oc.workdir / "home", oc.env)
    texts = {}
    for name in sorted(oc.raw):
        if not ARTIFACT_RE.fullmatch(name):
            raise ValueError("invalid artifact name %r" % name)
        value = oc.raw[name]
        text = value if isinstance(value, str) else N.canonical(value)
        text = N.normalize_text(text, table, masks)
        if item_norm is not None:
            text = item_norm(name, text, ctx)
        texts[name] = text
    return texts


def _write_case_cache(item_dir: Path, case_id: str, texts: Dict[str, str]) -> None:
    """Replace the case's folder as a unit."""
    item_dir.mkdir(parents=True, exist_ok=True)
    new, old, final = item_dir / ("." + case_id + ".new"), item_dir / ("." + case_id + ".old"), item_dir / case_id
    for d in (new, old):
        if d.exists():
            shutil.rmtree(d)
    new.mkdir()
    for name, text in texts.items():
        (new / name).write_bytes(text.encode("utf-8"))
    if final.exists():
        final.rename(old)
    new.rename(final)
    if old.exists():
        shutil.rmtree(old)


def _check_mode_ids(mods, mode: str, case_ids, manifest_dir: Path) -> Optional[List[str]]:
    if mode not in ("check", "regen"):
        raise UsageError("mode must be check or regen, not %r" % (mode,))
    ids = None
    if case_ids is not None:
        ids = [str(i).strip() for i in case_ids if str(i).strip()] or None
    for cid in ids or ():
        if cid != "ALL" and not CASE_ID_RE.fullmatch(cid):
            raise UsageError("invalid case id %r" % cid)
    if ids and "ALL" in ids and len(ids) > 1:
        raise UsageError("ALL cannot be combined with other case ids")
    if mode == "regen":
        if not ids:
            raise UsageError("MACE_REGEN_GOLDEN=1 needs case ids in the same command "
                             "(--case ID[,ID...] or --case-file F; --case ALL for a first capture)")
        if ids == ["ALL"]:
            for mod in mods:
                if manifest_path(mod.ITEM, manifest_dir).exists():
                    raise UsageError("--case ALL is only for the first capture; %s exists: list the ids to regenerate"
                                     % manifest_path(mod.ITEM, manifest_dir))
    elif ids == ["ALL"]:
        ids = None
    return ids


def _status_line(item: int, cid: str, st: CaseStatus, out: Path) -> str:
    parts = ["item_%02d" % item, cid, st.status]
    if st.diffs:
        parts.append("; ".join("%s %s -> %s" % (name, old[7:19] if old else "-", new[7:19] if new else "-")
                               for name, old, new in st.diffs))
    if st.status in ("changed", "new", "written"):
        parts.append("text: %s" % (out / ("item_%02d" % item) / cid))
    if st.reason:
        parts.append("(%s)" % st.reason)
    return " ".join(parts)


def run_items(items, *, case_ids=None, workers: int = 4, out: Path, manifest_dir: Path = MANIFEST_DIR,
              mode: str = "check", corpus=_AUTO, keep_work: bool = False, timeout: Optional[float] = None,
              mplconfig: Optional[Path] = None, emit=None) -> RunResult:
    """Check (or regenerate, by case id) the given items. ``items``: numbers
    or modules. ``mplconfig``: a matplotlib config folder shared beyond this
    run (default: <out>.work/mplconfig). ``emit``: called with each line as
    it is made (main prints them)."""
    start = time.monotonic()
    mods = _resolve_items(items)
    ids = _check_mode_ids(mods, mode, case_ids, manifest_dir)
    corpus = default_corpus() if corpus is _AUTO else (Path(corpus) if corpus else None)
    out = Path(out)
    work_root, timing_path = _sibling(out, ".work"), _sibling(out, ".timing.json")
    lines: List[str] = []

    def say(line):
        lines.append(line)
        if emit is not None:
            emit(line)

    statuses: Dict[Tuple[int, str], CaseStatus] = {}
    plans: List[_Plan] = []
    jobs: List[Tuple[_Plan, Case]] = []
    known = set()
    all_ids = ids is None or ids == ["ALL"]
    if mode == "regen" and all_ids and corpus is None:
        need = ["item_%02d" % m.ITEM for m in mods if getattr(m, "CORPUS", False)]
        if need:
            raise UsageError("%s: CORPUS = True and there is no test/ corpus; a first capture (--case ALL) "
                             "without it would record only the repo cases. Nothing written: run it where "
                             "test/ exists" % ", ".join(need))
    for mod in mods:
        by_id = {c.id: c for c in item_cases(mod, corpus)}
        path = manifest_path(mod.ITEM, manifest_dir)
        plan = _Plan(mod.ITEM, mod, path, read_manifest(path), whole=all_ids)
        plans.append(plan)
        wanted = (set(by_id) | set(plan.manifest)) if all_ids else {i for i in ids if i in by_id or i in plan.manifest}
        known |= wanted
        for cid in sorted(wanted):
            key, case = (plan.item, cid), by_id.get(cid)
            if case is None:                      # a manifest line whose case is gone
                source = plan.manifest[cid][1]["source"]
                present = source == "repo" or corpus is not None
                if mode == "check":
                    statuses[key] = CaseStatus("missing") if present else CaseStatus("skipped", "corpus line, no corpus")
                elif not present:
                    raise UsageError("item_%02d %s: its case is gone but it is a corpus line and there is no corpus; "
                                     "%s is left untouched" % (plan.item, cid, path))
                else:
                    plan.remove.append(cid)
                    plan.listed.append(cid)
                continue
            why = _unsatisfied(case, corpus)
            if why:
                if mode == "regen" and not all_ids:
                    raise UsageError("item_%02d %s: %s; %s is left untouched" % (plan.item, cid, why, path))
                statuses[key] = CaseStatus("skipped", why)
                continue
            jobs.append((plan, case))
            plan.listed.append(cid)
    if not all_ids:
        unknown = [i for i in ids if i not in known]
        if unknown:
            raise UsageError("unknown case id(s): %s" % " ".join(unknown))
    if mode == "regen":
        for plan in plans:
            if plan.listed:
                say("regen item_%02d: %s" % (plan.item, " ".join(sorted(plan.listed))))

    outcomes: Dict[Tuple[int, str], _Outcome] = {}
    mpl = Path(mplconfig) if mplconfig else work_root / "mplconfig"
    if jobs:
        _warm_mplconfig(mpl)
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
            futures = {(plan.item, case.id): pool.submit(_run_case, plan, case, work_root, corpus, mpl, timeout)
                       for plan, case in jobs}
            for key, fut in futures.items():
                outcomes[key] = fut.result()

    produced: Dict[int, set] = {plan.item: set() for plan in plans}
    for plan, case in jobs:
        key, oc = (plan.item, case.id), outcomes[(plan.item, case.id)]
        if oc.ok:
            try:
                texts = _normalize_artifacts(plan, case, oc, corpus, mpl)
            except Exception as exc:
                oc.ok, oc.reason = False, "normalize failed: %s" % type(exc).__name__
                oc.stderr_tail += "\nnormalize: %r" % (exc,)
        if not oc.ok:
            statuses[key] = CaseStatus("error", oc.reason, seconds=oc.seconds)
            continue
        digests = {name: N.digest(text) for name, text in texts.items()}
        sizes = {name: len(text.encode("utf-8")) for name, text in texts.items()}
        line = manifest_line(case.id, case.source, case.requires, digests, sizes)
        _write_case_cache(out / ("item_%02d" % plan.item), case.id, texts)
        produced[plan.item].add(case.id)
        if mode == "regen":
            plan.new_lines[case.id] = line
            statuses[key] = CaseStatus("written", seconds=oc.seconds)
            continue
        old = plan.manifest.get(case.id)
        if old is None:
            statuses[key] = CaseStatus("new", seconds=oc.seconds)
        elif old[0] == line:
            statuses[key] = CaseStatus("same", seconds=oc.seconds)
        else:
            was = old[1]["artifacts"]
            diffs = [(n, was.get(n), digests.get(n)) for n in sorted(set(was) | set(digests))
                     if was.get(n) != digests.get(n)]
            statuses[key] = CaseStatus("changed", "" if diffs else "source or requires differ",
                                       diffs, seconds=oc.seconds)

    for plan in plans:
        item_dir = out / ("item_%02d" % plan.item)
        if plan.whole and item_dir.is_dir():          # a reused --out keeps nothing this run did not produce
            for entry in item_dir.iterdir():
                if entry.name not in produced[plan.item]:
                    shutil.rmtree(entry) if entry.is_dir() else entry.unlink()
        if mode == "regen" and (plan.new_lines or plan.remove):
            new = {cid: raw for cid, (raw, _) in plan.manifest.items() if cid not in plan.remove}
            new.update(plan.new_lines)
            write_manifest(plan.path, new)
            for cid in plan.remove:
                statuses[(plan.item, cid)] = CaseStatus("removed")

    for key in sorted(statuses):
        if statuses[key].status != "same":
            say(_status_line(key[0], key[1], statuses[key], out))
    counts: Dict[str, int] = {}
    for st in statuses.values():
        counts[st.status] = counts.get(st.status, 0) + 1
    say("counts: " + (", ".join("%s %d" % (k, counts[k]) for k in STATUSES if k in counts) or "no cases"))

    requires = sorted({REQUIRE_RE.fullmatch(r).group(1) for plan in plans for c in item_cases(plan.mod, corpus)
                       for r in c.requires})
    timing = {
        "python": platform.python_version(), "executable": sys.executable,
        "numpy": _module_version("numpy"), "numpy_blas": _numpy_blas() or None,
        "modules": {r: _module_version(r) for r in requires},
        "mode": mode, "workers": int(workers), "seconds": round(time.monotonic() - start, 3),
        "cases": {"item_%02d/%s" % key: {"status": st.status, "reason": st.reason, "seconds": round(st.seconds, 3),
                                         **({"stderr_tail": outcomes[key].stderr_tail} if key in outcomes else {})}
                  for key, st in sorted(statuses.items())},
    }
    timing_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _sibling(timing_path, ".tmp")
    tmp.write_text(json.dumps(timing, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, timing_path)
    if not keep_work:
        shutil.rmtree(work_root, ignore_errors=True)
    code = 1 if any(st.status in FAILING for st in statuses.values()) else 0
    return RunResult(statuses, code, lines, out, timing_path)


# ---------------------------------------------------------------- pytest

def golden_params(item: int, manifest_dir: Path = MANIFEST_DIR) -> list:
    """The committed manifest's case ids as pytest parameters (cases() is not
    called). Corpus cases skip unless MACE_GOLDEN_CORPUS=1 and test/ exists;
    a case whose `requires` module is missing here skips naming it."""
    import pytest
    path = manifest_path(item, manifest_dir)
    if not path.exists():
        return [pytest.param(None, id="item_%02d-no-manifest" % item,
                             marks=pytest.mark.skip(reason="no golden manifest %s" % path))]
    corpus_on = os.environ.get("MACE_GOLDEN_CORPUS") == "1" and default_corpus() is not None
    params = []
    for cid, (_, obj) in sorted(read_manifest(path).items()):
        marks = []
        if obj["source"] == "corpus" and not corpus_on:
            marks.append(pytest.mark.skip(reason="corpus case: runs with MACE_GOLDEN_CORPUS=1 and the test/ corpus"))
        missing = missing_modules(obj["requires"])
        if missing:
            marks.append(pytest.mark.skip(reason="needs %s" % ", ".join(missing)))
        params.append(pytest.param(cid, id=cid, marks=marks))
    return params


def check_case(item: int, case_id: str, tmp: Path, *, manifest_dir: Path = MANIFEST_DIR,
               mplconfig: Optional[Path] = None) -> None:
    """Run one case and compare it with the manifest; pytest.fail with the
    ids and short hashes only (never an artifact's text)."""
    import pytest
    tmp = Path(tmp)
    try:
        res = run_items([load_item(item)], case_ids=[case_id], workers=1, out=tmp / "out",
                        manifest_dir=manifest_dir, mode="check", mplconfig=mplconfig)
    except UsageError as exc:
        pytest.fail("item_%02d %s: %s" % (item, case_id, exc), pytrace=False)
    st = res.statuses.get((item, case_id))
    if st is None:
        pytest.fail("item_%02d %s: no status" % (item, case_id), pytrace=False)
    if st.status == "skipped":
        pytest.skip(st.reason)
    if st.status != "same":
        msg = [ln for ln in res.lines if ln.startswith("item_%02d " % item)]
        msg.append("reproduce: python tests/corpus_golden/run.py --only %d --case %s (timing: %s)"
                   % (item, case_id, res.timing))
        msg.append("an intended change: MACE_REGEN_GOLDEN=1 python tests/corpus_golden/run.py --only %d --case %s"
                   % (item, case_id))
        pytest.fail("\n".join(msg), pytrace=False)


# ---------------------------------------------------------------- CLI

def _child_main(argv: List[str]) -> int:
    item_name, case_json, workdir = argv
    case_json, workdir = Path(case_json), Path(workdir)
    data = json.loads(case_json.read_text(encoding="utf-8"))
    mod = importlib.import_module(item_name)
    case = Case(data["id"], data["source"], data["params"], tuple(data["requires"]))
    corpus = Path(data["corpus"]) if data.get("corpus") else None
    ctx = CaseContext(REPO_ROOT, corpus, case, workdir, Path(os.environ.get("HOME", str(workdir / "home"))),
                      dict(os.environ))
    arts = mod.produce(case, ctx)
    if not isinstance(arts, Mapping):
        raise TypeError("produce() returned %s, not a mapping" % type(arts).__name__)
    for name, value in arts.items():
        if not isinstance(name, str) or not ARTIFACT_RE.fullmatch(name):
            raise ValueError("invalid artifact name %r" % (name,))
        if not isinstance(value, (str, dict, list)):
            raise TypeError("artifact %s is %s, not text or JSON" % (name, type(value).__name__))
    target = case_json.parent / "artifacts.json"
    tmp = target.with_name("artifacts.json.tmp")
    tmp.write_text(json.dumps(dict(arts), sort_keys=True, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, target)
    return 0


def _read_ids(case: Optional[str], case_file: Optional[str]) -> Optional[List[str]]:
    if case is None and case_file is None:
        return None
    ids = [i.strip() for i in (case or "").split(",") if i.strip()]
    if case_file:
        try:
            text = Path(case_file).read_text(encoding="utf-8")
        except OSError as exc:
            raise UsageError("cannot read --case-file %s: %s" % (case_file, exc)) from None
        ids += [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    return ids


def main(argv: Optional[List[str]] = None, *, refuse_roots: Sequence[Path] = REFUSE_ROOTS) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["--_child"]:
        return _child_main(argv[1:])
    parser = argparse.ArgumentParser(
        prog="run.py", description="Check the golden items against their manifests, or regenerate listed "
        "case ids with MACE_REGEN_GOLDEN=1. Exit 0: all same; 1: a case changed, is new, missing or "
        "failed; 2: usage error or refused --out.")
    parser.add_argument("--only", help="item numbers, e.g. 1,2 (default: every item_NN.py)")
    parser.add_argument("--case", help="case ids, comma-separated (ALL: the first capture of an item)")
    parser.add_argument("--case-file", help="a file with one case id per line (# comments)")
    parser.add_argument("--workers", type=int, default=4, help="parallel cases (default 4, capped)")
    parser.add_argument("--out", default=os.environ.get(OUT_ENV) or None,
                        help="normalized texts, outside /tmp and the repository (default: $%s)" % OUT_ENV)
    parser.add_argument("--manifest-dir", default=str(MANIFEST_DIR), help="default %(default)s")
    parser.add_argument("--keep-work", action="store_true", help="keep the per-case work folders")
    parser.add_argument("--list", action="store_true", help="print the case ids and run nothing")
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code or 0)
    start = time.monotonic()
    try:
        if args.only:
            try:
                nums = [int(x) for x in args.only.split(",") if x.strip()]
            except ValueError:
                raise UsageError("--only takes item numbers, e.g. 1,2") from None
        else:
            nums = discover_items()
        if not nums:
            print("no golden items (tests/corpus_golden/item_NN.py)")
            return 0
        mods = _resolve_items(nums)
        mode = "regen" if os.environ.get("MACE_REGEN_GOLDEN") == "1" else "check"
        ids = _check_mode_ids(mods, mode, _read_ids(args.case, args.case_file), Path(args.manifest_dir))
        if args.list:
            corpus = default_corpus()
            for mod in mods:
                for case in item_cases(mod, corpus):
                    req = " requires=" + ",".join(case.requires) if case.requires else ""
                    print("item_%02d %s %s%s" % (mod.ITEM, case.id, case.source, req))
            return 0
        if not args.out:
            raise UsageError("give --out DIR or set %s (outside /tmp and the repository)" % OUT_ENV)
        out = Path(os.path.expanduser(args.out))
        for path in (out, _sibling(out, ".work"), _sibling(out, ".timing.json")):
            why = refuse_out(path, refuse_roots)
            if why:
                print("refusing --out: %s" % why, file=sys.stderr)
                return 2
        workers, note = clamp_workers(args.workers, os.cpu_count())
        if note:
            print(note)
        res = run_items(mods, case_ids=ids, workers=workers, out=out, manifest_dir=Path(args.manifest_dir),
                        mode=mode, keep_work=args.keep_work, emit=print)
    except UsageError as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 2
    print("wall time %.1f s" % (time.monotonic() - start))
    return res.exit_code


if __name__ == "__main__":
    # Script mode: one copy of this module. Drop this folder from sys.path (so
    # `import conftest` could never find corpus_golden/conftest.py) and run the
    # package's copy, the one items import.
    sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != PACKAGE_DIR]
    if str(TESTS_DIR) in sys.path:
        sys.path.remove(str(TESTS_DIR))
    sys.path.insert(0, str(TESTS_DIR))
    from corpus_golden.run import main as _main
    sys.exit(_main())
