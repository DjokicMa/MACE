"""The Builder's own environments (BUILDER BK84, BK5, BK80): tools that run in an interpreter of their own, made by
``mace build setup <name>`` under the user's data folder as ``mace mlip setup`` makes the ML environments.

One table, ``ENVS``, holds an ``EnvSpec(name, python, packages, worker, gpu)`` per environment; adding an
environment is one row plus its setup hook (a function that calls ``setup(name, ...)``). An environment lives in
``<data>/mace-tool/builder/envs/<name>/`` (``<data>`` = ``XDG_DATA_HOME``, else ``~/.local/share``) beside the
Builder's fetched assets, with the pin file ``pins.json``: ``{"packages", "python", "created_utc", ...}`` plus
what the setup read from the tool (PORMAKE: its topology names, the node coordination numbers of each topology
and the connection points of each building block). ``ready(name)`` is true when the interpreter exists and the
pin file's packages equal the table's (BK80: no import, no subprocess).

``Worker`` drives a worker script (``mace/builder/workers/<worker>.py``, BK5) in the environment's interpreter:
one process, JSON lines over stdin and stdout. Guarded (BK3): standard library and guarded ``mace.builder``
modules at module level; ``mace.preopt``'s installer helpers (Python finder, free space, quota, the pip step and
the rollback) are imported inside the functions that use them.
"""
from __future__ import annotations

import datetime
import json
import os
import queue
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from . import deps

__all__ = ["EnvSpec", "ENVS", "PIN_FILE", "PORMAKE_PINS", "WorkerError", "Worker", "env_dir", "python_of",
           "pins", "ready", "worker_path", "start", "setup", "setup_pormake", "ATTRIBUTION", "NOT_SET_UP",
           "WORKER_FAILED", "WORKER_TIMEOUT", "MATTERGEN_PINS", "MATTERGEN_NOTICE", "MATTERGEN_REVISION",
           "MATTERGEN_CHECKPOINTS", "setup_mattergen"]

PIN_FILE = "pins.json"
WORKERS = Path(__file__).resolve().parent / "workers"


@dataclass(frozen=True)
class EnvSpec:
    name: str                        # the environment and its setup tool ("pormake")
    python: str                      # the Python it needs, ">=3.12"
    packages: Tuple[str, ...]        # the pip pins, installed in this order in one pip call
    worker: str                      # the worker script under mace/builder/workers/ (no ".py")
    gpu: bool = False                # uses the decision-48 GPU device
    size: Tuple[int, int] = (0, 0)   # (MB, files) once installed, for the free-space and quota checks
    notice: Tuple[str, ...] = ()     # the license and attribution lines the setup shows first

    @property
    def min_python(self) -> Tuple[int, int]:
        text = self.python[2:] if self.python.startswith(">=") else self.python
        major, minor = (int(x) for x in text.split(".")[:2])
        return major, minor


#: PORMAKE 0.2.3 (MIT) and the versions pip resolved for its dependencies on 2026-11-14 (PyPI metadata:
#: pormake requires Python >= 3.10, ase >= 3.23.0, jax[cpu] >= 0.4.13, networkx >= 3.1, pymatgen >= 2023.8.10;
#: jax and jaxlib 0.12.0.1, numpy 2.5.4, scipy 1.18.1 and networkx 3.7 require Python >= 3.12)
PORMAKE_PINS = ("pormake==0.2.3", "ase==3.29.0", "jax==0.12.0.1", "jaxlib==0.12.0.1", "networkx==3.7",
                "numpy==2.5.4", "pymatgen==2026.10.24", "scipy==1.18.1")

#: what every PORMAKE result says about citation and license (round 120: the license research's text B), defined once:
#: the setup shows these lines first, and ``frameworks.ATTRIBUTION_PAIRS`` pairs the record's keys with them (the
#: citation, the courtesy citations of the blocks' and the topologies' sources, the license sentence)
ATTRIBUTION = (
    "Built with PORMAKE (MIT License). Cite: S. Lee, B. Kim, H. Cho, H. Lee, S. Y. Lee, E. S. Cho and J. Kim, ACS "
    "Appl. Mater. Interfaces 13, 23647 (2021), doi:10.1021/acsami.1c02471",
    "PORMAKE's block library draws on ToBaCCo: Y. J. Colón, D. A. Gómez-Gualdrón and R. Q. Snurr, Cryst. Growth Des. "
    "17, 5801 (2017), doi:10.1021/acs.cgd.7b00848",
    "PORMAKE's block library also draws on CoRE MOF 2019: Y. G. Chung et al., J. Chem. Eng. Data 64, 5985 (2019), "
    "doi:10.1021/acs.jced.9b00835",
    "Net topologies from RCSR: M. O'Keeffe, M. A. Peskov, S. J. Ramsden and O. M. Yaghi, Acc. Chem. Res. 41, 1782 "
    "(2008), doi:10.1021/ar800124u",
    "MACE asserts no license on the generated structure. Upstream terms for reference: PORMAKE MIT; ToBaCCo code "
    "LGPL-3.0 / GPL-3.0; CoRE MOF 2019 dataset CC BY 4.0; some PORMAKE blocks originate from Cambridge Structural "
    "Database entries.",
)

#: MatterGen 1.0.3 (MIT) and the versions pip resolved for it on 2026-11-16 (Python 3.12): its own pins (torch 2.2.1
#: built for CUDA 11.8 on Linux, numpy < 2, monty 2024.7.30, pytorch-lightning 2.0.6) and the ones that keep its
#: imports working (emmet-core 0.84.5 still has pymatgen 2024.10.29's graphs module; setuptools < 81 still ships
#: pkg_resources). torch and the torch_* wheels come from the PyTorch and PyG indexes named at the end (no wheel
#: for Python 3.13: the environment needs Python 3.10-3.12).
MATTERGEN_PINS = ("mattergen==1.0.3", "torch==2.2.1+cu118", "torchvision==0.17.1+cu118", "torchaudio==2.2.1+cu118",
                  "torch_scatter==2.1.2+pt22cu118", "torch_sparse==0.6.18+pt22cu118",
                  "torch_cluster==1.6.3+pt22cu118", "torch-geometric==2.8.1", "numpy==1.26.4",
                  "pymatgen==2024.10.29", "emmet-core==0.84.5", "mattersim==1.1.2", "huggingface_hub==2.4.0",
                  "setuptools==75.8.0", "--extra-index-url", "https://download.pytorch.org/whl/cu118",
                  "--find-links", "https://data.pyg.org/whl/torch-2.2.0+cu118.html")
#: the Hugging Face model revision the setup downloads (microsoft/mattergen, not gated, MIT) and its checkpoints:
#: the base model (condition none) and the chemical-system model
MATTERGEN_REVISION = "5244495dd9a979ff71abc7548a0b14b9deb0069a"
MATTERGEN_CHECKPOINTS = ("mattergen_base", "chemical_system")
#: the license lines the setup shows first (BUILDER_LICENSES: MatterGen code and weights MIT)
MATTERGEN_NOTICE = (
    "MatterGen 1.0.3 (MIT License, Microsoft Corporation): C. Zeni et al., Nature (2025), "
    "doi:10.1038/s41586-025-08628-5",
    "Model weights (MIT License) from Hugging Face microsoft/mattergen, revision " + MATTERGEN_REVISION[:12]
    + ": the mattergen_base and chemical_system checkpoints, about 1 GB, downloaded without an account or token",
    "Needs Python 3.10-3.12 and runs on the GPU set in Settings (MACE_GUI_GPU)",
)

ENVS: Mapping[str, EnvSpec] = MappingProxyType({
    "pormake": EnvSpec("pormake", ">=3.12", PORMAKE_PINS, "pormake_worker", False, size=(1100, 32000),
                       notice=ATTRIBUTION),
    "mattergen": EnvSpec("mattergen", ">=3.10", MATTERGEN_PINS, "mattergen_worker", True, size=(7400, 70000),
                         notice=MATTERGEN_NOTICE),
})

# The texts (R-1; provisional)
NOT_SET_UP = "{name} has no environment yet: run mace build setup {name} first"
WORKER_FAILED = "the {name} worker stopped: {why}"
WORKER_TIMEOUT = "the {name} worker gave no answer within {seconds:.0f} s"
SETUP_ASK = "Create it? [y/N] "
SETUP_NO_TTY = "the setup downloads about {mb:,} MB: run it again with --yes to go ahead"
SETUP_DECLINED = "Nothing was installed."

#: seconds a worker may take for one answer (a large framework or a slow file system); the hello gets the same
#: BLAS/OpenMP/XLA threads of a Builder worker and of MACE Clean after a fragment build (BK59: one thread, so a
#: build is the same on a rerun; the one place this number is set)
THREADS = 1
ANSWER_TIMEOUT = 900.0
HELLO_TIMEOUT = 300.0
#: seconds a refusal waits, once the worker is gone, for its stderr reader to hand over the last line (the two
#: pipes have their own readers: on a busy machine the stdout reader can see the end first)
DRAIN_TIMEOUT = 2.0


def env_dir(name: str) -> Path:
    """``<data>/mace-tool/builder/envs/<name>``, beside the Builder's fetched assets (``deps._data_dir()``)."""
    return deps._data_dir() / "envs" / name


def python_of(name: str) -> Path:
    """The environment's interpreter (it may not exist)."""
    return env_dir(name) / "bin" / "python"


def worker_path(name: str) -> Path:
    return WORKERS / (ENVS[name].worker + ".py")


def pins(name: str) -> Optional[Dict[str, Any]]:
    """The pin file's contents, or None when there is none or it is not JSON."""
    try:
        data = json.loads((env_dir(name) / PIN_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def ready(name: str) -> bool:
    """BK80: the interpreter exists and the pin file names exactly the table's packages (no import, no
    subprocess)."""
    spec = ENVS.get(name)
    if spec is None:
        return False
    py = python_of(name)
    if not (py.is_file() and os.access(py, os.X_OK)):
        return False
    data = pins(name)
    return data is not None and list(data.get("packages") or []) == list(spec.packages)


# --- the worker -------------------------------------------------------------------------------------------

class WorkerError(RuntimeError):
    """The worker died, answered something that is not JSON, or took too long (a failure, not a refusal)."""


def _child_env(library_dirs: Sequence[str] = (), gpu: bool = False) -> Dict[str, str]:
    """The parent's environment without PYTHON*, VIRTUAL_ENV and MACE_* (``preopt.proc.child_env``), one thread
    for numpy, SciPy and XLA (BK59), jax on the CPU in its default precision, and the base Python's library folder
    when the environment needs it. A ``gpu`` environment has no jax lines and sees only the configured GPU
    (``_visible_gpu``), which it calls ``cuda:0``."""
    from mace.preopt import detect, proc
    if gpu:
        n = str(THREADS)
        env = proc.child_env(OMP_NUM_THREADS=n, OPENBLAS_NUM_THREADS=n, MKL_NUM_THREADS=n,
                             NUMEXPR_NUM_THREADS=n, PYTHONUNBUFFERED="1", CUDA_VISIBLE_DEVICES=_visible_gpu())
        return detect.with_library_dirs(env, list(library_dirs))
    n = str(THREADS)
    env = proc.child_env(OMP_NUM_THREADS=n, OPENBLAS_NUM_THREADS=n, MKL_NUM_THREADS=n,
                         NUMEXPR_NUM_THREADS=n, JAX_PLATFORMS="cpu", JAX_ENABLE_X64="0",
                         XLA_FLAGS="--xla_cpu_multi_thread_eigen=false", PYTHONUNBUFFERED="1")
    return detect.with_library_dirs(env, list(library_dirs))


def _visible_gpu(environ: Optional[Mapping[str, str]] = None) -> str:
    """BK73 with MACE's one device rule (``mlip_client.device_mapping``, as Clean and ``mace calc``): the setting
    of ``deps.gpu_device()`` counts within an inherited ``CUDA_VISIBLE_DEVICES`` ("3,5" and 1 -> "5"), else it is
    the physical index; "none" shows no GPU (""). An index the job cannot see is a ``ValueError``."""
    from mace.preopt import mlip_client
    dev = deps.gpu_device()
    if dev == "none":
        return ""
    return mlip_client.device_mapping(f"cuda:{dev}", dict(os.environ if environ is None else environ))[0]


class Worker:
    """One worker process (BK5): ``request(obj)`` sends one JSON line and returns the answer's mapping. Start it
    with ``start(name)`` and close it with ``close()`` (or as a context manager)."""

    def __init__(self, argv: Sequence[str], *, name: str, env: Optional[Mapping[str, str]] = None,
                 timeout: float = ANSWER_TIMEOUT):
        self.name = name
        self.timeout = timeout
        self._log: deque = deque(maxlen=40)
        try:
            self._proc = subprocess.Popen(list(argv), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                          stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
                                          bufsize=1, env=dict(env) if env is not None else None,
                                          start_new_session=True)
        except OSError as exc:
            raise WorkerError(WORKER_FAILED.format(name=name, why=str(exc))) from None
        self._lines: "queue.Queue[Optional[str]]" = queue.Queue()
        threading.Thread(target=self._pump, args=(self._proc.stdout, self._lines.put), daemon=True).start()
        self._err = threading.Thread(target=self._pump, args=(self._proc.stderr, self._log.append), daemon=True)
        self._err.start()
        self.hello = self._read(HELLO_TIMEOUT)

    @staticmethod
    def _pump(stream: Any, put: Callable[[Any], None]) -> None:
        for line in stream:
            put(line.rstrip("\n"))
        put(None)

    def _why(self) -> str:
        tail = [x for x in self._log if x]
        return tail[-1][:300] if tail else f"exit code {self._proc.poll()}"

    def _drain(self) -> None:
        """Before ``_why()`` reads the log of a worker that is gone: wait for the process and for the stderr reader
        to finish, DRAIN_TIMEOUT at most in all."""
        end = time.monotonic() + DRAIN_TIMEOUT
        try:
            self._proc.wait(timeout=DRAIN_TIMEOUT)
        except subprocess.TimeoutExpired:
            pass
        self._err.join(max(0.0, end - time.monotonic()))

    def _read(self, timeout: float) -> Dict[str, Any]:
        end = time.monotonic() + timeout
        while True:
            left = end - time.monotonic()
            if left <= 0:
                self.close()
                raise WorkerError(WORKER_TIMEOUT.format(name=self.name, seconds=timeout))
            try:
                line = self._lines.get(timeout=min(left, 1.0))
            except queue.Empty:
                continue
            if line is None:
                self._proc.wait()
                self._drain()
                raise WorkerError(WORKER_FAILED.format(name=self.name, why=self._why()))
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except ValueError:
                raise WorkerError(WORKER_FAILED.format(name=self.name, why="it printed something that is not "
                                                                            "JSON")) from None
            if isinstance(obj, dict):
                return obj

    def request(self, obj: Mapping[str, Any], timeout: Optional[float] = None) -> Dict[str, Any]:
        try:
            self._proc.stdin.write(json.dumps(obj, sort_keys=True) + "\n")
            self._proc.stdin.flush()
        except (OSError, ValueError):
            self._drain()
            raise WorkerError(WORKER_FAILED.format(name=self.name, why=self._why())) from None
        return self._read(self.timeout if timeout is None else timeout)

    def close(self) -> None:
        p = self._proc
        if p.poll() is None:
            try:
                p.stdin.write(json.dumps({"op": "quit"}) + "\n")
                p.stdin.flush()
                p.stdin.close()
                p.wait(timeout=10)
            except (OSError, ValueError, subprocess.TimeoutExpired):
                from mace.preopt import proc
                proc.stop(p)

    def __enter__(self) -> "Worker":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def start(name: str, argv: Optional[Sequence[str]] = None) -> Worker:
    """The worker of environment ``name`` in its interpreter (``python -I <worker>``: no PYTHONPATH and no script
    folder on sys.path, so nothing of MACE can be imported there), or ``argv`` (tests)."""
    if argv is None:
        if not ready(name):
            raise WorkerError(NOT_SET_UP.format(name=name))
        argv = [str(python_of(name)), "-I", str(worker_path(name))]
    lib = (pins(name) or {}).get("library_dirs") or []
    spec = ENVS.get(name)
    try:
        env = _child_env(lib, bool(spec is not None and spec.gpu))
    except ValueError as exc:                           # the configured GPU is not visible to this job
        raise WorkerError(WORKER_FAILED.format(name=name, why=str(exc))) from None
    return Worker(argv, name=name, env=env)


# --- the setup (BK25 hooks) -------------------------------------------------------------------------------

def _utc() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _count(d: Path) -> Tuple[float, int]:
    """(MB, files) under ``d``."""
    size, files = 0, 0
    for root, _, names in os.walk(str(d)):
        for n in names:
            files += 1
            try:
                size += os.lstat(os.path.join(root, n)).st_size
            except OSError:
                pass
    return size / 1e6, files


def setup(name: str, *, yes: bool = False, tty: bool = False, ask: Optional[Callable[[str], str]] = None,
          out: Callable[[str], None] = print, python: Optional[str] = None,
          read: Optional[Callable[["Worker"], Dict[str, Any]]] = None) -> int:
    """Make environment ``name``: show its license and attribution lines, find a Python (``python``, else the one
    that runs MACE, else the newest python3.1x on PATH), check the free space and the quota, create the venv,
    install the pins, run the worker's self-check, then write the pin file (with what ``read(worker)`` returns).
    Any failure is refused with its reason and the folder this run created is removed. Returns the exit code:
    0 done (or already there), 1 failed, 2 refused (declined, no terminal without ``yes``, no Python, no space)."""
    from mace.preopt import detect, mlip_install as mi
    spec = ENVS[name]
    say = lambda text="": out(str(text) + "\n")          # noqa: E731 (the hooks' out() writes what it is given)
    for line in spec.notice:
        say(line)
    say()
    d = env_dir(name)
    if ready(name):
        say(f"The {name} environment is ready in {d} (Python {(pins(name) or {}).get('python', '?')}).")
        return 0
    state = "existing" if (d / "pyvenv.cfg").is_file() else ("empty" if d.is_dir() and not any(d.iterdir())
                                                              else ("new" if not d.exists() else "other"))
    if state == "other":
        say(f"{d} exists and is not a Python environment: move it away and run the setup again.")
        return 2
    base = mi.find_python(python, spec.min_python)
    if "error" in base:
        say(base["error"])
        return 2
    mb, files = spec.size
    free = mi.free_bytes(d)
    if state != "existing" and free is not None and free < mb * 1e6 * mi.SPACE_MARGIN:
        say(f"Only {free / 1e9:.1f} GB is free under {mi._existing_ancestor(d)}; about {mb / 1000:.1f} GB is "
            "needed.")
        return 2
    say(f"The {name} environment: {d}")
    say(f"Python {base['version']} ({base['why']}: {base['python']}); packages {', '.join(spec.packages)}")
    say(f"About {mb:,} MB and {files:,} files once installed.")
    for line in (mi.quota_lines(d, mb, files) if state != "existing" else []):
        say(line)
    if not yes:
        if not (tty and ask is not None):
            say(SETUP_NO_TTY.format(mb=mb))
            return 2
        if str(ask(SETUP_ASK) or "").strip().lower() not in ("y", "yes"):
            say(SETUP_DECLINED)
            return 2
    t0 = time.monotonic()
    log = lambda text: say(text)                        # noqa: E731
    try:
        if state == "existing":
            py = detect.venv_python(d)
            if not py:
                raise mi.InstallError(f"{d} has a pyvenv.cfg but no bin/python: delete it and run the setup again")
            say(f"== Repairing the environment in {d}")
        else:
            say(f"== Creating the environment in {d}")
            d.parent.mkdir(parents=True, exist_ok=True)
            if mi.run_step([base["python"], "-m", "venv", str(d)], log, lambda: False, timeout=600,
                           dirs=base.get("library_dirs")) != 0:
                raise mi.InstallError("python -m venv failed (the log above says why)")
            py = detect.venv_python(d)
            if not py:
                raise mi.InstallError(f"python -m venv made no interpreter in {d}")
        lib = list(base.get("library_dirs") or [])
        say("== Upgrading pip")
        if mi.run_step([py, "-m", "pip", "install", "--upgrade", "pip"], log, lambda: False, dirs=lib) != 0:
            raise mi.InstallError("the pip upgrade failed (the log above says why)")
        say("== Installing " + ", ".join(spec.packages))
        if mi.run_step([py, "-m", "pip", "install", *spec.packages], log, lambda: False, dirs=lib) != 0:
            raise mi.InstallError("the package install failed (the log above says why)")
        if mi.run_step([py, "-m", "pip", "check"], log, lambda: False, timeout=300, dirs=lib) != 0:
            say("Warning: pip check found a conflict (above); the self-check below decides")
        say("== Self-check")
        argv = [py, "-I", str(WORKERS / (spec.worker + ".py"))]
        with Worker(argv, name=name, env=_child_env(lib, spec.gpu)) as w:
            check = w.request({"op": "self_check"})
            if not check.get("ok"):
                raise mi.InstallError(f"the self-check failed: {check.get('message') or check}")
            say("  " + str(check.get("summary") or "ok"))
            extra = dict(read(w)) if read is not None else {}
        data = {"name": name, "packages": list(spec.packages), "python": str(w.hello.get("python") or
                                                                              base["version"]),
                "created_utc": _utc(), "library_dirs": lib, **extra}
        tmp = d / (PIN_FILE + ".tmp")
        tmp.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, d / PIN_FILE)
    except Exception as exc:  # boundary: any failed setup step (pip, the worker, a file): the folder this run made goes
        say(f"Failed: {exc}")
        mi._rollback(d, state, say)
        return 1
    size_mb, n_files = _count(d)
    say(f"Done in {time.monotonic() - t0:.0f} s: {size_mb:,.0f} MB, {n_files:,} files in {d}.")
    deps.reset()
    return 0


def _pormake_tables(w: Worker) -> Dict[str, Any]:
    """What ``framework.topology``'s list and the node and edge checks read without a worker (§15.5): the topology
    names PORMAKE ships, each topology's node coordination numbers and each block's connection points."""
    ans = w.request({"op": "topologies"})
    if not ans.get("ok"):
        raise RuntimeError(f"the topology list failed: {ans.get('message') or ans}")
    return {"pormake": ans.get("pormake"), "topologies": list(ans["topologies"]), "nodes": dict(ans["nodes"]),
            "blocks": dict(ans["blocks"])}


def setup_pormake(*, yes: bool = False, accept_academic: bool = False, tty: bool = False,
                  ask: Optional[Callable[[str], str]] = None, out: Callable[[str], None] = print) -> int:
    """BK25: ``mace build setup pormake`` and the GUI's Set up. No academic acknowledgment is asked (``accept_academic``
    is ignored): PORMAKE is MIT, and MACE asserts no license on a generated structure (``frameworks.ATTRIBUTION_PAIRS``
    gives the upstream terms for reference)."""
    return setup("pormake", yes=yes, tty=tty, ask=ask, out=out, read=_pormake_tables)


def _mattergen_tables(w: Worker) -> Dict[str, Any]:
    """What the estimate and the record read without a worker: MatterGen's version, the checkpoints' sha256, the
    self-check's model-load and one-batch seconds on the GPU (None when it ran without one) and its structure (the
    sample whose file size the estimate gives)."""
    ans = w.request({"op": "describe"})
    if not ans.get("ok"):
        raise RuntimeError(f"the MatterGen description failed: {ans.get('message') or ans}")
    return {k: ans.get(k) for k in ("mattergen", "torch", "cuda", "revision", "checkpoints", "device",
                                    "load_seconds", "seconds_per_batch", "sample")}


def setup_mattergen(*, yes: bool = False, accept_academic: bool = False, tty: bool = False,
                    ask: Optional[Callable[[str], str]] = None, out: Callable[[str], None] = print) -> int:
    """BK25: ``mace build setup mattergen`` and the GUI's Set up: the pins, then the self-check, which downloads
    the checkpoints (``MATTERGEN_CHECKPOINTS`` at ``MATTERGEN_REVISION``, into the environment's folder) and makes
    one structure on the configured GPU (an import check when the GPU setting is none). MatterGen's code and
    weights permit commercial use, so no academic acknowledgment is asked (``accept_academic`` is ignored)."""
    return setup("mattergen", yes=yes, tty=tty, ask=ask, out=out, read=_mattergen_tables)
