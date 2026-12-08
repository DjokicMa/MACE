"""F456-221: `mace opt2d12 --calc-type PHONOPY` runs its in-process math on one thread unless the user says otherwise.

With none of the four thread variables set, numpy's BLAS (MKL here, OpenBLAS elsewhere) starts a thread per core,
each spinning while it waits: on a 192-core development node the child spent 3,888 CPU-s for 41 s of wall on the
corpus diamond, and a second run was killed at the node's 7,200 CPU-s limit (step 0, FIX3-P456d); with
MKL_NUM_THREADS=1 alone it took 1.2 CPU-s. OpenBLAS reads the variables when it loads, MKL and OpenMP at their first
parallel call. So the variables are set while numpy is imported (before CRYSTALOptToD12 imports it) and only then,
and the loaded libraries' own thread counts are set to 1 in the process: the step runs on one thread, and the
processes the run starts (numpy.testing's lscpu and platform's uname, probes started while scipy and phonopy are
imported) see the environment as the user left it. V2F-9's rule: a user's setting of any of the four is the one
the libraries read, and MACE sets nothing then.

Through the real path (mace_cli as a subprocess) on the corpus OPT whose set phonopy writes; a sitecustomize on
PYTHONPATH records the four variables when numpy and phonopy start loading and when the displacement step
(mace.phonopy_bridge.structure.generate) starts, each loaded math library's own thread count at that step, and
every process the run starts with the variables it was given, so the cases hold on any core count."""
import json
import os
import resource
import subprocess
import sys
import time

import pytest

from helpers import CORPUS, MACE_CLI

VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
PARENT = CORPUS / "OPT" / "1_dia_opt_BULK_OPTGEOM.out"
NONE = dict.fromkeys(VARS)
ONE = dict.fromkeys(VARS, "1")

needs_parent = pytest.mark.skipif(not (PARENT.is_file() and PARENT.with_suffix(".d12").is_file()),
                                  reason="needs the test/ corpus (OPT/1_dia_opt_BULK_OPTGEOM)")

RECORDER = '''
import atexit, json, os, sys
VARS = %r
OUT = os.environ["F3D_SEEN"]
seen = {}
# the calls that read a math library's own thread count (MKL, OpenBLAS, an OpenMP runtime)
GETTERS = ("MKL_Get_Max_Threads", "openblas_get_num_threads", "openblas_get_num_threads64_",
           "scipy_openblas_get_num_threads", "scipy_openblas_get_num_threads64_", "omp_get_max_threads")

def snap(key):
    seen.setdefault(key, {k: os.environ.get(k) for k in VARS})

def counts():
    import ctypes
    got = {}
    with open("/proc/self/maps") as fh:
        paths = {l.split(None, 5)[5].strip() for l in fh if len(l.split(None, 5)) == 6}
    for p in sorted(paths):
        base = os.path.basename(p)
        if not p.startswith("/") or not any(s in base.lower() for s in ("mkl", "openblas", "gomp", "iomp", "libomp")):
            continue
        try:
            lib = ctypes.CDLL(p, mode=os.RTLD_NOLOAD | os.RTLD_NOW)
        except OSError:
            continue
        for g in GETTERS:
            fn = getattr(lib, g, None)
            if fn is not None:
                got[base + ":" + g] = fn()
    return got

class Finder:
    def find_spec(self, name, path, target=None):
        if name in ("numpy", "phonopy"):
            snap(name)
        if name == "mace.phonopy_bridge.structure":
            sys.meta_path.remove(self)
            import importlib.util
            spec = importlib.util.find_spec(name)
            run = spec.loader.exec_module
            def exec_module(module):
                run(module)
                gen = module.generate
                def generate(*a, **k):
                    snap("step")
                    seen.setdefault("counts", counts())
                    return gen(*a, **k)
                module.generate = generate
            spec.loader.exec_module = exec_module
            sys.meta_path.insert(0, self)
            return spec
        return None

sys.meta_path.insert(0, Finder())

# every process the run starts (subprocess, multiprocessing's fork, os.system/exec/spawn), with the four variables
# it is given and where it was started
children = []

def started(how, what, env=None):
    import traceback
    env = os.environ if env is None else env
    where = [f"{f.filename}:{f.lineno}" for f in traceback.extract_stack()[:-2] if "sitecustomize" not in f.filename]
    children.append([how, str(what)[:200], {k: env.get(k) for k in VARS}, where[-14:]])

import subprocess
_popen = subprocess.Popen.__init__
def _init(self, args, *a, **k):
    started("Popen", args, k.get("env"))
    return _popen(self, args, *a, **k)
subprocess.Popen.__init__ = _init
for name in ("fork", "forkpty", "posix_spawn", "posix_spawnp", "system", "execv", "execve", "execvp", "execvpe",
             "spawnv", "spawnve"):
    if hasattr(os, name):
        def wrap(fn, name=name):
            def call(*a, **k):
                started(name, a[:1])
                return fn(*a, **k)
            return call
        setattr(os, name, wrap(getattr(os, name)))

@atexit.register
def _end():
    snap("end")
    seen["children"] = children
    with open(OUT, "w") as fh:
        json.dump(seen, fh)
''' % (VARS,)


def _site(tmp_path):
    site = tmp_path / "site"
    site.mkdir()
    (site / "sitecustomize.py").write_text(RECORDER)
    return site


def _run(tmp_path, given):
    """`mace opt2d12 --calc-type PHONOPY --non-interactive` on the corpus diamond in ``tmp_path`` with ``given`` as
    the only thread variables: (process, what the recorder saw, the child's CPU-s, its wall s)."""
    work = tmp_path / "w"
    work.mkdir()
    for f in (PARENT, PARENT.with_suffix(".d12")):
        (work / f.name).write_bytes(f.read_bytes())
    env = {k: v for k, v in os.environ.items() if k not in VARS and k != "PYTHONPATH"}
    env.update(given, PYTHONPATH=str(_site(tmp_path)), F3D_SEEN=str(tmp_path / "seen.json"), MACE_NO_BANNER="1")
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    t0 = time.monotonic()
    p = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "opt2d12", "--out-file", PARENT.name,
                        "--calc-type", "PHONOPY", "--non-interactive", "--output-dir", "out"],
                       cwd=str(work), env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600)
    wall = time.monotonic() - t0
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = (after.ru_utime - before.ru_utime) + (after.ru_stime - before.ru_stime)
    seen = json.loads((tmp_path / "seen.json").read_text())
    return p, seen, cpu, wall


def test_the_recorder_sees_a_child_process(tmp_path):
    """The control of the child assertions below: a process that starts one child (subprocess) and forks once is
    recorded twice."""
    env = {k: v for k, v in os.environ.items() if k not in VARS and k != "PYTHONPATH"}
    env.update(PYTHONPATH=str(_site(tmp_path)), F3D_SEEN=str(tmp_path / "seen.json"))
    code = ("import os, subprocess, sys; subprocess.run([sys.executable, '-c', 'pass'], env={'F3D_SEEN': os.devnull});"
            " pid = os.fork()\nif pid == 0: os._exit(0)\nos.waitpid(pid, 0)")
    p = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stderr
    seen = json.loads((tmp_path / "seen.json").read_text())
    assert [c[0] for c in seen["children"]] == ["Popen", "fork"], seen["children"]


@needs_parent
def test_the_phonopy_step_runs_on_one_math_thread_when_no_variable_is_set(tmp_path):
    pytest.importorskip("phonopy")
    p, seen, _, _ = _run(tmp_path, {})
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    assert any((tmp_path / "w" / "out").rglob("phonopy_disp.yaml")), p.stdout
    # numpy loads with the four at 1 (OpenBLAS's reading); from then on the environment is the user's
    assert {k: seen.get(k) for k in ("numpy", "phonopy", "step", "end")} == {
        "numpy": ONE, "phonopy": NONE, "step": NONE, "end": NONE}, seen
    # the libraries themselves run one thread at the step (MKL, OpenBLAS, the OpenMP runtimes loaded)
    assert seen["counts"] and set(seen["counts"].values()) == {1}, seen["counts"]
    # no process the run starts gets a setting of MACE's
    assert all(c[2] == NONE for c in seen["children"]), seen["children"]


@needs_parent
def test_a_thread_variable_of_the_user_reaches_phonopy_s_libraries_unchanged(tmp_path):
    """V2F-9: the user's OMP_NUM_THREADS=8 alone, nothing of MACE's beside it (an OPENBLAS_NUM_THREADS=1 of MACE's
    would be read first), and no library's own count set to 1 by MACE: each loaded one (MKL, OpenBLAS, an OpenMP
    runtime, whichever this numpy brings) runs the user's count, 8 or the CPUs it caps it to."""
    pytest.importorskip("phonopy")
    p, seen, _, _ = _run(tmp_path, {"OMP_NUM_THREADS": "8"})
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    user = {**NONE, "OMP_NUM_THREADS": "8"}
    assert {k: seen.get(k) for k in ("numpy", "phonopy", "step", "end")} == dict.fromkeys(
        ("numpy", "phonopy", "step", "end"), user), seen
    assert seen["counts"], seen
    if len(os.sched_getaffinity(0)) > 1:                      # one CPU: every library caps at 1 by itself
        assert all(1 < v <= 8 for v in seen["counts"].values()), seen["counts"]
    omp = [v for k, v in seen["counts"].items() if k.endswith(":omp_get_max_threads")]
    assert all(v == 8 for v in omp), seen["counts"]          # an OpenMP runtime keeps the value as given
    assert all(c[2] == user for c in seen["children"]), seen["children"]


@needs_parent
def test_the_phonopy_step_spends_about_its_wall_time_in_cpu(tmp_path):
    """The ledger's measure: the child's CPU time below 4 x its wall time with no thread variable (red at the base:
    3,888 CPU-s for 41 s on 192 cores, about 95 x). On a node with fewer than about 8 cores it holds either way;
    the cases above hold on any core count."""
    pytest.importorskip("phonopy")
    p, _, cpu, wall = _run(tmp_path, {})
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    assert cpu < 4 * wall, f"{cpu:.1f} CPU-s for {wall:.1f} s of wall on {os.cpu_count()} cores"
