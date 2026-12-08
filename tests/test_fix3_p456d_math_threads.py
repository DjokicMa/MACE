"""The GUI server's one math-library thread with an MKL numpy (FIX3-P456d, the row F456-221 found).

`mace gui` called one_math_thread(): the four thread variables set while numpy loads, removed right after, so the
server's children and the jobs it starts see the user's environment (F2-CPULIMIT, F456-V2F-9). That is enough for
OpenBLAS, which reads them when it loads. MKL sizes its pool at the first parallel call, after the variables are
gone: the server's first linear-algebra call then started a thread per core (FIX3-P456d step 0: 8 threads where 8
CPUs were given, 5.9 CPU-s against 1.2). Now the loaded libraries' own counts are set in the server process too
(MKL's, OpenBLAS's and the OpenMP runtimes' runtime calls, through the libraries numpy loaded), and the environment
is left alone. The first two cases need no MKL (stand-ins for /proc/self/maps and the loader); the third runs the
server's helper and a first matrix product on the numpy installed."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from helpers import CORPUS, MACE_CLI

GUI_DIR = Path(__file__).resolve().parent / "gui"
if str(GUI_DIR) not in sys.path:
    sys.path.insert(0, str(GUI_DIR))

VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")

MAPS = """7f0000000000-7f0000001000 r-xp 00000000 08:01 11 /env/lib/libmkl_rt.so.2
7f0000001000-7f0000002000 r--p 00001000 08:01 11 /env/lib/libmkl_rt.so.2
7f0000002000-7f0000003000 r-xp 00000000 08:01 12 /env/lib/libomp.so
7f0000003000-7f0000004000 r-xp 00000000 08:01 13 /site/numpy.libs/libscipy_openblas64_-ff651d7f.so
7f0000004000-7f0000005000 r-xp 00000000 08:01 14 /usr/lib/libc.so.6
7f0000005000-7f0000006000 rw-p 00000000 00:00 0
7f0000006000-7f0000007000 r-xp 00000000 08:01 15 /env/lib/libz.so.1
"""


class _Lib:
    """A stand-in for a loaded library: the setter calls it has, each recording its argument."""

    def __init__(self, path, names, calls):
        for n in names:
            setattr(self, n, lambda v, n=n: calls.append((os.path.basename(path), n, v)))


def test_the_loaded_libraries_own_thread_counts_are_set_to_one():
    from mace.utils import math_threads as M
    calls, opened = [], []
    names = {"libmkl_rt.so.2": ["MKL_Set_Num_Threads"], "libomp.so": ["omp_set_num_threads"],
             "libscipy_openblas64_-ff651d7f.so": ["scipy_openblas_set_num_threads64_"]}

    def opener(path):
        opened.append(path)
        return _Lib(path, names.get(os.path.basename(path), []), calls)

    made = M.one_thread_in_loaded_libraries(maps=MAPS, opener=opener)
    # each math library once, nothing else opened (libc, libz, an anonymous map)
    assert opened == ["/env/lib/libmkl_rt.so.2", "/env/lib/libomp.so", "/site/numpy.libs/libscipy_openblas64_-ff651d7f.so"]
    assert calls == [("libmkl_rt.so.2", "MKL_Set_Num_Threads", 1), ("libomp.so", "omp_set_num_threads", 1),
                     ("libscipy_openblas64_-ff651d7f.so", "scipy_openblas_set_num_threads64_", 1)]
    assert made == [c[:2] for c in calls]


def test_nothing_is_set_when_the_user_set_a_thread_variable(monkeypatch):
    """V2F-9 for the runtime calls too: with OMP_NUM_THREADS=8 the helper makes no call and sets no variable; with
    none set (numpy already loaded) it makes the calls and leaves the environment as it was."""
    from mace.utils import math_threads as M
    seen = []
    monkeypatch.setattr(M, "one_thread_in_loaded_libraries", lambda *a, **k: seen.append("called") or ["x"])
    for k in VARS:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("OMP_NUM_THREADS", "8")
    assert M.one_math_thread() == [] and seen == []
    assert {k: os.environ.get(k) for k in VARS} == {**dict.fromkeys(VARS), "OMP_NUM_THREADS": "8"}
    monkeypatch.delenv("OMP_NUM_THREADS")
    import numpy  # noqa: F401
    assert M.one_math_thread() == ["x"] and seen == ["called"]
    assert {k: os.environ.get(k) for k in VARS} == dict.fromkeys(VARS)


SERVER = """import json, os, resource, subprocess, sys, time
def state():
    ru = resource.getrusage(resource.RUSAGE_SELF)
    with open("/proc/self/status") as fh:
        th = int(fh.read().split("Threads:")[1].split()[0])
    return {"threads": th, "cpu_s": round(ru.ru_utime + ru.ru_stime, 3)}
from mace.gui import cli
cli.one_math_thread()
out = {"start": state()}
import numpy as np
a = np.ones((1500, 1500))
t0 = time.monotonic()
for _ in range(3):
    a @ a
out["first_linalg"] = dict(state(), wall_s=round(time.monotonic() - t0, 3))
child = subprocess.run([sys.executable, "-c", "import json, os; print(json.dumps({k: os.environ.get(k) for k in %r}))"],
                       capture_output=True, text=True)
out["child_env"] = json.loads(child.stdout)
print(json.dumps(out))
""" % (VARS,)


def test_the_server_s_first_linear_algebra_runs_one_thread_and_its_children_see_nothing(tmp_path):
    """The server's helper, then a first matrix product, with no thread variable: one thread in the process
    afterwards (red with an MKL numpy before: a pool of one thread per CPU), and a child the server starts then
    sees none of the four."""
    env = {k: v for k, v in os.environ.items() if k not in VARS and k != "PYTHONPATH"}
    r = subprocess.run([sys.executable, "-c", SERVER], capture_output=True, text=True, cwd=str(MACE_CLI.parent),
                       env=env, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    got = json.loads(r.stdout.strip().splitlines()[-1])
    print(got)
    assert got["first_linalg"]["threads"] == 1, got
    assert got["child_env"] == dict.fromkeys(VARS), got


# ------------------------------------------------------------------ F3-V1-4: the helper never stops MACE
def test_without_ctypes_or_with_failing_libraries_the_helper_does_nothing(monkeypatch):
    """No ctypes here (`import ctypes` fails): no library is opened and nothing is raised. A library whose symbol
    lookup or runtime call fails is passed over, and the others are still set (each failure caught at that call)."""
    from mace.utils import math_threads as M
    monkeypatch.setitem(sys.modules, "ctypes", None)                 # `import ctypes` raises ImportError
    assert M.one_thread_in_loaded_libraries(maps=MAPS) == []
    monkeypatch.undo()
    calls = []

    class Broken:
        def __getattr__(self, name):
            if name == "MKL_Set_Num_Threads":
                raise OSError("stand-in: the symbol lookup failed")
            if name == "omp_set_num_threads":
                def fail(v):
                    raise TypeError("stand-in: the call failed")
                return fail
            raise AttributeError(name)

    def opener(path):
        if "openblas" in path:
            return _Lib(path, ["scipy_openblas_set_num_threads64_"], calls)
        return Broken()

    assert M.one_thread_in_loaded_libraries(maps=MAPS, opener=opener) == [
        ("libscipy_openblas64_-ff651d7f.so", "scipy_openblas_set_num_threads64_")]
    assert calls == [("libscipy_openblas64_-ff651d7f.so", "scipy_openblas_set_num_threads64_", 1)]


# a sitecustomize that gives mace.utils.math_threads a failing opener once it loads: F3D_FAIL=noctypes (the ImportError
# of a Python without ctypes) or symbols (a lookup that raises OSError, a call that raises TypeError); each use is
# written to F3D_MARK, so the case knows the failure was met
STANDIN = '''
import os, sys
MODE, MARK = os.environ["F3D_FAIL"], os.environ["F3D_MARK"]

class Broken:
    def __getattr__(self, name):
        if name.startswith("MKL") or name.startswith("openblas") or name.startswith("scipy"):
            raise OSError("stand-in: the symbol lookup failed")
        if name.startswith("omp"):
            def fail(v):
                raise TypeError("stand-in: the call failed")
            return fail
        raise AttributeError(name)

def opener(path):
    with open(MARK, "a") as fh:
        fh.write(MODE + " " + os.path.basename(path) + chr(10))
    if MODE == "noctypes":
        raise ImportError("No module named 'ctypes' (stand-in)")
    return Broken()

class Finder:
    def find_spec(self, name, path, target=None):
        if name != "mace.utils.math_threads":
            return None
        sys.meta_path.remove(self)
        import importlib.util
        spec = importlib.util.find_spec(name)
        run = spec.loader.exec_module
        def exec_module(module):
            run(module)
            module._open_loaded = opener
        spec.loader.exec_module = exec_module
        return spec

sys.meta_path.insert(0, Finder())
'''
PARENT = CORPUS / "OPT" / "1_dia_opt_BULK_OPTGEOM.out"


def _standin(tmp_path, mode):
    site = tmp_path / "site"
    site.mkdir()
    (site / "sitecustomize.py").write_text(STANDIN)
    return {"PYTHONPATH": str(site), "F3D_FAIL": mode, "F3D_MARK": str(tmp_path / "mark.txt")}


@pytest.mark.parametrize("mode", ["noctypes", "symbols"])
@pytest.mark.skipif(not (PARENT.is_file() and PARENT.with_suffix(".d12").is_file()),
                    reason="needs the test/ corpus (OPT/1_dia_opt_BULK_OPTGEOM)")
def test_mace_opt2d12_runs_when_the_helper_cannot_set_a_library(tmp_path, mode):
    pytest.importorskip("phonopy")
    work = tmp_path / "w"
    work.mkdir()
    for f in (PARENT, PARENT.with_suffix(".d12")):
        (work / f.name).write_bytes(f.read_bytes())
    env = {k: v for k, v in os.environ.items() if k not in VARS and k != "PYTHONPATH"}
    env.update(_standin(tmp_path, mode), MACE_NO_BANNER="1")
    # with the helper failing, MKL starts a thread per CPU it is given (F456-221: a many-core node's CPU-time limit
    # killed such a run, here too under load): the child gets one CPU, which no thread variable would give it
    # without skipping the helper
    one_cpu = min(os.sched_getaffinity(0))
    p = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "opt2d12", "--out-file", PARENT.name,
                        "--calc-type", "PHONOPY", "--non-interactive", "--output-dir", "out"],
                       cwd=str(work), env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600,
                       preexec_fn=lambda: os.sched_setaffinity(0, {one_cpu}))
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    assert any((work / "out").rglob("phonopy_disp.yaml")), p.stdout[-2000:]
    assert (tmp_path / "mark.txt").read_text().startswith(mode), "the stand-in was not met"


@pytest.mark.parametrize("mode", ["noctypes", "symbols"])
def test_mace_gui_starts_when_the_helper_cannot_set_a_library(tmp_path, monkeypatch, mode):
    import guiharness as H
    root = tmp_path / "root"
    root.mkdir()
    for k in VARS:                          # none set: the server's helper runs (the harness copies os.environ)
        monkeypatch.delenv(k, raising=False)
    proc, base, _ = H.start_server(root, tmp_path / "xdg", MACE_GUI_NO_WARMUP="1", **_standin(tmp_path, mode))
    try:
        assert base.startswith("http")                              # the server printed its URL: it started
    finally:
        proc.terminate()
        proc.wait(timeout=30)
    assert (tmp_path / "mark.txt").read_text().startswith(mode), "the stand-in was not met"
