"""One math-library thread for MACE's own in-process numerical work (the GUI server, `mace opt2d12`).

With none of the thread variables set, numpy's BLAS (OpenBLAS or MKL) and an OpenMP runtime start a thread per core,
each spinning while it waits: CPU time that a shared login or development node's per-process limit counts
(F2-CPULIMIT: 7.7 CPU-s at the GUI server's start on a 192-core node; F456-221: `mace opt2d12 --calc-type PHONOPY`
3,888 CPU-s for 41 s of wall there, MKL). OpenBLAS reads the variables when it loads, so they are set while numpy is
imported, and only then (importing numpy starts no process). MKL and OpenMP size their pool at the first parallel
call, after that import, so their own thread count is set in this process through the libraries already loaded
(their runtime calls, as threadpoolctl makes them): the environment stays as it was, and a process started later,
a job from the GUI or a probe a library runs (numpy.testing's lscpu, platform's uname), sees no setting of MACE's.
A user's setting of any of the four variables is the one the libraries read: MACE then sets nothing at all
(F456-V2F-9; a helper's OPENBLAS_NUM_THREADS=1 would be read before the user's OMP_NUM_THREADS=8).
"""
from __future__ import annotations

import contextlib
import os
import re
import sys

MATH_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
# the loaded libraries whose own thread count is set (a file name in /proc/self/maps), and the calls that set it
MATH_LIBRARY = re.compile(r"(mkl|openblas|gomp|iomp|libomp)", re.I)
SETTERS = ("MKL_Set_Num_Threads", "openblas_set_num_threads", "openblas_set_num_threads64_",
           "scipy_openblas_set_num_threads", "scipy_openblas_set_num_threads64_", "omp_set_num_threads")


@contextlib.contextmanager
def one_math_thread_while():
    """The four variables at 1 for the block when none of them is set, and removed after it. A process started
    inside the block gets them too: hold it around numpy's import only (one_math_thread)."""
    if any(k in os.environ for k in MATH_THREAD_VARS):
        yield
        return
    for k in MATH_THREAD_VARS:
        os.environ[k] = "1"
    try:
        yield
    finally:
        for k in MATH_THREAD_VARS:
            os.environ.pop(k, None)


def loaded_math_libraries(maps=None) -> list:
    """The paths of the math libraries this process has loaded, from /proc/self/maps (none where it cannot be
    read: no Linux, no /proc)."""
    if maps is None:
        try:
            with open("/proc/self/maps", encoding="utf-8", errors="replace") as fh:
                maps = fh.read()
        except OSError:
            return []
    paths = []
    for line in maps.splitlines():
        parts = line.split(None, 5)
        if len(parts) == 6:
            path = parts[5].strip()
            if path.startswith("/") and MATH_LIBRARY.search(os.path.basename(path)) and path not in paths:
                paths.append(path)
    return paths


def _open_loaded(path):
    import ctypes
    # RTLD_NOLOAD: only a library already in this process is opened; nothing new is loaded
    return ctypes.CDLL(path, mode=os.RTLD_NOLOAD | os.RTLD_NOW)


def _call_errors() -> tuple:
    """What a runtime call through ctypes may raise: ctypes' ArgumentError where ctypes can be imported."""
    try:
        from ctypes import ArgumentError
    except ImportError:
        return (OSError, TypeError, ValueError)
    return (OSError, TypeError, ValueError, ArgumentError)


def one_thread_in_loaded_libraries(maps=None, opener=None) -> list:
    """Each loaded math library's own thread count set to 1 (SETTERS); the (library file name, call) pairs made.
    The environment is not touched. A convenience MACE runs without: a library that cannot be opened (no ctypes, not
    loaded, no RTLD_NOLOAD off POSIX), a call it lacks or a call that fails is passed over (F3-V1-4).
    ``maps``/``opener`` stand in for /proc/self/maps and the loader (tests)."""
    opener = opener or _open_loaded
    errors = _call_errors()
    made = []
    for path in loaded_math_libraries(maps):
        try:
            lib = opener(path)
        except (ImportError, OSError, AttributeError):
            continue
        for name in SETTERS:
            try:
                fn = getattr(lib, name)
            except (AttributeError, OSError, ValueError):
                continue
            try:
                fn(1)
            except errors:
                continue
            made.append((os.path.basename(path), name))
    return made


def one_math_thread() -> list:
    """numpy, and the math libraries this process has loaded, on one thread, unless the user set any of the four
    variables (then nothing is done). numpy is imported with the variables set (OpenBLAS reads them when it loads)
    and they are removed right after; MKL's, OpenBLAS's and the OpenMP runtimes' own counts are then set to 1
    (one_thread_in_loaded_libraries). Call it again after a library that brings its own runtime is imported
    (phonopy's OpenMP). The environment, and every process started from this one, are left as they were.
    Returns the calls made."""
    if any(k in os.environ for k in MATH_THREAD_VARS):
        return []
    if "numpy" not in sys.modules:
        with one_math_thread_while():
            try:
                import numpy  # noqa: F401
            except ImportError:
                return []
    return one_thread_in_loaded_libraries()
