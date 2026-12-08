"""FIX-P456e (e2): MACE Clean after a fragment build runs under the Builder workers' thread cap.

``fragments._finish`` cleans every fragment build with ``mace.preopt.clean.clean`` in the calling process (the GUI
server, ``mace build run``). Without a cap its BLAS took every core: HKUST-1's 156-atom cell on the workstation (MKL)
took 7.90 s wall and 94.6 s CPU (12 cores) uncapped, 5.59 s wall on one thread (FIX-P456e e1's probe). The cap is
the one the Builder's workers get (``envs.THREADS`` in ``envs._child_env``, BK59's one thread), read when Clean runs,
so changing that number changes both. The thread count is read inside Clean with threadpoolctl, in a fresh process
(a process's BLAS pools start at its CPU count).
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

PROBE = r'''
import json, sys
from ase import Atoms
from threadpoolctl import threadpool_info
from mace.builder import envs, fragments
from mace.core.structure import Structure
from mace.preopt import clean as clean_mod

seen = []
real = clean_mod.clean


def spy(atoms, **kw):
    seen.append(sorted({p["num_threads"] for p in threadpool_info()}))
    return real(atoms, **kw)


clean_mod.clean = spy
water = Atoms("OH2", positions=[(0, 0, 0), (0.98, 0, 0), (-0.3, 0.95, 0)])
s = Structure.from_ase(water, pbc=(False, False, False))
fragments._clean(s)
if len(sys.argv) > 1:
    envs.THREADS = int(sys.argv[1])
    fragments._clean(s)
after = sorted({p["num_threads"] for p in threadpool_info()})
print(json.dumps({"seen": seen, "after": after, "child": envs._child_env()["OMP_NUM_THREADS"]}))
'''


def _probe(tmp_path, *args):
    pytest.importorskip("ase")
    pytest.importorskip("threadpoolctl")
    env = {k: v for k, v in os.environ.items() if k not in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                                           "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "PYTHONPATH")}
    env.update(PYTHONPATH=str(REPO), HOME=str(tmp_path), MACE_CONFIG_DIR=str(tmp_path / "cfg"))
    r = subprocess.run([sys.executable, "-c", PROBE, *args], cwd=str(tmp_path), env=env, text=True,
                       capture_output=True, timeout=300)
    assert r.returncode == 0, r.stderr[-3000:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    if not out["after"]:
        pytest.skip("no BLAS/OpenMP pool that threadpoolctl can see in this interpreter")
    return out


def test_clean_after_a_fragment_build_runs_on_the_builder_workers_thread_count(tmp_path):
    from mace.builder import envs
    out = _probe(tmp_path)
    assert out["seen"] == [[envs.THREADS]], out           # every pool Clean sees is capped
    assert out["child"] == str(envs.THREADS)              # the workers' cap is the same number


def test_the_one_thread_setting_changes_clean_and_the_workers_alike(tmp_path):
    out = _probe(tmp_path, "2")
    assert out["seen"] == [[1], [2]], out
    assert out["child"] == "2"
