"""One materials row for one structure, whatever route registers it (U-297): Quantum ESPRESSO and LAMMPS.

A Quantum ESPRESSO or LAMMPS run's material is registered by the queue's `register_run` (what `mace run --track`
and `mace submit --track` call), by a folder build of its finished output (`mace analyze --extract-properties .
--register`) and by a folder build of its failed output (a recorded failure). Every route stores the formula
reduced in Hill order (the cell's counts kept apart as `cell_formula`) and the dimensionality the run declared
(its run record's periodicity), never CRYSTAL for a slab. Real inputs and outputs: tests/data/qe F03 (diamond,
pw.x 7.4.1), F08a (hBN slab), F13a (an SCF that did not converge), the example suite's LAMMPS diamond and hBN;
the folder builds through `mace_cli`; `mace run --track` with the stub pw.x of tests/test_local_run_qe.py."""
import json
import lzma
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import REPO_ROOT
from test_local_run_qe import box  # noqa: F401 (box: fixture)
from test_local_run_qe import pytestmark as stubs_only

MACE_CLI = REPO_ROOT / "mace_cli"
QE = REPO_ROOT / "tests" / "data" / "qe"
F03 = QE / "F03_diamond_pbe_scf" / "F03_diamond_pbe_scf.pwi"
F08A = QE / "F08a_hbn_relax_2d" / "F08a_hbn_relax_2d.pwi"
F13A = QE / "F13a_scf_maxstep" / "F13a_scf_maxstep.pwo"
LMP = REPO_ROOT / "examples" / "suite" / "lammps"
UPF = '<UPF version="2.0.1">\n<PP_HEADER element="{e}" pseudo_type="NC" z_valence="4.0"/>\n</UPF>\n'

#: structure -> (formula, cell formula, dimensionality) every route stores
QE_EXPECT = {"diamond": ("C", "C2", "CRYSTAL"), "hBN": ("BN", "BN", "SLAB")}
LMP_EXPECT = {"diamond": ("C", "C8", "CRYSTAL"), "hBN": ("BN", "BN", "SLAB")}


def _env(tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update(HOME=str(tmp_path / "home"), MACE_NO_BANNER="1", MACE_SITE_CONFIG="none", OMP_NUM_THREADS="1",
               PYTHONNOUSERSITE="1", MPLBACKEND="Agg")
    (tmp_path / "home").mkdir(exist_ok=True)
    return env


def _material(db):
    with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as conn:
        rows = conn.execute("SELECT formula, dimensionality, metadata_json FROM materials").fetchall()
    assert len(rows) == 1, rows
    formula, dim, meta = rows[0]
    return formula, json.loads(meta or "{}").get("cell_formula"), dim


def _build(folder, tmp_path):
    r = subprocess.run([sys.executable, str(MACE_CLI), "analyze", "--extract-properties", ".", "--db-path",
                        "materials.db", "--register"], cwd=str(folder), env=_env(tmp_path), capture_output=True,
                       text=True, timeout=600, stdin=subprocess.DEVNULL)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    return _material(folder / "materials.db")


def _register(inp, monkeypatch):
    from mace.queue.manager import EnhancedCrystalQueueManager
    monkeypatch.chdir(inp.parent)
    m = EnhancedCrystalQueueManager(d12_dir=str(inp.parent), db_path=str(inp.parent / "materials.db"),
                                    enable_tracking=True, organize_outputs=False, enable_error_recovery=False)
    m.register_run(str(inp), status="running")
    return _material(inp.parent / "materials.db")


def _qe_folder(where, pwi, out=None):
    (where / "pseudo").mkdir(parents=True)
    for line in pwi.read_text().split("ATOMIC_SPECIES", 1)[1].splitlines()[1:]:
        fields = line.split()
        if len(fields) != 3 or not fields[2].lower().endswith(".upf"):
            break
        (where / "pseudo" / fields[2]).write_text(UPF.format(e=fields[0]))
    shutil.copyfile(pwi, where / "job.pwi")
    if out is not None:
        shutil.copyfile(out, where / "job.pwo")
        os.utime(where / "job.pwo", (1e9, 1e9))          # an output an hour old: not a run still going
    return where / "job.pwi"


@pytest.mark.parametrize("name,pwi", [("diamond", F03), ("hBN", F08A)])
def test_qe_routes_store_one_row(tmp_path, monkeypatch, name, pwi):
    expect = QE_EXPECT[name]
    assert _register(_qe_folder(tmp_path / "register", pwi), monkeypatch) == expect
    assert _build(_qe_folder(tmp_path / "build", pwi, pwi.with_suffix(".pwo")).parent, tmp_path) == expect
    assert _build(_qe_folder(tmp_path / "recorded", pwi, F13A).parent, tmp_path) == expect


def _lmp_folder(where, src, with_log):
    where.mkdir(parents=True)
    for p in src.iterdir():
        if p.suffix == ".xz":
            (where / p.name[:-3]).write_bytes(lzma.decompress(p.read_bytes()))
        elif with_log or p.suffix != ".log":
            shutil.copyfile(p, where / p.name)
    return next(where.glob("*.lmp"))


@pytest.mark.parametrize("name,src", [("diamond", LMP / "2-dense-3d/diamond/SP"), ("hBN", LMP / "3-slab-2d/hBN/SP")])
def test_lammps_routes_store_one_row(tmp_path, monkeypatch, name, src):
    expect = LMP_EXPECT[name]
    assert _register(_lmp_folder(tmp_path / "register", src, False), monkeypatch) == expect
    assert _build(_lmp_folder(tmp_path / "build", src, True).parent, tmp_path) == expect


@stubs_only
def test_a_failed_tracked_qe_slab_is_a_slab(box):
    _qe_folder(box.work, F08A)
    r = box.run("job.pwi", "--timeout", "10m", "-n", "2", "--track", STUB_PWO=str(F13A))
    assert r.returncode == 1, r.text
    assert _material(box.work / "materials.db") == QE_EXPECT["hBN"]
