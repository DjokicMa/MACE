"""F456-V1F-1: a SPOLBP chain's reference structure keeps its formula on the queue callback's job route.

Since R456-B-9 the reference POLARI run (``<x>_disp_spolbp_ref``) is filed under the reference structure's material
(``<x>_ref``). Its input is a .d3 and its output prints no geometry, so the job route's material update
(``EnhancedCrystalQueueManager.update_material_information``) fell back to the first CIF of the folder and wrote
its ``_chemical_formula_sum`` text as the formula: "C3O3H4" for ethylene carbonate and "B1N1" for hBN, against the
Hill-order formula the folder build and the structure's own SP give ("C3H4O3", "BN"), and the material lost its
``cell_formula``.

The route is the one golden item 18's ``job`` cases take (``tests/corpus_golden/item_18.py`` DRIVER_JOB): the rows
``populate_database`` creates are set running and each goes through ``check_completed_or_failed_job(row,
"COMPLETED")``, in a child process, with scheduler stand-ins that fail if called. Independent source: the formula
of each reference structure's own SCF output (``<x>_ref_sp.out``), read as the folder build reads it."""
import json
import lzma
import os
import shutil
import sqlite3
import subprocess
import sys

import pytest

from conftest import REPO_ROOT

pytest.importorskip("ase", reason="the structure reader needs ase")

SUITE = REPO_ROOT / "examples" / "suite"
CASES = {"EC": ("5-molecule-0d/EC/SPOLBP", "C3H4O3"), "hBN": ("3-slab-2d/hBN/SPOLBP", "BN")}

DRIVER = '''import sys; sys.path.insert(0, %(repo)r)
from pathlib import Path
from mace.queue.manager import EnhancedCrystalQueueManager
m = EnhancedCrystalQueueManager(d12_dir=".", db_path=%(db)r, enable_tracking=True, enable_error_recovery=True,
                                max_recovery_attempts=3, organize_outputs=False)
m.workflow_enabled = False
m.auto_submit_followups = False
from mace.database.populate_completed_jobs import scan_for_completed_calculations, populate_database
populate_database(scan_for_completed_calculations(Path.cwd()), m.db)
rows = sorted(m.db.get_calculations_by_status("completed"), key=lambda r: (str(r.get("output_file")), str(r.get("input_file"))))
for row in rows:
    m.db.update_calculation_status(row["calc_id"], "running")
    row = m.db.get_calculation(row["calc_id"])
    m.check_completed_or_failed_job(row, "COMPLETED")
'''


def _stage(tmp_path, rel):
    work = tmp_path / "run"
    shutil.copytree(SUITE / rel, work)
    for xz in list(work.glob("*.xz")):
        xz.with_suffix("").write_bytes(lzma.decompress(xz.read_bytes()))
        xz.unlink()
    stubs = tmp_path / "stubs"
    stubs.mkdir()
    log = tmp_path / "slurm_calls.log"
    for name in ("squeue", "sbatch", "sacct", "scancel", "scontrol", "sacctmgr", "sinfo"):
        (stubs / name).write_text('#!/bin/sh\necho "%s $*" >> "%s"\nexit 1\n' % (name, log))
        (stubs / name).chmod(0o755)
    return work, stubs, log


@pytest.mark.parametrize("name", sorted(CASES))
def test_the_job_route_keeps_the_reference_structures_formula(tmp_path, name):
    rel, formula = CASES[name]
    work, stubs, log = _stage(tmp_path, rel)
    db = tmp_path / "materials.db"
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "MACE_WORKFLOW_ID")}
    env.update(HOME=str(tmp_path / "home"), MACE_FOLDER_SETTINGS="none", MPLBACKEND="Agg",
               PATH=str(stubs) + os.pathsep + env.get("PATH", ""))
    p = subprocess.run([sys.executable, "-c", DRIVER % {"repo": str(REPO_ROOT), "db": str(db)}], cwd=str(work),
                       env=env, capture_output=True, text=True, timeout=900, stdin=subprocess.DEVNULL)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    assert not log.exists(), log.read_text()
    from mace.codes.crystal.formula_extractor import material_info
    assert material_info(output_file=work / f"{name}_ref_sp.out")["formula"] == formula      # the source
    with sqlite3.connect(str(db)) as conn:
        rows = dict(conn.execute("SELECT material_id, formula FROM materials").fetchall())
        meta = json.loads(conn.execute("SELECT metadata_json FROM materials WHERE material_id = ?",
                                       (f"{name}_ref",)).fetchone()[0] or "{}")
        ref_runs = [r[0] for r in conn.execute("SELECT calc_type FROM calculations WHERE material_id = ?",
                                                (f"{name}_ref",))]
    assert "SPOLBP" in ref_runs, ref_runs                     # the reference POLARI run is the reference's (R456-B-9)
    assert rows[f"{name}_ref"] == formula, rows
    assert rows[f"{name}_disp"] == formula, rows
    assert meta.get("cell_formula"), meta
