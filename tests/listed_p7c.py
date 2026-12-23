"""Adapters for P7-C's gate-A7 listed-change pins (tests/data/listed_changes/P7-A7-row*.json).

    early_cancel  text = the .out of a running job; args = its calc type. A tracking queue manager in a
                  temporary folder (SLURM stubs that only log, a fake scancel) holds one running job,
                  started 30 minutes ago, writing ``text``; one running-job check
                  (check_early_job_failure) runs. Returns {"status", "error_type", "sbatch"}: the job's
                  row afterwards and the number of jobs submitted (a `sbatch --test-only` probe is not).
    analyze       text = a .out. The job monitor's answer (EnhancedCrystalQueueManager
                  .analyze_calculation_error, from the file alone): [error_type, message].
    detector      text = a .out. The `mace monitor` report's answer (CrystalErrorDetector
                  .analyze_output_file): [error_type, status, recoverable, first recovery hint].
    bucket        text = a .out. Its `mace completion` bucket (categorize_output_file, also its folder
                  name) and the hint the GUI's failed list shows for that bucket, None when the failed list
                  does not show it: {"bucket", "gui_hint"}.
"""
import contextlib
import io
import os
import sqlite3
import subprocess
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

JOB = "991234"
NEW_JOB = "991235"
# the job script a recovery edits: a memory fix raises --mem-per-cpu, a timeout fix raises -t
JOB_SCRIPT = ("#!/bin/bash --login\n#SBATCH -J job\n#SBATCH -o job-%J.o\n#SBATCH --ntasks=32\n"
              "#SBATCH -A lab_q\n#SBATCH -N 1\n#SBATCH -t 1-00:00:00\n#SBATCH --mem-per-cpu=5G\n"
              "export JOB=case\nexport DIR=$SLURM_SUBMIT_DIR\nexport scratch=$SCRATCH/crys23\n")
CLEARED = ("MACE_CONTEXT_DIR", "MACE_WORKFLOW_ID", "MACE_ISOLATION_MODE", "SLURM_JOB_ID",
           "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID")


@contextlib.contextmanager
def _environ(**changes):
    saved = {k: os.environ.get(k) for k in changes}
    try:
        for k, v in changes.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def early_cancel(text, calc_type="SP"):
    from mace.queue import manager as M
    with tempfile.TemporaryDirectory(prefix="p7c-row5-") as d:
        d = Path(d)
        bindir, log, work = d / "fakebin", d / "slurm.log", d / "work"
        bindir.mkdir()
        work.mkdir()
        stubs = {
            "sbatch": f'echo "sbatch $*" >> {log}; echo "Submitted batch job {NEW_JOB}"',
            "scancel": f'echo "scancel $*" >> {log}',
            "squeue": f"case \"$*\" in *%Z*) echo '{JOB}|RUNNING|||||||||||{work}||(null)|case'; exit;; esac; "
                     f"echo 'JOBID,STATE,START'; echo '{JOB},RUNNING,2026-01-01T00:00:00'",
            "sacct": "echo RUNNING",
            # SLURM's third tool, by which MACE knows SLURM is here (scheduler/slurm.py TOOLS): it answers as a
            # controller that cannot be reached (without it `auto` takes MACE's local queue where it can be made)
            "scontrol": "echo 'scontrol: error: Unable to contact slurm controller' >&2; exit 1",
        }
        for name, body in stubs.items():
            (bindir / name).write_text("#!/bin/bash\n" + body + "\n")
            (bindir / name).chmod(0o755)
        deck = work / "case.d12"
        deck.write_text("case\nCRYSTAL\n")
        (work / "case.sh").write_text(JOB_SCRIPT)
        out = work / "case.out"
        out.write_text(text)

        def fake_scancel(job_id, db=None, search_dirs=()):
            with open(log, "a") as fh:
                fh.write(f"scancel {job_id}\n")
            return subprocess.CompletedProcess(["scancel", str(job_id)], 0, "", "")

        env = {k: None for k in CLEARED}
        env.update(PATH=f"{bindir}{os.pathsep}{os.environ.get('PATH', '')}",
                   MACE_QUEUE_STATE_DIR=str(d / "queue_state"))
        cwd, real_scancel = os.getcwd(), M.safe_scancel
        try:
            with _environ(**env), contextlib.redirect_stdout(io.StringIO()):
                os.chdir(work)
                M.safe_scancel = fake_scancel
                mgr = M.EnhancedCrystalQueueManager(d12_dir=str(work), db_path=str(work / "materials.db"),
                                                    enable_tracking=True, organize_outputs=False)
                mgr.db.create_material("case", "Si")
                calc_id = mgr.db.create_calculation("case", calc_type, input_file=str(deck),
                                                    work_dir=str(work))
                mgr.db.update_calculation_status(calc_id, "running", slurm_job_id=JOB, output_file=str(out))
                started = (datetime.now() - timedelta(minutes=30)).isoformat()
                with sqlite3.connect(mgr.db_path) as con:
                    con.execute("UPDATE calculations SET started_at=? WHERE calc_id=?", (started, calc_id))
                mgr.check_early_job_failure()
        finally:
            M.safe_scancel = real_scancel
            os.chdir(cwd)
        with sqlite3.connect(work / "materials.db") as con:
            status, error_type = con.execute("SELECT status, error_type FROM calculations WHERE calc_id=?",
                                             (calc_id,)).fetchone()
        lines = log.read_text().splitlines() if log.exists() else []
        sbatch = sum(1 for ln in lines if ln.startswith("sbatch ") and "--test-only" not in ln)
        return {"status": status, "error_type": error_type, "sbatch": sbatch}


def _as_out(text, d):
    out = Path(d) / "case.out"
    out.write_text(text)
    return out


def analyze(text):
    from mace.queue.manager import EnhancedCrystalQueueManager as M
    with tempfile.TemporaryDirectory(prefix="p7c-analyze-") as d, contextlib.redirect_stdout(io.StringIO()):
        return list(M.__new__(M).analyze_calculation_error({"output_file": str(_as_out(text, d))}))


def detector(text):
    from mace.codes.crystal.recovery.detector import CrystalErrorDetector
    with tempfile.TemporaryDirectory(prefix="p7c-detector-") as d, contextlib.redirect_stdout(io.StringIO()):
        det = CrystalErrorDetector(base_dir=d, db_path=str(Path(d) / "x.db"), enable_tracking=False)
        found = det.analyze_output_file(_as_out(text, d))
    hints = found["recovery_hints"]
    return [found["error_type"], found["status"], found["recoverable"], hints[0] if hints else None]


def bucket(text):
    from mace.codes.crystal.classify import categorize_output_file
    from mace.gui.batch import ERROR_BUCKETS, FAILED_ROUTE
    with tempfile.TemporaryDirectory(prefix="p7c-bucket-") as d, contextlib.redirect_stdout(io.StringIO()):
        b = categorize_output_file(_as_out(text, d))[0]
    return {"bucket": b, "gui_hint": FAILED_ROUTE.get(b, "Failed: see its .out") if b in ERROR_BUCKETS else None}
