"""`mace recover` on a failed row of another registered code (REV-W17 finding 4).

A QE row keeps the class its own classifier gave (contracts/QE.md Q12, stored by the job's callback): it is
never renamed to CRYSTAL's ``timeout_error``, never takes a handler or "recoverable" from CRYSTAL's recovery
configuration: it takes QE's own table (QL-J, contracts/QE.md Q13), and a class that table stops (a single point
out of time) is planned, dry-run and ``--yes``'d as nothing to do. Real `mace_cli` subprocesses with tests/fake_slurm.py on PATH; the row is
registered as `mace submit --track` would (``register_run``) from PQ-B's golden ``diamond_sp`` input.
"""
import json
import re
import subprocess
import sys

from fake_slurm import FakeSlurm
from test_queue_callback_codes import _cut_before_job_done, fresh, manager, qe_job
from test_recover_resubmits import MACE_CLI, _env, _ok, _row, _snapshot

from mace import codes


def _failed_qe_row(tmp_path, error_type, message, slurm_state):
    """A QE row the callback recorded as failed (status, class, SLURM state), its output cut before the end and a
    job log that says the walltime ran out."""
    work = tmp_path / "qe"
    inp = qe_job(work)
    db = work / "materials.db"
    m = manager(db, work)
    calc_id = m.register_run(inp, work_dir=work, slurm_job_id="5001", status="submitted")
    fresh(work / "job.pwo", text=_cut_before_job_done())
    (work / "job-5001.o").write_text("[2026-11-04T12:53:46.235] error: *** JOB 5001 ON amr-026 CANCELLED AT "
                                     "2026-11-04T12:53:46 DUE TO TIME LIMIT ***\n")
    m.db.update_calculation_status(calc_id, "failed", slurm_state=slurm_state, error_type=error_type,
                                   error_message=message)
    return work, db, calc_id


def _recover(env, cwd, *args):
    return subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "recover", *args], cwd=str(cwd),
                          env=env, capture_output=True, text=True, timeout=600)


def test_a_qe_timeout_row_has_no_handler_and_is_not_resubmitted(tmp_path):
    # contracts/QE.md Q12 WALLTIME_HARD; the message _walltime_kill_evidence gives for a SLURM TIMEOUT
    work, db, calc_id = _failed_qe_row(tmp_path, "WALLTIME_HARD", "SLURM state TIMEOUT (walltime reached)",
                                       "TIMEOUT")
    fake = FakeSlurm(tmp_path / "fs")
    env = _env(tmp_path, fake)
    before = _snapshot(work)
    # QL-J: QE's table stops a single point that ran out of time with the walltime advice (Q13 :411)
    reason = "no automatic recovery: raise the walltime (mace submit --walltime) and resubmit"

    doc = json.loads(_ok(_recover(env, work, "--dry-run", "--json")))
    (entry,) = doc["entries"]
    assert entry["calc_id"] == calc_id
    assert entry["error_type"] == entry["error_class"] == "WALLTIME_HARD"
    assert entry["handler"] is None and entry["state"] == "manual" and entry["fix"] == reason
    assert entry["code"] == "qe"
    assert "preview" not in entry
    text = doc["text"]
    assert "timeout_error" not in text and "walltime x" not in text and "[resubmit]" not in text
    assert re.search(rf"{calc_id}  \[skip: needs a person\]\n\s+stopped at the time limit \(WALLTIME_HARD\); "
                     rf"{re.escape(reason)}", text), text
    assert "0 to resubmit; 1 without automatic recovery." in text
    assert f"[1] {calc_id} - {reason}\n    nothing is changed or resubmitted for it, with --yes too" in text

    out = _ok(_recover(env, work, "--yes"))
    assert reason in out and "[resubmit]" not in out and "Resubmitted" not in out
    assert not fake.calls("sbatch")
    assert _snapshot(work) == before
    row = _row(db, calc_id)
    assert (row["status"], row["error_type"]) == ("failed", "WALLTIME_HARD")


def test_a_qe_row_keeps_its_own_class_over_the_job_log(tmp_path):
    # an SCF stop the callback stored (MANIFEST F13a classes[0]) with a time-limit job log beside it: the stored
    # class stands, CRYSTAL's walltime override does not apply to another code's row
    work, db, calc_id = _failed_qe_row(tmp_path, "SCF_NOT_CONVERGED", "QE reported SCF_NOT_CONVERGED in job.pwo",
                                       "CANCELLED")
    fake = FakeSlurm(tmp_path / "fs")
    doc = json.loads(_ok(_recover(_env(tmp_path, fake), work, "--dry-run", "--json")))
    (entry,) = doc["entries"]
    # QL-J: the stored class takes QE's own table (Q13 :407), never CRYSTAL's
    assert entry["error_type"] == "SCF_NOT_CONVERGED" and entry["handler"] == "qe_mixing"
    assert entry["message"] == "QE reported SCF_NOT_CONVERGED in job.pwo"
    assert not fake.calls("sbatch")
