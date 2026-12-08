"""No recovery, drain or plan acts on a run the folder build recorded (DBV-SPEC §12.1 WO-4 (2), §4.6 blocker B2;
FIX-P456c).

A row the folder build makes for a run that did not complete carries ``settings_json.run_mode = "recorded"``
(beside ``mace run --track``'s ``"local"``). It was never a job MACE submitted, so: ``mace recover`` without
``--calc-id`` lists none of them (a ``"local"`` row it still takes; the sweeps below skip both) (``--calc-id ID --dry-run``, the user's own act, still previews that one); the
recovery engine's sweep returns none; the queue's drain (``budget.migrate_db``) makes no held job of a recorded QE
run that has a job script beside its input and no ``.out``; a workflow's step lookup (``_fitting_rows``) never
takes such a row for a plan step. The rows come from a real build (``tests/data`` failed runs, the real CLI)."""
import json
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

from fake_slurm import FakeSlurm
from helpers import REPO_ROOT, mace_env
from test_db_build_failed_runs import BOX, _build, _lammps_failed, _qe_failed, _rows

MACE_CLI = REPO_ROOT / "mace_cli"
JOB_SH = "#!/bin/bash\n#SBATCH --job-name=job\n#SBATCH --time=1:00:00\nmpirun pw.x -i job.pwi > job.pwo\n"


def _recorded_folder(tmp_path):
    folder = tmp_path / "runs"
    _qe_failed(folder)
    (folder / "job.sh").write_text(JOB_SH)          # a job script beside the input, as `mace submit` leaves one
    _lammps_failed(folder)
    shutil.copyfile(BOX, folder / "box.out")
    _build(tmp_path, folder)
    rows = _rows(folder)
    assert len(rows) == 3 and {r["status"] for r in rows} == {"failed"}
    assert all(json.loads(r["settings_json"])["run_mode"] == "recorded" and r["error_message"] for r in rows)
    return folder, rows


def _recover(tmp_path, folder, *args):
    fake = FakeSlurm(tmp_path / "fs")
    env = mace_env(tmp_path, USER="tester", MACE_SITE_CONFIG="none", **{k: v for k, v in fake.env.items()
                                                                       if k == "PATH" or k.startswith("FAKE")})
    for k in ("PYTHONPATH", "MACE_HOME", "MACE_RECOVER_MAX_AGE_DAYS"):
        env.pop(k, None)
    r = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "recover", "--db", str(folder / "materials.db"),
                        *args], cwd=str(folder), env=env, capture_output=True, text=True, timeout=600,
                       stdin=subprocess.DEVNULL)
    return r, fake


def test_mace_recover_lists_none_of_them_and_submits_nothing(tmp_path):
    folder, rows = _recorded_folder(tmp_path)
    r, fake = _recover(tmp_path, folder, "--dry-run")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "No failed calculations to recover." in r.stdout
    assert not any(row["calc_id"] in r.stdout for row in rows)
    r, fake = _recover(tmp_path, folder, "--yes")
    assert r.returncode == 0, r.stdout + r.stderr
    assert [c for c in fake.calls("sbatch") if "--test-only" not in c["argv"]] == []
    # --calc-id is the user's own act: its preview shows that one
    qe = next(row for row in rows if row["code"] == "qe")
    r, _ = _recover(tmp_path, folder, "--calc-id", qe["calc_id"], "--dry-run")
    assert qe["calc_id"] in r.stdout, r.stdout + r.stderr


def test_the_engine_sweep_and_the_drain_skip_them(tmp_path, monkeypatch):
    folder, rows = _recorded_folder(tmp_path)
    db = folder / "materials.db"
    # a `mace run --track` row: run_mode "local", a failed run with a recoverable class
    from mace.database.materials import MaterialDatabase
    mdb = MaterialDatabase(str(db))
    cid = mdb.create_calculation(material_id="box", calc_type="SP", input_file=str(folder / "box.d12"),
                                 work_dir=str(folder), settings={"run_mode": "local", "host": "node"})
    mdb.update_calculation_status(cid, "failed", error_type="memory_error", error_message="Detected: OOM")
    from mace.recovery.recovery import ErrorRecoveryEngine, PACKAGED_RECOVERY_CONFIG
    eng = ErrorRecoveryEngine(str(db), str(PACKAGED_RECOVERY_CONFIG))
    assert eng.get_recoverable_calculations() == []
    monkeypatch.setenv("MACE_QUEUE_STATE_DIR", str(tmp_path / "queue_state"))
    from mace.queue import budget
    assert budget.migrate_db(db, None) == 0
    with sqlite3.connect(db) as c:
        assert c.execute("SELECT COUNT(*) FROM calculations WHERE status = 'held'").fetchone()[0] == 0
        assert {r[0] for r in c.execute("SELECT status FROM calculations")} == {"failed"}


def test_the_sweeps_skip_a_mace_run_row_the_drain_would_hold(tmp_path, monkeypatch):
    """A `mace run --track` row (run_mode "local") of the form the queue's drain turns into a held job (failed,
    no job id, no message, a batch job script beside its deck, no output): the recovery engine's sweep and the
    drain skip it (DBV-SPEC §4.6 B2), while the hand-run `mace recover` takes such a row
    (tests/test_fix_p2a_queue.py). Without the marker the same row is the drain's: the guard keeps it out."""
    folder = tmp_path / "runs"
    folder.mkdir()
    deck = folder / "loc.d12"
    deck.write_text("loc\nCRYSTAL\n0 0 0\n227\n3.57\n1\n6 0.125 0.125 0.125\nEND\n")
    (folder / "loc.sh").write_text(JOB_SH)
    db = folder / "materials.db"
    from mace.database.materials import MaterialDatabase
    mdb = MaterialDatabase(str(db))
    mdb.create_material(material_id="loc", formula="C", space_group=227, dimensionality="CRYSTAL",
                        source_type="d12", source_file=str(deck))
    cid = mdb.create_calculation(material_id="loc", calc_type="SP", input_file=str(deck), work_dir=str(folder),
                                 settings={"run_mode": "local", "host": "node"})
    mdb.update_calculation_status(cid, "failed")
    from mace.recovery.recovery import ErrorRecoveryEngine, PACKAGED_RECOVERY_CONFIG
    assert ErrorRecoveryEngine(str(db), str(PACKAGED_RECOVERY_CONFIG)).get_recoverable_calculations() == []
    monkeypatch.setenv("MACE_QUEUE_STATE_DIR", str(tmp_path / "queue_state"))
    from mace.queue import budget
    assert budget.migrate_db(db, None) == 0
    with sqlite3.connect(db) as c:
        assert c.execute("SELECT status FROM calculations WHERE calc_id = ?", (cid,)).fetchone()[0] == "failed"
        c.execute("UPDATE calculations SET settings_json = ? WHERE calc_id = ?", (json.dumps({"host": "node"}), cid))
    assert budget.migrate_db(db, None) == 1


def test_a_plan_step_is_never_a_recorded_row(tmp_path):
    folder, rows = _recorded_folder(tmp_path)
    from mace.workflow.engine import WorkflowEngine
    eng = WorkflowEngine(str(folder / "materials.db"), str(folder), auto_submit=False)
    box = next(r for r in rows if r["material_id"] == "box")
    assert eng._fitting_rows("box") == []
    assert eng._calculation_already_exists("box", box["calc_type"]) is False


# --- a job `mace submit` recorded without --track (settings_json.run_mode "submitted", UXR2-TRK1) ------------------
# Its job script is 1.1.6's: the completion step runs in the deck's folder and settles the row there, but it never
# recovers it, and nothing else does (no sweep, no FINALRUN check). Each case below uses a failure class MACE recovers
# (convergence_error and SCF_NOT_CONVERGED are recoverable classes, finalrun_loop is one): an unclassified output
# would make attempt_error_recovery return without an sbatch, so only a recoverable class makes these cases bite.

SUBMITTED = {"run_mode": "submitted"}


def _job_callback(env, folder, job_id):
    """The completion line of the job script `mace submit` writes (submitcrystal23.sh: no --db-path, run in the
    deck's folder), as job ``job_id`` runs it."""
    env = dict(env, PYTHONPATH=str(REPO_ROOT), MACE_HOME=str(REPO_ROOT), SLURM_JOB_ID=str(job_id))
    return subprocess.run([sys.executable, str(REPO_ROOT / "mace" / "queue" / "manager.py"), "--max-jobs", "950",
                           "--reserve", "50", "--max-submit", "10", "--callback-mode", "completion",
                           "--max-recovery-attempts", "3"], cwd=str(folder), env=env, capture_output=True,
                          text=True, timeout=600, stdin=subprocess.DEVNULL)


def _sbatches(fake):
    return [c for c in fake.calls("sbatch") if "--test-only" not in c["argv"]]


def test_a_recorded_crystal_job_that_failed_is_recorded_failed_and_never_resubmitted(tmp_path):
    """The deck's SCF stopped (FERMI ENERGY NOT IN INTERVAL, convergence_error) and its job left the queue: its own
    completion step records the row failed with its class and says the row is recorded only; no sbatch."""
    from array_helpers import rows as calc_rows
    from test_recover_resubmits import _env, _seed
    fake = FakeSlurm(tmp_path / "fs")
    env = _env(tmp_path, fake)
    work = tmp_path / "w"
    cid = _seed(work, "scf", job_id="7001", status="submitted", settings=SUBMITTED)
    cb = _job_callback(env, work, "7001")
    text = cb.stdout + cb.stderr
    assert cb.returncode == 0, text[-4000:]
    found = calc_rows(work / "materials.db")
    assert len(found) == 1, text[-4000:]
    assert found[cid]["status"] == "failed" and found[cid]["error_type"] == "convergence_error", text[-4000:]
    assert f"recorded only: `mace recover --calc-id {cid}` retries it" in text, text[-4000:]
    assert _sbatches(fake) == []


def test_a_recorded_quantum_espresso_job_that_failed_is_recorded_failed_and_never_resubmitted(tmp_path):
    """The same for a Quantum ESPRESSO input (SCF_NOT_CONVERGED, which QE's table recovers with a lower
    mixing_beta): another code's row is settled by _finish_code_row, never by handle_failed_calculation."""
    from datetime import datetime, timedelta
    from array_helpers import rows as calc_rows
    from test_codes_qe_recovery import render_job_sh
    from test_queue_callback_codes import F13A, GOLDEN, _env, fresh, manager, qe_job
    work = tmp_path / "qe"
    inp = qe_job(work)
    db = work / "materials.db"
    calc_id = manager(db, work).register_run(inp, work_dir=work, slurm_job_id="5001", status="submitted",
                                             settings=SUBMITTED)
    (work / "job.sh").write_text(render_job_sh(tmp_path / "r", sorted(GOLDEN.iterdir()), "job.pwi")[0])
    fresh(work / "job.pwo", F13A)
    fake = FakeSlurm(tmp_path / "fs")
    end = (datetime.now() - timedelta(minutes=5)).replace(microsecond=0).isoformat()
    fake.update(sacct={"5001": [["5001", "COMPLETED", end]]})
    cb = _job_callback(_env(tmp_path, fake), work, "5001")
    text = cb.stdout + cb.stderr
    assert cb.returncode == 0 and "Traceback" not in text, text[-4000:]
    found = calc_rows(db)
    assert len(found) == 1, text[-4000:]
    assert found[calc_id]["status"] == "failed" and found[calc_id]["error_type"] == "SCF_NOT_CONVERGED", text[-4000:]
    assert f"recorded only: `mace recover --calc-id {calc_id}` retries it" in text, text[-4000:]
    assert _sbatches(fake) == []
    assert "mixing_beta = 0.3" not in (work / "job.pwi").read_text()


def test_a_recorded_optimization_in_a_finalrun_loop_is_neither_canceled_nor_resubmitted(tmp_path):
    """Another job's completion step finds a recorded OPT that loops on FINALRUN (finalrun_loop): it leaves the job
    running, cancels nothing and submits nothing."""
    from test_finalrun_loop import loop_output
    from test_finalrun_loop_while_running import _box, _manager, _row
    work, calc_id, env, log = _box(tmp_path, loop_output(end="running"))
    with sqlite3.connect(work / "materials.db") as c:
        c.execute("UPDATE calculations SET settings_json = ? WHERE calc_id = ?", (json.dumps(SUBMITTED), calc_id))
    env["SLURM_JOB_ID"] = "999777"            # another job's callback
    r = _manager(work, env, "--callback-mode", "completion")
    assert r.returncode == 0, r.stdout + r.stderr
    slurm = log.read_text() if log.exists() else ""
    assert "scancel" not in slurm and "sbatch" not in slurm, slurm + r.stdout[-3000:]
    assert _row(work, calc_id)["status"] == "running"


def test_a_hand_recovered_recorded_row_stays_recorded_only(tmp_path):
    """`mace recover --calc-id` of a recorded failed row is the user's own act: it submits once. The row it makes
    carries the mode (run_mode "submitted", C3-819), so when that job fails too its completion step records it
    and says it is recorded only: one sbatch in all, the user's."""
    from array_helpers import rows as calc_rows
    from conftest import find_data
    from test_recover_resubmits import CASES, _env, _ok, _recover, _seed
    fake = FakeSlurm(tmp_path / "fs")
    env = _env(tmp_path, fake)
    work = tmp_path / "w"
    cid = _seed(work, "scf", job_id="7001", settings=SUBMITTED)
    _ok(_recover(env, work, "--calc-id", cid, "--yes"))
    assert len(_sbatches(fake)) == 1
    (new,) = [r for r in calc_rows(work / "materials.db").values() if r["calc_id"] != cid]
    assert new["status"] == "submitted" and new["slurm_job_id"] == "5000"
    # the recovered job stops in its SCF again and leaves the queue
    shutil.copy(find_data(CASES["scf"][0]), Path(new["input_file"]).with_suffix(".out"))
    fake.remove_record("5000")
    cb = _job_callback(env, work, "5000")
    text = cb.stdout + cb.stderr
    assert cb.returncode == 0, text[-4000:]
    again = calc_rows(work / "materials.db")
    assert again[new["calc_id"]]["status"] == "failed", text[-4000:]
    assert len(_sbatches(fake)) == 1 and len(again) == 2, text[-4000:]
    assert f"recorded only: `mace recover --calc-id {new['calc_id']}` retries it" in text, text[-4000:]
    assert json.loads(again[new["calc_id"]]["settings_json"])["run_mode"] == "submitted"


def test_a_hand_recovered_recorded_row_has_its_mode_from_its_first_write(tmp_path):
    """The row `mace recover --calc-id` makes for a recorded job's fixed deck (resubmit_fixed_calculation, through
    submit_calculation) holds run_mode "submitted" in the INSERT that makes it, before its job is submitted: no
    moment exists at which that job's completion step could read the row without its mode. A trigger in the
    database keeps each calculations row as it was inserted."""
    from array_helpers import rows as calc_rows
    from test_recover_resubmits import _env, _ok, _recover, _seed
    fake = FakeSlurm(tmp_path / "fs")
    env = _env(tmp_path, fake)
    work = tmp_path / "w"
    cid = _seed(work, "scf", job_id="7001", settings=SUBMITTED)
    with sqlite3.connect(work / "materials.db") as c:
        c.execute("CREATE TABLE inserted_rows (calc_id TEXT, settings_json TEXT)")
        c.execute("CREATE TRIGGER keep_inserted_rows AFTER INSERT ON calculations BEGIN "
                  "INSERT INTO inserted_rows VALUES (NEW.calc_id, NEW.settings_json); END")
    _ok(_recover(env, work, "--calc-id", cid, "--yes"))
    assert len(_sbatches(fake)) == 1
    (new,) = [r for r in calc_rows(work / "materials.db").values() if r["calc_id"] != cid]
    with sqlite3.connect(work / "materials.db") as c:
        first = c.execute("SELECT calc_id, settings_json FROM inserted_rows").fetchall()
    assert [calc_id for calc_id, _ in first] == [new["calc_id"]]
    assert json.loads(first[0][1] or "{}").get("run_mode") == "submitted", first
    assert json.loads(new["settings_json"])["run_mode"] == "submitted"


def test_a_prepared_recovery_of_a_recorded_row_carries_the_mode(tmp_path):
    """`mace recover --prepare-only` writes the fixed deck and a pending row (ErrorRecoveryEngine's
    create_recovery_calculation): for a recorded row that row is recorded only too, and nothing is submitted."""
    from array_helpers import rows as calc_rows
    from test_recover_resubmits import _env, _ok, _recover, _seed
    fake = FakeSlurm(tmp_path / "fs")
    env = _env(tmp_path, fake)
    work = tmp_path / "w"
    cid = _seed(work, "scf", job_id="7001", settings=SUBMITTED)
    with sqlite3.connect(work / "materials.db") as c:
        c.execute("UPDATE calculations SET error_type = 'convergence_error' WHERE calc_id = ?", (cid,))
    _ok(_recover(env, work, "--prepare-only", "--calc-id", cid))
    (new,) = [r for r in calc_rows(work / "materials.db").values() if r["calc_id"] != cid]
    assert json.loads(new["settings_json"]).get("run_mode") == "submitted"
    assert _sbatches(fake) == []


def test_a_prepared_recovery_of_a_recorded_quantum_espresso_row_carries_the_mode(tmp_path):
    """Another code's recovery row (code_recovery's registration) of a recorded row is recorded only too."""
    from array_helpers import rows as calc_rows
    from test_codes_qe_recovery import render_job_sh
    from test_queue_callback_codes import F13A, GOLDEN, fresh, manager, qe_job
    from test_recover_resubmits import _env, _ok, _recover
    work = tmp_path / "qe"
    inp = qe_job(work)
    db = work / "materials.db"
    calc_id = manager(db, work).register_run(inp, work_dir=work, slurm_job_id="5001", status="submitted",
                                             settings=SUBMITTED)
    (work / "job.sh").write_text(render_job_sh(tmp_path / "r", sorted(GOLDEN.iterdir()), "job.pwi")[0])
    fresh(work / "job.pwo", F13A)
    with sqlite3.connect(db) as c:
        c.execute("UPDATE calculations SET status = 'failed', output_file = ?, error_type = 'SCF_NOT_CONVERGED' "
                  "WHERE calc_id = ?", (str(work / "job.pwo"), calc_id))
    fake = FakeSlurm(tmp_path / "fs")
    _ok(_recover(_env(tmp_path, fake), work, "--prepare-only", "--calc-id", calc_id))
    (new,) = [r for r in calc_rows(db).values() if r["calc_id"] != calc_id]
    assert json.loads(new["settings_json"]).get("run_mode") == "submitted"
    assert _sbatches(fake) == []


def test_the_engine_sweep_skips_a_recorded_failed_row(tmp_path):
    """The recovery engine's sweep (resubmit.NOT_SUBMITTED) takes no recorded row, whatever its class."""
    folder = tmp_path / "w"
    folder.mkdir()
    db = folder / "materials.db"
    from mace.database.materials import MaterialDatabase
    mdb = MaterialDatabase(str(db))
    mdb.create_material(material_id="dia", formula="C", space_group=227, dimensionality="CRYSTAL",
                        source_type="d12", source_file=str(folder / "dia.d12"))
    cid = mdb.create_calculation(material_id="dia", calc_type="SP", input_file=str(folder / "dia.d12"),
                                 work_dir=str(folder), settings=SUBMITTED)
    mdb.update_calculation_status(cid, "failed", slurm_job_id="7001", error_type="memory_error",
                                  error_message="Detected: OOM")
    from mace.recovery.recovery import ErrorRecoveryEngine, PACKAGED_RECOVERY_CONFIG
    assert ErrorRecoveryEngine(str(db), str(PACKAGED_RECOVERY_CONFIG)).get_recoverable_calculations() == []
