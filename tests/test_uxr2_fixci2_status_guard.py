"""A queue sweep never writes a status over one another process recorded after the sweep read the row (FIXCI2).

A job array task whose callback waits out the queue lock records its own row 'completed' without the lock
(classify_own_row). A sweep that holds the lock read its rows before that and then wrote squeue's RUNNING over
the 'completed' (seen in tests/test_array_task_state.py::test_many_task_callbacks_at_once under load: the row
ended 'running' with completed_at and output_file set). The sweep's writes now apply only from the status it
read."""
import os

from array_helpers import SP_DONE, make_task_rows, rows
from fake_slurm import FakeSlurm


def test_update_only_from_the_status_read(tmp_path):
    db, ids = make_task_rows(tmp_path / "materials.db", [tmp_path / "decks"])
    db.update_calculation_status(ids[0], "completed")
    assert db.update_calculation_status(ids[0], "running", only_from=("submitted",)) is False
    assert rows(tmp_path / "materials.db")[ids[0]]["status"] == "completed"
    assert db.update_calculation_status(ids[0], "failed", only_from=("completed",)) is True
    assert db.update_calculation_status(ids[0], "submitted") is None
    assert rows(tmp_path / "materials.db")[ids[0]]["status"] == "submitted"


def test_sweep_keeps_a_completed_recorded_after_it_read_the_rows(tmp_path, monkeypatch):
    d = tmp_path / "decks"
    fake = FakeSlurm(tmp_path / "slurm", {"records": [
        {"id": "4242_0", "array": "4242", "task": 0, "state": "RUNNING"}]})
    db_path = tmp_path / "materials.db"
    db, ids = make_task_rows(db_path, [d])
    (d / "mat0.out").write_text(SP_DONE)
    monkeypatch.setenv("USER", "tester")
    for key in ("PATH", "FAKE_SLURM_STATE", "FAKE_SLURM_LOG", "FAKE_SLURM_HOOK_LOG"):
        monkeypatch.setenv(key, fake.env[key])
    for key in list(os.environ):
        if key.startswith(("SLURM_", "MACE_ARRAY_")):
            monkeypatch.delenv(key)
    from mace.queue.manager import EnhancedCrystalQueueManager
    m = EnhancedCrystalQueueManager(d12_dir=str(d), db_path=str(db_path), enable_tracking=True,
                                    enable_error_recovery=True, max_recovery_attempts=3,
                                    organize_outputs=False)
    read = m.db.get_calculations_by_status

    def read_then_task_completes(status):
        got = read(status)
        if status == "submitted":    # the task's own callback, without the lock, right after this read
            db.update_calculation_status(ids[0], "completed", output_file=str(d / "mat0.out"))
        return got

    monkeypatch.setattr(m.db, "get_calculations_by_status", read_then_task_completes)
    m.check_queue_status()
    assert fake.calls("squeue"), "the sweep never asked squeue"
    row = rows(db_path)[ids[0]]
    assert (row["status"], row["started_at"]) == ("completed", None), row
