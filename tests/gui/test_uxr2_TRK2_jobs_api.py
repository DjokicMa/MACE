"""The Jobs refresh settles a recorded run (round 227 item 1): after a poll that succeeded, a row `mace submit`
recorded in the served folder's own materials.db whose job left the queue gets its end state
(``run_record.settle_left_queue``), from that poll's queue answer (no second squeue), on a thread of its own,
under the database's one-writer lock (busy: skipped). Nothing else is settled: a failed poll, another folder's
database, a database the Database view opened. A recorded failed job is offered Recover… in the Finished list, and
the recovered job stays recorded only. Through the real `mace gui` with the fake SLURM (tests/fake_slurm.py), and
the hook itself in this process."""
import json
import sqlite3
import subprocess
import sys
import threading
from pathlib import Path

import pytest

import submit_util as SU

from mace.gui import dbwriters, jobs

OLD = "2026-01-02T03:04:05"          # older than budget.PHANTOM_AGE_S


def _seed(db, work, job_id, status="submitted", name="m"):
    """A row as the default route of `mace submit` records it (run_mode "submitted"), made long ago."""
    work.mkdir(parents=True, exist_ok=True)
    (work / f"{name}.d12").write_text(SU.SP_D12)
    code = f"""
import sys
sys.path.insert(0, {str(SU.REPO)!r})
from mace.database.materials import MaterialDatabase
db = MaterialDatabase({str(db)!r})
if not db.get_material({name!r}):
    db.create_material({name!r}, "C")
cid = db.create_calculation(material_id={name!r}, calc_type="SP", input_file={str(work / (name + '.d12'))!r},
                            work_dir={str(work)!r}, settings={{"run_mode": "submitted"}})
db.update_calculation_status(cid, {status!r}, slurm_job_id={job_id!r})
print(cid)
"""
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    cid = r.stdout.split()[-1]
    with sqlite3.connect(db) as con:
        con.execute("UPDATE calculations SET created_at = ?, submitted_at = ? WHERE calc_id = ?", (OLD, OLD, cid))
    return cid


def _status(db, cid):
    with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as con:
        return con.execute("SELECT status FROM calculations WHERE calc_id = ?", (cid,)).fetchone()[0]


def _until(fn, timeout=90):
    """``fn()`` until it answers truthy or the deadline passes (a poll, no fixed wait), and its last answer."""
    tick = threading.Event()
    for _ in range(int(timeout * 5)):
        if fn():
            return True
        tick.wait(0.2)
    return fn()


@pytest.fixture
def srv(tmp_path):
    s = SU.Served(tmp_path, {"sacct": {}})
    yield s
    s.stop()


def test_one_poll_settles_a_recorded_job_the_queue_dropped(srv):
    cid = _seed(srv.root / "materials.db", srv.root / "w", "12345")
    srv.fake.add_record(id="777", state="RUNNING", name="other", workdir=str(srv.root / "x"))   # another job, queued
    queued = _seed(srv.root / "materials.db", srv.root / "q", "777", name="q")
    srv.clear_calls()
    st, _, snap = srv.req("api/jobs?refresh=1")
    assert st == 200 and snap["slurm"], snap
    # base: the row stays submitted (only `mace status` settled it)
    assert _until(lambda: _status(srv.root / "materials.db", cid) == "failed"), _status(srv.root / "materials.db", cid)
    assert _status(srv.root / "materials.db", queued) == "submitted"          # its job is still in the queue
    # the poll's own squeue only: the settle read reused its answer
    assert len(srv.calls("squeue")) == 1, srv.calls("squeue")


def test_a_failed_poll_settles_nothing(srv):
    cid = _seed(srv.root / "materials.db", srv.root / "w", "12345")
    srv.fake.update(fail={"squeue": "slurm_load_jobs error: Socket timed out on send/recv operation"})
    srv.clear_calls()
    st, _, snap = srv.req("api/jobs?refresh=1")
    assert st == 200 and snap["error"], snap
    # no settle read starts (it would ask sacct for 12345 first): watched for as long as a settle takes here
    assert not _until(lambda: srv.calls("sacct") or _status(srv.root / "materials.db", cid) != "submitted", 3)


def test_another_folders_database_and_the_database_view_keep_every_row(srv):
    here = _seed(srv.root / "materials.db", srv.root / "w", "12345")
    (srv.root / "other").mkdir()
    there = _seed(srv.root / "other" / "materials.db", srv.root / "other" / "w", "12346")
    st, _, page = srv.req("api/db/x/calcs?path=other/materials.db")         # the Database view reads it
    assert st == 200 and [r["status"] for r in page["rows"]] == ["submitted"], page
    st, _, snap = srv.req("api/jobs?refresh=1")
    assert st == 200
    assert _until(lambda: _status(srv.root / "materials.db", here) == "failed")
    st, _, page = srv.req("api/db/x/calcs?path=other/materials.db")
    assert st == 200 and [r["status"] for r in page["rows"]] == ["submitted"], page
    assert _status(srv.root / "other" / "materials.db", there) == "submitted"


# ---------------------------------------------------------------- the hook itself (this process)
class _Settle:
    def __init__(self):
        self.calls, self.done = [], threading.Event()

    def __call__(self, db, rows=None, snapshot=None, out=print):
        self.calls.append({"db": Path(db), "rows": rows, "snapshot": snapshot,
                           "thread": threading.current_thread().name, "holder": dbwriters.owner(db)})
        self.done.set()
        return []


def _hooked(tmp_path, monkeypatch):
    from mace.database import run_record
    fake = _Settle()
    monkeypatch.setattr(run_record, "settle_left_queue", fake)
    from mace.queue import budget

    def no_squeue(*a, **k):
        raise AssertionError("a second squeue")
    monkeypatch.setattr(budget, "squeue_snapshot", no_squeue)
    j = jobs.Jobs(tmp_path, lambda *a: None)
    (tmp_path / "materials.db").write_bytes(b"")
    j.own.ok = True
    j.own.rows = [{"id": "5000", "state": "PENDING", "name": "a"}, {"id": "4242_1", "state": "RUNNING", "name": "b"}]
    return j, fake


def test_the_hook_is_the_watchers_and_reads_this_polls_queue(tmp_path, monkeypatch):
    j, fake = _hooked(tmp_path, monkeypatch)
    assert j.settle in j.watcher.hooks                       # base: Jobs has no settle hook
    j.watcher.update(tmp_path, [])
    assert fake.done.wait(30)
    (c,) = fake.calls
    assert c["db"] == tmp_path / "materials.db" and c["rows"] is None
    assert c["snapshot"].rows == [("5000", "PENDING", "a"), ("4242_1", "RUNNING", "b")]
    assert c["thread"] == "mace-jobs-settle" and c["thread"] != threading.current_thread().name
    assert c["holder"] == "Settle"
    assert _until(lambda: not j.settling.locked(), 30)          # the lock is given back when the read ends
    assert dbwriters.owner(tmp_path / "materials.db") is None


def test_the_hook_skips_a_busy_database_and_a_failed_poll(tmp_path, monkeypatch):
    j, fake = _hooked(tmp_path, monkeypatch)
    token = dbwriters.acquire(tmp_path / "materials.db", "Database build")
    try:
        j.settle(tmp_path, [])
        _until(lambda: not j.settling.locked(), 30)
        assert fake.calls == []
    finally:
        dbwriters.release(tmp_path / "materials.db", token)
    j.own.ok = False
    j.settle(tmp_path, [])
    assert not j.settling.locked() and fake.calls == []
    j.own.ok = True
    (tmp_path / "materials.db").unlink()                       # no database in the folder: nothing to settle
    j.settle(tmp_path, [])
    assert not j.settling.locked() and fake.calls == []


# ---------------------------------------------------------------- a recorded failed job: Recover… stays
def test_a_recorded_failed_job_is_offered_recover_and_stays_recorded_only(srv):
    from test_recover_api import _seed as seed_failed
    w, cid = seed_failed(srv.root, settings={"run_mode": "submitted"})
    srv.own()
    srv.fake.update(sacct_rows={"": [f"12345|3_dia3_opt_rev1|OUT_OF_MEMORY|00:10:00|{w}"]})
    st, _, rec = srv.req("api/jobs/recent")
    assert st == 200
    (job,) = rec["jobs"]
    assert job["recoverable"] is True and job["tracked"]["calc_id"] == cid, job
    st, prev = srv.task_result(srv.req("api/jobs/recover/preview", {"ids": ["12345"], "wait": 120}))
    assert st == 200 and prev["ready"] == 1, prev
    st, res = srv.task_result(srv.req("api/jobs/recover/run", {"preview_id": prev["preview_id"], "wait": 120}))
    assert st == 200 and res["exit"] == 0, res
    assert len(srv.calls("sbatch")) == 1
    with sqlite3.connect(srv.root / "materials.db") as con:
        modes = [json.loads(s or "{}").get("run_mode") for (s,) in con.execute(
            "SELECT settings_json FROM calculations WHERE status = 'submitted'")]
    assert modes == ["submitted"], modes
