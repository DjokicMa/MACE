"""Job ids of SLURM job arrays: parsing, ownership and task-scoped cancel.

Shapes below are the ones measured on SLURM 26.05 (MSU HPCC, 2026-10-04):
squeue folds pending tasks into ``A_[2-3%2]`` and, once the pending set has a
gap, ``A_[2,4-5%2]``; sacct without -P cuts the JobID column to ``A_[2+``; a
job submitted from inside an array task inherits every SLURM_ARRAY_* and
MACE_ARRAY_* variable but has a SLURM_JOB_ID of its own.
"""
import json
import os
import re
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest

from conftest import REPO_ROOT
from fake_slurm import FakeSlurm
from mace.queue import slurm_ids
from mace.queue.slurm_ids import (
    Truncated, expand_queue_id, own_job_ids, own_rows, safe_scancel, safe_scancel_many,
    scancel_refusal, split_job_id, split_squeue_line, verified_array_task)


# Plain squeue lines in the formats MACE asks for (-o %i,%T,%S and %i,%T,%S,%j).
PLAIN_LINES = [
    "JOBID,STATE,START_TIME",
    "12345678,RUNNING,2026-01-01T12:00:00",
    "12345679,PENDING,N/A",
    "12345680,CONFIGURING,2026-01-01T12:05:00",
    "12345681,COMPLETING,2026-01-01T11:00:00",
]


@pytest.mark.parametrize("line", PLAIN_LINES)
def test_split_equals_plain_split_on_plain_lines(line):
    assert split_squeue_line(line, 3) == line.split(",")[:2] + [",".join(line.split(",")[2:])]
    assert split_squeue_line(line, 3)[:2] == line.split(",")[:2]


def test_split_keeps_comma_brackets_whole():
    assert split_squeue_line("4242_[1,4-6%3],PENDING,N/A", 3) == ["4242_[1,4-6%3]", "PENDING", "N/A"]
    # the old split(',') cut it, reading "4-6%3]" as the state
    assert "4242_[1,4-6%3],PENDING,N/A".split(",")[1] == "4-6%3]"


def test_split_ends_a_cut_task_list_at_the_cut_mark():
    assert split_squeue_line("4242_[1,3,5,...,PENDING,N/A", 3) == [
        "4242_[1,3,5,...", "PENDING", "N/A"]
    assert split_squeue_line("4242_[1,3,5,...,PENDING,N/A,a,b", 4) == [
        "4242_[1,3,5,...", "PENDING", "N/A", "a,b"]


def test_split_keeps_a_job_name_with_commas_whole():
    assert split_squeue_line("4242_[2,4-5%2],PENDING,N/A,my,job", 4) == [
        "4242_[2,4-5%2]", "PENDING", "N/A", "my,job"]


@pytest.mark.parametrize("token,expected", [
    ("4242_[2-3%2]", ["4242_2", "4242_3"]),
    ("4242_[123]", ["4242_123"]),
    ("4242_[1,4-6%3]", ["4242_1", "4242_4", "4242_5", "4242_6"]),
    ("87654321_[2,4-5%2]", ["87654321_2", "87654321_4", "87654321_5"]),
    ("4242_[0-6:2]", ["4242_0", "4242_2", "4242_4", "4242_6"]),
    ("4242_7", ["4242_7"]),
    ("12345678", ["12345678"]),
])
def test_expand_queue_id(token, expected):
    assert expand_queue_id(token) == expected


@pytest.mark.parametrize("token", ["4242_[1,3,5,...", "4242_[1,3,5,7,9,11...]", "87654321_[2+",
                                   "4242_[1,3", "4242_[x-y]"])
def test_expand_truncated_gives_marker(token):
    assert expand_queue_id(token) == Truncated(re.match(r"\d+", token).group(0))


def test_split_job_id():
    assert split_job_id("4242_7") == ("4242", "7")
    assert split_job_id("12345") == ("12345", None)
    assert split_job_id(None) == ("", None)


def test_slurm_env_only_adds_bitstr_len():
    base = {"PATH": "/bin", "HOME": "/h"}
    assert slurm_ids.slurm_env(base) == {"PATH": "/bin", "HOME": "/h", "SLURM_BITSTR_LEN": "0"}


TASK_ENV = {"SLURM_JOB_ID": "9999", "SLURM_ARRAY_JOB_ID": "4242", "SLURM_ARRAY_TASK_ID": "1",
            "SLURM_ARRAY_TASK_COUNT": "4", "MACE_ARRAY_RAW_ID": "9999",
            "MACE_ARRAY_TASK": "4242_1"}


def test_own_ids_of_the_task_itself():
    assert own_job_ids(TASK_ENV) == {"9999", "4242_1"}
    assert verified_array_task(TASK_ENV) == "4242_1"


def test_child_job_that_inherited_the_task_env_is_not_the_task():
    """Measured: the child keeps all SLURM_ARRAY_* (TASK_COUNT too) and
    MACE_ARRAY_*; only SLURM_JOB_ID is its own."""
    child = dict(TASK_ENV, SLURM_JOB_ID="10001")
    assert own_job_ids(child) == {"10001"}
    assert verified_array_task(child) is None


def test_array_task_without_mace_wrapper_is_not_trusted():
    """A non-MACE array task (no MACE_ARRAY_RAW_ID): its A_T is never taken
    as a row id, since its children carry the same SLURM_ARRAY_* variables."""
    env = {k: v for k, v in TASK_ENV.items() if not k.startswith("MACE_")}
    assert own_job_ids(env) == {"9999"}


def test_last_task_raw_id_equal_to_array_id():
    env = dict(TASK_ENV, SLURM_JOB_ID="4242", MACE_ARRAY_RAW_ID="4242")
    assert own_job_ids(env) == {"4242", "4242_1"}


def test_plain_job_own_ids():
    assert own_job_ids({"SLURM_JOB_ID": "777"}) == {"777"}
    assert own_job_ids({}) == set()


def _db(tmp_path):
    from mace.database.materials import MaterialDatabase
    return MaterialDatabase(str(tmp_path / "materials.db"))


def test_own_rows_finds_the_row_through_the_manifest(tmp_path):
    db = _db(tmp_path)
    calc_id = db.create_calculation(material_id="m", calc_type="SP", input_file="x.d12",
                                    work_dir=str(tmp_path))
    manifest = tmp_path / "manifest.tsv"
    manifest.write_text("# MACE job array manifest v1: task\tdir\tjob\tscript\tcalc_id\n"
                        f"0\t/d\ta\t/d/a.sh\tother\n1\t{tmp_path}\tm\t{tmp_path}/m.sh\t{calc_id}\n")
    env = dict(TASK_ENV, MACE_ARRAY_CALC_ID=calc_id, MACE_ARRAY_MANIFEST=str(manifest))
    assert [r["calc_id"] for r in own_rows(db, env)] == [calc_id]
    # a child job with the same inherited variables finds nothing
    assert own_rows(db, dict(env, SLURM_JOB_ID="10001")) == []
    # a manifest naming another calc for this task: not trusted
    env2 = dict(env, MACE_ARRAY_CALC_ID="other")
    assert own_rows(db, env2) == []


def test_scancel_refusals(tmp_path):
    db = _db(tmp_path)
    calc_id = db.create_calculation(material_id="m", calc_type="SP", work_dir=str(tmp_path))
    db.update_calculation_status(calc_id, "submitted", slurm_job_id="4242_3")
    assert "task range" in scancel_refusal("4242_[1-3]")
    assert "4242_3" in scancel_refusal("4242", db=db)
    assert scancel_refusal("4242_3", db=db) is None
    assert scancel_refusal("42", db=db) is None      # 42_ is not a prefix of 4242_3
    assert scancel_refusal("5000", db=db) is None


def test_scancel_refuses_untracked_array_ids_from_submitted_json(tmp_path):
    arr = tmp_path / ".mace_arrays" / "arr_x_0"
    arr.mkdir(parents=True)
    (arr / "submitted.json").write_text(json.dumps({"array_job_id": "4300"}))
    assert "4300" in scancel_refusal("4300", search_dirs=[tmp_path])
    # found from a material dir below the submission dir as well
    sub = tmp_path / "mat"
    sub.mkdir()
    assert scancel_refusal("4300", search_dirs=[sub]) is not None
    assert scancel_refusal("4301", search_dirs=[tmp_path]) is None


def test_safe_scancel_runs_exactly_scancel_id(tmp_path, monkeypatch):
    fake = FakeSlurm(tmp_path)
    monkeypatch.setenv("PATH", fake.env["PATH"])
    monkeypatch.setenv("FAKE_SLURM_STATE", fake.env["FAKE_SLURM_STATE"])
    monkeypatch.setenv("FAKE_SLURM_LOG", fake.env["FAKE_SLURM_LOG"])
    db = _db(tmp_path)
    calc_id = db.create_calculation(material_id="m", calc_type="SP", work_dir=str(tmp_path))
    db.update_calculation_status(calc_id, "submitted", slurm_job_id="4242_3")
    assert safe_scancel("4242_3", db=db).returncode == 0
    assert safe_scancel("5000", db=db).returncode == 0
    refused = safe_scancel("4242", db=db)
    assert refused.returncode == 1 and "refused" in refused.stderr
    res, ref = safe_scancel_many(["5001", "4242", "4242_1"], db=db)
    assert [r[0] for r in ref] == ["4242"]
    assert [c["argv"] for c in fake.calls("scancel")] == [
        ["scancel", "4242_3"], ["scancel", "5000"], ["scancel", "5001", "4242_1"]]


class _BrokenDb:
    """A database whose every query raises (locked, corrupt, unreadable)."""

    def _get_connection(self):
        raise sqlite3.OperationalError("database is locked")


def _fake_env(fake, monkeypatch):
    for k in ("PATH", "FAKE_SLURM_STATE", "FAKE_SLURM_LOG"):
        monkeypatch.setenv(k, fake.env[k])


def test_scancel_fails_closed_on_db_error_for_an_array_id(tmp_path, monkeypatch):
    fake = FakeSlurm(tmp_path)
    _fake_env(fake, monkeypatch)
    fake.add_record(id="7000_1", array="7000", task=1, state="RUNNING")
    fake.add_record(id="7000_2", array="7000", task=2, state="PENDING")
    why = scancel_refusal("7000", db=_BrokenDb())
    assert why and "job array" in why and "7000_<task>" in why
    res = safe_scancel("7000", db=_BrokenDb())
    assert res.returncode == 1 and "refused" in res.stderr
    _, refused = safe_scancel_many(["7000"], db=_BrokenDb())
    assert [r[0] for r in refused] == ["7000"]
    assert fake.calls("scancel") == []


def test_scancel_uses_scontrol_when_squeue_cannot_answer(tmp_path, monkeypatch):
    fake = FakeSlurm(tmp_path)
    _fake_env(fake, monkeypatch)
    fake.update(fail={"squeue": "slurm_load_jobs error: Socket timed out"},
                job_text={"7100": "JobId=7101 ArrayJobId=7100 ArrayTaskId=1 JobState=RUNNING",
                          "7200": "JobId=7200 JobName=x JobState=RUNNING"})
    assert "job array" in scancel_refusal("7100", db=_BrokenDb())
    assert scancel_refusal("7200", db=_BrokenDb()) is None


def test_scancel_refuses_when_neither_db_nor_slurm_answers(tmp_path, monkeypatch):
    fake = FakeSlurm(tmp_path)
    _fake_env(fake, monkeypatch)
    fake.update(fail={"squeue": "slurm_load_jobs error: Unable to contact slurm controller",
                      "scontrol": "slurm_load_jobs error: Unable to contact slurm controller"})
    why = scancel_refusal("7300", db=_BrokenDb())
    assert why == ("could not check whether 7300 is a job array (database error: database "
                   "is locked); cancel a single task 7300_<task>, or retry")
    res = safe_scancel("7300", db=_BrokenDb())
    assert res.returncode == 1 and "could not check" in res.stderr
    assert fake.calls("scancel") == []


def test_scancel_refuses_when_slurm_tools_are_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))          # no squeue, no scontrol
    assert "could not check" in scancel_refusal("7400", db=_BrokenDb())


def test_scancel_cancels_a_plain_id_slurm_confirms_on_db_error(tmp_path, monkeypatch):
    fake = FakeSlurm(tmp_path)
    _fake_env(fake, monkeypatch)
    fake.add_record(id="7500", state="RUNNING")
    assert scancel_refusal("7500", db=_BrokenDb()) is None
    assert safe_scancel("7500", db=_BrokenDb()).returncode == 0
    assert [c["argv"] for c in fake.calls("scancel")] == [["scancel", "7500"]]


def test_scancel_happy_path_asks_slurm_nothing(tmp_path, monkeypatch):
    """A readable database: no squeue/scontrol call, exactly as before."""
    fake = FakeSlurm(tmp_path)
    _fake_env(fake, monkeypatch)
    db = _db(tmp_path)
    assert scancel_refusal("5000", db=db) is None
    assert scancel_refusal("5000") is None
    assert fake.calls("squeue") == [] and fake.calls("scontrol") == []


# --- .o id lookup -----------------------------------------------------------

def _old_find_slurm_job_id(out_file_path):
    """completion_checker.find_slurm_job_id before job arrays (reference)."""
    base = out_file_path.stem
    parent = out_file_path.parent
    for f in parent.glob(f"{base}-*.o"):
        m = re.search(r'-(\d+)\.o$', f.name)
        if m:
            return m.group(1)
    for f in parent.glob(f"{base}.o*"):
        m = re.search(r'\.o(\d+)$', f.name)
        if m:
            return m.group(1)
    for f in parent.glob(f"*{base}*.o"):
        m = re.search(r'[-_](\d{6,})\.o$', f.name)
        if m:
            return m.group(1)
    return None


@pytest.mark.parametrize("names", [
    ["X-12345678.o"], ["X.o12345678"], [], ["X-abc.o", "X.o99"],
])
def test_find_job_id_unchanged_without_array_logs(tmp_path, names):
    from mace.completion_checker import find_slurm_job_id
    out = tmp_path / "X.out"
    out.write_text("")
    for n in names:
        (tmp_path / n).write_text("")
    assert find_slurm_job_id(out) == _old_find_slurm_job_id(out)


@pytest.mark.parametrize("names, expect", [
    (["pre_X_12345678.o"], None),            # the log of another calculation, pre_X
    (["X_sp-12345678.o"], None),             # ... and of X_sp
    (["X_sp-222.o", "X-111.o"], "111"),
    (["X-222.o", "X-111.o", "X-1000.o"], "1000"),   # the newest job id, not the glob's first
])
def test_find_job_id_reads_only_its_own_logs(tmp_path, names, expect):
    from mace.completion_checker import find_slurm_job_id
    out = tmp_path / "X.out"
    out.write_text("")
    for n in names:
        (tmp_path / n).write_text("")
    assert find_slurm_job_id(out) == expect


def test_find_job_id_never_reads_a_task_index(tmp_path):
    from mace.completion_checker import find_slurm_job_id
    out = tmp_path / "X.out"
    out.write_text("")
    (tmp_path / "X-4242_123456.o").write_text("")
    assert _old_find_slurm_job_id(out) == "123456"  # the old misreading
    assert find_slurm_job_id(out) == "4242_123456"


@pytest.mark.parametrize("newer", ["X-111.o", "X-4242_3.o"])
def test_find_job_id_newest_log_wins_when_a_task_log_exists(tmp_path, newer):
    from mace.completion_checker import find_slurm_job_id
    out = tmp_path / "X.out"
    out.write_text("")
    for name in ("X-111.o", "X-4242_3.o"):
        (tmp_path / name).write_text("")
    now = time.time()
    older = "X-4242_3.o" if newer == "X-111.o" else "X-111.o"
    os.utime(tmp_path / older, (now - 100, now - 100))
    os.utime(tmp_path / newer, (now, now))
    expect = "111" if newer == "X-111.o" else "4242_3"
    assert find_slurm_job_id(out) == expect


def test_find_job_id_through_a_task_log_link(tmp_path):
    from mace.completion_checker import find_slurm_job_id
    logs = tmp_path / ".mace_arrays" / "t" / "logs"
    logs.mkdir(parents=True)
    (logs / "t-4242_2.o").write_text("")
    out = tmp_path / "X.out"
    out.write_text("")
    os.symlink(logs / "t-4242_2.o", tmp_path / "X-4242_2.o")
    assert find_slurm_job_id(out) == "4242_2"


def test_running_jobs_expand_pending_brackets(tmp_path, monkeypatch):
    from mace.completion_checker import get_running_jobs
    fake = FakeSlurm(tmp_path, {"records": [
        {"id": "4242_0", "array": "4242", "task": 0, "state": "RUNNING"},
        {"id": "4242_2", "array": "4242", "task": 2, "state": "PENDING"},
        {"id": "4242_4", "array": "4242", "task": 4, "state": "PENDING"},
        {"id": "5000", "state": "RUNNING"}], "throttle": {"4242": 2}})
    for k in ("PATH", "FAKE_SLURM_STATE", "FAKE_SLURM_LOG"):
        monkeypatch.setenv(k, fake.env[k])
    assert get_running_jobs() == {"4242_0", "4242_2", "4242_4", "5000"}
    (call,) = fake.calls("squeue")
    assert call["argv"] == ["squeue", "-u", os.environ.get("USER", ""), "-h", "-o", "%i"]
    assert call["env"] == {"SLURM_BITSTR_LEN": "0"}


# --- queue counts through the manager ---------------------------------------

def _manager(tmp_path, monkeypatch, records, **state):
    fake = FakeSlurm(tmp_path / "slurm", dict(records=records, **state))
    for k in ("PATH", "FAKE_SLURM_STATE", "FAKE_SLURM_LOG"):
        monkeypatch.setenv(k, fake.env[k])
    monkeypatch.chdir(tmp_path)
    from mace.queue.manager import EnhancedCrystalQueueManager
    mgr = EnhancedCrystalQueueManager(d12_dir=str(tmp_path), enable_tracking=True,
                                      db_path=str(tmp_path / "materials.db"))
    return mgr, fake


ARRAY_RECORDS = [
    {"id": "4242_0", "array": "4242", "task": 0, "state": "RUNNING"},
    {"id": "4242_1", "array": "4242", "task": 1, "state": "PENDING"},
    {"id": "4242_4", "array": "4242", "task": 4, "state": "PENDING"},
    {"id": "4242_5", "array": "4242", "task": 5, "state": "PENDING"},
    {"id": "777", "state": "PENDING"},
]


def test_check_queue_counts_every_task(tmp_path, monkeypatch):
    mgr, fake = _manager(tmp_path, monkeypatch, ARRAY_RECORDS, throttle={"4242": 3})
    assert mgr.check_queue() == (1, 4)
    (call,) = fake.calls("squeue")
    # the queue budget's snapshot (S-28): one row per array task, so no bracketed range to expand
    assert call["argv"][:3] == ["squeue", "-a", "-u"] and call["argv"][4:] == ["-h", "-r", "-o", "%i|%T|%j"]
    rows = subprocess.run(call["argv"], env=dict(fake.env, SLURM_BITSTR_LEN="0"),
                          capture_output=True, text=True).stdout.splitlines()
    assert {"4242_1|PENDING|", "4242_4|PENDING|", "4242_5|PENDING|"} <= set(rows), rows


def test_check_queue_status_keeps_plain_rows_and_sees_bracket_tasks(tmp_path, monkeypatch):
    mgr, fake = _manager(tmp_path, monkeypatch, ARRAY_RECORDS, throttle={"4242": 3})
    calc_id = mgr.db.create_calculation(material_id="m", calc_type="SP",
                                        input_file=str(tmp_path / "m.d12"), work_dir=str(tmp_path))
    mgr.db.update_calculation_status(calc_id, "submitted", slurm_job_id="777")
    mgr.check_queue_status()
    assert mgr.db.get_calculation(calc_id)["status"] == "submitted"
    assert not fake.calls("sacct"), "a queued job is never looked up in sacct"


def test_monitor_health_counts_tasks(tmp_path, monkeypatch):
    fake = FakeSlurm(tmp_path / "slurm", {"records": ARRAY_RECORDS, "throttle": {"4242": 3}})
    for k in ("PATH", "FAKE_SLURM_STATE", "FAKE_SLURM_LOG"):
        monkeypatch.setenv(k, fake.env[k])
    from mace.queue.monitor import MaterialMonitor
    mon = MaterialMonitor.__new__(MaterialMonitor)
    health = mon._check_queue_status()
    assert health["total_jobs"] == 5
    assert health["by_status"] == {"RUNNING": 1, "PENDING": 4}


@pytest.mark.parametrize("logs,expected", [
    (["X-4242_3.o"], "4242_3"),
    (["X-12345.o"], "12345"),
])
def test_populate_scan_reads_task_ids(tmp_path, logs, expected):
    """The completed-job scan records A_T from a task's <name>-A_T.o (it
    used to drop it: 'A_T' is not all digits). Real CRYSTAL output."""
    import shutil
    from conftest import find_data
    from mace.database.populate_completed_jobs import scan_for_completed_calculations
    src = find_data("SP/1_dia_opt_rev1_sp_B3LYP-D3-D3_optimized.out")
    shutil.copy(src, tmp_path / "X.out")
    for name in logs:
        (tmp_path / name).write_text("")
    (calc,) = scan_for_completed_calculations(tmp_path)
    assert calc["slurm_job_id"] == expected


def _time_left_run(seen):
    def fake_run(cmd, **kw):
        seen.append(cmd)
        job = cmd[cmd.index("-j") + 1]
        # squeue -j A lists every task of A; its first line is a pending task
        out = "7-00:00:00\n0:02:00\n" if job == "4242" else "0:02:00\n"
        return subprocess.CompletedProcess(cmd, 0, out, "")
    return fake_run


def test_time_left_of_the_last_task_names_the_task(monkeypatch):
    """The last task of an array to start has the array id as its raw
    SLURM_JOB_ID; squeue -j A would list the whole array."""
    seen = []
    monkeypatch.setattr(slurm_ids.subprocess, "run", _time_left_run(seen))
    env = dict(TASK_ENV, SLURM_JOB_ID="4242", MACE_ARRAY_RAW_ID="4242",
               SLURM_ARRAY_TASK_ID="3", MACE_ARRAY_TASK="4242_3")
    assert slurm_ids.remaining_walltime_seconds(env) == 120
    assert seen[0][seen[0].index("-j") + 1] == "4242_3"


def test_time_left_of_a_plain_job_and_of_a_child_job(monkeypatch):
    seen = []
    monkeypatch.setattr(slurm_ids.subprocess, "run", _time_left_run(seen))
    assert slurm_ids.remaining_walltime_seconds({"SLURM_JOB_ID": "5000"}) == 120
    child = dict(TASK_ENV, SLURM_JOB_ID="10001")
    assert slurm_ids.remaining_walltime_seconds(child) == 120
    assert [c[c.index("-j") + 1] for c in seen] == ["5000", "10001"]
    assert slurm_ids.remaining_walltime_seconds({}) is None


def test_outside_allocation_env_is_defined_once():
    # A second definition later in the module silently replaced the first
    # (and dropped its whitespace handling).
    src = Path(slurm_ids.__file__).read_text()
    assert len(re.findall(r"^def outside_allocation_env\(", src, re.M)) == 1


@pytest.mark.parametrize("job_id", ["", " ", "\t", "  \n"])
def test_blank_slurm_job_id_is_outside_an_allocation(job_id):
    env = {"SLURM_JOB_ID": job_id, "SLURM_MEM_PER_CPU": "4000",
           "SLURM_CONF": "/etc/slurm.conf", "PATH": "/bin"}
    assert slurm_ids.outside_allocation_env(env) == env


def test_real_slurm_job_id_drops_allocation_settings():
    env = {"SLURM_JOB_ID": "123", "SLURM_MEM_PER_CPU": "4000",
           "SLURM_CONF": "/etc/slurm.conf", "PATH": "/bin"}
    assert slurm_ids.outside_allocation_env(env) == {
        "SLURM_CONF": "/etc/slurm.conf", "PATH": "/bin"}
