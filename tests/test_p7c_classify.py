"""What MACE's error checks answer, and how the gate-A7 rows changed it (P7-C).

The job monitor (EnhancedCrystalQueueManager), the `mace monitor` report
(CrystalErrorDetector) and the completion buckets (categorize_output_file)
read failed CRYSTAL outputs through one table, mace.codes.crystal.recovery
.crystal_errors. The running-job check (is_job_failing_early) keeps its own
list of eight lines. These tests pinned the answers of the W14 base as
literals; each gate-A7 row (P7_PARITY.md section 1, approved in round 28 of
MARCUS_RULINGS.md) flipped exactly the literals its commit names:

1. table parity: each pattern of the table alone -> the job monitor's type;
2. the job monitor's pre-checks run before the table;
3. the running-job check's truth table;
4. a job the running-job check cancels: failed with the end-of-job answer and
   its recovery (row 5; before: canceled, never recovered);
5. the report and the buckets on the row 2, 3, 4 and 6 test files (rows 3, 4:
   the report gives the job monitor's answer; row 6: the folders and the GUI
   follow the screened-hybrid check; row 2: a normal end is a finished run);
6. where the job monitor's table and early-failure list live;
7. the two real out-of-memory kills of the corpus (row 5).
"""

import ast
import contextlib
import io
import os
import sqlite3
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from conftest import REPO_ROOT, find_data
from test_opt_timeout_restart import job_script

MANAGER_PY = REPO_ROOT / "mace" / "queue" / "manager.py"
HEADER = " CRYSTAL23 constructed output for tests/test_p7c_classify.py\n"
# a line with no pattern of the table and none of the early-failure list
FILLER = " CYC   4 ETOT(AU) -2.886424535468E+02 DETOT -1.32E-04 tst  2.75E-06 PX  1.00E+00\n"
JOB = "991234"
NEW_JOB = "991235"


@pytest.fixture
def bare_mgr():
    from mace.queue.manager import EnhancedCrystalQueueManager
    return EnhancedCrystalQueueManager.__new__(EnhancedCrystalQueueManager)


def _quiet(fn, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


def _write(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text)
    return p


# --- 1. table parity ----------------------------------------------------------------------------------
# Each (class key, pattern) of crystal_errors.ERROR_CLASSES except "runtime" (the generic MPI/SLURM lines,
# which the job monitor drops on purpose), and the error type that table entry names (V2: the expected
# type is the entry's own error_type field, read off crystal_errors.py; the constructed .out is HEADER plus
# the pattern on its own line, with no pre-check marker: no "ERROR: no writable scratch directory", no
# FINALRUN restarts, no trust radius, no open-shell HSE run).
PARITY = [
    ("scratch", "no writable scratch directory", "scratch_error"),
    ("oom", "out-of-memory handler", "memory_error"),
    ("oom", "KILLED BY SIGNAL: 9", "memory_error"),
    ("oom", "INSUFFICIENT MEMORY", "memory_error"),
    ("oom", "OUT OF MEMORY", "memory_error"),
    ("oom", "MEMORY ALLOCATION", "memory_error"),
    ("time_limit", "DUE TO TIME LIMIT", "timeout_error"),
    ("time_limit", "TIME LIMIT EXCEEDED", "timeout_error"),
    ("disk", "error during write", "disk_space_error"),
    ("disk", "DISK FULL", "disk_space_error"),
    ("disk", "NO SPACE LEFT", "disk_space_error"),
    ("disk", "DISK QUOTA EXCEEDED", "disk_space_error"),
    ("opt_unconverged", "OPT END - FAILED", "opt_unconverged_error"),
    ("scf", "TOO MANY CYCLES", "convergence_error"),
    ("scf", "SCF NOT CONVERGED", "convergence_error"),
    ("scf", "CONVERGENCE NOT ACHIEVED", "convergence_error"),
    ("scf", "FERMI ENERGY NOT IN INTERVAL", "convergence_error"),
    ("atoms_too_close", "**** NEIGHB ****", "geometry_error"),
    ("atoms_too_close", "ATOMS TOO CLOSE", "geometry_error"),
    ("atoms_too_close", "SMALL DISTANCE BETWEEN ATOMS", "geometry_error"),
    ("shrink", "ANISOTROPIC SHRINKING FACTOR", "shrink_error"),
    ("shrink", "SHRINK FACTOR TOO SMALL", "shrink_error"),
    ("shrink", "TOO SMALL SHRINK FACTOR", "shrink_error"),
    ("linear_basis", "BASIS SET LINEARLY DEPENDENT", "basis_error"),
    ("geometry_failed", "GEOMETRY OPTIMIZATION FAILED", "geometry_error"),
    ("io", "I/O ERROR", "io_error"),
    ("segfault", "segmentation fault", "memory_error"),
]


def test_parity_cases_are_the_whole_table():
    from mace.codes.crystal.recovery import crystal_errors as ce
    table = [(c.key, p, c.error_type) for c in ce.ERROR_CLASSES if c.key != "runtime" for p in c.patterns]
    assert table == PARITY


@pytest.mark.parametrize("key, pattern, error_type", PARITY, ids=[f"{k}:{p}" for k, p, _ in PARITY])
def test_each_table_pattern_alone_gives_its_error_type(tmp_path, bare_mgr, key, pattern, error_type):
    out = _write(tmp_path, "case.out", HEADER + FILLER + f" {pattern}\n")
    got_type, message = _quiet(bare_mgr.analyze_calculation_error, {"output_file": str(out)})
    assert got_type == error_type
    if key == "opt_unconverged":
        # the pre-check (OPT END - FAILED) answers before the table, with the line itself
        assert message == pattern
    else:
        assert message == f"Detected: {pattern.upper()}"


# --- 2. pre-check order -------------------------------------------------------------------------------
def test_opt_end_failed_pre_check_wins_over_too_many_cycles(tmp_path, bare_mgr):
    line = "* OPT END - FAILED *  E(AU):  -2.886424535468E+02  POINTS   100 *"
    out = _write(tmp_path, "case.out", HEADER + " TOO MANY CYCLES\n" + FILLER + f" {line}\n")
    got = _quiet(bare_mgr.analyze_calculation_error, {"output_file": str(out)})
    # the pre-check's answer: the line itself, not the table's "Detected: TOO MANY CYCLES"
    assert got == ("opt_unconverged_error", line)


def test_scratch_guard_pre_check_wins_over_an_oom_line(tmp_path, bare_mgr):
    line = "ERROR: no writable scratch directory (tried /mnt/scratch/u, the submit directory, $TMPDIR)"
    out = _write(tmp_path, "case.out", line + "\n KILLED BY SIGNAL: 9\n")
    assert _quiet(bare_mgr.analyze_calculation_error, {"output_file": str(out)}) == ("scratch_error", line)


# --- 3. the running-job check's truth table -----------------------------------------------------------
# The eight lines of is_job_failing_early, each written in mixed case (the check upper-cases both sides).
EARLY = [
    ("CRYSTAL STOPS", " Crystal Stops"),
    ("FORTRAN STOP", " Fortran Stop"),
    ("segmentation fault", " Segmentation Fault (core dumped)"),
    ("killed by signal", " Killed By Signal: 9"),
    ("out of memory", " Out Of Memory"),
    ("disk full", " Disk Full"),
    ("SLURMSTEPD: error", " SlurmStepD: Error: *** STEP 1.0 ON node CANCELLED ***"),  # british-ok: SLURM's word
    ("DUE TO TIME LIMIT", " Due To Time Limit"),
]
EARLY_PATTERNS = [p for p, _ in EARLY]


def _long(text=""):
    """At least 1,000 characters of FILLER, then ``text``: the size rule cannot fire."""
    return HEADER + FILLER * 13 + text


def _early(bare_mgr, out, calc_type):
    calc = {"output_file": str(out), "calc_type": calc_type, "work_dir": str(out.parent),
            "material_id": "case", "input_file": str(out.with_suffix(".d12"))}
    return _quiet(bare_mgr.is_job_failing_early, calc)


@pytest.mark.parametrize("calc_type", ["OPT", "SP"])
@pytest.mark.parametrize("pattern, line", EARLY, ids=EARLY_PATTERNS)
def test_each_early_pattern_in_mixed_case_is_an_early_failure(tmp_path, bare_mgr, pattern, line, calc_type):
    out = _write(tmp_path, "case.out", _long(line + "\n"))
    assert len(out.read_text()) >= 1000
    assert _early(bare_mgr, out, calc_type) is True


def _sized(n):
    text = (HEADER + FILLER * 20)[:n]
    assert len(text) == n
    return text


@pytest.mark.parametrize("size, calc_type, expected", [
    (999, "OPT", True),      # an OPT output under 1,000 characters: an immediate crash
    (1000, "OPT", False),
    (999, "SP", False),      # the size rule is for OPT only
])
def test_size_rule(tmp_path, bare_mgr, size, calc_type, expected):
    out = _write(tmp_path, "case.out", _sized(size))
    assert _early(bare_mgr, out, calc_type) is expected


OPT_RUNNING_TAIL = HEADER + FILLER * 6 + """
 *******************************************************************************
 OPTIMIZATION - POINT    3
 *******************************************************************************
 CYC   0 ETOT(AU) -2.886425771208E+02 DETOT -2.89E+02 tst  0.00E+00 PX  1.00E+00
 CYC   1 ETOT(AU) -2.886425771893E+02 DETOT -6.85E-08 tst  1.44E-10 PX  1.00E+00
 MAX GRADIENT      0.000312  THRESHOLD              0.000450 CONVERGED YES
 RMS GRADIENT      0.000101  THRESHOLD              0.000300 CONVERGED YES
 MAX DISPLACEMENT  0.002240  THRESHOLD              0.001800 CONVERGED NO
 RMS DISPLACEMENT  0.000710  THRESHOLD              0.001200 CONVERGED YES
"""


def test_a_clean_running_optimization_is_not_failing(tmp_path, bare_mgr):
    out = _write(tmp_path, "case.out", OPT_RUNNING_TAIL)
    assert len(OPT_RUNNING_TAIL) >= 1000
    assert _early(bare_mgr, out, "OPT") is False


def test_no_output_yet_is_not_failing(tmp_path, bare_mgr):
    calc = {"output_file": None, "calc_type": "OPT", "work_dir": str(tmp_path),
            "material_id": "case", "input_file": str(tmp_path / "case.d12")}
    assert _quiet(bare_mgr.is_job_failing_early, calc) is False


# --- 4. the early-cancel path today -------------------------------------------------------------------
@pytest.fixture
def tracked(tmp_path, monkeypatch):
    """A tracking manager with one running SP job (started 30 minutes ago), a fake safe_scancel and
    fake SLURM tools on PATH that only log: nothing reaches a real queue."""
    for var in ("MACE_CONTEXT_DIR", "MACE_WORKFLOW_ID", "MACE_ISOLATION_MODE", "SLURM_JOB_ID",
                "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID"):
        monkeypatch.delenv(var, raising=False)
    bindir = tmp_path / "fakebin"
    bindir.mkdir()
    log = tmp_path / "slurm.log"
    # sbatch and scancel only log (sbatch answers with a new job id); squeue shows the job RUNNING until
    # it is canceled, then CANCELLED, and a resubmitted job PENDING
    stubs = {
        "sbatch": f'echo "sbatch $*" >> {log}; echo "Submitted batch job {NEW_JOB}"',
        "scancel": f'echo "scancel $*" >> {log}',
        # (asked for the folder too, %Z: the user's own jobs, read before a cancel; the fields of cluster/reader.py)
        "squeue": (f"case \"$*\" in *%Z*) echo '{JOB}|RUNNING|||||||||||{tmp_path / 'work'}||(null)|case'; exit;; esac; "
                   f"echo 'JOBID,STATE,START'; if grep -q '^scancel {JOB}' {log} 2>/dev/null; "
                   f"then echo '{JOB},CANCELLED,2026-01-01T00:00:00'; "
                   f"else echo '{JOB},RUNNING,2026-01-01T00:00:00'; fi; "
                   f"if grep -q '^sbatch' {log} 2>/dev/null; then echo '{NEW_JOB},PENDING,N/A'; fi"),
        "sacct": "echo CANCELLED",
        # SLURM's third tool, by which MACE knows SLURM is here (scheduler/slurm.py TOOLS): it answers as a
        # controller that cannot be reached (common §5.3 b: without it `auto` takes MACE's local queue)
        "scontrol": "echo 'scontrol: error: Unable to contact slurm controller' >&2; exit 1",
    }
    for name, body in stubs.items():
        (bindir / name).write_text("#!/bin/bash\n" + body + "\n")
        (bindir / name).chmod(0o755)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ.get('PATH', '')}")
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    from mace.queue import manager as M
    canceled = []

    def fake_scancel(job_id, db=None, search_dirs=()):
        canceled.append(str(job_id))
        with open(log, "a") as fh:
            fh.write(f"scancel {job_id}\n")
        return subprocess.CompletedProcess(["scancel", str(job_id)], 0, "", "")

    monkeypatch.setattr(M, "safe_scancel", fake_scancel)
    mgr = _quiet(M.EnhancedCrystalQueueManager, d12_dir=str(work), db_path=str(work / "materials.db"),
                 enable_tracking=True, organize_outputs=False)

    def add(out_text, calc_type="SP"):
        deck = work / "case.d12"
        deck.write_text("case\nCRYSTAL\n")
        job_script(work, "1-00:00:00", name="case")   # --mem-per-cpu=5G: what the memory fix raises
        out = _write(work, "case.out", out_text)
        mgr.db.create_material("case", "Si")
        calc_id = mgr.db.create_calculation("case", calc_type, input_file=str(deck), work_dir=str(work))
        mgr.db.update_calculation_status(calc_id, "running", slurm_job_id=JOB, output_file=str(out))
        started = (datetime.now() - timedelta(minutes=30)).isoformat()
        with sqlite3.connect(mgr.db_path) as con:
            con.execute("UPDATE calculations SET started_at=? WHERE calc_id=?", (started, calc_id))
        return calc_id

    def row(calc_id):
        with sqlite3.connect(mgr.db_path) as con:
            con.row_factory = sqlite3.Row
            return dict(con.execute("SELECT * FROM calculations WHERE calc_id=?", (calc_id,)).fetchone())

    def slurm_log():
        return log.read_text() if log.exists() else ""

    return mgr, add, row, canceled, slurm_log


@pytest.mark.parametrize("who", ["another folder's job", "a database that is not the user's own"])
def test_a_job_that_is_not_the_rows_own_is_left_running(tracked, tmp_path, monkeypatch, who):
    """A row that came with a folder can name any job number of the user."""
    from mace.cluster import reader
    from mace.queue import trust
    mgr, add, row, canceled, slurm_log = tracked
    calc_id = add(_long(" Killed By Signal: 9\n"))
    if who.startswith("another"):
        listed = reader.squeue_own(fresh=True)
        assert [j["workdir"] for j in listed.value] == [str(tmp_path / "work")]
        listed.value[0]["workdir"] = str(tmp_path)
        monkeypatch.setattr(reader, "squeue_own", lambda **k: listed)
    else:
        monkeypatch.setattr(trust, "trusted", lambda *a, **kw: False)        # (the list itself: test_queue_trust.py)
    for step in (mgr.check_early_job_failure, mgr.recover_running_finalrun_loops):
        _quiet(step)
    assert canceled == [] and _submissions(slurm_log()) == [] and row(calc_id)["status"] == "running"


def _submissions(slurm_log):
    """The sbatch lines that submit a job (the timeout fix's `sbatch --test-only` probe submits nothing)."""
    return [ln for ln in slurm_log.splitlines() if ln.startswith("sbatch ") and "--test-only" not in ln]


# Row 5 (gate A7, round 28 of MARCUS_RULINGS.md): a job the running-job check cancels is recorded as
# failed with the end-of-job answer and gets that answer's recovery. Before: every pattern gave status
# "cancelled", error_type "early_failure", "Job canceled due to early failure detection", no sbatch.  # british-ok: stored database value
# V2: each answer is the table entry (crystal_errors.ERROR_CLASSES, part 1's PARITY rows) that matches the
# constructed line, or none; the routing is mace/config/recovery_config.yaml (memory_error ->
# memory_handler, disk_space_error -> cleanup_handler, timeout_error -> timeout_handler).
EARLY_END = {
    # no table pattern matches the line: the job monitor's last answer, nothing recoverable
    "CRYSTAL STOPS": ("unknown_error", "Calculation failed with unknown error"),
    "FORTRAN STOP": ("unknown_error", "Calculation failed with unknown error"),
    # segfault class ("segmentation fault") -> memory_error
    "segmentation fault": ("memory_error", "Detected: SEGMENTATION FAULT"),
    # oom class ("KILLED BY SIGNAL: 9", "OUT OF MEMORY") -> memory_error
    "killed by signal": ("memory_error", "Detected: KILLED BY SIGNAL: 9"),
    "out of memory": ("memory_error", "Detected: OUT OF MEMORY"),
    # disk class ("DISK FULL") -> disk_space_error
    "disk full": ("disk_space_error", "Detected: DISK FULL"),
    # only the runtime class ("slurmstepd: error: ***") matches, which the job monitor drops: unknown
    "SLURMSTEPD: error": ("unknown_error", "Calculation failed with unknown error"),
    # time_limit class ("DUE TO TIME LIMIT") -> timeout_error
    "DUE TO TIME LIMIT": ("timeout_error", "Detected: DUE TO TIME LIMIT"),
}


@pytest.mark.parametrize("pattern, line", EARLY, ids=EARLY_PATTERNS)
def test_early_failure_is_recorded_failed_with_the_end_of_job_answer(tracked, pattern, line):
    mgr, add, row, canceled, slurm_log = tracked
    calc_id = add(_long(line + "\n"))
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        mgr.check_early_job_failure()
    assert canceled == [JOB]
    error_type, message = EARLY_END[pattern]
    r = row(calc_id)
    assert r["error_type"] == error_type
    assert r["slurm_state"] == "CANCELLED"
    if error_type in mgr.RECOVERABLE_ERRORS:
        # recovered at once: the row is superseded and its fix submitted once, as at the job's end
        assert r["status"] == "resubmitted"
        assert f"Error: {error_type} - {message}" in out.getvalue()
        assert len(_submissions(slurm_log())) == 1
    else:
        assert r["status"] == "failed"
        assert r["error_message"] == message
        assert "sbatch" not in slurm_log()


def test_oom_kill_seen_while_running_gets_one_memory_resubmission(tracked):
    """One monitoring cycle (squeue: RUNNING), then a later status check (squeue: the job CANCELLED,
    its resubmission PENDING): the memory fix is submitted exactly once and nothing else is."""
    mgr, add, row, canceled, slurm_log = tracked
    calc_id = add(_long(" Killed By Signal: 9\n"))
    _quiet(mgr.run_monitoring_cycle)
    _quiet(mgr.check_queue_status)
    assert canceled == [JOB]
    (submitted,) = _submissions(slurm_log())
    r = row(calc_id)
    assert (r["status"], r["error_type"]) == ("resubmitted", "memory_error")
    with sqlite3.connect(mgr.db_path) as con:
        new = con.execute("SELECT status FROM calculations WHERE slurm_job_id=?", (NEW_JOB,)).fetchall()
    assert new == [("submitted",)]
    script = Path(submitted.split()[-1]).read_text()
    # the fix raised the job's memory request (job_script: --mem-per-cpu=5G)
    assert "#SBATCH --mem-per-cpu=" in script and "#SBATCH --mem-per-cpu=5G\n" not in script


def test_early_failure_callback_mode_recovers_an_oom_kill(tmp_path):
    """The job scripts' callback (`manager.py --callback-mode early_failure`) as a subprocess, with SLURM
    stubs: the real scancel path, then the same memory recovery."""
    bindir = tmp_path / "fakebin"
    bindir.mkdir()
    log = tmp_path / "slurm.log"
    stubs = {
        "squeue": f"case \"$*\" in *%Z*) echo '{JOB}|RUNNING|||||||||||{tmp_path / 'work'}||(null)|case'; exit;; esac; "
                  f"echo 'JOBID,STATE,START'; echo '{JOB},RUNNING,2026-01-01T00:00:00'",
        "sacct": "echo RUNNING",
        "scancel": f'echo "scancel $*" >> {log}',
        "sbatch": f'echo "sbatch $*" >> {log}; echo "Submitted batch job {NEW_JOB}"',
        # as above: scontrol, so that MACE knows SLURM is here (common §5.3 b)
        "scontrol": "echo 'scontrol: error: Unable to contact slurm controller' >&2; exit 1",
    }
    for name, body in stubs.items():
        (bindir / name).write_text("#!/bin/bash\n" + body + "\n")
        (bindir / name).chmod(0o755)
    work = tmp_path / "work"
    work.mkdir()
    (work / "case.d12").write_text("case\nCRYSTAL\n")
    job_script(work, "1-00:00:00", name="case")
    out = _write(work, "case.out", _long(" Killed By Signal: 9\n"))
    from mace.database.materials import MaterialDatabase
    db = MaterialDatabase(str(work / "materials.db"))
    db.create_material("case", "Si")
    calc_id = db.create_calculation("case", "SP", input_file=str(work / "case.d12"), work_dir=str(work))
    db.update_calculation_status(calc_id, "running", slurm_job_id=JOB, output_file=str(out))
    started = (datetime.now() - timedelta(minutes=30)).isoformat()
    with sqlite3.connect(work / "materials.db") as con:
        con.execute("UPDATE calculations SET started_at=? WHERE calc_id=?", (started, calc_id))
    env = dict(os.environ)
    env["PATH"] = f"{bindir}{os.pathsep}{env['PATH']}"
    env["MACE_NO_BANNER"] = "1"
    for var in ("MACE_CONTEXT_DIR", "MACE_WORKFLOW_ID", "MACE_ISOLATION_MODE", "SLURM_JOB_ID",
                "MACE_HOME", "PYTHONPATH", "COLORTERM", "TERM", "NO_COLOR"):
        env.pop(var, None)
    env["PYTHONPATH"] = str(REPO_ROOT)      # as the job scripts' callback has it
    r = subprocess.run([sys.executable, str(MANAGER_PY), "--db-path", str(work / "materials.db"),
                        "--callback-mode", "early_failure"], cwd=str(work), env=env,
                       capture_output=True, text=True, timeout=180)
    text = r.stdout + r.stderr
    assert r.returncode == 0, text
    slurm = log.read_text()
    assert f"scancel {JOB}" in slurm, text
    assert len(_submissions(slurm)) == 1, slurm
    with sqlite3.connect(work / "materials.db") as con:
        row = con.execute("SELECT status, error_type FROM calculations WHERE calc_id=?", (calc_id,)).fetchone()
    assert row == ("resubmitted", "memory_error"), text


def test_a_clean_running_job_is_left_alone(tracked):
    mgr, add, row, canceled, slurm_log = tracked
    calc_id = add(OPT_RUNNING_TAIL, calc_type="OPT")
    _quiet(mgr.check_early_job_failure)
    assert canceled == []
    assert row(calc_id)["status"] == "running"
    assert slurm_log() == ""


# --- 5. the report and the buckets on the row files ---------------------------------------------------
# Measured by P7-A on the W13 tip and recorded in P7_PARITY/p7a_extra.tsv.xz (columns d_type, d_status,
# d_recoverable, bucket): the detector's (error_type, status, recoverable) and categorize_output_file's
# bucket for each tracked row-2, -3, -4 and -6 output.
ROW_FILES = [
    # row 2: CRYSTAL's normal last line, no "TOTAL CPU TIME" line. Before: report "ongoing"/"incomplete",
    # bucket "ongoing"; after: finished. V2: each file's last line is " EEEEEEEEEE TERMINATION  DATE ...",
    # with no error line, no "OPT END" and no "    TOTAL CPU TIME ="; the complete* bucket is
    # determine_completed_subtype's type for it (a QHA run: the EQUATION OF STATE banner; ECHG/PATO: the
    # charge-density run; the rest: an SCF that ended, "== SCF ENDED").
    ("examples/gui/outputs/Si_sp.out", (None, "completed", None), "completesp"),
    ("tests/data/hpcc_116/mechanics/dia_qha_full.out", (None, "completed", None), "completeqha"),
    ("tests/fixtures/gui_parity/mgo_dens/mgo_dens.out", (None, "completed", None), "completecharge_potential"),
    ("tests/fixtures/gui_parity/mgo_echg.out", (None, "completed", None), "completecharge_potential"),
    ("tests/fixtures/gui_parity/mgo_pato/mgo_pato.out", (None, "completed", None), "completecharge_potential"),
    ("tests/fixtures/phonopy_crystal/NaCl/parent.out", (None, "completed", None), "completesp"),
    ("tests/fixtures/phonopy_crystal/Si/parent.out", (None, "completed", None), "completesp"),
    # row 3: MPI abort with no listed message. Before: ("system_error", "error", False) from the runtime
    # class's "abort(1) on node" line; after: the job monitor's answer (MONITOR below: unknown_error, not in
    # RECOVERABLE_ERRORS). The bucket is unchanged.
    ("tests/data/charged_runs/box_not_neutral_pcrystal.out", ("unknown_error", "error", False), "potential"),
    ("tests/data/charged_runs/box_not_neutral_serial.out", ("unknown_error", "error", False), "potential"),
    # row 4: the trust radius fell to zero, then MPI_Abort. Before: ("system_error", "error", False); after:
    # the job monitor's trust-radius check (opt_restart.trust_radius_abort on the file's "UPDATED TRUST
    # RADIUS 0.000E+00" and Abort(1) lines) -> opt_trust_radius_error, which RECOVERABLE_ERRORS lists.
    ("tests/data/opt_restart/tqb_pto.out", ("opt_trust_radius_error", "error", True), "potential"),
    # row 6: HSE-type hybrid, odd-electron open-shell crash. Before: buckets "potential", "memory",
    # "potential" (the segfault / oom lines its ranks print); after: the table's screened_hybrid_odd class
    # (mace.recovery.screened_hybrid.odd_electron_crash: HSE functional, UNRESTRICTED OPEN SHELL, an odd
    # "N. OF ELECTRONS PER CELL", DIIS NaN or killed ranks), checked before the memory lines.
    ("tests/data/charged_runs/odd_hse06_0d_crash.out",
     ("screened_hybrid_odd_error", "error", False), "screened_hybrid_odd"),
    ("tests/data/charged_runs/odd_hsesol3c_0d_crash.out",
     ("screened_hybrid_odd_error", "error", False), "screened_hybrid_odd"),
    ("tests/data/charged_runs/odd_hsesol3c_3d_crash.out",
     ("screened_hybrid_odd_error", "error", False), "screened_hybrid_odd"),
]


@pytest.fixture
def detector(tmp_path):
    from mace.codes.crystal.recovery.detector import CrystalErrorDetector
    return CrystalErrorDetector(base_dir=str(tmp_path), db_path=str(tmp_path / "x.db"),
                                enable_tracking=False)


@pytest.mark.parametrize("rel, report, bucket", ROW_FILES, ids=[Path(r).name for r, _, _ in ROW_FILES])
def test_report_and_bucket_of_each_row_file(detector, rel, report, bucket):
    from mace.codes.crystal.classify import categorize_output_file
    path = REPO_ROOT / rel
    found = _quiet(detector.analyze_output_file, path)
    assert (found["error_type"], found["status"], found["recoverable"]) == report
    assert _quiet(categorize_output_file, path)[0] == bucket


# The job monitor on the same files (P7_PARITY/p7a_extra.tsv.xz, columns m_type and m_msg). Since row 2 it
# never asks this for the two row-2 files: their bucket is complete* (test below).
MONITOR = [
    ("examples/gui/outputs/Si_sp.out", "unknown_error", "Calculation failed with unknown error"),
    ("tests/data/hpcc_116/mechanics/dia_qha_full.out", "unknown_error",
     "Calculation failed with unknown error"),
    ("tests/data/charged_runs/box_not_neutral_pcrystal.out", "unknown_error",
     "CRYSTAL stopped with MPI_Abort and printed no error"),
    ("tests/data/charged_runs/box_not_neutral_serial.out", "unknown_error",
     "CRYSTAL: ERROR **** INPBAS **** UNIT CELL NOT NEUTRAL"),
    ("tests/data/opt_restart/tqb_pto.out", "opt_trust_radius_error", "optimization step collapsed"),
    ("tests/data/charged_runs/odd_hse06_0d_crash.out", "screened_hybrid_odd_error", "HSE06 (HSE-type"),
    ("tests/data/charged_runs/odd_hsesol3c_0d_crash.out", "screened_hybrid_odd_error", "HSEsol (HSE-type"),
]


@pytest.mark.parametrize("rel, error_type, start", MONITOR, ids=[Path(r).name for r, _, _ in MONITOR])
def test_job_monitor_on_row_files(bare_mgr, rel, error_type, start):
    got_type, message = _quiet(bare_mgr.analyze_calculation_error, {"output_file": str(REPO_ROOT / rel)})
    assert got_type == error_type
    assert message.startswith(start), message


# Row 2 (gate A7, round 28): the job monitor records a run that reached CRYSTAL's normal last line as
# completed (before: failed, "Calculation failed with unknown error"), so its results are stored.
@pytest.mark.parametrize("rel", ["tests/data/hpcc_116/mechanics/dia_qha_full.out", "examples/gui/outputs/Si_sp.out"],
                         ids=lambda r: Path(r).name)
def test_job_monitor_records_a_normal_end_as_completed(tracked, monkeypatch, rel):
    mgr, add, row, canceled, slurm_log = tracked
    calc_id = add((REPO_ROOT / rel).read_text(errors="replace"))
    done = []
    monkeypatch.setattr(mgr, "handle_completed_calculation", lambda cid: done.append(cid))
    monkeypatch.setattr(mgr, "handle_failed_calculation", lambda cid, state: done.append(("failed", cid)))
    _quiet(mgr.check_completed_or_failed_job, mgr.db.get_calculation(calc_id), slurm_state="COMPLETED")
    assert done == [calc_id]
    assert row(calc_id)["status"] == "completed"


# Rows 3 and 4 (gate A7, round 28): the report gives the job monitor's answer, in its words.
@pytest.mark.parametrize("rel", ["tests/data/charged_runs/box_not_neutral_pcrystal.out",
                                 "tests/data/charged_runs/box_not_neutral_serial.out",
                                 "tests/data/opt_restart/tqb_pto.out"], ids=Path)
def test_report_gives_the_job_monitors_answer(detector, bare_mgr, rel):
    path = REPO_ROOT / rel
    found = _quiet(detector.analyze_output_file, path)
    got_type, message = _quiet(bare_mgr.analyze_calculation_error, {"output_file": str(path)})
    assert found["error_type"] == got_type
    assert found["recoverable"] is (got_type in bare_mgr.RECOVERABLE_ERRORS)
    assert message in found["recovery_hints"] + [d.get("line") for d in found["error_details"]]


# Row 6 (gate A7, round 28): the folders of `mace completion` and the GUI's failed list follow the same
# check, and both say to change the functional, never to add memory.
ODD_FILES = ["tests/data/charged_runs/odd_hse06_0d_crash.out", "tests/data/charged_runs/odd_hsesol3c_0d_crash.out",
             "tests/data/charged_runs/odd_hsesol3c_3d_crash.out"]


def test_odd_electron_crash_folder_and_gui_hint_agree(tmp_path, monkeypatch, bare_mgr):
    from mace.codes.crystal import classify as C
    from mace.gui import batch
    root = tmp_path / "runs"
    root.mkdir()
    for rel in ODD_FILES:
        (root / Path(rel).name).write_bytes((REPO_ROOT / rel).read_bytes())
    # mace completion: one bucket, one folder of that name
    buckets = C.initialize_buckets()
    for p in sorted(root.glob("*.out")):
        bucket, stem = _quiet(C.categorize_output_file, p)
        buckets[bucket].append(stem)
    assert sorted(buckets["screened_hybrid_odd"]) == sorted(Path(r).stem for r in ODD_FILES)
    assert "change the functional" in C.ERROR_DESCRIPTIONS["screened_hybrid_odd"]
    monkeypatch.chdir(root)
    _quiet(C.organize_files, buckets, target_dir="sorted", extensions=[".out"])
    folder = root / "sorted" / "screened_hybrid_odd"
    assert sorted(p.name for p in folder.iterdir()) == sorted(Path(r).name for r in ODD_FILES)
    # the GUI's failed list: the same bucket, and the hint says to change the functional, not more memory
    rows = batch.scan(tmp_path, folder, "failed", None, False)["rows"]
    assert {r["bucket"] for r in rows} == {"screened_hybrid_odd"} and len(rows) == len(ODD_FILES)
    assert all("change the functional" in r["why_not"] and "more memory won't help" in r["why_not"]
               for r in rows)
    # the job monitor's answer for the same files: not recoverable, never more memory
    for rel in ODD_FILES:
        got_type, _ = _quiet(bare_mgr.analyze_calculation_error, {"output_file": str(REPO_ROOT / rel)})
        assert got_type == "screened_hybrid_odd_error" and got_type not in bare_mgr.RECOVERABLE_ERRORS


# --- 6. where the table and the early-failure list live -----------------------------------------------
def _tree():
    return ast.parse(MANAGER_PY.read_text())


def test_manager_reads_the_one_table():
    from mace.codes.crystal.recovery import crystal_errors as moved
    from mace.queue import manager as M
    assert M.crystal_errors is moved
    tree = _tree()
    binds = [n for n in tree.body if isinstance(n, ast.ImportFrom)
             and any((a.asname or a.name) == "crystal_errors" for a in n.names)]
    assert len(binds) == 1, [ast.dump(n) for n in binds]
    assert binds[0].module in ("mace.utils", "mace.codes.crystal.recovery")
    # no second, private pattern table: no other module-level import of the table under another name
    assert not [n for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))
                and n not in binds and "crystal_errors" in ast.dump(n)]


def _string_sequences(tree):
    for node in ast.walk(tree):
        if isinstance(node, (ast.List, ast.Tuple)) and node.elts and all(
                isinstance(e, ast.Constant) and isinstance(e.value, str) for e in node.elts):
            yield node, [e.value for e in node.elts]


def test_early_failure_list_is_one_literal_used_by_the_check():
    tree = _tree()
    found = [node for node, values in _string_sequences(tree) if values == EARLY_PATTERNS]
    assert len(found) == 1
    (literal,) = found
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "EnhancedCrystalQueueManager")
    check = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "is_job_failing_early")
    inside = any(n is literal for n in ast.walk(check))
    if not inside:
        # a module-level name bound to the literal, read inside the check
        owner = next(n for n in tree.body if isinstance(n, ast.Assign) and n.value is literal)
        (target,) = owner.targets
        assert any(isinstance(n, ast.Name) and n.id == target.id for n in ast.walk(check))


def test_mace_cli_help_runs_without_pythonpath(tmp_path):
    env = dict(os.environ)
    for var in ("PYTHONPATH", "MACE_CONTEXT_DIR", "MACE_WORKFLOW_ID", "MACE_HOME"):
        env.pop(var, None)
    env["MACE_NO_BANNER"] = "1"
    r = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "--help"], cwd=str(tmp_path),
                       env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]


# --- 7. the corpus out-of-memory kills (row 5) ---------------------------------------------------------
# Both files print "KILLED BY SIGNAL: 9" (crystal_errors' oom class -> memory_error) and "killed by
# signal" is one of the running-job check's lines.
CORPUS_OOM = [
    ("FAILED_QA/3_dia3_opt_killed_signal9_oom.out", "OPT"),
    ("FAILED_QA/T7_sp_killed_signal9_scf_converged.out", "SP"),
]


@pytest.mark.parametrize("name, calc_type", CORPUS_OOM, ids=[Path(n).name for n, _ in CORPUS_OOM])
def test_corpus_oom_kill_is_early_and_memory_at_the_end(bare_mgr, name, calc_type):
    out = find_data(name)
    assert _early(bare_mgr, Path(out), calc_type) is True
    got_type, message = _quiet(bare_mgr.analyze_calculation_error, {"output_file": str(out)})
    assert got_type == "memory_error"
    assert message == "Detected: KILLED BY SIGNAL: 9"


@pytest.mark.parametrize("name, calc_type", CORPUS_OOM, ids=[Path(n).name for n, _ in CORPUS_OOM])
def test_corpus_oom_kill_seen_while_running_gets_the_memory_fix(tracked, name, calc_type):
    # row 5: before, canceled as "early_failure" with no sbatch; after, the end-of-job answer
    # (memory_error, the corpus line "=   KILLED BY SIGNAL: 9 (Killed)") and one memory resubmission
    mgr, add, row, canceled, slurm_log = tracked
    calc_id = add(Path(find_data(name)).read_text(errors="replace"), calc_type=calc_type)
    _quiet(mgr.check_early_job_failure)
    assert canceled == [JOB]
    r = row(calc_id)
    assert (r["status"], r["error_type"]) == ("resubmitted", "memory_error")
    assert len(_submissions(slurm_log())) == 1
