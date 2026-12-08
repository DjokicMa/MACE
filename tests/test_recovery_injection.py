"""Failure injection for every recovery handler, through the job callback.

Each case is one failed job as the queue sees it: a job folder (the deck, the
failed .out, the job script submitcrystal23.sh writes), its row 'running' in
materials.db, and tests/fake_slurm.py saying the job has left the queue with
an end state. The real callback (manager.py --callback-mode status_check, run
by array_helpers.callback) classifies the output, runs the handler the
recovery configuration names for its error type and resubmits with sbatch.
The fake records sbatch only: it cannot run a CRYSTAL job script (the script
stops without SLURM_SUBMIT_DIR, then runs Pcrystal after `module load`).

Asserted per case: the error type recorded, the handler's own line in the
callback's output, the number of sbatch calls and what the resubmitted files
say. The test/ corpus has no output of most of these classes, so every output
is a constructed tail; each names where its line comes from.
"""
import re
import subprocess
from pathlib import Path

import pytest
import yaml

from array_helpers import SP_D12, callback, rows
from conftest import REPO_ROOT
from fake_slurm import FakeSlurm
from test_finalrun_loop import A_LOW, DECK as OPT_DECK, loop_output, unconverged_output

TEMPLATE = REPO_ROOT / "mace" / "submission" / "submitcrystal23.sh"
NAME = "inj"
JOB_ID = "12345"

# An SCF that ran out of cycles: SCF MAXCYCLE 2, FMIXING 30.
SCF_DECK = SP_D12.replace("SHRINK\n8 8\nEND\n", "SHRINK\n8 8\nMAXCYCLE\n2\nFMIXING\n30\nEND\n")
# An anisotropic k-mesh (IS = 0, then IS1 IS2 IS3).
SHRINK_DECK = SP_D12.replace("SHRINK\n8 8\n", "SHRINK\n0 8\n8 8 4\n")

# The start of a CRYSTAL SP output, cut off in its SCF (no TOTAL CPU TIME line).
HEAD = (" *******************************************************************************\n"
        " *                              CRYSTAL23                                       *\n"
        " *******************************************************************************\n"
        " TESTGEOM\n"
        " CRYSTAL - PROPERTIES OF THE CRYSTALLINE STATE\n"
        " CYC   0 ETOT(AU) -7.584899080477E+01 DETOT -7.58E+01 tst  0.00E+00 PX  1.00E+00\n"
        " CYC   1 ETOT(AU) -7.584899080511E+01 DETOT -3.40E-07 tst  1.20E-09 PX  1.00E+00\n")

# Tails. Sources of the lines:
# - "SCF ENDED - TOO MANY CYCLES": CRYSTAL's SCF stop as MACE records it
#   (Crystal_d12/d12_constants.py, graphene's FREQ at 100 cycles;
#   examples/gui/build_suite.py, "SCF ENDED - TOO MANY CYCLES at 200 cycles").
# - "DUE TO TIME LIMIT": SLURM's line in the job's -o log after a walltime
#   kill, measured on the HPCC (mace/queue/manager.py, _record_failure).
# - "ERROR **** INPBAS **** UNIT CELL NOT NEUTRAL": a serial CRYSTAL23 run of a
#   charged periodic deck (mace/queue/manager.py, analyze_calculation_error).
# - "ERROR: no writable scratch directory": the job script's own scratch guard
#   (mace/submission/submitcrystal23.sh; mace/recovery/opt_restart.py
#   SCRATCH_GUARD_ERROR).
# - "END OF DATA IN INPUT DECK": CRYSTAL's stop on a deck it read past the end
#   of (mace/submission/job_script_age.py, line 7).
# - "ANISOTROPIC SHRINKING FACTOR", "DISK QUOTA EXCEEDED": the lines of the
#   shrink and disk classes, alone (code/Check_Scripts/README.md;
#   tests/test_recovery_config.py's "Detected: DISK QUOTA EXCEEDED").
# - "KILLED BY SIGNAL: 9": mpirun's OOM kill, as in
#   tests/data/charged_runs/odd_hsesol3c_0d_crash.out line 368.
# - the optimizations: tests/test_finalrun_loop.py's outputs (the form of a
#   measured CRYSTAL23 FINALRUN loop, and MAXCYCLE reached without one).
SCF_OUT = HEAD + " == SCF ENDED - TOO MANY CYCLES      E(AU) -7.5848990805E+01 CYCLES   2\n"
TIMEOUT_OUT = HEAD + " CYC   2 ETOT(AU) -7.5848990805"
TIMEOUT_LOG = (f"slurmstepd: error: *** JOB {JOB_ID} ON node-001 CANCELLED AT 2026-11-02T03:04:05 "
               "DUE TO TIME LIMIT ***\n")
INPBAS_OUT = HEAD.split(" CYC")[0] + " ERROR **** INPBAS **** UNIT CELL NOT NEUTRAL\n"
SCRATCH_OUT = ('ERROR: no writable scratch directory on node-001 ($SCRATCH=""); tried: '
               '/mnt/scratch/tester /home/tester/job /tmp\n')
END_OF_DATA_OUT = HEAD.split(" CYC")[0] + " END OF DATA IN INPUT DECK\n"
SHRINK_OUT = HEAD.split(" CYC")[0] + " ANISOTROPIC SHRINKING FACTOR\n"
MEMORY_OUT = (HEAD + "\n===================================================================================\n"
              "=   BAD TERMINATION OF ONE OF YOUR APPLICATION PROCESSES\n"
              "=   RANK 3 PID 12345 RUNNING AT node-001\n"
              "=   KILLED BY SIGNAL: 9 (Killed)\n"
              "===================================================================================\n")
DISK_OUT = HEAD + " DISK QUOTA EXCEEDED\n"


def _mem(script_text):
    return re.search(r"#SBATCH --mem-per-cpu=(\S+)", script_text).group(1)


def _time(script_text):
    return re.search(r"#SBATCH -t (\S+)", script_text).group(1)


# case: (deck, .out, calc type, sacct state, error type, the handler's line (None: no
#        handler runs), sbatch calls)
CASES = {
    "scf_failed": (SCF_DECK, SCF_OUT, "SP", "FAILED", "convergence_error",
                   "Applying convergence fix for {cid}", 1),
    "walltime": (SP_D12, TIMEOUT_OUT, "SP", "TIMEOUT", "timeout_error",
                 "Applying timeout fix for {cid}", 1),
    "inpbas": (SP_D12, INPBAS_OUT, "SP", "FAILED", "unknown_error", None, 0),
    "empty_scratch": (SP_D12, SCRATCH_OUT, "SP", "FAILED", "scratch_error", None, 0),
    "end_of_data": (SP_D12, END_OF_DATA_OUT, "SP", "FAILED", "unknown_error", None, 0),
    "shrink": (SHRINK_DECK, SHRINK_OUT, "SP", "FAILED", "shrink_error",
               "Applying fixk.py fix for SHRINK error in {cid}", 1),
    "memory": (SP_D12, MEMORY_OUT, "SP", "FAILED", "memory_error", "Applying memory fix for {cid}", 1),
    "opt_unconverged": (OPT_DECK, unconverged_output(), "OPT", "FAILED", "opt_unconverged_error",
                        "Starting a fresh optimization from the best point for {cid}", 1),
    "finalrun_loop": (OPT_DECK, loop_output(), "OPT", "FAILED", "finalrun_loop",
                      "Restarting the looping optimization of {cid} with a tighter TOLINTEG", 1),
    "disk": (SP_D12, DISK_OUT, "SP", "FAILED", "disk_space_error", "Applying cleanup fix for {cid}", 1),
}

# The handler each recovering case reaches (recovery_config.yaml's handler of its error type).
HANDLER_OF = {"scf_failed": "convergence_handler", "walltime": "timeout_handler", "shrink": "fixk_handler",
              "memory": "memory_handler", "opt_unconverged": "opt_fresh_start_handler",
              "finalrun_loop": "finalrun_loop_handler", "disk": "cleanup_handler"}


def _failed_job(work, fake, case):
    """The job folder and its 'running' row; returns (database, calc id)."""
    deck, out, calc_type, *_ = CASES[case]
    (work / f"{NAME}.d12").write_text(deck)
    subprocess.run(["bash", str(TEMPLATE), NAME], cwd=str(work), env=fake.env, check=True,
                   capture_output=True, text=True, timeout=120)
    script = work / f"{NAME}.sh"
    if case == "walltime":
        # one day, so that twice that is still below the 7-day limit
        script.write_text(script.read_text().replace("#SBATCH -t 7-00:00:00", "#SBATCH -t 1-00:00:00"))
        (work / f"{NAME}-{JOB_ID}.o").write_text(TIMEOUT_LOG)
    (work / f"{NAME}.out").write_text(out)
    from mace.database.materials import MaterialDatabase
    db = work / "materials.db"
    mdb = MaterialDatabase(str(db))
    mdb.create_material(NAME, "C")
    cid = mdb.create_calculation(material_id=NAME, calc_type=calc_type, input_file=str(work / f"{NAME}.d12"),
                                 work_dir=str(work))
    mdb.update_calculation_status(cid, "running", slurm_job_id=JOB_ID)
    return db, cid


@pytest.mark.parametrize("case", sorted(CASES))
def test_injected_failure_reaches_its_handler(isolated_dir, tmp_path, case):
    deck, _, _, state, error_type, line, n_sbatch = CASES[case]
    if case == "shrink":
        # the SHRINK fix runs code/Check_Scripts/fixk.py with this interpreter, and fixk.py imports pandas
        try:
            import pandas  # noqa: F401
        except ImportError as e:
            pytest.skip(f"fixk.py needs pandas: {e}")
    work = isolated_dir
    fake = FakeSlurm(tmp_path / "fs", {"records": [], "sacct": {JOB_ID: [[JOB_ID, state]]}})
    db, cid = _failed_job(work, fake, case)
    template_script = (work / f"{NAME}.sh").read_text()
    home = tmp_path / "home"
    home.mkdir()
    p = callback(fake.env, work, db, mode="status_check", extra_env={"HOME": str(home), "USER": "tester"})
    out = p.stdout + p.stderr
    assert p.returncode == 0, out[-6000:]
    table = rows(db)
    parent = table[cid]
    assert parent["error_type"] == error_type, out[-6000:]
    if line:
        assert line.format(cid=cid) in out, out[-6000:]
    # submissions (the walltime cap asks `sbatch --test-only` first, which submits nothing)
    sbatch = [c for c in fake.calls("sbatch") if "--test-only" not in c["argv"]]
    assert len(sbatch) == n_sbatch, out[-6000:]
    new = [r for r in table.values() if r["calc_id"] != cid]
    if not n_sbatch:
        assert parent["status"] == "failed" and new == []
        assert f"Error type '{error_type}' is not recoverable for {cid}" in out, out[-6000:]
        assert (work / f"{NAME}.d12").read_text() == deck
        if case == "inpbas":
            assert parent["error_message"] == "CRYSTAL: ERROR **** INPBAS **** UNIT CELL NOT NEUTRAL"
        elif case == "empty_scratch":
            assert parent["error_message"] == SCRATCH_OUT.strip()
            # the class's no-recovery reason (crystal_errors.py)
            assert "not recoverable for %s: a person has to make a scratch or submit directory writable" % cid \
                in out
        else:
            # no class of crystal_errors.py names this line
            assert parent["error_message"] == "Calculation failed with unknown error"
        return
    (sb,) = sbatch
    assert parent["status"] == "resubmitted", out[-6000:]
    assert len(new) == 1 and new[0]["status"] == "submitted" and new[0]["slurm_job_id"] == "5000", new
    assert new[0]["job_script"] == sb["script"]
    submitted_deck = Path(new[0]["input_file"])
    if case == "scf_failed":
        # MAXCYCLE 2 + max_cycles_increase 1000 = 1002; FMIXING 30 - fmixing_adjustment 10 = 20
        # (mace/config/recovery_config.yaml, convergence_error)
        assert re.fullmatch(rf"{NAME}_recovery_\d{{8}}_\d{{6}}\.d12", submitted_deck.name)
        assert submitted_deck.read_text() == deck.replace("MAXCYCLE\n2\nFMIXING\n30\n", "MAXCYCLE\n1002\nFMIXING\n20\n")
        assert f"export JOB={submitted_deck.stem}" in sb["script_text"]
        assert (work / f"{NAME}.d12").read_text() == deck
    elif case == "shrink":
        # fixk.py: the line after IS = 0 becomes the smallest of IS1 IS2 IS3, three times
        assert re.fullmatch(rf"{NAME}_recovery_\d{{8}}_\d{{6}}\.d12", submitted_deck.name)
        assert submitted_deck.read_text() == deck.replace("SHRINK\n0 8\n8 8 4\n", "SHRINK\n0 8\n 4 4 4\n")
        assert f"export JOB={submitted_deck.stem}" in sb["script_text"]
    elif case in ("walltime", "memory"):
        # the deck as it was, with a bumped copy of the job's own script
        assert submitted_deck == work / f"{NAME}.d12" and submitted_deck.read_text() == deck
        assert re.fullmatch(rf"{NAME}_recovery_\d{{8}}_\d{{6}}\.sh", Path(sb["script"]).name)
        before = (work / f"{NAME}.sh").read_text()
        if case == "walltime":
            # 1 day x walltime_factor 2.0 (recovery_config.yaml, timeout_error)
            assert (_time(before), _time(sb["script_text"])) == ("1-00:00:00", "2-00:00:00")
            assert "Error: timeout_error - SLURM state TIMEOUT (walltime reached)" in out
        else:
            # 5G per cpu (the template) x memory_factor 1.5 = 7.5, whole GB: 7 (recovery_config.yaml)
            assert (_mem(before), _mem(sb["script_text"])) == ("5G", "7GB")
        assert sb["script_text"].replace(_mem(sb["script_text"]), _mem(before)).replace(
            _time(sb["script_text"]), _time(before)) == before
    elif case in ("opt_unconverged", "finalrun_loop"):
        # the same deck, from the lowest-energy point (tests/test_finalrun_loop.py's A_LOW), and the
        # job script that ran, as it was
        assert submitted_deck == work / f"{NAME}.d12"
        moved = deck.replace("\n5.43100000\n", f"\n{A_LOW:.8f}\n")
        if case == "finalrun_loop":
            # TOLINTEG one preset level up: Standard 7 7 7 7 14 -> Tight 8 8 8 9 24
            moved = moved.replace("TOLINTEG\n7 7 7 7 14\n", "TOLINTEG\n8 8 8 9 24\n")
            assert (work / f"{NAME}.d12.orig").read_text() == deck
            assert (work / f"{NAME}.out.finalrunloop1").is_file()
        else:
            assert (work / f"{NAME}.out.optabort1").is_file()
        assert submitted_deck.read_text() == moved
        assert sb["script"] == str(work / f"{NAME}.sh") and sb["script_text"] == template_script
    elif case == "disk":
        # nothing over 100 MB to remove: the same deck, its script from the template again
        assert submitted_deck == work / f"{NAME}.d12" and submitted_deck.read_text() == deck
        assert sb["script"] == str(work / f"{NAME}.sh")
        assert f"export JOB={NAME}" in sb["script_text"]
    else:
        raise AssertionError(case)


def test_every_handler_is_injected():
    """The cases reach every handler recovery_config.yaml names, each one through its own error type."""
    shipped = yaml.safe_load((REPO_ROOT / "mace" / "config" / "recovery_config.yaml").read_text())["error_recovery"]
    handlers = {entry["handler"] for entry in shipped.values()}
    assert handlers == {"fixk_handler", "memory_handler", "convergence_handler", "timeout_handler",
                        "opt_fresh_start_handler", "finalrun_loop_handler", "cleanup_handler"}
    assert set(HANDLER_OF.values()) == handlers
    for case, handler in HANDLER_OF.items():
        assert shipped[CASES[case][4]]["handler"] == handler, case
    assert {c for c in CASES if CASES[c][6]} == set(HANDLER_OF)
