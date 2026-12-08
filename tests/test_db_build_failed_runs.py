"""The folder build records a run that did not complete (round 145; DBV-SPEC §12.1 WO-4 (1), (4); FIX-P456c).

Marcus (round 145, verbatim): "Also the materials db currently only shows completed runs or at least QE failed runs
do not pop up there or are listed?"; "5 it was a mace run". Update from Folder… (``mace analyze --extract-properties
DIR --register``) skipped such a run: "Skipping …: a QE run that did not complete (failed), with no calculation
record", 0 calculations. Now it gives one ``failed`` row per run, with the class and the message the queue gives the
same output (one recorder for CRYSTAL, QE and LAMMPS), no values, the dates the output gives and
``settings_json.run_mode = "recorded"``; a second build does not record it twice; a rerun to its normal end leaves
the same row completed; ``mace database --action calculations --status failed`` and ``properties --calc-id`` say
why. Real outputs, the real CLI as a subprocess. Each expected class is read from the output's own line (V2)."""
import gzip
import json
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

from helpers import REPO_ROOT, mace_env

MACE_CLI = REPO_ROOT / "mace_cli"
DATA = REPO_ROOT / "tests" / "data"
F03 = DATA / "qe" / "F03_diamond_pbe_scf"                 # pw.x 7.4.1 SCF of diamond, JOB DONE. (PQ-H0)
F13A = DATA / "qe" / "F13a_scf_maxstep" / "F13a_scf_maxstep.pwo"     # SCF not converged (PQ-H0 F13a)
SOD10 = DATA / "lammps" / "hpcc" / "opt-SOD-boxrelax-maxiter10"      # HPCC: "Result: failed / MIN_MAXITER"
BOX = DATA / "charged_runs" / "box_not_neutral_serial.out"          # serial CRYSTAL23: UNIT CELL NOT NEUTRAL
UPF = '<UPF version="2.0.1">\n<PP_HEADER element="C" pseudo_type="NC" z_valence="4.0"/>\n</UPF>\n'


def _cli(tmp_path, *args, cwd):
    env = mace_env(tmp_path, USER="tester", OMP_NUM_THREADS="1")
    env.pop("PYTHONPATH", None)
    return subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *map(str, args)], cwd=str(cwd), env=env,
                          capture_output=True, text=True, timeout=600, stdin=subprocess.DEVNULL)


def _build(tmp_path, folder, *extra):
    r = _cli(tmp_path, "analyze", "--extract-properties", folder, "--db-path", folder / "materials.db",
             "--register", *extra, cwd=folder)
    r.text = r.stdout + r.stderr
    assert r.returncode == 0 and "Traceback" not in r.text, r.text[-4000:]
    return r


def _rows(folder):
    with sqlite3.connect(folder / "materials.db") as c:
        c.row_factory = sqlite3.Row
        return [dict(r) for r in c.execute("SELECT * FROM calculations ORDER BY calc_id")]


def _n_props(folder, null_only=False):
    with sqlite3.connect(folder / "materials.db") as c:
        q = "SELECT COUNT(*) FROM properties" + (" WHERE calc_id IS NULL" if null_only else "")
        return c.execute(q).fetchone()[0]


def _qe_failed(folder):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "pseudo").mkdir(exist_ok=True)
    (folder / "pseudo" / "C_std.upf").write_text(UPF)
    shutil.copyfile(F03 / "F03_diamond_pbe_scf.pwi", folder / "job.pwi")
    shutil.copyfile(F13A, folder / "job.pwo")


def _lammps_failed(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for f in SOD10.iterdir():
        if f.suffix == ".gz":
            (folder / f.stem).write_bytes(gzip.decompress(f.read_bytes()))
        elif f.name not in ("README.md", "stored.json"):
            shutil.copyfile(f, folder / f.name)


def test_a_failed_qe_run_is_recorded_once_and_completed_by_its_rerun(tmp_path):
    folder = tmp_path / "qe"
    _qe_failed(folder)
    assert "convergence NOT achieved after   3 iterations: stopping" in F13A.read_text()   # the output's own line
    r = _build(tmp_path, folder)
    assert "Skipping" not in r.text
    assert "   📝 QE run recorded as failed (SCF_NOT_CONVERGED): QE reported SCF_NOT_CONVERGED in job.pwo" in r.text
    rows = _rows(folder)
    assert len(rows) == 1
    row = rows[0]
    assert (row["status"], row["error_type"], row["code"]) == ("failed", "SCF_NOT_CONVERGED", "qe")
    assert row["error_message"] == "QE reported SCF_NOT_CONVERGED in job.pwo"
    assert json.loads(row["settings_json"])["run_mode"] == "recorded"
    assert _n_props(folder) == 0
    # the dates are the run's: F13a's "This run was terminated on:  14:46:36  30Oct2026"
    assert (row["completed_at"] or "").startswith("2026-10-30T14:46:36"), row["completed_at"]
    # a second build: the same row, never a second one
    _build(tmp_path, folder)
    assert [x["calc_id"] for x in _rows(folder)] == [row["calc_id"]]
    # the CLI says why
    c = _cli(tmp_path, "database", "--action", "calculations", "--status", "failed", "--db-path",
             folder / "materials.db", cwd=folder)
    assert c.returncode == 0, c.stdout + c.stderr
    assert "1 failed calculation" in c.stdout and row["calc_id"] in c.stdout
    assert "SCF_NOT_CONVERGED: QE reported SCF_NOT_CONVERGED in job.pwo" in [ln.strip() for ln in c.stdout.splitlines()]
    p = _cli(tmp_path, "database", "--action", "properties", "--calc-id", row["calc_id"], "--db-path",
             folder / "materials.db", cwd=folder)
    assert p.returncode == 0, p.stdout + p.stderr
    assert "Failed: SCF_NOT_CONVERGED. QE reported SCF_NOT_CONVERGED in job.pwo" in p.stdout
    # run again to its normal end (F03's output in its place): the same row, completed, with values
    shutil.copyfile(F03 / "F03_diamond_pbe_scf.pwo", folder / "job.pwo")
    _build(tmp_path, folder)
    rows = _rows(folder)
    assert [(x["calc_id"], x["status"], x["error_type"], x["error_message"]) for x in rows] == \
        [(row["calc_id"], "completed", None, None)]
    assert _n_props(folder) > 0


def test_a_failed_lammps_run_is_recorded(tmp_path):
    folder = tmp_path / "lmp"
    _lammps_failed(folder)
    assert "Result: failed / MIN_MAXITER" in (SOD10 / "README.md").read_text()
    r = _build(tmp_path, folder)
    rows = _rows(folder)
    assert len(rows) == 1 and rows[0]["status"] == "failed" and rows[0]["error_type"] == "MIN_MAXITER", rows
    assert rows[0]["error_message"] and rows[0]["code"] == "lammps"
    assert f"   📝 LAMMPS run recorded as failed (MIN_MAXITER): {rows[0]['error_message']}" in r.text
    assert json.loads(rows[0]["settings_json"])["run_mode"] == "recorded" and _n_props(folder) == 0


def test_a_failed_crystal_run_is_one_row_and_no_orphan_values(tmp_path):
    folder = tmp_path / "cry"
    folder.mkdir()
    shutil.copyfile(BOX, folder / "box.out")
    assert " ERROR **** INPBAS **** UNIT CELL NOT NEUTRAL" in BOX.read_text().splitlines()
    r = _build(tmp_path, folder)
    assert "   📝 CRYSTAL run recorded as failed (unknown_error): CRYSTAL: ERROR **** INPBAS **** UNIT CELL NOT " \
           "NEUTRAL" in r.text
    rows = _rows(folder)
    assert [(x["material_id"], x["status"], x["error_type"]) for x in rows] == [("box", "failed", "unknown_error")]
    assert rows[0]["error_message"] == "CRYSTAL: ERROR **** INPBAS **** UNIT CELL NOT NEUTRAL"
    # its date: "STARTING  DATE 02 10 2026 TIME 09:10:00.0"
    assert rows[0]["started_at"] == "2026-10-02T09:10:00"
    assert _n_props(folder) == 0 and _n_props(folder, null_only=True) == 0
    _build(tmp_path, folder)
    assert len(_rows(folder)) == 1 and _n_props(folder) == 0


def test_three_codes_in_one_folder_each_get_their_own_row(tmp_path):
    """The folder's only calculation is never taken for another output's record (``calc_for_output``'s last
    rule): each failed run of the folder is a row of its own."""
    folder = tmp_path / "mix"
    _qe_failed(folder)
    _lammps_failed(folder)
    shutil.copyfile(BOX, folder / "box.out")
    _build(tmp_path, folder)
    got = sorted((x["code"] or "crystal", x["status"], x["error_type"]) for x in _rows(folder))
    assert got == [("crystal", "failed", "unknown_error"), ("lammps", "failed", "MIN_MAXITER"),
                   ("qe", "failed", "SCF_NOT_CONVERGED")], got
    # the dry run lists them as runs it records
    d = _cli(tmp_path, "analyze", "--extract-properties", folder, "--db-path", tmp_path / "dry.db", "--register",
             "--dry-run", cwd=folder)
    assert d.returncode == 0, d.stdout + d.stderr
    assert "recorded as failed" in d.stdout and "with no calculation record" not in d.stdout


def test_an_output_with_no_verdict_is_recorded_only_when_it_is_not_fresh(tmp_path):
    """DBV-SPEC §4.6: an output changed in the last 60 minutes with no verdict may still be running: skipped with
    that reason; an older one is recorded, its message never empty."""
    import os
    import time
    folder = tmp_path / "qe"
    _qe_failed(folder)
    # the first 120 lines of a real pw.x stdout: no "JOB DONE.", no error: no verdict
    (folder / "job.pwo").write_text("".join((F03 / "F03_diamond_pbe_scf.pwo").read_text().splitlines(True)[:120]))
    r = _build(tmp_path, folder)
    assert "it may still be running" in r.text and _rows(folder) == []
    old = time.time() - 2 * 3600
    os.utime(folder / "job.pwo", (old, old))
    _build(tmp_path, folder)
    (row,) = _rows(folder)
    assert row["status"] == "failed" and row["error_type"] == "UNKNOWN_END" and row["error_message"], row


def test_an_output_whose_input_is_gone_is_skipped_with_the_reason(tmp_path):
    folder = tmp_path / "qe"
    _qe_failed(folder)
    (folder / "job.pwi").unlink()
    r = _build(tmp_path, folder)
    assert _rows(folder) == []
    assert "Skipping " + str(folder / "job.pwo") + ": no QE input beside it names the run" in r.text, r.text
