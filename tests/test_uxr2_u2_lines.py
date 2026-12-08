"""What the interactive commands print: `mace workflow --status` ends with the command the user reads, on one
line; the recovery engine's log lines ("Attempting recovery for ...", "Applying ... fix for ...") go to a job's
output file (the queue manager's callback) and not between `mace recover`'s own lines. Real `mace_cli`
subprocesses, tests/fake_slurm.py on PATH."""
import sqlite3

from fake_slurm import FakeSlurm
from test_recover_resubmits import _env, _ok, _recover, _seed
from test_workflow_spec_cli_e2e import _setup
from test_array_default_path_golden import _mace

LOG_LINES = ("Attempting recovery for calculation", "Applying memory fix for", "Applying convergence fix for")


def test_workflow_status_ends_with_the_status_command_on_one_line(tmp_path):
    out, deck, fake, env, root = _setup(tmp_path)
    r = _mace(root, env, "workflow", "--status")
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.splitlines()[-2:] == ["One workflow's steps per material: mace workflow --status <ID>",
                                          "All your jobs and their ETA: mace status"], r.stdout


def test_recover_prints_its_own_lines_not_the_engines_log(tmp_path):
    fake = FakeSlurm(tmp_path / "fs")
    env = _env(tmp_path, fake)
    w = tmp_path / "w"
    _seed(w, "oom_opt", job_id="12345")
    _seed(w, "scf", name="dia_sp", material="dia_sp", job_id="12346")
    dry = _ok(_recover(env, w, "--dry-run"))
    assert "fix: Memory increased from 5GB to 7GB" in dry, dry
    assert not [x for x in LOG_LINES if x in dry], dry
    out = _ok(_recover(env, w, "--yes"))
    assert "Resubmitted 2 of 2 calculation(s)." in out, out
    assert not [x for x in LOG_LINES if x in out], out
    assert len(fake.calls("sbatch")) == 2


def test_prepare_only_prints_its_own_lines_not_the_engines_log(tmp_path):
    env = _env(tmp_path, FakeSlurm(tmp_path / "fs"))
    w = tmp_path / "w"
    cid = _seed(w, "scf", name="dia_sp", job_id="12346")
    with sqlite3.connect(w / "materials.db") as con:     # the class the queue manager stored (the sweep reads it)
        con.execute("UPDATE calculations SET error_type = 'convergence_error' WHERE calc_id = ?", (cid,))
    out = _ok(_recover(env, w, "--action", "recover", "--prepare-only"))
    assert "Prepared recovery for 1 calculation(s)" in out, out
    assert "Increased MAXCYCLE from 1600 to 2600" in out, out
    assert not [x for x in LOG_LINES if x in out], out
