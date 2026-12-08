"""U-280, U-287, U-279: the status lines of ``mace status`` and ``mace manager --status`` (UXR2-s row 13; S-21).

- ``mace status`` says once that it is ``mace monitor --status``, then prints the status.
- ``mace manager --status`` in a folder without ``materials.db``: "mace manager: no materials.db in this folder",
  exit status 2, the folder still empty (1.1.6 created ``materials.db`` and ``.queue_locks/`` and ended with 0).
- With a database: no ``.queue_locks/``, no start-up line ("Error recovery enabled", "Queue locking enabled"),
  the queue budget said once in one sentence (``budget.budget_sentence``).

Every case runs ``mace_cli`` as a subprocess, with no SLURM on the path.
"""
import subprocess
import sys

from helpers import MACE_CLI, REPO_ROOT, mace_env


def _env(tmp_path):
    env = mace_env(tmp_path, MACE_SITE_CONFIG="none", MACE_FOLDER_SETTINGS="none", USER="tester", COLUMNS="80",
                   PYTHONPATH=str(REPO_ROOT))
    for k in list(env):
        if k.startswith(("SLURM_", "MACE_WORKFLOW", "MACE_CONTEXT")):
            env.pop(k)
    return env


def _mace(tmp_path, cwd, *args):
    return subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *args], cwd=str(cwd), env=_env(tmp_path),
                          stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600)


def _make_db(tmp_path, folder):
    p = subprocess.run([sys.executable, "-c",
                        "from mace.database.materials import MaterialDatabase as D; D('materials.db')"],
                       cwd=str(folder), env=_env(tmp_path), capture_output=True, text=True, timeout=600)
    assert p.returncode == 0 and (folder / "materials.db").is_file(), p.stderr


def test_mace_status_says_once_what_it_is(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    p = _mace(tmp_path, work, "status")
    assert p.returncode == 0, p.stderr
    out = p.stdout + p.stderr
    assert out.count("mace status is mace monitor --status") == 1, out
    assert "merged into" not in out


def test_manager_status_without_a_database_creates_nothing(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    p = _mace(tmp_path, work, "manager", "--status")
    assert p.stderr.strip().splitlines()[-1] == "mace manager: no materials.db in this folder", p.stderr
    assert p.returncode == 2
    assert sorted(x.name for x in work.iterdir()) == []


def test_manager_status_with_a_database_makes_no_locks_and_says_the_budget_once(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    _make_db(tmp_path, work)
    p = _mace(tmp_path, work, "manager", "--status")
    out = p.stdout + p.stderr
    assert not (work / ".queue_locks").exists(), sorted(x.name for x in work.iterdir())
    assert "Error recovery enabled" not in out and "Queue locking enabled" not in out, out
    assert out.count("MACE keeps at most") == 1, out
    assert "Reserved Slots" not in out and "Queue budget:" not in out, out
