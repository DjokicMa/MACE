"""U-280 (the manager's half): the queue manager's start-up lines and its status-only constructor.

- ``EnhancedCrystalQueueManager(..., status_only=True)`` opens an existing database only
  (``MaterialDatabase.open_existing``: in a folder without one it raises ``FileNotFoundError`` and the folder
  stays empty); it makes no recovery engine and no lock manager, so no ``.queue_locks/`` appears, and it prints
  nothing.
- "Error recovery enabled ..." and "Queue locking enabled ..." are printed by a job's completion step
  (``manager.py --callback-mode completion``, whose output goes to the job's output file) and by no other
  process: a manager built by a command (here as ``mace submit --track`` builds one) prints neither.

Each case runs in its own Python (the start-up lines are a property of the process), with this tree first on
the path and no SLURM or workflow variables.
"""
import subprocess
import sys

import pytest

from conftest import REPO_ROOT
from helpers import mace_env

MANAGER = REPO_ROOT / "mace" / "queue" / "manager.py"
STARTUP = ("Error recovery enabled", "Queue locking enabled")


def _env(tmp):
    env = mace_env(tmp, PYTHONPATH=str(REPO_ROOT), MACE_HOME=str(REPO_ROOT), MACE_SITE_CONFIG="none",
                   MACE_FOLDER_SETTINGS="none", USER="tester")
    for k in list(env):
        if k.startswith(("SLURM_", "MACE_WORKFLOW", "MACE_CONTEXT")):
            env.pop(k)
    return env


def _py(tmp, cwd, code):
    p = subprocess.run([sys.executable, "-c", code], cwd=str(cwd), env=_env(tmp), stdin=subprocess.DEVNULL,
                       capture_output=True, text=True, timeout=600)
    return p, p.stdout + p.stderr


def _make_db(tmp, folder):
    p, out = _py(tmp, folder, "from mace.database.materials import MaterialDatabase as D; D('materials.db')")
    assert p.returncode == 0 and (folder / "materials.db").is_file(), out


def test_status_only_without_a_database_raises_and_creates_nothing(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    p, out = _py(tmp_path, empty,
                 "from mace.queue.manager import EnhancedCrystalQueueManager as M\n"
                 "try:\n    M(d12_dir='.', status_only=True)\nexcept FileNotFoundError:\n    print('@raised')\n")
    assert p.returncode == 0 and "@raised" in out, out
    assert sorted(x.name for x in empty.iterdir()) == [], out


def test_status_only_with_a_database_prints_nothing_and_makes_no_locks(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    _make_db(tmp_path, work)
    p, out = _py(tmp_path, work,
                 "import sys\n"
                 "from mace.queue.manager import EnhancedCrystalQueueManager as M\n"
                 "print('@start', flush=True); print('@start', file=sys.stderr, flush=True)\n"
                 "m = M(d12_dir='.', status_only=True)\n"
                 "print('@end', m.lock_manager is None, m.error_recovery_engine is None)\n"
                 "print('@end', file=sys.stderr)\n")
    assert p.returncode == 0, out
    assert p.stdout.split("@start\n", 1)[1] == "@end True True\n", out
    # the constructor's own stderr (an import's note, e.g. a Python without ASE, comes before @start)
    assert p.stderr.split("@start\n", 1)[1] == "@end\n", out
    assert not (work / ".queue_locks").exists()


def test_a_command_built_manager_prints_no_startup_lines(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    _make_db(tmp_path, work)
    p, out = _py(tmp_path, work,
                 "import os\nfrom mace.queue.manager import EnhancedCrystalQueueManager as M\n"
                 "m = M(d12_dir=os.getcwd(), enable_tracking=True, organize_outputs=False, db_path='materials.db')\n"
                 "print('@built', m.lock_manager is not None)\n")
    assert p.returncode == 0 and "@built True" in out, out
    for line in STARTUP:
        assert line not in out, out


def test_a_completion_step_prints_the_startup_lines_once(tmp_path):
    pytest.importorskip("yaml")              # recovery needs PyYAML (else the one sentence of FIX3-P456a)
    work = tmp_path / "work"
    work.mkdir()
    _make_db(tmp_path, work)
    env = _env(tmp_path)
    p = subprocess.run([sys.executable, str(MANAGER), "--callback-mode", "completion", "--db-path", "materials.db"],
                       cwd=str(work), env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600)
    out = p.stdout + p.stderr
    assert p.returncode == 0, out
    assert out.count("Error recovery enabled with max 3 attempts per job") == 1, out
    assert out.count("Queue locking enabled - lock directory: ") == 1, out
