"""FIX3-P456a: a completion step whose Python lacks a module error recovery imports (PyYAML: mace/recovery/recovery.py
imports yaml at its top) says so once, in one plain sentence that names the module and what stops working, and goes
on recording the run.

Through the job's own callback (``mace/queue/manager.py --callback-mode completion``, as the job script runs it) in a
subprocess whose ``sitecustomize.py`` makes ``import yaml`` fail (``sys.modules["yaml"] = None``), as on a site whose
Python modules carry no PyYAML; the same callback with PyYAML present still enables recovery as before.
"""
import subprocess
import sys

import pytest

from conftest import REPO_ROOT
from helpers import mace_env

SENTENCE = ("mace: error recovery is off for this completion step: its Python cannot import yaml (PyYAML), so a "
            "failed run is recorded but not fixed and resubmitted automatically (site key [modules] python)")


def _callback(tmp, block_yaml):
    custom = tmp / "sitecustom"
    custom.mkdir()
    if block_yaml:
        (custom / "sitecustomize.py").write_text('import sys\nsys.modules["yaml"] = None\n')
    env = mace_env(tmp, PYTHONPATH=f"{custom}:{REPO_ROOT}", MACE_HOME=str(REPO_ROOT), MACE_SITE_CONFIG="none",
                   MACE_FOLDER_SETTINGS="none")
    for k in list(env):
        if k.startswith(("SLURM_", "MACE_WORKFLOW")):
            env.pop(k)
    p = subprocess.run([sys.executable, str(REPO_ROOT / "mace" / "queue" / "manager.py"), "--callback-mode",
                        "completion", "--db-path", str(tmp / "materials.db")], cwd=str(tmp), env=env,
                       stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600)
    return p, p.stdout + p.stderr


def test_a_missing_pyyaml_is_said_once_plainly(tmp_path):
    p, out = _callback(tmp_path, True)
    assert out.count(SENTENCE) == 1, out[-3000:]
    assert "Error recovery disabled" not in out and "ErrorRecoveryEngine" not in out, out[-3000:]
    assert "Traceback" not in out, out[-3000:]


SENTENCE_RUN = ("mace: error recovery is off for this run: its Python cannot import yaml (PyYAML), so a failed run "
                "is recorded but not fixed and resubmitted automatically (site key [modules] python)")


def test_a_manager_a_command_builds_names_the_run_not_a_completion_step(tmp_path):
    """Two managers built in one Python as ``mace submit --track`` builds one (tracking and recovery on; no
    callback mode): the sentence once, naming the run."""
    custom = tmp_path / "sitecustom"
    custom.mkdir()
    (custom / "sitecustomize.py").write_text('import sys\nsys.modules["yaml"] = None\n')
    env = mace_env(tmp_path, PYTHONPATH=f"{custom}:{REPO_ROOT}", MACE_HOME=str(REPO_ROOT), MACE_SITE_CONFIG="none",
                   MACE_FOLDER_SETTINGS="none")
    for k in list(env):
        if k.startswith(("SLURM_", "MACE_WORKFLOW")):
            env.pop(k)
    code = ("import os\nfrom mace.queue.manager import EnhancedCrystalQueueManager as M\n"
            "for _ in range(2):\n"
            "    M(d12_dir=os.getcwd(), enable_tracking=True, organize_outputs=False, db_path='materials.db')\n")
    p = subprocess.run([sys.executable, "-c", code], cwd=str(tmp_path), env=env, stdin=subprocess.DEVNULL,
                       capture_output=True, text=True, timeout=600)
    out = p.stdout + p.stderr
    assert p.returncode == 0, out[-3000:]
    assert out.count(SENTENCE_RUN) == 1, out[-3000:]
    assert "completion step" not in out, out[-3000:]


def test_with_pyyaml_recovery_is_enabled_as_before(tmp_path):
    pytest.importorskip("yaml")
    p, out = _callback(tmp_path, False)
    assert "Error recovery enabled with max" in out, out[-3000:]
    assert SENTENCE not in out
