"""U-456 (the manager's line): a job the completion step makes is held only until the queue drain at the end of
the same step, which submits it two lines later; the manager says "  Queued: submitted at the end of this step"
and not "Held ... (queue budget full): it is submitted as queue slots free up" (the queue is not full). The stored
hold reason stays "budget".

A manager in its own Python under the fake SLURM, submitting one deck inside ``budget.deferred()`` (what the
completion step does, manager.py ``_run_callback_check_locked``).
"""
import json
import sqlite3
import subprocess
import sys

from conftest import REPO_ROOT
from queue_budget_helpers import OPT_D12, setup

CODE = """
import os
from pathlib import Path
from mace.queue import budget
from mace.queue.manager import EnhancedCrystalQueueManager as M
m = M(d12_dir=os.getcwd(), enable_tracking=True, organize_outputs=False, db_path="materials.db")
with budget.deferred():
    print("@calc", m.submit_calculation(Path("MgO_opt.d12")))
"""


def test_a_job_held_for_this_steps_drain_says_queued(tmp_path):
    fake, env = setup(tmp_path)
    work = tmp_path / "work"
    work.mkdir()
    (work / "MgO_opt.d12").write_text(OPT_D12)
    p = subprocess.run([sys.executable, "-c", CODE], cwd=str(work), env=dict(env, PYTHONPATH=str(REPO_ROOT)),
                       stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600)
    out = p.stdout + p.stderr
    assert p.returncode == 0 and "@calc MgO" in out, out
    assert "  Queued: submitted at the end of this step" in out.splitlines(), out
    assert "queue budget full" not in out and "as queue slots free up" not in out, out
    assert fake.calls("sbatch") == [], out
    with sqlite3.connect(work / "materials.db") as conn:
        (settings,) = conn.execute("SELECT settings_json FROM calculations").fetchone()
    assert json.loads(settings)["held_reason"] == "budget"
