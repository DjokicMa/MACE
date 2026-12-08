"""U-288, U-290 (the manager's lines): the job callback's log lines ("Enhanced QM: ...", "🔧 Attempting error
recovery ...", "🚀 Successfully resubmitted ...") are printed only in a job's completion step, whose output goes to
the job's output file; a command a user runs (a manual ``mace manager`` cycle, ``mace recover``) does not print
them. The cycle's and the callback's headings keep their lines without microseconds.

The manual cycle runs through ``mace_cli`` with a stub ``sbatch``; the other cases build a manager in their own
Python, once as a completion step (``budget.set_callback_mode("completion")``, what manager.main sets for
``--callback-mode completion``) and once as a command.
"""
import re
import subprocess
import sys

import pytest

from conftest import REPO_ROOT
from helpers import mace_env
from test_submit_progress_cli_e2e import OPT_D12

STAMP_US = re.compile(r"\d\d:\d\d:\d\d\.\d{6}")


@pytest.fixture
def stub_env(tmp_path):
    bindir = tmp_path / "fakebin"
    bindir.mkdir()
    (bindir / "sbatch").write_text(
        "#!/bin/bash\nn=$(cat \"$0.count\" 2>/dev/null || echo 0); n=$((n+1)); "
        "echo $n > \"$0.count\"; echo \"Submitted batch job 77$n\"\n")
    for tool in ("squeue", "sacct"):
        (bindir / tool).write_text("#!/bin/bash\nexit 0\n")
    for f in bindir.iterdir():
        f.chmod(0o755)
    env = mace_env(tmp_path, MACE_SITE_CONFIG="none", MACE_FOLDER_SETTINGS="none", USER="tester")
    env["PATH"] = f"{bindir}:{env['PATH']}"
    for k in list(env):
        if k.startswith(("SLURM_", "MACE_WORKFLOW", "MACE_CONTEXT")) or k in ("MACE_HOME", "PYTHONPATH"):
            env.pop(k)
    return env


def test_a_manual_cycle_prints_no_callback_log(tmp_path, stub_env):
    work = tmp_path / "work"
    work.mkdir()
    for name in ("MgO", "CaO"):
        (work / f"{name}_opt.d12").write_text(OPT_D12)
    p = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "--no-banner", "manager", "--d12-dir", ".",
                        "--max-jobs", "5", "--reserve", "0"], cwd=str(work), env=stub_env,
                       stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600)
    out = p.stdout + p.stderr
    assert p.returncode == 0, out
    assert "Enhanced QM:" not in out, out
    assert not STAMP_US.search(out), out
    assert re.search(r"=== Queue Monitoring Cycle - \d{4}-\d\d-\d\d \d\d:\d\d:\d\d ===", out), out


_RECOVERY = """
import os, sys
from pathlib import Path
from mace.queue import budget
if sys.argv[1] == "completion":
    budget.set_callback_mode("completion")
from mace.queue.manager import EnhancedCrystalQueueManager as M
m = M(d12_dir=os.getcwd(), enable_tracking=True, organize_outputs=False, db_path="materials.db")
_, _, _, _, calc_id = m._prepare_calculation(Path("MgO_opt.d12"))
class Engine:
    config = {}
    def attempt_recovery(self, calc, create_record=False):
        return None
m.error_recovery_engine = Engine()
m.enable_error_recovery = True
print("@ok", m.attempt_error_recovery(m.db.get_calculation(calc_id), "memory_error", "out of memory"))
"""


@pytest.mark.parametrize("mode", ["completion", "command"])
def test_the_log_lines_belong_to_the_completion_step(tmp_path, stub_env, mode):
    work = tmp_path / "work"
    work.mkdir()
    (work / "MgO_opt.d12").write_text(OPT_D12)
    env = dict(stub_env, PYTHONPATH=str(REPO_ROOT))
    p = subprocess.run([sys.executable, "-c", _RECOVERY, mode], cwd=str(work), env=env, stdin=subprocess.DEVNULL,
                       capture_output=True, text=True, timeout=600)
    out = p.stdout + p.stderr
    assert p.returncode == 0 and "@ok False" in out, out
    lines = ("Enhanced QM: extracted material_id=", "Enhanced QM: creating calculation record for",
             "Enhanced QM: created calc_id=", "🔧 Attempting error recovery for", "🔧 Recovery not successful for")
    for line in lines:
        assert (line in out) == (mode == "completion"), (line, out)
