"""U-282, U-041 (the CLI half): ``mace cluster``'s texts.

- "Your jobs: 0 running · 0 pending (limits: 520 running, 1,000 submitted)": the two numbers are SLURM's
  MaxJobs and MaxSubmit, named (the base: "(of 520 / 1,000)");
- the fairshare to two decimals, every account on one line ("Fairshare: 0.23 (acct1), 1.00 (acct2)"; the base
  printed one line per account with six decimals);
- ``mace cluster fit``'s request with real plurals ("1 core on 1 node", not "1 cores on 1 node(s)");
- the queue-wait line (``mace cluster job`` and the GUI's Job view): "Queue wait: SLURM has no start estimate
  yet" with SLURM's reason in a parenthesis only when it gives one (not for "None", "(null)" or nothing).

The CLI cases run ``mace_cli cluster`` under the cluster tests' fake SLURM (tests/cluster/cluster_fixtures.py).
"""
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / "cluster"))
from cluster_fixtures import MACE_CLI, REPO_ROOT, fake, own_cache  # noqa: E402,F401  (own_cache: autouse)


def _mace(fs, *args):
    p = subprocess.run([sys.executable, str(MACE_CLI), *args], env=dict(fs.env), cwd=str(REPO_ROOT),
                       stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stdout + p.stderr
    return p.stdout


@pytest.fixture
def fs(tmp_path):
    return fake(tmp_path)


def test_overview_names_the_limits_and_prints_fairshare_once(fs):
    out = _mace(fs, "cluster")
    assert "Your jobs: 0 running · 0 pending (limits: 520 running, 1,000 submitted)" in out, out
    assert "Fairshare: 0.23 (acct1), 1.00 (acct2)" in out, out
    assert out.count("Fairshare") == 1, out


def test_fit_says_one_core_on_one_node(fs):
    out = _mace(fs, "cluster", "fit", "--cpus", "1", "--nodes", "1")
    assert "Request: 1 core on 1 node," in out, out


@pytest.mark.parametrize("reason", ["None", "(null)", "", None])
def test_queue_wait_without_a_reason(reason):
    from mace.cluster import totals
    q = totals.queue_wait({"state": "PENDING", "start": "N/A", "reason": reason}, 0.0)
    assert q["text"] == "Queue wait: SLURM has no start estimate yet", q


def test_queue_wait_with_slurms_reason():
    from mace.cluster import totals
    q = totals.queue_wait({"state": "PENDING", "start": "N/A", "reason": "Priority"}, 0.0)
    assert q["text"] == "Queue wait: SLURM has no start estimate yet (reason: Priority)", q
