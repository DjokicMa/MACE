"""Adapters for the listed-change pin P5-test-only (tests/data/listed_changes/P5-test-only.json).

Each takes the case's text first, as the loader calls them (tests/test_listed_changes.py).
"""
import subprocess
from pathlib import Path

from mace.recovery import slurm_limits


def recovery_verdict(text, returncode):
    """The walltime recovery's ``sbatch --test-only`` verdict (True accepted,
    False refused, None unknown) for SLURM's answer ``text`` (stderr) with
    exit code ``returncode``; a stub runner stands in for sbatch."""
    def runner(argv, cwd=None):
        return subprocess.CompletedProcess(argv, returncode, "", text)
    script = Path("/nonexistent-p5-test-only") / "job.sh"
    return slurm_limits.sbatch_test_only(script, "7-00:00:00", runner)[0]
