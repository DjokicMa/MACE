"""Commands given in a folder of the user's own about another folder. Fake SLURM; a harmless dummy script."""
import shutil

import pytest

from queue_budget_helpers import _mace, sbatch_calls, setup
from test_queue_trust import DECK, dummy
from test_queue_trust_beside_other_files import plan_of


def own_folder(tmp_path, env):
    mine = tmp_path / "mine"
    mine.mkdir()
    shutil.copy(DECK, mine / "dia.d12")
    assert _mace(mine, env, "submit", "--progress", "opt_sp", "dia.d12").returncode == 0
    return mine


@pytest.mark.parametrize("below", [False, True])
@pytest.mark.parametrize("route", [[], ["--track"]])
def test_an_own_folder_does_not_answer_for_one_elsewhere(tmp_path, route, below):
    fake, env = setup(tmp_path)
    mine = own_folder(tmp_path, env)
    came = (mine if below else tmp_path) / "came"
    came.mkdir()
    shutil.copy(DECK, came / "b.d12")
    dummy(came / "b.sh", tmp_path / "ran")
    n = len(sbatch_calls(fake))
    p = _mace(mine, env, "submit", *route, str(came / "b.d12"))
    assert p.returncode == 0 and len(sbatch_calls(fake)) == n + 1 and not (tmp_path / "ran").exists()
    assert ("Your MACE did not write b.sh" in p.stdout + p.stderr) == (not below), p.stdout + p.stderr


def test_an_own_plan_starts_from_another_folder_too(tmp_path):
    fake, env = setup(tmp_path)
    mine = own_folder(tmp_path, env)
    file, _ = plan_of(mine, env)
    other = tmp_path / "other"
    other.mkdir()
    n = len(sbatch_calls(fake))
    p = _mace(other, env, "workflow", "--execute", str(file))
    assert p.returncode == 0 and len(sbatch_calls(fake)) == n + 1, p.stdout + p.stderr
