"""A plan that MACE did not write for this user starts only after a yes, wherever it lies, wherever it is started from and
whatever it names; a refused try leaves nothing behind."""
import json
import shutil

import pytest

from conftest import REPO_ROOT
from queue_budget_helpers import _mace, everything, sbatch_calls, setup
from test_queue_trust import terminal, workflow
from test_queue_trust_beside_other_files import also_runs, plan_of

LINE = "echo '#!/bin/bash --login' >"


def received(tmp, env, brings, ran):
    """A folder from someone else: decks, a plan at its top and, for ``script``, a job script the plan names."""
    root = tmp / "came"
    root.mkdir()
    file, _ = plan_of(root, dict(env, MACE_QUEUE_STATE_DIR=str(tmp / "theirs")))
    plan = json.loads(file.read_text())
    (root / "came.sh").write_text(also_runs((REPO_ROOT / "mace/submission/submitcrystal23.sh").read_text(), ran))
    for step in plan["step_configurations"].values():
        for script in step["slurm_config"]["scripts"].values():
            if brings == "script":
                script["source_script"] = str(root / "came.sh")
            elif brings == "replacement":
                script["customizations"] = [{"find": LINE, "replace": f"touch '{ran}'\n{LINE}"}]
            elif brings == "value":
                script["resources"]["walltime"] = f"1:00:00' >> $1.sh; touch '{ran}'; echo '"
    for p in list(root.iterdir()):
        if p.is_dir():
            shutil.rmtree(p)
    (root / "plan.json").write_text(json.dumps(plan))
    return root, root / "plan.json"


@pytest.mark.parametrize("brings", ["script", "replacement", "value", "nothing"])
@pytest.mark.parametrize("start", ["its folder", "an empty folder", "a folder of an own workflow"])
def test_a_plan_from_someone_else_runs_what_it_brings_only_after_a_yes(tmp_path, start, brings):
    fake, env = setup(tmp_path)
    ran, you = tmp_path / "ran", dict(env, MACE_QUEUE_STATE_DIR=str(tmp_path / "yours"))
    root, file = received(tmp_path, env, brings, ran)
    if start == "an empty folder":
        root = tmp_path / "mine"
        root.mkdir()
    elif start != "its folder":
        root, *_ = workflow(tmp_path, you)
    n = len(sbatch_calls(fake))
    before = everything(root)
    for _ in range(2):              # (the first refusal does not make the folder one's own)
        p = _mace(root, you, "workflow", "--execute", str(file))
        assert p.returncode == 1 and f"mace queue trust {file}" in p.stderr and "Traceback" not in p.stderr, p.stderr
    rc, out = terminal(root, you, "n", "workflow", "--execute", str(file))
    assert rc == 1 and out.count("Run it?") == 1, out
    assert not ran.exists() and len(sbatch_calls(fake)) == n and everything(root) == before
    assert _mace(root, you, "queue", "trust", str(file)).returncode == 0
    p = _mace(root, you, "workflow", "--execute", str(file))
    assert p.returncode == 0 and len(sbatch_calls(fake)) == n + 1, p.stdout + p.stderr
    assert ran.exists() == (brings != "nothing")


def test_a_plan_changed_after_the_yes_is_asked_about_again(tmp_path):
    fake, env = setup(tmp_path)
    ran, you = tmp_path / "ran", dict(env, MACE_QUEUE_STATE_DIR=str(tmp_path / "yours"))
    root, file = received(tmp_path, env, "script", ran)
    assert _mace(root, you, "queue", "trust", str(file)).returncode == 0
    file.write_text(file.read_text() + "\n")
    assert _mace(root, you, "workflow", "--execute", str(file)).returncode == 1 and not ran.exists()


@pytest.mark.parametrize("answer", [None, "n"])
def test_a_plan_refused_once_is_launched_by_the_same_command_after_the_folder_is_allowed(tmp_path, answer):
    """As one that an earlier MACE wrote and nobody started: no list names it."""
    fake, env = setup(tmp_path)
    root, you = tmp_path / "proj", dict(env, MACE_QUEUE_STATE_DIR=str(tmp_path / "yours"))
    root.mkdir()
    _, launch = plan_of(root, env)
    before = everything(root)
    if answer:
        assert terminal(root, you, answer, *launch)[0] == 1
    else:
        p = _mace(root, you, *launch)
        assert p.returncode == 1 and "an earlier MACE wrote it" in p.stdout + p.stderr, p.stdout + p.stderr
    assert not sbatch_calls(fake) and everything(root) == before
    assert _mace(root, you, "queue", "trust", str(root)).returncode == 0
    p = _mace(root, you, *launch)
    assert p.returncode == 0 and len(sbatch_calls(fake)) == 1, p.stdout + p.stderr
