"""One question about resources for all steps, one about the advanced options (UXR2-z row 12, U-357; sentence S-36).

The planner asked three questions per step (resources, excluded nodes, SLURM directives) and three blocks of settings
(isolation, clean-up, queue); mace submit --progress interactive the same three per step and its queue block. Now
"Change resources or SLURM options for any step? [y/N]" is asked once (both commands), and the planner asks
"Advanced workflow options (isolation, clean-up, queue)? [y/N]" once; "y" asks today's questions in today's order.
Each case pipes answers through mace_cli with a fake sbatch first on PATH and "n" at "Execute workflow now?".
"""
import json
import os
import re
import shutil
import subprocess
import sys

from conftest import REPO_ROOT

CIF = REPO_ROOT / "tests" / "data" / "1_dia_opt_BULK_OPTGEOM_symm.cif"
DECK = REPO_ROOT / "tests" / "data" / "crystal17" / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.d12"
RESOURCES = "Change resources or SLURM options for any step? [y/N]:"
ADVANCED = "Advanced workflow options (isolation, clean-up, queue)? [y/N]:"
PER_STEP = ("Customize resources for", "Exclude specific nodes for", "Add custom SLURM directives for")
BLOCKS = ("Select isolation mode [1]:", "Select action [1]:", "Modify queue management settings? [y/N]:")
B = [""]


def _run(tmp_path, answers, args=("workflow", "--interactive"), deck=False):
    work = tmp_path / "work"
    work.mkdir()
    if deck:
        (work / "decks").mkdir()
        shutil.copy(DECK, work / "decks" / DECK.name)
    else:
        shutil.copy(CIF, work / CIF.name)
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "sbatch").write_text("#!/bin/sh\necho 'fake sbatch: nothing submitted' >&2\nexit 1\n")
    (fake / "sbatch").chmod(0o755)
    env = {k: v for k, v in os.environ.items() if k not in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME", "PYTHONPATH")}
    env.update(MACE_NO_BANNER="1", MACE_FOLDER_SETTINGS="none", PATH=f"{fake}{os.pathsep}{env.get('PATH', '')}")
    r = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), *args], cwd=work,
                       input="\n".join(answers) + "\n", capture_output=True, text=True, timeout=300, env=env)
    plans = sorted(work.rglob("workflow_plan_*.json"))
    return r, r.stdout + r.stderr, (json.loads(plans[-1].read_text()) if plans else None)


def _same(plan):
    """A plan without what differs between two runs (its time, its id and the paths that carry them)."""
    text = json.dumps({k: v for k, v in plan.items() if k not in ("created", "workflow_id", "scripts_directory")},
                      sort_keys=True)
    return json.loads(re.sub(r"workflow_\d{8}_\d{6}_[0-9a-f]+", "<id>", text).replace(str(plan.get("input_directory")),
                                                                                       "<dir>"))


def test_two_blank_lines_where_the_planner_asked_three_per_step_and_three_blocks(tmp_path):
    # input type, folder, template 3 (OPT SP BAND DOSS), keep it, the default CIF conversion; the resources question;
    # the three levels by Enter; the advanced options question; "n" at "Execute workflow now?"
    r, log, plan = _run(tmp_path, B * 5 + B + B * 3 + B + ["n"])
    assert r.returncode == 0 and plan, log[-3000:]
    assert log.count(RESOURCES) == 1 and log.count(ADVANCED) == 1, log[-4000:]
    for text in PER_STEP + BLOCKS:
        assert text not in log, (text, log[-4000:])
    assert (plan["isolation_mode"], plan["post_completion_action"]) == ("isolated", "keep")
    assert set(plan["queue_management"]) == {"max_jobs", "reserve_slots", "max_submit_batch", "max_recovery_attempts"}


def test_yes_to_both_asks_todays_questions_in_todays_order_and_plans_the_same(tmp_path):
    (tmp_path / "no").mkdir()
    (tmp_path / "yes").mkdir()
    _, _, plan_no = _run(tmp_path / "no", B * 5 + B + B * 3 + B + ["n"])
    # "y", OPT_1's three questions, each other step's level and three questions; "y", the three blocks
    r, log, plan_yes = _run(tmp_path / "yes", B * 5 + ["y"] + B * 3 + (B + B * 3) * 3 + ["y"] + B * 3 + ["n"])
    assert r.returncode == 0 and plan_yes, log[-3000:]
    asked = re.findall(r"(Customize resources for [A-Z]+|Exclude specific nodes for [A-Z]+|"
                       r"Add custom SLURM directives for [A-Z]+|Select isolation mode|Select action|"
                       r"Modify queue management settings)", log)
    steps = [f"{w} {t}" for t in ("OPT", "SP", "BAND", "DOSS")
             for w in ("Customize resources for", "Exclude specific nodes for", "Add custom SLURM directives for")]
    assert asked == steps + ["Select isolation mode", "Select action", "Modify queue management settings"], asked
    assert _same(plan_yes) == _same(plan_no)


def test_submit_progress_interactive_asks_one_resources_question_and_keeps_its_queue_block(tmp_path):
    # template 3 and keep it; the resources question; SP, BAND, DOSS by Enter at the level; the queue block as today
    r, log, plan = _run(tmp_path, B * 2 + B + B * 3 + B + ["n"] * 4,
                        args=("submit", "decks", "--progress", "interactive"), deck=True)
    assert plan and plan["workflow_sequence"] == ["OPT", "SP", "BAND", "DOSS"], log[-3000:]
    assert log.count(RESOURCES) == 1 and ADVANCED not in log, log[:4000]
    for text in PER_STEP:
        assert text not in log, (text, log[:4000])
    assert log.count("Modify queue management settings? [y/N]:") == 1, log[:4000]
