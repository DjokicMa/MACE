"""The workflow planner's text (UXR2-z rows 1 to 4, U-353, U-354, U-356, U-358, U-361; sentence S-26).

Each case runs ``mace_cli workflow --interactive`` (or ``mace submit DIR --progress interactive``) with piped
answers in a folder that holds the diamond CIF (or deck), a fake ``sbatch`` first on PATH, and "n" at "Execute
workflow now?", so nothing is submitted.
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
MARK = re.compile(r"^(\[(i|OK|WARN|ERROR)\] ?|[i✓!✗] )")
EMOJI = re.compile("[☀-➿\U0001f300-\U0001faff]")

B = [""]
#: input type, folder, template 3 (OPT SP BAND DOSS), keep it, the default CIF conversion; the resources question;
#: SP_2, BAND_3 and DOSS_4: Enter at the level; the advanced options question; "n" at "Execute workflow now?"
DEFAULTS = B * 5 + B + B * 3 + B + ["n"]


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


def _lines(log):
    return [MARK.sub("", ln).rstrip() for ln in log.splitlines()]


def test_the_planners_steps_are_numbered_in_order(tmp_path):
    r, log, plan = _run(tmp_path, DEFAULTS)
    assert r.returncode == 0 and plan, log[-3000:]
    heads = [m.groups() for m in (re.match(r"^Step (\S+): (.+)$", ln) for ln in _lines(r.stdout)) if m]
    assert heads == [("1", "Input"), ("2", "Workflow sequence"), ("3", "CIF conversion"), ("4", "Steps"),
                     ("5", "Advanced options"), ("6", "Scripts and files")], heads
    first = _lines(r.stdout).index("Step 1: Input")
    intro = [ln.strip() for ln in _lines(r.stdout)[:first] if re.match(r"^  [1-7]\. ", ln)]
    assert [ln.split(":")[0] for ln in intro] == ["1. Input", "2. Workflow sequence", "3. CIF conversion",
                                                 "4. Steps", "5. Advanced options", "6. Scripts and files",
                                                 "7. Execute"], intro


def test_submit_progress_interactive_shows_the_headings_without_numbers(tmp_path):
    # template 3 and keep it; the resources question; SP_2, BAND_3, DOSS_4 as above; the queue as it is
    answers = B * 2 + B + B * 3 + B + ["n"] * 4
    r, log, plan = _run(tmp_path, answers, args=("submit", "decks", "--progress", "interactive"), deck=True)
    assert plan and plan["workflow_sequence"] == ["OPT", "SP", "BAND", "DOSS"], log[-3000:]
    lines = _lines(r.stdout)
    assert not [ln for ln in lines if re.match(r"^Step \S+: ", ln)], log[:4000]
    for title in ("Workflow sequence", "Steps", "Queue management", "Scripts and files"):
        assert title in lines, (title, log[:4000])


def test_the_closing_line_names_mace_workflow_execute(tmp_path):
    r, log, plan = _run(tmp_path, DEFAULTS)
    assert r.returncode == 0 and plan, log[-3000:]
    assert "workflow_planner.py" not in log
    assert re.search(r"Workflow plan saved\. Run it later: mace workflow --execute "
                     r"workflow_configs/workflow_plan_\S+\.json", log), log[-2000:]


def test_enter_at_a_level_question_takes_the_level_marked_default(tmp_path):
    r, log, plan = _run(tmp_path, DEFAULTS)
    assert r.returncode == 0 and plan, log[-3000:]
    steps = plan["step_configurations"]
    assert steps["SP_2"]["customization_level"] == 0
    assert steps["BAND_3"]["d3_config_mode"] == "basic" and steps["DOSS_4"]["d3_config_mode"] == "basic"
    assert "Select customization level (0-4) [0]: " in log and "Select customization level (1-3) [1]: " in log
    assert "0: Inherit all settings from the previous OPT (default)" in log and "1. Basic (default)" in log
    assert "3: Expert (every opt2d12 question)" in log and "3. Expert (every opt2d3 question)" in log
    assert ".py integration" not in log


def test_each_level_menu_stops_with_its_own_range(tmp_path):
    # template 4 (OPT, OPT2, SP): OPT2's menu is 0 to 3; three answers off it stop the plan
    (tmp_path / "opt").mkdir()
    r, log, plan = _run(tmp_path / "opt", ["", "", "4", "", ""] + B + ["9"] * 3)
    assert r.returncode == 2 and plan is None, log[-3000:]
    assert log.count("Enter a number from 0 to 3.") == 2, log[-3000:]
    assert ('3 answers in a row to "Select customization level (0-3) [0]:" were not a number from 0 to 3'
            in r.stderr), r.stderr
    # SP's menu is 0 to 4
    (tmp_path / "sp").mkdir()
    r, log, plan = _run(tmp_path / "sp", B * 5 + B + ["9"] * 3)
    assert r.returncode == 2 and plan is None, log[-3000:]
    assert ('3 answers in a row to "Select customization level (0-4) [0]:" were not a number from 0 to 4'
            in r.stderr), r.stderr


def test_the_planner_text_reads_as_written_for_a_person(tmp_path):
    r, log, plan = _run(tmp_path, DEFAULTS)
    assert r.returncode == 0 and plan, log[-3000:]
    lines = _lines(r.stdout)
    assert "Workflow planning for CRYSTAL, Quantum ESPRESSO and LAMMPS calculations" in lines
    # the templates keep their numbers; the text after each number is its steps
    for line in ("1: OPT", "2: OPT, SP", "3: OPT, SP, BAND, DOSS", "9: Custom (your own sequence)",
                 "10: OPT, SP, FREQ"):
        assert line in lines, (line, log[:3000])
    assert "Found 1 CIF file and 0 D12 files" in lines and "Total: 1 input file" in lines
    assert "      Setting up the job script templates..." in lines
    assert "submitcrystal23.sh..." not in log and "submit_prop.sh..." not in log
    assert "centralized MACE installation" not in log
    assert not EMOJI.findall(log), sorted(set(EMOJI.findall(log)))
    # no mark alone on a line, none doubled
    assert not [ln for ln in log.splitlines() if re.match(r"^\[(i|OK|WARN|ERROR)\]\s*$", ln)], log[:4000]
    assert not re.search(r"\[OK\]\s+✓", log)
