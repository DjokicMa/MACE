"""The workflow planner reads magnetic CIF files, counts its jobs and asks Magnetic order (MAG-SPEC §6.2, §6.5, §11.3,
§11.4), ``mace workflow --interactive`` as a subprocess with piped answers, in the plan-only form (the last answer
says no to running it).

- The input scan takes ``*.mcif`` beside ``*.cif`` (as ``mace convert --cif-dir`` and a workflow file's directory
  do): a folder holding NiO's type II magnetic CIF is planned, and its first step's deck carries ATOMSPIN.
- The summary before submission counts the jobs under "Total materials": one per structure and step.
- For a structure with an element that can carry a moment, Magnetic order is asked after the planner's defaults
  answer (or after "Use spin polarization?" answered yes), in CRYSTAL's list, as the rule for every structure.
  Enter ("Not set") gives the plan the same answers give without the question, with no "magnetic" in it. The
  other choices are listed as not available, and choosing one asks again: a workflow's first step converts each
  structure into one deck of its own folder, and an ordering is written into a folder of its own.
- Diamond is not asked; the two closing questions keep Enter = yes.
"""
import json
import os
import shutil
import subprocess
import sys

import pytest

from helpers import REPO_ROOT
from mace.magnetic import texts
from mace.workflow import planner
from test_mag_b_study import NIO_CIF

pytest.importorskip("ase", reason="mace convert reads CIF files with ASE")
pytest.importorskip("spglib", reason="the question reads the structure's elements with the converter's reader")

UX = REPO_ROOT / "tests" / "data" / "ux"
SUITE = REPO_ROOT / "examples" / "suite"
MCIF = REPO_ROOT / "tests" / "data" / "mcif" / "NiO_afm_R-3m.mcif"
PROMPT = "Select Magnetic order (1-6) [1]: "
#: CIF files in this folder; template 9 (custom) SP; the default CIF conversion
HEAD = ["", "", "9", "SP", "done", ""]
#: no resources changed; no advanced options; not executed now
TAIL = ["", "", "n"]


def _env(tmp_path):
    env = {k: v for k, v in os.environ.items() if k not in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME",
                                                            "PYTHONPATH")}
    env.update(MACE_NO_BANNER="1", MACE_SITE_CONFIG="none", MACE_FOLDER_SETTINGS="none", HOME=str(tmp_path / "home"),
               COLUMNS="80")
    return env


def _plan(tmp_path, files, answers, name="w"):
    """mace workflow --interactive in a folder of ``files``: (process, the folder)."""
    work = tmp_path / name
    work.mkdir()
    for f in files:
        if f == "NiO.cif":
            (work / f).write_text(NIO_CIF, encoding="utf-8")
        elif f.endswith(".mcif"):
            shutil.copyfile(MCIF, work / f)
        else:
            shutil.copyfile(next(SUITE.rglob(f)), work / f)
    (tmp_path / "home").mkdir(exist_ok=True)
    p = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "workflow", "--interactive"], cwd=str(work),
                       input="\n".join(answers) + "\n", capture_output=True, text=True, timeout=600,
                       env=_env(tmp_path))
    return p, work


def _plans(work):
    return sorted((work / "workflow_configs").glob("workflow_plan_*.json")) if (work / "workflow_configs").is_dir() \
        else []


def _launch(tmp_path, work, out):
    """The launch's conversion (executor.convert_cifs_with_config: one mace convert --batch run with the plan's
    settings) on the folder's structure files: the decks it writes, flat in the step folder."""
    p = subprocess.run([sys.executable, str(REPO_ROOT / "Crystal_d12" / "NewCifToD12.py"), "--batch",
                        "--options_file", str(work / "workflow_configs" / "cif_conversion_config.json"),
                        "--cif_dir", str(work), "--output_dir", str(out)],
                       capture_output=True, text=True, timeout=600, env=_env(tmp_path))
    assert p.returncode == 0, (p.stdout + p.stderr)[-3000:]
    return sorted(out.glob("*.d12"))


# --- the scan and the job count ------------------------------------------------------------------------------------

def test_a_folder_of_a_magnetic_cif_is_planned_and_its_first_deck_has_atomspin(tmp_path):
    p, work = _plan(tmp_path, ["NiO_afm_R-3m.mcif"], HEAD + TAIL)
    assert p.returncode == 0, (p.stdout + p.stderr)[-3000:]
    assert "Found 1 CIF file and 0 D12 files" in p.stdout, p.stdout[-3000:]
    assert PROMPT not in p.stdout                     # its own moments: nothing is asked
    (plan_file,) = _plans(work)
    plan = json.loads(plan_file.read_text())
    assert [os.path.basename(f) for f in plan["input_files"]["cif"]] == ["NiO_afm_R-3m.mcif"]
    (deck,) = _launch(tmp_path, work, tmp_path / "step_001_SP")
    assert "ATOMSPIN" in [x.strip() for x in deck.read_text().splitlines()]


#: template 9 SP, OPT, FREQ; the default CIF conversion; no resources changed; OPT's and FREQ's levels at Enter; no
#: advanced options; run it now: yes, then no at "Proceed with workflow execution?"
THREE = ["", "", "9", "SP", "OPT", "FREQ", "done", "", "", "", "", "", "y", "n"]


def test_the_summary_counts_the_jobs(tmp_path):
    p, _ = _plan(tmp_path, ["diamond_opt.cif", "EC_opt.cif"], THREE)
    assert p.returncode == 0, (p.stdout + p.stderr)[-3000:]
    lines = p.stdout.splitlines()
    i = next(k for k, x in enumerate(lines) if x.endswith("  Total materials: 2"))
    assert lines[i + 1].endswith("  Jobs: 6 (2 structures × 3 steps)"), lines[i - 3:i + 3]
    assert "Workflow execution canceled." in p.stdout


@pytest.mark.parametrize("n,steps,line", [(1, 1, "Jobs: 1 (1 structure × 1 step)"),
                                          (4, 3, "Jobs: 12 (4 structures × 3 steps)")])
def test_the_jobs_line(n, steps, line):
    assert planner._jobs_line(n, steps) == line


# --- the question -----------------------------------------------------------------------------------------------------

def test_the_question_follows_the_defaults_answer_and_enter_plans_as_before(tmp_path):
    p, work = _plan(tmp_path, ["NiO.cif"], HEAD + [""] + TAIL)
    assert p.returncode == 0, (p.stdout + p.stderr)[-3000:]
    out = p.stdout.splitlines()
    start = next(k for k, x in enumerate(out) if x.startswith("Use default CIF conversion settings?"))
    end = next(k for k, x in enumerate(out) if x.startswith(PROMPT))
    assert out[start:end] == (UX / "planner_nio_magnetic.txt").read_text(encoding="utf-8").splitlines()
    assert out[end].startswith(PROMPT + "[OK] CIF conversion config saved to: "), out[end]
    (plan_file,) = _plans(work)
    assert "magnetic" not in plan_file.read_text()
    cfg = (work / "workflow_configs" / "cif_conversion_config.json").read_text()
    assert "magnetic" not in cfg
    # the settings are the ones the same answers write for a structure that is not asked (diamond)
    q, other = _plan(tmp_path, ["diamond_opt.cif"], HEAD + TAIL, name="diamond")
    assert q.returncode == 0, (q.stdout + q.stderr)[-3000:]
    assert cfg == (other / "workflow_configs" / "cif_conversion_config.json").read_text()
    plan = json.loads(plan_file.read_text())
    again = json.loads(_plans(other)[0].read_text())
    assert plan["cif_conversion_config"] == again["cif_conversion_config"]
    # the two closing questions keep Enter = yes
    assert "Execute workflow now? [Y/n]: " in p.stdout


def test_a_structure_that_is_not_asked_plans_as_before(tmp_path):
    p, work = _plan(tmp_path, ["diamond_opt.cif"], HEAD + TAIL)
    assert p.returncode == 0, (p.stdout + p.stderr)[-3000:]
    assert PROMPT not in p.stdout and "can carry a magnetic moment" not in p.stdout
    assert len(_plans(work)) == 1


def test_ferromagnetic_is_taken_and_runs_as_one_ordering(tmp_path):
    p, work = _plan(tmp_path, ["NiO.cif"], HEAD + ["3", "n"] + TAIL)
    assert p.returncode == 0, (p.stdout + p.stderr)[-3000:]
    assert p.stdout.count(PROMPT) == 1, p.stdout[-3000:]
    (plan_file,) = _plans(work)
    plan = json.loads(plan_file.read_text())
    assert "magnetic" not in json.dumps(plan["cif_conversion_config"])
    assert plan["magnetic"]["structures"]["NiO"]["branches"] == {"1": "FM"}
    assert "magnetic_choice" not in plan["step_configurations"]["SP_1"]


def test_the_planner_lists_custom_as_one_structure_at_a_time(tmp_path):
    p, _ = _plan(tmp_path, ["NiO.cif"], HEAD + ["2"] + TAIL)
    assert texts.CUSTOM_FOLDER in p.stdout.splitlines(), p.stdout[-3000:]
    assert "(not available in a workflow yet)" not in p.stdout
    assert p.returncode == 0


#: the CIF conversion customized at level 2 (Advanced), then Enter for the method type, the functional group, the
#: functional, its D3, the basis set and "Use spin polarization?"
ADVANCED = ["", "", "9", "OPT", "done", "n", "2"] + [""] * 6


def test_the_custom_path_asks_after_spin_polarization(tmp_path):
    p, _ = _plan(tmp_path, ["NiO.cif"], ADVANCED + ["3"])
    out = p.stdout
    assert "Use spin polarization? [Y/n]: " in out, out[-3000:]
    assert out.index("Use spin polarization? [Y/n]: ") < out.index("can carry a magnetic moment") < out.index(PROMPT)
    after = out[out.index(PROMPT) + len(PROMPT):]
    assert after.startswith("Also write the nonmagnetic calculation?"), after[:2000]
