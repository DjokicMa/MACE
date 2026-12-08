"""The workflow planner with another code's step (UXR2-z rows 5 and 7, U-359, U-362).

Each case runs ``mace_cli workflow --interactive`` with piped answers in a folder that holds water.cif and a site
file naming Quantum ESPRESSO and LAMMPS (so both are offered), a fake ``sbatch`` first on PATH, and "n" at "Execute
workflow now?", so nothing is submitted.
"""
import json
import os
import shutil
import subprocess
import sys

import pytest

from conftest import REPO_ROOT

WATER = REPO_ROOT / "tests" / "data" / "mixed" / "smoke-water" / "water.cif"


def _plan(tmp_path, answers):
    pytest.importorskip("ase")
    work = tmp_path / "work"
    work.mkdir()
    shutil.copy(WATER, work / "water.cif")
    (tmp_path / "site.toml").write_text('[qe]\npw = "pw.x"\n\n[lammps]\nlmp = "lmp"\n')
    (tmp_path / "home").mkdir()
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "sbatch").write_text("#!/bin/sh\necho 'fake sbatch: nothing submitted' >&2\nexit 1\n")
    (fake / "sbatch").chmod(0o755)
    env = {k: v for k, v in os.environ.items() if k not in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME", "PYTHONPATH")}
    env.update(MACE_SITE_CONFIG=str(tmp_path / "site.toml"), MACE_FOLDER_SETTINGS="none", MACE_NO_BANNER="1",
               HOME=str(tmp_path / "home"), PATH=f"{fake}{os.pathsep}{env.get('PATH', '')}")
    r = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "workflow", "--interactive"], cwd=work,
                       input="\n".join(answers) + "\n", capture_output=True, text=True, timeout=600, env=env)
    plans = sorted((work / "workflow_configs").glob("workflow_plan_*.json"))
    return r, r.stdout + r.stderr, (json.loads(plans[-1].read_text()) if plans else None), work


#: CIF input; template 9 (custom) MD, OPT, SP; the resources question; MD (LAMMPS, the one code that runs it) with
#: its defaults; OPT's code 1 (CRYSTAL) at level 0; SP's code 1 at level 0; the supercell and frame questions of
#: OPT_2; the advanced options question; "n" at "Execute workflow now?"
MD_FIRST = ["", "", "9", "MD", "OPT", "SP", "done", "", "", "1", "0", "1", "0", "", "", "", "n"]


def test_a_first_step_crystal_does_not_run_is_not_led_through_the_cif_conversion(tmp_path):
    r, log, plan, work = _plan(tmp_path, MD_FIRST)
    assert r.returncode == 0 and plan, log[-3000:]
    assert "Traceback" not in log
    for text in ("Step 3: CIF conversion", "Configuring CIF to D12 conversion", "Use default CIF conversion settings",
                 "Method: DFT/HSE06-D3", "Basis set: POB-TZVP-REV2", "(Geometry optimization)"):
        assert text not in log, (text, log[:4000])
    # the MD step's own settings are shown in Step 4, as mace convert --code lammps shows them
    assert "LAMMPS settings MACE sets or you changed:" in log, log[:4000]
    assert plan["step_configurations"]["MD_1"]["code"] == "lammps"
    # the plan keeps the conversion settings Enter gave before (later steps and the checks read them)
    from mace.workflow.planner import WorkflowPlanner
    want = json.loads(json.dumps(WorkflowPlanner.enter_cif_config("MD")))
    assert plan["cif_conversion_config"] == want
    assert json.loads((work / "workflow_configs" / "cif_conversion_config.json").read_text()) == want


def _manual_choice(tmp_path):
    """The number of "Custom node exclusion list" in the planner's exclusion menu on this machine (its last entry)."""
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH",)}
    env.update(MACE_SITE_CONFIG=str(tmp_path / "site.toml"), HOME=str(tmp_path / "home"))
    r = subprocess.run([sys.executable, "-c", "from mace.utils.node_exclusion import site_menu, PLANNER_MENU; "
                        "print(len(site_menu(PLANNER_MENU)))"], cwd=REPO_ROOT, capture_output=True, text=True,
                       env=env, timeout=120)
    return r.stdout.strip()


def test_the_opt_put_before_a_freq_takes_the_freqs_job(tmp_path):
    """OPT, OPT2 in Quantum ESPRESSO, FREQ in CRYSTAL: MACE puts a CRYSTAL OPT (OPT3_3) before the FREQ, which runs
    the FREQ's method on the FREQ's structure, so it takes the FREQ's walltime, memory and excluded nodes, as the
    spec route gives them (F-PXH-2)."""
    (tmp_path / "home").mkdir()
    (tmp_path / "site.toml").write_text('[qe]\npw = "pw.x"\n\n[lammps]\nlmp = "lmp"\n')
    manual = _manual_choice(tmp_path)
    assert manual.isdigit(), manual
    (tmp_path / "home").rmdir()
    # CIF input; template 9 OPT, OPT, FREQ; the default CIF conversion; "y" to the resources question and OPT_1's
    # three; OPT2's code 2 (QE) with its defaults and its edge's dispersion question; FREQ at level 1, its resources
    # changed (walltime 1-00:00:00) and nodes excluded (the custom list), its edge's questions (reoptimize,
    # dispersion); the inserted OPT's dispersion question; the advanced options; "n"
    answers = (["", "", "9", "OPT", "OPT", "FREQ", "done", "", "y", "", "", "", "2", "", "", "", "y", "", "",
                "1-00:00:00", "", "y", manual, "amr-[001-002]", ""] + [""] * 2 + [""] + [""] + ["n"])
    r, log, plan, work = _plan(tmp_path, answers)
    assert r.returncode == 0 and plan, log[-3000:]
    assert plan["workflow_sequence"] == ["OPT", "OPT2", "OPT3", "FREQ"], plan["workflow_sequence"]
    freq = plan["step_configurations"]["FREQ_4"]["slurm_config"]["scripts"]["submitcrystal23.sh"]
    opt = plan["step_configurations"]["OPT3_3"]["slurm_config"]["scripts"]["submitcrystal23.sh"]
    assert freq["resources"]["walltime"] == "1-00:00:00" and freq["node_exclusion"] == "amr-[001-002]"
    for key in ("ntasks", "walltime", "memory_per_cpu"):
        assert opt["resources"][key] == freq["resources"][key], (key, opt["resources"], freq["resources"])
    assert opt["node_exclusion"] == "amr-[001-002]"
    script = (work / "workflow_scripts" / opt["step_specific_name"]).read_text()
    assert "#SBATCH -t 1-00:00:00" in script and "#SBATCH --exclude=amr-[001-002]" in script, script[:3000]


def test_each_edge_is_asked_with_its_step_and_the_codes_by_name(tmp_path):
    """Row 6 (U-360): the code menu names Quantum ESPRESSO in full; the questions of the edge into OPT_2 (from the MD
    run) come right after OPT_2's own, not after the last step's; the supercell question is a yes/no whose default
    stays "stop"; the frame question names the step."""
    # CIF input; MD, OPT, SP; the resources question; MD with its defaults; OPT's code 1 at level 0; "y" to the
    # supercell and "last" to the frame; SP's code 1 at level 0; the advanced options; "n"
    answers = ["", "", "9", "MD", "OPT", "SP", "done", "", "", "1", "0", "y", "last", "1", "0", "", "n"]
    r, log, plan, work = _plan(tmp_path, answers)
    assert r.returncode == 0 and plan, log[-3000:]
    assert "1: CRYSTAL" in log and "2: Quantum ESPRESSO" in log and "3: LAMMPS" in log, log[:4000]
    supercell = log.index("Run CRYSTAL on the MD supercell (3 atoms)? [y/N]:")
    frame = log.index("Which MD frame does OPT (step 2) start from? [representative]:")
    assert log.index("Configuring OPT (") < supercell < frame < log.index("Configuring SP ("), log[:6000]
    assert plan["step_configurations"]["OPT_2"]["handoff"] == {"md_supercell": "use", "frame": "last"}


def test_the_supercell_default_stays_stop(tmp_path):
    answers = ["", "", "9", "MD", "OPT", "SP", "done", "", "", "1", "0", "", "", "1", "0", "", "n"]
    r, log, plan, work = _plan(tmp_path, answers)
    assert r.returncode == 0 and plan, log[-3000:]
    assert plan["step_configurations"]["OPT_2"]["handoff"] == {"md_supercell": "stop"}
