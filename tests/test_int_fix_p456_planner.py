"""The interactive planner (``mace workflow --interactive``) with another code's step, piped through mace_cli.

F456-209: a custom sequence that starts with a step CRYSTAL does not run (MD, which LAMMPS runs) stopped with
``KeyError: 'MD_1'``: the "Code for this step" question was asked only from the second step on, so the first step
got no configuration. It is now that code's step, as a later one is, and CRYSTAL's first OPT after it is not called
a duplicate OPT. F456-210: an Expert step whose CRYSTALOptToD12 session writes nothing stops the plan with a sentence.
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
WATER = REPO / "tests" / "data" / "mixed" / "smoke-water" / "water.cif"


def _plan(tmp_path, answers):
    """mace workflow --interactive in a folder holding water.cif, with a site file naming QE and LAMMPS (so both
    are offered) and no folder settings: (process, the plan's step configurations or None)."""
    pytest.importorskip("ase")
    shutil.copy(WATER, tmp_path / "water.cif")
    (tmp_path / "site.toml").write_text('[qe]\npw = "pw.x"\n\n[lammps]\nlmp = "lmp"\n')
    (tmp_path / "home").mkdir()
    env = {k: v for k, v in os.environ.items() if k not in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME")}
    env.update(MACE_SITE_CONFIG=str(tmp_path / "site.toml"), MACE_FOLDER_SETTINGS="none",
               HOME=str(tmp_path / "home"))
    p = subprocess.run([sys.executable, str(REPO / "mace_cli"), "workflow", "--interactive"], cwd=str(tmp_path),
                       input="\n".join(answers) + "\n" * 60, capture_output=True, text=True, timeout=600, env=env)
    plans = sorted((tmp_path / "workflow_configs").glob("workflow_plan_*.json"))
    steps = json.loads(plans[-1].read_text())["step_configurations"] if plans else None
    return p, steps


#: CIF input in this folder; template 9 (custom) MD, OPT, SP; the one resources question; MD (LAMMPS, the one code
#: that runs it: no code question and no CRYSTAL conversion question) with its defaults; OPT's code 1 (CRYSTAL) at
#: level 0; SP's code 1 (CRYSTAL) at level 0; Enter for every other question
MD_FIRST = ["", "", "9", "MD", "OPT", "SP", "done", "", "", "1", "0", "1", "0"]


def test_a_sequence_that_starts_with_md_is_planned(tmp_path):
    p, steps = _plan(tmp_path, MD_FIRST)
    assert "Traceback" not in p.stderr, p.stderr[-3000:]
    assert steps is not None, (p.stdout + p.stderr)[-3000:]
    assert steps["MD_1"]["code"] == "lammps"
    assert steps["MD_1"]["calculation_type"] == "MD"
    assert "code" not in steps["OPT_2"] and "code" not in steps["SP_3"]
    assert "Converting CIF files to LAMMPS inputs" in p.stdout
    assert "duplicate OPT" not in p.stdout + p.stderr


# F456-210: the Expert level runs CRYSTALOptToD12 as a child; when it writes nothing (it failed, was canceled, or
# its piped answers ran out) the planner went on with None and ended in a TypeError. It now stops with one sentence.
#: CIF input; template 9 OPT, OPT (OPT2), SP; the default CIF conversion and the one resources question; OPT2's
#: code 2 (QE) with its defaults and its edge's dispersion question; SP's code 1 (CRYSTAL) at level 3 (Expert), whose
#: child's answers run out
EXPERT_AFTER_QE = ["", "", "9", "OPT", "OPT", "SP", "done", "", "", "2", "", "", "", "3"]


def test_an_expert_step_that_writes_nothing_stops_with_a_sentence(tmp_path):
    p, steps = _plan(tmp_path, EXPERT_AFTER_QE)
    out = p.stdout + p.stderr
    assert "Traceback" not in out, out[-3000:]
    assert p.returncode != 0
    assert "mace workflow: mace opt2d12 stopped on the piped answers, so the plan stops here" in out, out[-3000:]
    assert steps is None
