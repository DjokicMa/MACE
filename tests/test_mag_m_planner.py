"""The workflow planner's Magnetic order answer runs each structure's orderings through the workflow (MAG-SPEC §12.2):
``mace workflow --interactive`` as a subprocess with piped answers, in the plan-only form of
``tests/test_mag_f_planner.py``. The plan holds the keys a workflow file's plan holds (``plan["magnetic"]``, the first
step's ``magnetic_choice``, ``plan_version`` for an all-CRYSTAL plan, no ``frame_branches``), the job count is said
before "Execute workflow now?", and the plan executes with the first step's one folder and job per ordering.

While the choice among orderings is not built in, the planner says ``Every ordering runs through every step.`` and
writes the rule "all"; once it is (``mace.magnetic.workflow.choice_available``, true here through a
``sitecustomize`` on the subprocess's path), it asks "Continue with:".
"""
import json
from pathlib import Path

import pytest

from conftest import REPO_ROOT
from mag_callback import Workflow
from test_mag_b_study import NIO_CIF
from test_mag_f_planner import HEAD, PROMPT, TAIL

pytest.importorskip("ase", reason="mace convert reads CIF files with ASE")
pytest.importorskip("spglib", reason="the question reads the structure's elements with the converter's reader")

#: Antiferromagnetic, a cell up to 2x the primitive cell, every ordering, no ferromagnetic and no nonmagnetic one
RULE_ANSWERS = ["4", "2", "all", "n", "n"]
COUNT = "Jobs: 2 (1 structure: 2 orderings × 1 step; not counting resubmitted jobs)"


def _planner(tmp, answers, *, choice_built=False):
    w = Workflow(tmp)
    w.file("NiO.cif", NIO_CIF)
    if choice_built:
        site = tmp / "site"
        site.mkdir()
        (site / "sitecustomize.py").write_text(f"import sys\nsys.path.insert(0, {str(REPO_ROOT)!r})\n"
                                               "import mace.magnetic.workflow as w\nw.choice_available = lambda: True\n")
        w.env["PYTHONPATH"] = str(site)
    p = w.mace("workflow", "--interactive", stdin="\n".join(answers) + "\n", check=False)
    plans = sorted((w.root / "workflow_configs").glob("workflow_plan_*.json"))
    return w, p, plans


def test_the_rule_all_is_planned_with_the_keys_of_a_workflow_file(tmp_path):
    w, p, plans = _planner(tmp_path, HEAD + RULE_ANSWERS + TAIL[:2] + ["3"] + TAIL[2:])
    assert p.returncode == 0, (p.stdout + p.stderr)[-4000:]
    assert p.stdout.count(PROMPT) == 1
    (plan_file,) = plans
    plan = json.loads(plan_file.read_text())
    assert plan["magnetic"] == {
        "request": {"order": "antiferromagnetic", "cell": "2x", "with_fm": False, "symprec": 1e-05, "pick": "all"},
        "structures": {"NiO": {"source": str((w.root / "NiO.cif").resolve()), "study_file": "step_001_SP/NiO/magnetic_orderings.json",
                               "branches": {"1": "AFM-1", "2": "AFM-2"}, "gated": False}}}
    assert plan["step_configurations"]["SP_1"]["magnetic_choice"] == {"rule": "all", "within_mev": None,
                                                                      "if_lowest_changed": "continue"}
    assert plan["plan_version"] and not any(c.get("frame_branches") for c in plan["step_configurations"].values())
    assert not any(str(k).startswith("magnetic") for k in plan["cif_conversion_config"])
    out = p.stdout
    asked = out.index("Select what continues (1-3) [1]: ")
    count = out.index("\n" + COUNT + "\n")
    assert asked < count < out.index("Execute workflow now?", count), out[asked - 200:]


def test_once_the_choice_is_built_in_the_planner_asks_what_continues(tmp_path):
    w, p, plans = _planner(tmp_path, HEAD + RULE_ANSWERS + TAIL[:2] + ["1"] + TAIL[2:], choice_built=True)
    assert p.returncode == 0, (p.stdout + p.stderr)[-4000:]
    out = p.stdout
    assert "Continue with:\n  1: The lowest ordering\n  2: Every ordering within 5 meV per formula unit of the lowest\n" \
           "  3: Every ordering\nSelect what continues (1-3) [1]: " in out, out[-3000:]
    plan = json.loads(plans[0].read_text())
    assert plan["step_configurations"]["SP_1"]["magnetic_choice"] == {"rule": "lowest", "within_mev": None,
                                                                      "if_lowest_changed": "continue"}
    assert plan["magnetic"]["structures"]["NiO"]["gated"] is True
    assert "Every ordering runs through every step." not in out


def test_the_planned_orderings_execute_one_folder_and_job_each(tmp_path):
    """Run now: yes, then yes at "Proceed with workflow execution?": the first step's one folder and job per ordering
    (the fan-out of a workflow file), the count said in the summary too."""
    w, p, plans = _planner(tmp_path, HEAD + RULE_ANSWERS + ["", "", "3", "y", "y"])
    assert p.returncode == 0, (p.stdout + p.stderr)[-4000:]
    assert p.stdout.count(COUNT) == 2, p.stdout[-3000:]        # before the closing question, and in the summary
    plan = json.loads(plans[0].read_text())
    w.wid = plan["workflow_id"]
    rows = sorted(w.rows(), key=lambda r: r["settings"]["frame_branch"])
    assert [r["settings"]["magnetic"]["id"] for r in rows] == ["AFM-1", "AFM-2"]
    for i, r in enumerate(rows, 1):
        assert Path(r["input_file"]) == w.outputs / "step_001_SP" / f"NiO_sp_f{i}" / f"NiO_sp_f{i}.d12"
    assert w.sbatch() == 2
