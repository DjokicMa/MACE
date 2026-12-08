"""Adapters for the P5-B listed pin (tests/data/listed_changes/P5-mem.json).

Each takes the case text, as tests/test_listed_changes.py calls it.

    mem_line       text = JSON {"line", "resources"}: mace.submission.site.memory_line(line, resources),
                   the memory directive an editor writes for that template line (None: the editor's own rule)
    executor_mem   text = JSON {"kind" ("scf" | "prop"), "resources"}: the workflow executor's copy of the
                   shipped template (WorkflowExecutor.apply_script_customizations, as `mace workflow
                   --execute` writes workflow_scripts/): its memory line
"""
import json
import tempfile
from pathlib import Path

from helpers import REPO_ROOT

TEMPLATES = {"scf": REPO_ROOT / "mace" / "submission" / "submitcrystal23.sh",
             "prop": REPO_ROOT / "mace" / "submission" / "submit_prop.sh"}


def mem_line(text):
    from mace.submission import site
    case = json.loads(text)
    return site.memory_line(case["line"], case["resources"])


def executor_mem(text):
    from mace.workflow.executor import WorkflowExecutor
    case = json.loads(text)
    ex = WorkflowExecutor.__new__(WorkflowExecutor)
    with tempfile.TemporaryDirectory(prefix="p5mem_") as tmp:
        ex.work_dir = Path(tmp)
        ex.isolation_mode = "isolated"
        cfg = {"resources": case["resources"], "workflow_id": "workflow_20990101_000000"}
        out = ex.apply_script_customizations(TEMPLATES[case["kind"]].read_text(), cfg)
    lines = [l for l in out.splitlines() if l.startswith("echo '#SBATCH --mem")]
    return lines[0] if len(lines) == 1 else lines
