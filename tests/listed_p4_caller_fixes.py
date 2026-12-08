"""Adapters for tests/data/listed_changes/P4-deck-copy.json and P4-folder-lookup.json (gate I (c)).

Both naming rules stay; their callers are fixed. `copy_step` runs the planner's own submission step
(`WorkflowPlanner.execute_calculation_sequence`) on decks built from the case text, with a stub queue
and the planner's `ui` collected; `folder_lookup` runs `WorkflowEngine.get_workflow_output_base` on a
`workflow_outputs` tree built from the case text, with no workflow id anywhere.
"""
import contextlib
import io
import json
import os
import re
import tempfile
from pathlib import Path


class Ui:
    """The planner's ui facade, collecting every line."""

    def __init__(self):
        self.lines = []

    def info(self, text=""):
        self.lines.append(str(text))

    ok = warn = err = info


class Queue:
    """A queue manager that only counts process_new_d12_files calls."""

    def __init__(self):
        self.calls = 0

    def process_new_d12_files(self, *args, **kwargs):
        self.calls += 1


def run_copy_step(input_dir, work_dir):
    """(ui lines, queue calls) of the copy step for the decks of input_dir, run in work_dir."""
    import mace.workflow.planner as planner_mod
    planner = planner_mod.WorkflowPlanner.__new__(planner_mod.WorkflowPlanner)
    planner.db_path = Path(work_dir) / "materials.db"
    ui, queue = Ui(), Queue()
    saved, cwd = planner_mod.ui, os.getcwd()
    planner_mod.ui = ui
    os.chdir(work_dir)
    try:
        planner.execute_calculation_sequence({"input_directory": str(input_dir)}, queue)
    finally:
        os.chdir(cwd)
        planner_mod.ui = saved
    return ui.lines, queue.calls


def prepared_count(lines):
    """The deck count the step's message gives (the base said "Submitting N OPT jobs")."""
    for line in lines:
        m = re.search(r"Prepared (\d+) OPT decks?\b", line) or re.search(r"Submitting (\d+) OPT jobs", line)
        if m:
            return int(m.group(1))
    return None


def copy_step(text):
    """text: lines "<deck name>\\t<content tag>" and "existing <name>\\t<tag>" (a file already in the
    working folder). Returns the working folder's .d12 names, whether the queue was called, and the
    count the message gives."""
    with tempfile.TemporaryDirectory() as tmp:
        inp, work = Path(tmp) / "in", Path(tmp) / "work"
        inp.mkdir()
        work.mkdir()
        for line in text.splitlines():
            if not line.strip():
                continue
            name, tag = line.split("\t")
            if name.startswith("existing "):
                (work / name[len("existing "):]).write_text(tag + "\n")
            else:
                (inp / name).write_text(tag + "\n")
        lines, calls = run_copy_step(inp, work)
        return {"files": sorted(p.name for p in work.iterdir() if p.suffix == ".d12"),
                "queue_called": calls > 0, "prepared": prepared_count(lines)}


def build_tree(base, lines):
    """workflow_outputs/<rel> folders, each with a .workflow_metadata.json unless its tag is "-"."""
    for line in lines:
        rel, meta = line.split("\t")
        d = Path(base) / "workflow_outputs" / rel
        d.mkdir(parents=True, exist_ok=True)
        if meta != "-":
            (d / ".workflow_metadata.json").write_text(json.dumps({"material_id": meta}))


def find_workflow(base, material_id):
    """The existing workflow folder get_workflow_output_base gives a record of material_id that
    carries no workflow id (MACE_WORKFLOW_ID unset), or None (it made a new one)."""
    from mace.workflow.engine import WorkflowEngine
    engine = WorkflowEngine.__new__(WorkflowEngine)
    engine.base_work_dir = Path(base)
    outputs = Path(base) / "workflow_outputs"
    existing = {d.name for d in outputs.iterdir()} if outputs.is_dir() else set()
    saved = os.environ.pop("MACE_WORKFLOW_ID", None)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            out = engine.get_workflow_output_base({"material_id": material_id, "input_file": "",
                                                   "settings_json": None})
    finally:
        if saved is not None:
            os.environ["MACE_WORKFLOW_ID"] = saved
    return out.name if out.name in existing else None


def folder_lookup(text):
    """text: lines "<workflow>/<step dir>/<folder>\\t<metadata material_id or ->" and one
    "query <material_id>". Returns the workflow folder found, or None."""
    query, tree = None, []
    for line in text.splitlines():
        if line.startswith("query "):
            query = line[len("query "):].strip()
        elif line.strip():
            tree.append(line)
    with tempfile.TemporaryDirectory() as tmp:
        build_tree(tmp, tree)
        return find_workflow(tmp, query)
