"""Adapter for tests/data/listed_changes/REC-w-1-workflow-recovery-template.json and
REC-w-2-recovered-results-own-row.json.

`recovered_template(text, calc_type, scripts)`: the template the queue manager writes the job of a recovered
workflow row from (a fix that writes only a new deck), for the row's settings ``text`` (JSON) and calculation
type, in a workflow folder whose ``workflow_scripts/`` holds the files ``scripts``: [the template's file name or
None, whether that file exists].

`output_owner(text, statuses)`: the row a finished output's results are stored on (REC-w-2).
"""
import tempfile
from pathlib import Path
from types import SimpleNamespace


def recovered_template(text, calc_type, scripts):
    from mace.queue.manager import EnhancedCrystalQueueManager as M, _workflow_row_target
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for d in ("workflow_configs", "workflow_outputs", "workflow_scripts"):
            (root / d).mkdir()
        for name in scripts:
            (root / "workflow_scripts" / name).write_text("#!/bin/bash\n")
        ns = SimpleNamespace(is_workflow_context=True, workflow_root=root)
        ns.script_paths = M._setup_script_paths(ns)
        _, template = _workflow_row_target(ns, {"calc_type": calc_type, "settings_json": text})
        template = template or M._get_submit_script_for_calc_type(ns, calc_type)
        return [Path(template).name if template else None, bool(template) and Path(template).is_file()]


def output_owner(text, statuses):
    """The row the output scan's extraction stores the results of the finished output ``text`` on, when rows of
    ``statuses`` (made in that order) all record it: its index in ``statuses``."""
    from mace.database.materials import MaterialDatabase
    from mace.queue.manager import EnhancedCrystalQueueManager as M
    with tempfile.TemporaryDirectory() as tmp:
        db = MaterialDatabase(str(Path(tmp) / "materials.db"))
        db.create_material("NiO", "NiO")
        ids = []
        for status in statuses:
            cid = db.create_calculation(material_id="NiO", calc_type="SP", input_file=str(Path(tmp) / "NiO_sp.d12"),
                                        work_dir=tmp)
            db.update_calculation_status(cid, status, output_file=text)
            ids.append(cid)
        row = M._find_calculation_by_output_file(SimpleNamespace(db=db), text)
        return ids.index(row["calc_id"]) if row else None
