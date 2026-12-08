"""Adapter for tests/data/listed_changes/W11e-fermi-scope.json (FIX-W11e, twentieth round "TRANSPORT b").

`fermi_scope` drives the engine's TRANSPORT generation in a workflow of a real database with opt2d3
replaced by a stub, which reads the Fermi energy the engine passes it as opt2d3 itself does
(trusted_fermi_au). The finished rows are copies of example-suite outputs.
"""
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from listed_p6w import REPO, SUITE, WID, _cwd, _env, _put


def fermi_scope(text):
    """text: one finished row per line, in the order they finish, "<calc type> <suite path> [from <calc
    type>] [wf]": "from" names the row whose wavefunction it ran from (its prerequisite_calc_id), "wf"
    marks the SCF whose wavefunction the TRANSPORT runs from (it alone gets an .f9); a line "dat <suite
    path>" puts that file beside the output before it. Returns the Fermi energy the engine records on the
    TRANSPORT row (Hartree, 8 decimals; the source's file name; its tier) and the one opt2d3 reads."""
    from mace.codes.crystal.d3.d3_interactive import trusted_fermi_au
    from mace.database.materials import MaterialDatabase
    from mace.workflow.engine import WorkflowEngine
    seen = {}

    def run(cmd, **kw):
        parents = (kw.get("env") or {}).get("MACE_WORKFLOW_FERMI_PARENTS") or None
        with _env(MACE_WORKFLOW_FERMI_PARENTS=parents):
            ef, note = trusted_fermi_au(cmd[cmd.index("--input") + 1])
        seen["opt2d3"] = {"value_au": None if ef is None else round(ef, 8), "note": note}
        out = Path(cmd[cmd.index("--output-dir") + 1])
        (out / "m_transport.d3").write_text("TRANSPORT\nEND\n")
        (out / "m_transport.f9").write_bytes(b"\0")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    with tempfile.TemporaryDirectory() as tmp, _cwd(tmp):
        root = Path(tmp)
        base = root / "proj" / "workflow_outputs" / WID
        base.mkdir(parents=True)
        db = MaterialDatabase(str(root / "proj" / "materials.db"), str(root / "structures.db"))
        db.create_material(material_id="m", formula="C", space_group=1, dimensionality="CRYSTAL",
                           source_type="d12", source_file="m.d12")
        eng = WorkflowEngine.__new__(WorkflowEngine)
        eng.db, eng.base_work_dir = db, root / "proj"
        stub = root / "CRYSTALOptToD3.py"
        stub.write_text("# stub\n")
        eng.script_paths = {"crystal_to_d3": str(stub)}
        eng.get_workflow_output_base = lambda calc: base
        eng._get_next_step_number = lambda b, t: 9
        eng._get_plan_step_config = lambda wid, t: {}
        ids, seq, wf, last = {}, [], None, None

        def submit(material_id, calc_type, d3_file, final_dir, parent_id):
            cid = db.create_calculation(material_id=material_id, calc_type=calc_type, input_file=str(d3_file),
                                        work_dir=str(final_dir), prerequisite_calc_id=parent_id,
                                        settings={"workflow_id": WID})
            db.update_calculation_status(cid, "submitted")
            return cid

        eng._create_and_submit_d3_calculation = submit
        for n, words in enumerate(ln.split() for ln in text.strip().splitlines()):
            if words[0] == "dat":
                src = SUITE / words[1]
                _put(src, last.parent / src.name[:-3])
                continue
            calc, rel, rest = words[0], words[1], words[2:]
            src = SUITE / rel
            folder = base / f"step_{n + 1:03d}_{calc}" / f"m_{calc.lower()}"
            last = _put(src, folder / src.name[:-3])
            parent = ids[rest[rest.index("from") + 1]] if "from" in rest else None
            cid = db.create_calculation(material_id="m", calc_type=calc, work_dir=str(folder),
                                        prerequisite_calc_id=parent, settings={"workflow_id": WID})
            db.update_calculation_status(cid, "completed", output_file=str(last))
            ids[calc] = cid
            seq.append(calc)
            if "wf" in rest:
                last.with_suffix(".f9").write_bytes(b"\0" * 8)
                wf = cid
        eng.get_workflow_sequence = lambda wid: seq + ["TRANSPORT"]
        with mock.patch("mace.workflow.engine.subprocess.run", run), _env(MACE_WORKFLOW_ID=None), \
                mock.patch("builtins.print"):
            tid = eng.generate_d3_calculation_new(wf, "TRANSPORT")
        row = db.get_calculation(tid) if tid else None
        s = json.loads(row.get("settings_json") or "{}") if row else {}
        fa = s.get("fermi_au")
        return {"engine": {"value_au": None if fa is None else round(fa, 8),
                           "source": Path(s["fermi_source"]).name if s.get("fermi_source") else None,
                           "tier": s.get("fermi_tier")},
                "opt2d3": seen.get("opt2d3")}
