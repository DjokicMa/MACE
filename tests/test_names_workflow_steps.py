"""The workflow planner and the quick start name structure files of one name as a workflow file does (NAMES-b2
rows 2 and 3; C2N-109, C2N-110; S-54).

1. ``mace workflow --interactive`` (piped answers) and ``mace workflow --quick-start`` over one folder with
   ``NiO_bulk.cif`` and ``NiO_slab.cif`` run them as ``NiO-bulk`` and ``NiO-slab``, show the names first and keep
   them in the plan (``input_names``). Before, they ran as ``NiO`` and ``NiO_2``.
2. The planner's per-material settings are kept under the run name the engine looks them up by: a D3 setting
   given to ``NiO-slab`` is the one its step uses (before, the second material's settings replaced the first's
   under ``NiO``).
3. A file is matched to its recorded row by its path or by its own stem, never by a stem inside another file's
   name (``NiO.d12`` is not ``NiO_A``).
"""
import contextlib
import importlib.util
import io
import json
import subprocess
import sys
from pathlib import Path

import pytest

from helpers import MACE_CLI
from test_names_workflow_cif import _mace, _nio, _ok, _root, _said

needs_ase = pytest.mark.skipif(importlib.util.find_spec("ase") is None,
                               reason="the CIF conversion reads CIF files with ASE")
WHY = "2 files are named NiO: each gets the rest of its file name"
#: CIF files in this folder; template 9 (custom) OPT; the default CIF conversion; no resources changed; no
#: advanced options; executed now and its execution confirmed (the planner asks no k-point mesh; Magnetic order
#: is answered with Enter: the default conversion settings are taken)
PLANNER = ["", "", "9", "OPT", "done", "", "", "", "", "", ""]


def _joined(p):
    return " ".join((p.stdout + " " + p.stderr).split())


def _folders(root):
    (wid,) = [p.name for p in (root / "workflow_outputs").iterdir()]
    return sorted(p.name for p in (root / "workflow_outputs" / wid / "step_001_OPT").iterdir() if p.is_dir())


def _two(root):
    _nio(root / "NiO_bulk.cif", "4.1770")
    _nio(root / "NiO_slab.cif", "3.9500")


@needs_ase
def test_the_planner_runs_two_structure_files_of_one_name_under_names_of_their_own(tmp_path):
    fake, env, root = _root(tmp_path)
    _two(root)
    p = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "workflow", "--interactive"], cwd=str(root),
                       env=env, input="\n".join(PLANNER) + "\n", capture_output=True, text=True, timeout=900)
    assert p.returncode == 0, _said(p)
    said = _joined(p)
    assert f"NiO_bulk.cif NiO-bulk {WHY}" in said and f"NiO_slab.cif NiO-slab {WHY}" in said, said[-3000:]
    (pf,) = (root / "workflow_configs").glob("workflow_plan_2*.json")
    plan = json.loads(pf.read_text())
    assert sorted(plan["input_names"].values()) == ["NiO-bulk", "NiO-slab"], plan.get("input_names")
    assert _folders(root) == ["NiO-bulk", "NiO-slab"]
    assert len(fake.calls("sbatch")) == 2


@needs_ase
def test_the_quick_start_runs_two_structure_files_of_one_name_under_names_of_their_own(tmp_path):
    fake, env, root = _root(tmp_path)
    _two(root / "cifs")
    p = _ok(_mace(root, env, "workflow", "--quick-start", "--cif-dir", "./cifs", "--workflow", "basic_opt"))
    said = _joined(p)
    assert f"cifs/NiO_bulk.cif NiO-bulk {WHY}" in said, said[-3000:]
    assert "Submitted NiO-bulk: job" in said and "Submitted NiO-slab: job" in said, said[-3000:]
    assert _folders(root) == ["NiO-bulk", "NiO-slab"]
    (pf,) = (root / "workflow_configs").glob("workflow_plan_2*.json")
    assert sorted(json.loads(pf.read_text())["input_names"].values()) == ["NiO-bulk", "NiO-slab"]


def test_a_per_material_d3_setting_reaches_the_material_it_was_given_to(tmp_path, monkeypatch):
    from mace.workflow import planner as planner_mod
    from mace.workflow.engine import WorkflowEngine
    for stem in ("NiO_bulk", "NiO_slab"):
        (tmp_path / f"{stem}.out").write_text("stand-in output\n")

    def configured(cmd, **kw):
        # opt2d3's interactive configuration, stood in for: the settings file names the output it was asked for
        out = Path(cmd[cmd.index("--options-file") + 1])
        out.write_text(json.dumps({"given_for": Path(cmd[cmd.index("--input") + 1]).stem}))
        return subprocess.CompletedProcess(cmd, 0)
    monkeypatch.setattr(planner_mod.subprocess, "run", configured)
    with contextlib.redirect_stdout(io.StringIO()):
        pl = planner_mod.WorkflowPlanner(str(tmp_path), str(tmp_path / "materials.db"))
        cfg = pl._get_per_material_expert_d3_config("BAND", 3)
        engine = WorkflowEngine(str(tmp_path / "materials.db"), str(tmp_path), auto_submit=False)
    assert sorted(cfg["material_configs"]) == ["NiO-bulk", "NiO-slab"], cfg["material_configs"]
    used = engine._per_material_d3_config(cfg["material_configs"], "NiO-slab", "BAND")
    assert json.loads(Path(used).read_text()) == {"given_for": "NiO_slab"}


def test_a_file_is_matched_to_its_row_by_its_own_stem(tmp_path):
    from mace.database.materials import MaterialDatabase
    from mace.workflow.engine import WorkflowEngine
    db = MaterialDatabase(str(tmp_path / "materials.db"))
    for mid in ("NiO_A", "NiO2"):
        db.create_material(material_id=mid, formula="NiO", source_type="d12", source_file=str(tmp_path / f"{mid}.d12"))
        db.create_calculation(material_id=mid, calc_type="OPT", input_file=str(tmp_path / "runs" / f"{mid}.d12"),
                              work_dir=str(tmp_path / "runs"))
    with contextlib.redirect_stdout(io.StringIO()):
        engine = WorkflowEngine(str(tmp_path / "materials.db"), str(tmp_path), auto_submit=False)
        assert engine.ensure_material_exists(Path("NiO.d12")) == "NiO"
