"""In a database other runs share, a run of another code never stands in for a planned CRYSTAL step.

The engine's selectors (``_calculation_already_exists``, every ``completed_by_type``, ``execute_workflow_step``'s
completed set, ``_find_calc_position_in_sequence``, ``_find_most_recent_wavefunction_calc``) matched rows by material
and calc type only, so in shared database mode a tracked QE SP of the same material (``mace submit --track``,
``register_run``'s row, ``calc_type`` SP) counted as the planned CRYSTAL SP, and BAND and DOSS started from it. They
all read one filter now (``WorkflowEngine._fitting_rows``): a row stands for its plan step only when its code is the
step's (CRYSTAL for every step of a plan without plan_version) and, in a shared database, its workflow is this one.

The probe uses real rows: the CRYSTAL OPT of ``tests/data/existing_calcs/dia_opt``, and the QE SP that
``register_run`` records for PQ-B's golden ``diamond_sp`` input with its material set to the CRYSTAL run's. In the
workflow's own database (isolated mode, the default) every selector returns what it returned before.
"""
import json
from pathlib import Path

import pytest

from conftest import REPO_ROOT
from test_engine_codes import WID, crystal_parent, engine, env, plan, row_of, settings_of  # noqa: F401 (env: fixture)

QE_GOLDEN = REPO_ROOT / "tests" / "data" / "qe" / "golden_inputs" / "diamond_sp"


def _qe_row(root, material, status="completed", parent=None):
    """``register_run``'s row for the golden QE SP input, its run record naming ``material``, no workflow id.

    The input's cell is the OPT's relaxed cell (``dia_opt.out``'s direct lattice vectors, 1.77240560173 A), so the
    row is the OPT's structure: a cell of another size would be recorded as a material of its own (S-58)."""
    from mace.queue.manager import EnhancedCrystalQueueManager
    work = root / "hand"
    work.mkdir()
    for p in QE_GOLDEN.iterdir():
        (work / p.name.replace("job", "dia_qe", 1)).write_text(p.read_text().replace("1.7834", "1.77240560173"))
    side = work / "dia_qe.mace.json"
    doc = json.loads(side.read_text())
    doc["material_id"] = material
    side.write_text(json.dumps(doc))
    if parent:                              # S-58: written from the parent run, as mace next writes its record
        (work / "dia_qe.handoff").mkdir()
        (work / "dia_qe.handoff" / "handoff.json").write_text(json.dumps({"geometry_source_calc_id": parent}))
    mgr = EnhancedCrystalQueueManager(d12_dir=str(work), db_path=str(root / "materials.db"), enable_tracking=True,
                                      organize_outputs=False)
    calc_id = mgr.register_run(work / "dia_qe.pwi", work_dir=work, status="submitted")
    (work / "dia_qe.pwo").write_text("stand-in\n")
    (work / "dia_qe.f9").write_text("stand-in\n")         # even a wavefunction-looking file never makes it a source
    mgr.db.update_calculation_status(calc_id, status, output_file=str(work / "dia_qe.pwo"))
    return calc_id


@pytest.fixture
def shared(env):
    """A v1 plan OPT -> SP -> BAND -> DOSS in a folder's materials.db with a hand-run QE SP of the same material."""
    root, _ = env
    plan(root, ["OPT", "SP", "BAND", "DOSS"], {}, version=None)
    eng = engine(root)
    opt = crystal_parent(eng, root, "3D")
    qe = _qe_row(root, "dia_opt", parent=opt)
    assert row_of(root, qe)["code"] == "qe" and row_of(root, qe)["calc_type"] == "SP"
    assert row_of(root, qe)["material_id"] == "dia_opt"
    return root, eng, opt, qe


def test_the_qe_sp_does_not_satisfy_the_planned_crystal_sp(shared, monkeypatch):
    root, eng, opt, qe = shared
    eng._step_wid = WID
    assert not eng._is_own_database(WID)                     # the shared mode of the probe
    assert eng._calculation_already_exists("dia_opt", "SP") is False
    assert "SP" not in eng._completed_by_type("dia_opt")
    assert eng._rows_for_step("dia_opt", "SP") == []
    assert eng._find_most_recent_wavefunction_calc("dia_opt") != qe
    made = []
    monkeypatch.setattr(eng, "generate_numbered_calculation", lambda src, t: made.append((src, t)))
    eng.execute_workflow_step("dia_opt", opt)
    assert set(made) == {(opt, "SP")}                         # before: "Calculation SP already exists"


def test_band_and_doss_never_start_from_it(shared, monkeypatch):
    root, eng, opt, qe = shared
    started = []
    monkeypatch.setattr(eng, "generate_d3_calculation_new", lambda src, t: started.append((src, t)))
    monkeypatch.setattr(eng, "generate_property_calculation", lambda src, t: started.append((src, t)))
    monkeypatch.setenv("MACE_WORKFLOW_ID", WID)               # the CRYSTAL job's callback environment
    assert eng.execute_workflow_step("dia_opt", qe) == []
    assert started == [] and "handoff_refused" not in settings_of(row_of(root, qe))
    # the sweep: the planned CRYSTAL SP starts from the CRYSTAL OPT (the QE SP no longer stands in for it); no
    # BAND or DOSS (they wait for that SP)
    (sp,) = eng._check_and_trigger_pending_calculations("dia_opt", ["OPT", "SP", "BAND", "DOSS"],
                                                        skip_geometry_steps=True, workflow_id=WID)
    assert (row_of(root, sp)["code"], settings_of(row_of(root, sp))["parent_calc_id"]) == ("crystal", opt)
    assert started == []


def test_the_isolated_database_selects_as_before(env):
    """The workflow's own database (``.mace_context_<id>/materials.db``): CRYSTAL rows only, the same answers as a
    by-type match."""
    root, _ = env
    plan(root, ["OPT", "SP"], {}, version=None)
    ctx = root / f".mace_context_{WID}"
    ctx.mkdir()
    from mace.workflow.engine import WorkflowEngine
    eng = WorkflowEngine(str(ctx / "materials.db"), str(root), auto_submit=False)
    assert eng._is_own_database(WID)
    opt = crystal_parent(eng, root, "3D")
    eng._step_wid = WID
    by_type = {}
    for r in eng.db.get_calculations_by_status(material_id="dia_opt"):
        if r["status"] == "completed":
            by_type.setdefault(r["calc_type"], []).append(r)
    assert eng._completed_by_type("dia_opt") == by_type
    assert eng._calculation_already_exists("dia_opt", "OPT") is True
    assert eng._calculation_already_exists("dia_opt", "SP") is False
    assert eng._find_calc_position_in_sequence("OPT", eng.db.get_calculation(opt), ["OPT", "SP"]) == 0
