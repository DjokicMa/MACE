"""UXR2-FIX6a row 1 (U6-V1-1): a step the workflow engine writes for another code from its own parent run joins the
parent's material, on both of its routes (the job submitted with ``mace submit --track``'s route, or recorded as
pending without auto-submission). Before, ``register_run`` passed a parent only for a recovery, so each sampled
frame's input was compared with the material's structure and split off as a material of its own.

The engine runs as ``tests/test_engine_branch_crystal.py`` runs it: LAMMPS MD (EC) -> sample:3 -> LAMMPS SP -> CRYSTAL
SP2, in process, the fake SLURM first on ``PATH``.
"""
from test_engine_branch_crystal import _branches, _of_step, _to_crystal_sp2
from test_engine_codes import env, row_of, rows  # noqa: F401


def test_every_branch_row_of_a_submitted_step_keeps_the_parent_material(env):
    root, _, _, md, sps, sp2 = _to_crystal_sp2(env)
    material = row_of(root, md)["material_id"]
    assert len(sps) == 3 and len(sp2) == 3
    assert {r["material_id"] for r in sps + sp2} == {material}
    assert {r["material_id"] for r in rows(root)} == {material}


def test_a_pending_step_of_another_code_keeps_the_parent_material(env):
    root, _, eng, md = _branches(env)
    eng.auto_submit = False
    material = row_of(root, md)["material_id"]
    eng.execute_workflow_step(material, md)
    sps = _of_step(root, "SP")
    assert len(sps) == 3 and {r["status"] for r in sps} == {"pending"}
    assert {r["material_id"] for r in sps} == {material}
