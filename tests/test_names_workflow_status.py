"""``mace workflow --status`` lists a workflow's structures by the names they run under (NAMES-b1 row 5).

A workflow file listing ``rocksalt/NiO.cif``, ``highP/NiO.cif`` and ``MgO.cif`` runs ``NiO_rocksalt``,
``NiO_highP`` and ``MgO``; the status read the plan's file names, so it listed a fourth material, ``NiO``, that
never ran. Through ``mace_cli`` with the logging fake SLURM first on PATH.
"""
import json

from test_names_workflow_cif import _launch, _mace, _ok, _root, _said, _three, pytestmark  # noqa: F401


def test_the_status_lists_the_run_names(tmp_path):
    fake, env, root = _root(tmp_path)
    _three(root)
    w, run = _launch(root, env)
    _ok(run)
    st = json.loads(_ok(_mace(root, env, "workflow", "--status", w["workflow_id"], "--json")).stdout)
    assert sorted(m["material_id"] for m in st["materials"]) == ["MgO", "NiO_highP", "NiO_rocksalt"], \
        (st["materials"], _said(run))
