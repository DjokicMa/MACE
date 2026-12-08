"""The example workflow specs (examples/workflows/): Marcus, decision 30 ("1 yes 1.1.7", mixed-code workflows).

9. mixed_lammps_qe_crystal.json loads (spec.validate_spec, with the suite's diamond CIF) and
   `mace workflow --spec <copy> --write-plan` (through mace_cli) writes a version 2 plan whose steps carry the codes
   LAMMPS, QE and CRYSTAL and the MD to OPT edge's answers;
10. the GUI's workflow builder writes this spec, byte for byte, from the equivalent draft (workflow_build.spec_files),
    and Open Workflow Spec… opens it (PX-F2);
11. every examples/workflows/*.json is valid JSON and a version 2 spec (a guard for later examples).
"""
import glob
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from helpers import MACE_CLI, REPO_ROOT, mace_env

EXAMPLES = REPO_ROOT / "examples" / "workflows"
MIXED = EXAMPLES / "mixed_lammps_qe_crystal.json"
DIAMOND = REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.cif"
#: the GUI builder's draft of the example: Steps MD (LAMMPS), OPT (QE), SP (CRYSTAL, the default code); on the
#: MD -> OPT edge the last frame, and the MD supercell answered "use"
DRAFT = {"label": "mixed-lammps-qe-crystal", "sequence": ["MD", "OPT", "SP"],
         "steps": {"MD_1": {"code": "lammps"},
                   "OPT_2": {"code": "qe", "handoff": {"frame": "last", "md_supercell": "use"}}}}


def _copy(tmp_path):
    """The examples folder's layout in tmp: workflows/<spec> beside suite/.../diamond_opt.cif."""
    wf = tmp_path / "examples" / "workflows"
    wf.mkdir(parents=True)
    shutil.copyfile(MIXED, wf / MIXED.name)
    cif = tmp_path / DIAMOND.relative_to(REPO_ROOT)
    cif.parent.mkdir(parents=True)
    shutil.copyfile(DIAMOND, cif)
    return wf / MIXED.name, cif


def test_the_mixed_example_loads_and_writes_a_version_2_plan(tmp_path):
    from mace.workflow.spec import validate_spec
    spec = validate_spec(json.loads(MIXED.read_text(encoding="utf-8")), EXAMPLES)
    assert spec["version"] == 2 and spec["sequence"] == ["MD", "OPT", "SP"]
    assert spec["inputs"]["files"] == [str(DIAMOND.resolve())]
    assert spec["steps"]["MD_1"]["code"] == "lammps" and spec["steps"]["OPT_2"]["code"] == "qe"
    assert "code" not in spec["steps"].get("SP_3", {})                  # CRYSTAL, the default code
    path, cif = _copy(tmp_path)
    env = mace_env(tmp_path, MACE_SITE_CONFIG="none", MACE_FOLDER_SETTINGS="none", MACE_DEV_FAKE_CODES="1")
    env.pop("PYTHONPATH", None)
    p = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "workflow", "--spec", path.name, "--write-plan",
                        "--json"], cwd=str(path.parent), env=env, stdin=subprocess.DEVNULL, capture_output=True,
                       text=True, timeout=300)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    out = json.loads(p.stdout)
    assert out["ok"] and out["written"] and out["sequence"] == ["MD", "OPT", "SP"]
    plan = json.loads(Path(out["plan_file"]).read_text(encoding="utf-8"))
    assert plan["plan_version"] == 2 and plan["spec"]["spec_version"] == 2
    steps = plan["step_configurations"]
    assert steps["MD_1"] == {"code": "lammps", "calculation_type": "MD"}
    assert steps["OPT_2"] == {"code": "qe", "calculation_type": "OPT",
                              "handoff": {"frame": "last", "md_supercell": "use"}}
    assert "code" not in steps["SP_3"] and steps["SP_3"]["calculation_type"] == "SP"
    assert plan["input_files"]["cif"] == [str(cif.resolve())]


def test_the_gui_builder_writes_the_mixed_example():
    pytest.importorskip("ase")
    from mace.gui import workflow_build as wb
    inp = wb.Inputs("cif", DIAMOND.parent, [DIAMOND.resolve()], [DIAMOND.stem])
    files = wb.spec_files(inp, DRAFT, spec_dir=EXAMPLES.resolve())
    assert list(files) == ["spec.json"]
    assert files["spec.json"] == MIXED.read_text(encoding="utf-8")


def test_open_workflow_spec_opens_the_mixed_example(tmp_path):
    pytest.importorskip("ase")
    from mace.gui import workflow_actions as wa
    from mace.gui import workflow_build as wb
    if not hasattr(wa, "open_spec"):
        pytest.skip("the GUI's Open Workflow Spec… (workflow_actions.open_spec, PX-F2) is not in this tree")
    path, cif = _copy(tmp_path)
    doc = wa.open_spec(tmp_path, path.resolve())          # a Path inside the served folder, as the route passes it
    assert doc["available"] is True, doc
    inp = wb.Inputs("cif", cif.parent, [cif.resolve()], [cif.stem])
    assert wb.spec_files(inp, doc["draft"], spec_dir=path.parent.resolve())["spec.json"] == path.read_text()


def test_every_example_spec_is_a_version_2_spec():
    from mace.workflow.spec import validate_spec
    specs = sorted(glob.glob(str(EXAMPLES / "*.json")))
    assert specs and MIXED.as_posix() in [Path(s).as_posix() for s in specs]
    for s in specs:
        raw = json.loads(Path(s).read_text(encoding="utf-8"))
        assert raw["version"] == 2, s
        validate_spec(raw, Path(s).parent)
