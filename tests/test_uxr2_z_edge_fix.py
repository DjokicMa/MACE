"""A refused edge's fix as its own sentence (UXR2-z row 10, U-058's stored wording).

"steps.BAND_3: <reason>; fix: add SP@crystal before BAND_3" reads as one run-on line; the fix is now its own sentence,
"<reason>. Fix: add SP@crystal before BAND_3", in the spec route and the interactive planner (one constant,
spec.EDGE_FIX, and one function, spec.edge_refusal); a reason that ends with a period is not given a second one.
"""
import json
import os
import shutil
import subprocess
import sys

import pytest

from conftest import REPO_ROOT

CIF = REPO_ROOT / "tests" / "data" / "1_dia_opt_BULK_OPTGEOM_symm.cif"


def _env(tmp_path):
    (tmp_path / "site.toml").write_text('[qe]\npw = "pw.x"\n\n[lammps]\nlmp = "lmp"\n')
    (tmp_path / "home").mkdir(exist_ok=True)
    fake = tmp_path / "bin"
    fake.mkdir(exist_ok=True)
    (fake / "sbatch").write_text("#!/bin/sh\necho 'fake sbatch: nothing submitted' >&2\nexit 1\n")
    (fake / "sbatch").chmod(0o755)
    env = {k: v for k, v in os.environ.items() if k not in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME", "PYTHONPATH")}
    env.update(MACE_SITE_CONFIG=str(tmp_path / "site.toml"), MACE_FOLDER_SETTINGS="none", MACE_NO_BANNER="1",
               HOME=str(tmp_path / "home"), PATH=f"{fake}{os.pathsep}{env.get('PATH', '')}")
    return env


def _reason():
    from mace import codes
    from mace.codes.handoff import RESTART_NEEDS_SAME_CODE
    return RESTART_NEEDS_SAME_CODE.format(kind="BAND", child=codes.entry("crystal").label,
                                          parent=codes.entry("qe").label)


def test_the_spec_route_says_the_fix_as_its_own_sentence(tmp_path):
    pytest.importorskip("ase")
    work = tmp_path / "work"
    work.mkdir()
    shutil.copy(CIF, work / CIF.name)
    spec = {"version": 2, "inputs": {"type": "cif", "files": [CIF.name]}, "sequence": ["OPT", "SP", "BAND"],
            "steps": {"SP_2": {"code": "qe"}}}
    (work / "spec.json").write_text(json.dumps(spec))
    r = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "--no-banner", "workflow", "--spec", "spec.json",
                        "--json"], cwd=work, capture_output=True, text=True, timeout=300, env=_env(tmp_path))
    assert r.returncode == 2, r.stdout + r.stderr
    doc = json.loads(r.stdout)
    assert doc["error"] == f"steps.BAND_3: {_reason().rstrip('.')}. Fix: add SP@crystal before BAND_3", doc


def test_the_planner_says_the_fix_as_its_own_sentence(tmp_path):
    pytest.importorskip("ase")
    work = tmp_path / "work"
    work.mkdir()
    shutil.copy(CIF, work / CIF.name)
    # CIF input; template 9 OPT, SP, BAND; Enter for the conversion and the resources question; SP's code 2
    # (Quantum ESPRESSO) with its defaults; BAND (CRYSTAL alone runs it) at level 1; the edge's dispersion question
    answers = ["", "", "9", "OPT", "SP", "BAND", "done"] + [""] * 2 + ["2", "", "1"] + [""] * 4
    r = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "workflow", "--interactive"], cwd=work,
                       input="\n".join(answers) + "\n", capture_output=True, text=True, timeout=600,
                       env=_env(tmp_path))
    assert f"steps.BAND_3: {_reason().rstrip('.')}. Fix: add SP@crystal before BAND_3" in r.stderr, \
        (r.stdout + r.stderr)[-3000:]
    assert "; fix: " not in r.stderr
    assert not list(work.glob("workflow_configs/workflow_plan_*.json"))


@pytest.mark.parametrize("reason", ["the parent ran in QE", "the parent ran in QE."])
def test_a_reason_keeps_one_period(reason):
    from mace.core.refusal import Refusal
    from mace.workflow import spec as S
    line = S.edge_refusal("BAND_3", Refusal(reason, fix="SP@crystal"))
    assert line == "steps.BAND_3: the parent ran in QE. Fix: add SP@crystal before BAND_3"
    assert S.edge_refusal("BAND_3", Refusal(reason)) == f"steps.BAND_3: {reason}"
