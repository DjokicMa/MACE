"""mace workflow --spec's check (UXR2-z row 9, U-364).

It prints each step with its code and each link with what it hands on, and "no account line" where the job
script has none; the JSON form's keys are unchanged.
"""
import json
import os
import shutil
import subprocess
import sys

import pytest

from conftest import REPO_ROOT

CIF = REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.cif"


def _mace(cwd, *args):
    env = {k: v for k, v in os.environ.items() if k not in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME", "PYTHONPATH")}
    env.update(MACE_FOLDER_SETTINGS="none", MACE_NO_BANNER="1")
    return subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "--no-banner", *args], cwd=cwd,
                          capture_output=True, text=True, timeout=300, env=env)


def _example(tmp_path):
    """The README's copy of the examples: workflows/ beside suite/ (the spec names ../suite/...)."""
    shutil.copytree(REPO_ROOT / "examples" / "workflows", tmp_path / "workflows")
    (tmp_path / "suite" / CIF.parent.relative_to(REPO_ROOT / "examples" / "suite")).mkdir(parents=True)
    shutil.copy(CIF, tmp_path / "suite" / CIF.relative_to(REPO_ROOT / "examples" / "suite"))
    return tmp_path / "workflows"


def test_the_check_names_each_steps_code_and_each_links_verdict(tmp_path):
    pytest.importorskip("ase")
    r = _mace(_example(tmp_path), "workflow", "--spec", "mixed_lammps_qe_crystal.json")
    assert r.returncode == 0, r.stderr[-3000:]
    lines = r.stdout.splitlines()
    assert lines[:5] == [
        "MD_1 (LAMMPS): settings builtin (LAMMPS defaults)",
        "MD_1 (LAMMPS) → OPT_2 (Quantum ESPRESSO): geometry only, last frame, supercell used",
        "OPT_2 (Quantum ESPRESSO): settings builtin (QE defaults)",
        "OPT_2 (Quantum ESPRESSO) → SP_3 (CRYSTAL): geometry and method, not carried: pseudopotentials",
        "SP_3 (CRYSTAL): settings parent; ntasks=32 (builtin), memory_per_cpu=4G (builtin), "
        "walltime=3-00:00:00 (builtin), no account line"], r.stdout
    assert "account=None" not in r.stdout


def test_the_json_form_keeps_its_keys(tmp_path):
    pytest.importorskip("ase")
    r = _mace(_example(tmp_path), "workflow", "--spec", "mixed_lammps_qe_crystal.json", "--json")
    assert r.returncode == 0, r.stderr[-3000:]
    doc = json.loads(r.stdout)
    assert sorted(doc) == ["ok", "sequence", "steps", "written"]
    for key, step in doc["steps"].items():
        assert sorted(step) == ["calc_type", "code", "handoff", "origins", "resources", "settings",
                                "settings_origin", "warnings"], (key, sorted(step))
