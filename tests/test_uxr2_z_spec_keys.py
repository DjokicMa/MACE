"""mace workflow --spec with a step key past the sequence (UXR2-z row 8, U-363; sentence S-20b).

A spec whose TRANSPORT gets a TAU step put before it and that names a step past the last one ended in an
IndexError traceback with exit status 1 (1.1.6 the same); it is refused with exit status 2 and one line.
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


def _tau_spec(tmp_path, version, steps):
    shutil.copy(CIF, tmp_path / CIF.name)
    spec = {"version": version, "inputs": {"type": "cif", "files": [CIF.name]},
            "sequence": ["OPT", "SP", "TRANSPORT", "BAND", "DOSS"],
            "steps": {"TRANSPORT_3": {"overrides": {"relaxation_time": "auto"}}, **steps}}
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    return _mace(tmp_path, "workflow", "--spec", "spec.json")


@pytest.mark.parametrize("version", [1, 2])
def test_a_step_key_past_the_sequence_is_refused(tmp_path, version):
    r = _tau_spec(tmp_path, version, {"SP_7": {}})
    assert "Traceback" not in r.stderr, r.stderr[-3000:]
    assert r.returncode == 2, r.stderr[-3000:]
    assert r.stderr.strip().splitlines()[-1].endswith("steps.SP_7: names step 7; the workflow has 5 steps"), r.stderr
    assert not list(tmp_path.glob("workflow_configs/workflow_plan_*.json"))


@pytest.mark.parametrize("version", [1, 2])
def test_keys_in_range_are_checked_as_before(tmp_path, version):
    r = _tau_spec(tmp_path, version, {"SP_2": {}})
    assert r.returncode == 0, r.stderr[-3000:]
    keys = [ln.split(":")[0].split(" ")[0] for ln in r.stdout.splitlines() if ": settings " in ln]
    assert keys == ["OPT_1", "SP_2", "TAU_3", "TRANSPORT_4", "BAND_5", "DOSS_6"], r.stdout
