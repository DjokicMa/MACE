"""`mace convert --explain-defaults` for CRYSTAL prints the defaults screen and exits 0, writing nothing (U-342).

The flag existed for `--code qe` and `--code lammps` only; for CRYSTAL it was "unrecognized arguments", exit 2.
The screen is the one the questions start from ("DEFAULT RECOMMENDED SETTINGS FOR CRYSTAL23"); nothing is asked,
and no deck or options file is written beside the CIF.

Every run is `mace_cli` as a subprocess on the example suite's diamond CIF.
"""
import re
import shutil

import pytest

from helpers import REPO_ROOT, mace_env, run_mace

pytest.importorskip("ase")

DIAMOND_CIF = REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.cif"
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def test_explain_defaults_prints_the_defaults_screen_and_writes_nothing(tmp_path):
    folder = tmp_path / "here"
    folder.mkdir()
    shutil.copy(DIAMOND_CIF, folder / DIAMOND_CIF.name)
    env = mace_env(tmp_path / "env", MACE_FOLDER_SETTINGS="none")
    proc = run_mace("convert", "--explain-defaults", cwd=folder, env=env, stdin=None)
    out = ANSI.sub("", proc.stdout + proc.stderr)
    assert proc.returncode == 0, out
    assert "DEFAULT RECOMMENDED SETTINGS FOR CRYSTAL23" in proc.stdout
    for line in ("Calculation type: OPT (Geometry optimization)", "DFT functional: HSE06-D3 ",
                 "Basis set: POB-TZVP-REV2 "):
        assert line in proc.stdout, line
    assert "?" not in out, out
    assert sorted(p.name for p in folder.iterdir()) == [DIAMOND_CIF.name]


def test_explain_defaults_is_in_the_help():
    from helpers import minimal_env
    proc = run_mace("convert", "--help", cwd=REPO_ROOT, env=minimal_env())
    assert proc.returncode == 0
    assert re.search(r"^\s+--explain-defaults\s", proc.stdout, re.M), proc.stdout
