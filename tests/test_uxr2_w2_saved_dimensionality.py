"""A detected dimensionality is not saved in the options file (U-304, UXR-CLI-201, CLIb-07).

The save question wrote diamond's detected 3D into ``qe_options.json``, and ``--batch`` then wrote hBN (detected 2D)
as a 3D crystal: no ``assume_isolated``, a 3D k mesh. The file now names the dimensionality only when a flag, an
options file or an answer that differs from the detected one gave it, as a folder's next files get it; an options
file that does name one says so for a file whose own differs. ``mace_cli`` as a subprocess.
"""
import json
import re
import shutil

from test_cli_code_qe import DIAMOND_CIF, HBN_CIF, _ase, child_env, mace


def _work(tmp_path):
    _ase()
    work = tmp_path / "w"
    work.mkdir()
    shutil.copy(DIAMOND_CIF, work / DIAMOND_CIF.name)
    shutil.copy(HBN_CIF, work / HBN_CIF.name)
    return child_env(tmp_path), work


def _text(work, stem, suffix):
    (f,) = [p for p in work.glob(stem + "*" + suffix)]
    return f.read_text(encoding="utf-8")


def test_qe_a_detected_3d_does_not_make_hbn_3d(tmp_path):
    env, work = _work(tmp_path)
    p = mace(env, "convert", "--code", "qe", "--calc-type", "SP", DIAMOND_CIF.name, cwd=work, stdin="\n" * 12)
    assert p.returncode == 0, p.stderr[-3000:]
    assert json.loads((work / "qe_options.json").read_text(encoding="utf-8"))["dimensionality"] is None
    p = mace(env, "convert", "--code", "qe", "--batch", "--calc-type", "SP", HBN_CIF.name, cwd=work)
    assert p.returncode == 0, p.stderr[-3000:]
    pwi = _text(work, "hBN", ".pwi")
    assert "assume_isolated = '2D'" in pwi
    assert re.search(r"K_POINTS automatic\n\s*16 16 1 ", pwi), pwi


def test_qe_a_detected_2d_does_not_make_diamond_2d(tmp_path):
    env, work = _work(tmp_path)
    p = mace(env, "convert", "--code", "qe", "--calc-type", "SP", HBN_CIF.name, cwd=work, stdin="\n" * 12)
    assert p.returncode == 0, p.stderr[-3000:]
    p = mace(env, "convert", "--code", "qe", "--batch", "--calc-type", "SP", DIAMOND_CIF.name, cwd=work)
    assert p.returncode == 0, p.stderr[-3000:]
    assert "assume_isolated" not in _text(work, "diamond", ".pwi")


def test_a_typed_dimensionality_is_saved_and_said(tmp_path):
    env, work = _work(tmp_path)
    p = mace(env, "convert", "--code", "qe", "--batch", "--save-options", "--dimensionality", "3", "--calc-type", "SP",
             DIAMOND_CIF.name, cwd=work)
    assert p.returncode == 0, p.stderr[-3000:]
    assert json.loads((work / "qe_options.json").read_text(encoding="utf-8"))["dimensionality"] == 3
    p = mace(env, "convert", "--code", "qe", "--batch", "--calc-type", "SP", HBN_CIF.name, cwd=work)
    assert p.returncode == 0, p.stderr[-3000:]
    assert "Note: hBN.cif: written as 3D from qe_options.json (detected: 2D)." in p.stderr, p.stderr
    assert "assume_isolated" not in _text(work, "hBN", ".pwi")


def test_lammps_a_detected_dimensionality_is_not_saved(tmp_path):
    env, work = _work(tmp_path)
    p = mace(env, "convert", "--code", "lammps", "--calc-type", "SP", DIAMOND_CIF.name, cwd=work, stdin="\n" * 12)
    assert p.returncode == 0, p.stderr[-3000:]
    assert json.loads((work / "lammps_options.json").read_text(encoding="utf-8"))["dimensionality"] is None
