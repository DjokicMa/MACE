"""Option values are read without regard to case (U-306, UXR-CLI-214): ``--method-dispersion NONE`` is ``none``,
``--method-functional pbe`` is PBE. ``mace_cli`` as a subprocess."""
import shutil

from test_cli_code_qe import DIAMOND_CIF, _ase, child_env, mace


def _batch(tmp_path, *flags):
    _ase()
    work = tmp_path / "w"
    work.mkdir()
    shutil.copy(DIAMOND_CIF, work / DIAMOND_CIF.name)
    p = mace(child_env(tmp_path), "convert", "--code", "qe", "--batch", "--calc-type", "SP", *flags,
             DIAMOND_CIF.name, cwd=work)
    return p, work


def test_a_dispersion_in_upper_case(tmp_path):
    p, work = _batch(tmp_path, "--method-dispersion", "NONE")
    assert p.returncode == 0, p.stderr[-3000:]
    (pwi,) = work.glob("*.pwi")
    assert "-D3" not in pwi.name and "dftd3" not in pwi.read_text(encoding="utf-8").lower()


def test_a_functional_in_lower_case(tmp_path):
    p, work = _batch(tmp_path, "--method-functional", "pbe")
    assert p.returncode == 0, p.stderr[-3000:]
    (pwi,) = work.glob("*.pwi")
    assert "_PBE-D3_" in pwi.name, pwi.name
