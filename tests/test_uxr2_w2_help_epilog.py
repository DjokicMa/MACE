"""``mace convert --code lammps --help`` (and qe) ends by saying more flags depend on the calculation type (U-305,
UXR-CLI-202). ``mace_cli`` as a subprocess."""
from test_cli_code_qe import child_env, mace


def test_lammps(tmp_path):
    p = mace(child_env(tmp_path), "convert", "--code", "lammps", "--help", cwd=tmp_path)
    assert p.returncode == 0
    assert " ".join(p.stdout.split()).endswith(
        "More flags depend on the calculation type: add --calc-type SP, OPT or MD before --help."), p.stdout[-400:]


def test_qe(tmp_path):
    p = mace(child_env(tmp_path), "convert", "--code", "qe", "--help", cwd=tmp_path)
    tail = " ".join(p.stdout.split())
    assert p.returncode == 0 and "More flags depend on the calculation type: add --calc-type " in tail
    assert tail.endswith(" before --help."), tail[-300:]
