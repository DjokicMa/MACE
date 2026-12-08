"""The Quantum ESPRESSO net-charge refusal names the flag ``--qe-cell input`` (UXR2-w2 row 9's other half, a line
grant to UXR2-NX). ``mace_cli`` as a subprocess."""
import shutil

import pytest

from test_cli_code_qe import DIAMOND_CIF, child_env, mace


@pytest.fixture(autouse=True)
def _ase():
    pytest.importorskip("ase", reason="the QE writer needs ASE")



# --- the net-charge refusal names the flag ----------------------------------------------------------------------------

def test_the_net_charge_refusal_names_the_flag(tmp_path):
    work = tmp_path / "w"
    work.mkdir()
    shutil.copyfile(DIAMOND_CIF, work / "diamond.cif")
    p = mace(child_env(tmp_path), "convert", "--code", "qe", "--batch", "--calc-type", "SP", "--net-charge", "2",
             "diamond.cif", cwd=work)
    assert p.returncode == 2, (p.stdout[-2000:], p.stderr[-2000:])
    text = " ".join(p.stderr.split())
    assert "the net charge is per written cell" in text and "pass --qe-cell input to charge the cell as given" in text
    assert "set qe.cell" not in text
