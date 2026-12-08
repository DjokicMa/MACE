"""d's row 1 (U-031), now UXR2-NX's: after a LAMMPS MD run whose supercell question is still open, the Quantum
ESPRESSO child's functional, dispersion and spin read "from the parent", though a force field carries none of them;
they are MACE's defaults (``next.mapped`` gives no verdict whose method is not carried). ``mace_cli`` as a subprocess
on the example suite's LAMMPS diamond MD run."""
import lzma
import shutil

import pytest

from helpers import REPO_ROOT
from test_cli_code_qe import child_env, mace

MD = REPO_ROOT / "examples" / "suite" / "lammps" / "2-dense-3d" / "diamond" / "MD"
MD_LOG = "diamond_md_lmp_nvt298p15K_UFF4MOF.log"


@pytest.fixture(autouse=True)
def _ase():
    pytest.importorskip("ase", reason="the QE writer needs ASE")



# --- d's row 1: no "from the parent" for what a force field does not carry -------------------------------------------

def _md_run(tmp_path):
    work = tmp_path / "md"
    work.mkdir()
    for p in MD.iterdir():
        if p.suffix == ".xz":
            (work / p.stem).write_bytes(lzma.decompress(p.read_bytes()))
        else:
            shutil.copyfile(p, work / p.name)
    return work


@pytest.mark.parametrize("command", [("convert", "--code", "qe"), ("next", "--code", "qe")], ids=["convert", "next"])
def test_an_open_supercell_question_carries_no_method_from_a_force_field(tmp_path, command):
    work = _md_run(tmp_path)
    p = mace(child_env(tmp_path), *command, "--batch", "--calc-type", "SP", "--explain-defaults", MD_LOG, cwd=work)
    assert p.returncode == 0, p.stderr[-3000:]
    lines = {ln.split(":")[0].strip(): ln for ln in p.stdout.splitlines() if ln.startswith("  ") and ":" in ln}
    for key in ("Functional", "Dispersion correction", "Spin polarized"):
        assert key in lines and "from the parent" not in lines[key], p.stdout[-3000:]
        assert "(MACE's default" in lines[key], lines[key]
