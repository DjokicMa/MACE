"""``mace next`` on a compressed output: the example suite ships its Quantum ESPRESSO outputs as ``.pwo.xz``.

The refusal said only that the file "is not one" of the runs ``mace next`` reads; it now says the file is compressed
and gives the command that unpacks it, with the path as the user typed it. The exit status stays 2.
"""
import shutil

import pytest

from helpers import REPO_ROOT
from test_cli_code_qe import child_env, mace

XZ = REPO_ROOT / "examples" / "suite" / "qe" / "3-slab-2d" / "hBN" / "SP" / "hBN_dft_qe_sp_HSE06-D3_pdnc04.pwo.xz"


@pytest.mark.parametrize("typed", ["hBN_dft_qe_sp_HSE06-D3_pdnc04.pwo.xz", "runs/hBN_dft_qe_sp_HSE06-D3_pdnc04.pwo.xz"])
@pytest.mark.parametrize("extra", [(), ("--list",)])
def test_a_compressed_output_says_unpack_it_first(tmp_path, typed, extra):
    (tmp_path / "runs").mkdir()
    shutil.copyfile(XZ, tmp_path / typed)
    r = mace(child_env(tmp_path), "next", *extra, typed, cwd=tmp_path)
    assert r.returncode == 2, r.stdout + r.stderr
    assert r.stderr.splitlines() == ["mace next: %s is compressed. Unpack it first: xz -d %s" % (typed, typed)]
    assert r.stdout == ""
