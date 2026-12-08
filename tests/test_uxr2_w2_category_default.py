"""Enter after a Quantum ESPRESSO functional category takes the name most users mean (U-320, the QE half; round 228
item 11 a).

GGA: PBE (before: BLYP, the list's first, which wrote ``input_dft = 'BLYP'`` beside PBE pseudopotentials);
meta-GGA: r2SCAN; LDA has one name; the hybrid list holds the default HSE06. No mark in the list: the prompt's
bracket names the default (CODES §10.2), and the lists keep their order. ``mace_cli`` as a subprocess.
"""
import shutil

import pytest

from test_cli_code_qe import DIAMOND_CIF, _ase, child_env, mace

#: Enter at the dimensionality, n at the defaults, Enter at the Structure gate and the method type, then the category
BEFORE_CATEGORY = "\nn\n\n\n"


def _run(tmp_path, category):
    _ase()
    work = tmp_path / "w"
    work.mkdir()
    shutil.copy(DIAMOND_CIF, work / DIAMOND_CIF.name)
    proc = mace(child_env(tmp_path), "convert", "--code", "qe", "--calc-type", "SP", DIAMOND_CIF.name, cwd=work,
                stdin=BEFORE_CATEGORY + category + "\n" + "\n" * 80)
    return proc, work


def test_enter_after_gga_writes_pbe(tmp_path):
    proc, work = _run(tmp_path, "2")
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    assert "  1: BLYP\n  2: PBE\n" in proc.stdout                  # the list keeps its order, unmarked
    assert "Select QE functional (1-11) [PBE]: " in proc.stdout
    (pwi,) = work.glob("*.pwi")
    assert "_PBE-D3_" in pwi.name, pwi.name
    assert "BLYP" not in pwi.read_text(encoding="utf-8")


@pytest.mark.parametrize("category,bracket", [("1", "(1-1) [SVWN]"), ("3", "(1-3) [r2SCAN]"),
                                              ("4", "(1-5) [HSE06]")])
def test_the_other_categories(tmp_path, category, bracket):
    proc, _ = _run(tmp_path, category)
    assert "Select QE functional %s: " % bracket in proc.stdout, proc.stdout[-3000:]
