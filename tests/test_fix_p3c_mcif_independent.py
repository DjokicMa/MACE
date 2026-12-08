"""The magnetic-CIF reader on files MACE did not write (REVIEW-P3-C C-17, rule V2).

``tests/data/mcif/pymatgen_*.mcif`` were written by pymatgen's ``CifWriter(write_magmoms=True)``; the expected cells,
sites and moments below are pymatgen's own ``CifParser`` reading of them (``tests/data/mcif/pymatgen_record.py``,
pymatgen 2025.4.24, recorded 2026-11-16), and of MACE's symmetric ``NiO_afm_R-3m.mcif``, which pymatgen expands with
its magnetic operations. ``mace.utils.mcif.read_mcif`` must give the same cell, the same sites in some order and the
same moment on each (a collinear moment along the file's axis), and ``mace convert --code qe`` must write the same
QE input from pymatgen's NiO file as from MACE's (the same words, every number within 1e-6: pymatgen writes the cell
with 8 decimals, MACE's file with 9)."""
import re
import shutil

import pytest

from helpers import REPO_ROOT
from mace.utils import mcif

DATA = REPO_ROOT / "tests" / "data" / "mcif"
NIO_CELL = (2.94863528, 2.94863528, 14.44530374, 90.0, 90.0, 120.0)
#: pymatgen's sites of the NiO AFM-II cell (both files): element, fractional position, moment along c (muB)
NIO_SITES = [("Ni", (0.0, 0.0, 0.0), 1.9), ("Ni", (0.66666667, 0.33333333, 0.33333333), 1.9),
             ("Ni", (0.33333333, 0.66666667, 0.66666667), 1.9), ("Ni", (0.0, 0.0, 0.5), -1.9),
             ("Ni", (0.66666667, 0.33333333, 0.83333333), -1.9), ("Ni", (0.33333333, 0.66666667, 0.16666667), -1.9),
             ("O", (0.0, 0.0, 0.25), 0.0), ("O", (0.66666667, 0.33333333, 0.58333333), 0.0),
             ("O", (0.33333333, 0.66666667, 0.91666667), 0.0), ("O", (0.0, 0.0, 0.75), 0.0),
             ("O", (0.66666667, 0.33333333, 0.08333333), 0.0), ("O", (0.33333333, 0.66666667, 0.41666667), 0.0)]
CASES = {
    "pymatgen_NiO_afm.mcif": (NIO_CELL, NIO_SITES),
    "pymatgen_Cr_afm.mcif": ((2.88, 2.88, 2.88, 90.0, 90.0, 90.0),
                             [("Cr", (0.0, 0.0, 0.0), 2.0), ("Cr", (0.5, 0.5, 0.5), -2.0)]),
    "NiO_afm_R-3m.mcif": ((2.94863528, 2.94863528, 14.44530373, 90.0, 90.0, 120.0), NIO_SITES),
}


def _key(symbol, frac):
    return symbol, tuple(round(f % 1.0, 6) % 1.0 for f in frac)


@pytest.mark.parametrize("name", sorted(CASES))
def test_the_reader_gives_pymatgens_sites_and_moments(name):
    cell, sites = CASES[name]
    got = mcif.read_mcif(DATA / name)
    assert got.cellpar == pytest.approx(cell, abs=1e-6)
    assert tuple(got.axis) == (0.0, 0.0, 1.0)            # every moment of these files is along c
    mine = {_key(s, f): m for s, f, m in zip(got.symbols, got.fractions, got.moments)}
    want = {_key(s, f): m for s, f, m in sites}
    assert len(mine) == len(got.symbols) == len(sites)
    assert mine.keys() == want.keys()
    assert all(mine[k] == pytest.approx(want[k], abs=1e-6) for k in want)


def test_qe_writes_the_same_input_from_pymatgens_nio_file_as_from_macess(tmp_path):
    pytest.importorskip("ase", reason="mace convert reads CIF files with ASE")
    pytest.importorskip("spglib", reason="the QE writer standardizes the cell with spglib")
    from test_cli_code_qe import child_env, mace, written
    texts = []
    for name in ("pymatgen_NiO_afm.mcif", "NiO_afm_R-3m.mcif"):
        work = tmp_path / name.split(".")[0]
        work.mkdir()
        shutil.copyfile(DATA / name, work / "NiO.mcif")
        p = mace(child_env(tmp_path), "convert", "--code", "qe", "--batch", "--calc-type", "SP", "NiO.mcif", cwd=work)
        assert p.returncode == 0, p.stderr[-3000:]
        (pwi,) = [f for f in written(work, keep=(".mcif",)) if f.suffix == ".pwi"]
        texts.append(pwi.read_text(encoding="utf-8"))
    words = [re.split(r"(-?\d+\.\d+(?:[eE][-+]?\d+)?)", t) for t in texts]
    assert len(words[0]) == len(words[1]) and words[0][0::2] == words[1][0::2]
    assert [float(x) for x in words[0][1::2]] == pytest.approx([float(x) for x in words[1][1::2]], abs=1e-6)
