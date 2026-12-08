"""MAG-b row 1: the magnetic CIF writer ``mace.utils.mcif.write_mcif`` (MAG-SPEC §3.7).

Every ordering is handed to the codes as a magnetic CIF of its own magnetic cell, so the writer must give back what
it was given: ``read_mcif(write_mcif(x))`` equals ``x`` (the cell to 1e-9, fractions to 1e-10, signed moments to
the 4 decimals written, the labels), and ``mace.codes.cli._read_cif`` (the route both codes take) reads the same
labels and moments. The cells: the orderings of the structures of SPEC §3.8 A (NiO, the sweep to 2x), B (Fe3O4,
this cell) and C (the CrI3 monolayer, this cell), built as MAG-a's tests build them, and the two NiO files of
``tests/data/mcif/`` as ``read_mcif`` expands them.
"""
import math
import re

import pytest

from helpers import REPO_ROOT
from mace.utils import mcif
from test_mag_a_enumeration import cri3, nio, spinel

DATA = REPO_ROOT / "tests" / "data" / "mcif"


def _cellpar(rows):
    import numpy as np
    r = np.asarray(rows, float)
    a, b, c = (float(np.linalg.norm(v)) for v in r)

    def angle(u, v):
        return math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(u, v) / np.linalg.norm(u) /
                                                                np.linalg.norm(v))))))
    return (a, b, c, angle(r[1], r[2]), angle(r[0], r[2]), angle(r[0], r[1]))


def _cell_of(structure):
    """(cellpar, symbols, fractions, labels, moments) of a magnetic cell, fractions wrapped as ``read_mcif`` wraps
    them, labels Ni1, Ni2, O1 ... per element."""
    from mace.magnetic import cells, sites
    rows, frac, _ = cells.boxed(structure)
    symbols = [sites.symbol(z) for z in structure.numbers]
    counter = {}
    labels = []
    for s in symbols:
        counter[s] = counter.get(s, 0) + 1
        labels.append("%s%d" % (s, counter[s]))
    moments = [float(m) for m in structure.magmoms] if structure.magmoms else [0.0] * len(symbols)
    return _cellpar(rows), symbols, [mcif._wrap(f) for f in frac], labels, moments


def _search_cells():
    from mace.magnetic import orderings
    out = []
    for name, st, cell in (("A", nio("primitive"), "2x"), ("B", spinel(), "this"), ("C", cri3(), "this")):
        res = orderings.search(st, order="all", cell=cell)
        for o in res.orderings:
            out.append(pytest.param(_cell_of(o["structure"]), id="%s-%s" % (name, o["id"])))
    return out


def _file_cells():
    out = []
    for name in ("NiO_afm_P1.mcif", "NiO_afm_R-3m.mcif"):
        c = mcif.read_mcif(DATA / name)
        out.append(pytest.param((c.cellpar, c.symbols, c.fractions, c.labels, c.moments), id=name))
    return out


CELLS = _search_cells() + _file_cells()


def _same(got, x):
    cellpar, symbols, fractions, labels, moments = x
    assert all(abs(a - b) < 1e-9 for a, b in zip(got.cellpar, cellpar)), (got.cellpar, cellpar)
    assert got.symbols == list(symbols)
    assert list(got.labels) == list(labels)
    assert len(got.fractions) == len(fractions)
    for f, g in zip(got.fractions, fractions):
        assert all(abs(a - b) < 1e-10 for a, b in zip(f, g)), (f, g)
    assert [round(m, 4) + 0.0 for m in got.moments] == [round(m, 4) + 0.0 for m in moments]


@pytest.mark.parametrize("x", CELLS)
def test_read_mcif_gives_back_what_write_mcif_wrote(tmp_path, x):
    path = tmp_path / "cell.mcif"
    text = mcif.write_mcif(path, *x, header=("source: test", "id: x"))
    assert path.read_bytes() == text.encode("utf-8") and b"\r" not in path.read_bytes()
    _same(mcif.read_mcif(path), x)


@pytest.mark.parametrize("x", CELLS)
def test_the_codes_reader_takes_the_same_labels_and_moments(tmp_path, x):
    pytest.importorskip("ase", reason="the codes' reader builds ASE atoms")
    from mace.codes.cli import _read_cif
    path = tmp_path / "cell.mcif"
    mcif.write_mcif(path, *x)
    atoms = _read_cif(path)
    assert [str(s) for s in atoms.arrays["labels"]] == list(x[3])
    assert [round(float(m), 4) + 0.0 for m in atoms.get_initial_magnetic_moments()] == \
        [round(m, 4) + 0.0 for m in x[4]]


def test_the_decimals_the_header_and_the_one_operation(tmp_path):
    x = _file_cells()[1].values[0]
    text = mcif.write_mcif(None, *x, header=("Made by MACE", "id: AFM-2\nclass: antiferromagnetic"))
    lines = text.split("\n")
    assert lines[0] == "# Made by MACE" and lines[1] == "# id: AFM-2 class: antiferromagnetic"
    assert lines[2] == "data_magnetic" and text.endswith("\n") and "\r" not in text
    assert re.search(r"^_cell_length_a +\d+\.\d{10}$", text, re.M)
    assert re.search(r"^_cell_angle_gamma +120\.0{10}$", text, re.M)
    assert re.search(r"^Ni1 Ni 0\.0{12} 0\.0{12} 0\.0{12}$", text, re.M)
    assert re.search(r"^O1 O \d\.\d{12} \d\.\d{12} \d\.\d{12}$", text, re.M)
    assert re.search(r"^Ni1 0\.0000 0\.0000 1\.9000$", text, re.M)
    assert re.search(r"^Ni2 0\.0000 0\.0000 -1\.9000$", text, re.M)
    assert text.count("x,y,z,+1") == 1 and "_space_group_symop_magn_operation.xyz" in text
    assert "_atom_site_moment.crystalaxis_z" in text and "O1 0.0000" not in text


def test_one_label_cannot_take_two_moments():
    with pytest.raises(ValueError):
        mcif.write_mcif(None, (4, 4, 4, 90, 90, 90), ["Ni", "Ni"], [(0, 0, 0), (0.5, 0.5, 0.5)], ["Ni1", "Ni1"],
                        [2.0, -2.0])
