"""The one SHRINK parser (`mace/codes/crystal/shrink.py`), read by `CrystalRead.kmesh_of`.

`mace.orbitals.kchoice._shrink_record` is `shrink.shrink_record` (P4-C2). `kmesh_of` gives what it gave
before it read through `shrink.py` (the literals below were recorded from the W9 base, 81e78b0b).
"""
from pathlib import Path

import pytest

from mace.codes.crystal import shrink

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent


def test_kchoice_shrink_record_is_the_one_parser():
    from mace.orbitals import kchoice
    assert kchoice._shrink_record is shrink.shrink_record


@pytest.mark.parametrize("text, want", [
    ("t\nCRYSTAL\nSHRINK\n12 24\nEND\n", [["12", "24"], ["END"]]),
    ("t\nSLAB\nshrink\n0 10\n5 5 1\nEND\n", [["0", "10"], ["5", "5", "1"]]),
    ("t\nCRYSTAL\nSHRINK\n8 8\n", [["8", "8"]]),
    ("t\nCRYSTAL\nSHRINK\n", None),
    ("SHRINK\n8 8\n", None),          # line 1 is the title, never a record
    ("t\nCRYSTAL\nEND\n", None),
    ("", None),
])
def test_shrink_record_cases(text, want):
    assert shrink.shrink_record(text) == want


@pytest.mark.parametrize("rec, want", [
    ([["12", "24"]], ((12, 12, 12), 24)),
    ([["0", "10"], ["5", "5", "1"]], ((5, 5, 1), 10)),
    ([["0", "10"]], None),
    ([["0", "10"], ["5", "5"]], None),
    ([["x"]], None),
    ([["8"]], ((8, 8, 8), None)),
    ([["8", "y"]], None),
    ([["0", "10"], ["5", "z", "1"]], None),
    ([], None),
    ([[]], None),
    (None, None),
])
def test_mesh_factors(rec, want):
    assert shrink.mesh_factors(rec) == want


# -- kmesh_of reads through shrink.py: the values the W9 base gives ------------------------------------

PTO = ((3.94649838, 0.0, 0.0), (0.0, 3.94649838, 0.0), (0.0, 0.0, 3.94649838))
HBN = ((2.5, 0.0, 0.0), (-1.2499999999999996, 2.165063509461097, 0.0), None)


@pytest.mark.parametrize("rel, want", [
    ("tests/data/opt_restart/tqb_pto.d12",
     dict(grid=(12, 12, 12), shift=(0, 0, 0), cell=PTO, pbc=(True, True, True), spacing=None, gilat=24,
          rule="crystal:shrink")),
    ("tests/data/label_band/hbn_p1_slab.d12",
     dict(grid=(8, 8, 1), shift=(0, 0, 0), cell=HBN, pbc=(True, True, False), spacing=None, gilat=8,
          rule="crystal:shrink")),
    ("examples/suite/5-molecule-0d/EC/SP/EC_sp.d12", None),
])
def test_kmesh_of_repo_decks(rel, want):
    pytest.importorskip("ase")
    from mace.codes.crystal.backend import CrystalBackend
    from mace.core.kmesh import KMesh
    got = CrystalBackend().kmesh_of(REPO_ROOT / rel)
    assert got == (None if want is None else KMesh(**want))


DECK = "test\nCRYSTAL\n0 0 0\n225\n5.43\n1\n14 0.0 0.0 0.0\nEND\n99 0\nEND\nSHRINK\n%s\nEND\n"


@pytest.mark.parametrize("record", ["0 0\n0 0 0", "0 8"])
def test_kmesh_of_zero_factor_or_is_gives_none(tmp_path, record):
    # a zero factor, and a zero IS without its factor line: None at the W9 base (the KMesh constructor's
    # ValueError stays inside kmesh_of's try)
    from mace.codes.crystal.backend import CrystalBackend
    p = tmp_path / "zero.d12"
    p.write_text(DECK % record)
    assert CrystalBackend().kmesh_of(p) is None
