"""The search of magnetic orderings repeats a structure along its periodic vectors only. Runs without ASE.

By hand: with one magnetic atom per cell, an ordering in a doubled cell is fixed by whether the moment turns over along
each lattice vector, and at least one does. Two vectors (a slab) give 2 x 2 - 1 = 3 of them, one (a chain) 1, three (a
crystal) 7, none (a molecule) 0.
"""
import itertools

import pytest

from mace.core.structure import Structure
from mace.magnetic import cells, study

np = pytest.importorskip("numpy")
pytest.importorskip("spglib", reason="the orderings are searched with spglib")

CELL = np.diag([3.6, 4.1, 22.0])


def one_iron(flags, rows=CELL):
    """Fe and O of a flat layer (its vacuum along c), as a file would give them, periodic where ``flags`` says."""
    return Structure.from_cell([26, 8], np.array([(0, 0, .48), (.5, .5, .53)]) @ rows, rows.tolist(), pbc=flags)


def turned_over(ordering, structure):
    """For each periodic vector of ``structure``: whether the moment turns over along it."""
    st = ordering["structure"]
    lattice = np.array([v if v else np.eye(3)[k] * 1e6 for k, v in enumerate(st.lattice)])
    iron = [i for i, z in enumerate(st.numbers) if z == 26]
    out = []
    for step in structure.lattice:
        if step is None:
            continue
        for i in iron:
            off = np.linalg.solve(lattice.T, (np.array(st.positions[i]) - st.positions[iron[0]] - step))
            if np.allclose(off, np.round(off), atol=1e-6):
                out.append(st.magmoms[i] * st.magmoms[iron[0]] < 0)
    return tuple(out)


@pytest.mark.parametrize("flags", [(True, True, True), (True, True, False), (True, False, True), (False, True, True),
                                   (True, False, False), (False, True, False), (False, False, True)])
def test_doubled_cells_along_the_periodic_vectors(flags):
    structure = one_iron(flags)
    found = study.plan(structure, study.Request(order="antiferromagnetic", cell="2x"), code="crystal").orderings
    want = [x for x in itertools.product((False, True), repeat=sum(flags)) if any(x)]
    assert sorted(turned_over(o, structure) for o in found) == sorted(want)
    assert all(o["structure"].periodicity == sum(flags) and len(o["structure"].numbers) == 4 for o in found)


@pytest.mark.parametrize("cell", ["this", "2x", "4x"])
def test_a_molecule_has_no_larger_cell(cell):
    two = Structure.from_cell([26, 26, 8], [(0, 0, 0), (0, 0, 2.4), (0, 1.5, 1.0)], None, pbc=(False,) * 3)
    found = study.plan(two, study.Request(order="antiferromagnetic", cell=cell), code="crystal").orderings
    assert [len(o["structure"].numbers) for o in found] == [3]
    one = study.plan(one_iron((False,) * 3), study.Request(order="antiferromagnetic", cell=cell), code="crystal")
    assert one.orderings == [] and one.blocked


def test_custom_moments_on_a_molecule():
    two = Structure.from_cell([26, 26], [(0, 0, 0), (0, 0, 2.4)], None, pbc=(False,) * 3)
    found = study.plan(two, study.Request(order="custom", moments={1: 4, 2: -4}), code="crystal")
    assert [list(o["structure"].magmoms) for o in found.orderings] == [[4.0, -4.0]]


@pytest.mark.parametrize("flags,given", [((True, True, False), "1,1,2"), ((False, True, True), "2,1,1"),
                                         ((True, False, False), "1,2,1"), ((False,) * 3, "2,1,1")])
def test_a_supercell_across_the_vacuum_is_refused(flags, given):
    with pytest.raises(study.Refused, match="periodic axes only|no cell to repeat"):
        study.plan(one_iron(flags), study.Request(order="antiferromagnetic", supercell=given), code="crystal")


def test_the_periodic_vectors_come_first():
    """A 22 x 5.2 x 6.3 Å cell with its vacuum along a: 5.2 and 6.3 repeat, and "1,2,1" doubles the file's b."""
    st = Structure.from_cell([26], [(11.0, 0, 0)], np.diag([22.0, 5.2, 6.3]).tolist(), pbc=(False, True, True))
    assert [round(float(np.linalg.norm(v)), 9) for v in st.lattice[:2]] == [5.2, 6.3] and st.lattice[2] is None
    choice = cells.in_frame(cells.parse_cell("supercell", "1,2,1"), st)
    assert choice.matrix == ((2, 0, 0), (0, 1, 0), (0, 0, 1))
