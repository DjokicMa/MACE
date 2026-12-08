"""UXR2-FIX8 row 6: a k-point spacing that a cell's reciprocal length reaches within a rounding error gives
the grid of the exact value.

A child cell equal to its parent's within 4e-7 A, but written in another basis, is not "the same cell" for
map_kmesh (that test compares vectors component by component), so its grid is recomputed at the parent's
spacing. That spacing is |b| / n of the parent, and the child's |b| is a few parts in 1e7 longer: the ceil
gave 13x13x1 for the parent's 12x12x1. The transport rule's 1e-9 slack and every real cell's grid
(tests/test_core_kmesh.py's K2 gate over the suite and the corpus) stay as they are.
"""
import math

from mace.core.kmesh import KMesh, grid_from_spacing, map_kmesh

PBC2 = (True, True, False)
A = 2.49486          # hBN's in-plane lattice parameter (examples/suite/3-slab-2d/hBN)


def _hexagonal(a):
    return ((a, 0.0, 0.0), (-a / 2, a * math.sqrt(3) / 2, 0.0), (0.0, 0.0, 500.0))


def test_a_child_cell_equal_to_its_parent_in_another_basis_keeps_the_parents_grid():
    parent = KMesh(grid=(12, 12, 1), cell=_hexagonal(A), pbc=PBC2)
    h = _hexagonal(A - 4e-7)
    child = (h[1], h[0], h[2])                       # the same lattice, its two vectors swapped
    mesh, notes = map_kmesh(parent, child, PBC2)
    assert "recomputed" in notes[0], notes           # another basis: not the copy branch
    assert mesh.grid == (12, 12, 1), notes


def test_a_length_a_rounding_error_above_a_grid_step_gives_that_step():
    assert grid_from_spacing((1.2 * (1 + 2e-7), 1.2, 0.0), 0.1, PBC2) == (12, 12, 1)
    assert grid_from_spacing((3.07 * (1 + 5e-7),) * 3, 3.07 / 25, (True,) * 3) == (25, 25, 25)


def test_a_real_difference_still_takes_the_next_grid():
    # 1e-5 of the length (2.5e-5 A on a 2.5 A cell, above the 1e-5 A at which two cells are the same)
    assert grid_from_spacing((1.2 * (1 + 1e-5), 1.2, 0.0), 0.1, PBC2) == (13, 12, 1)
    assert grid_from_spacing((1.01, 0.0, 0.0), 0.1, (True, False, False)) == (11, 1, 1)
