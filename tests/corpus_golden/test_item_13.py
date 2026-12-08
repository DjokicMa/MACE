"""Golden item 13 (the final structure from each of the five output readers)
and the pure tests of its conversion and atom matching."""
import math

import pytest

from corpus_golden import item_13 as I
from corpus_golden.run import golden_params


@pytest.mark.parametrize("case_id", golden_params(13))
def test_item_13(case_id, golden):
    golden.check(13, case_id)


def test_lattice_rows_orthorhombic_and_hexagonal():
    rows = I.lattice_rows(2, 3, 4, 90, 90, 90)
    assert rows[0] == [2.0, 0.0, 0.0]
    assert rows[1] == [pytest.approx(0.0, abs=1e-15), pytest.approx(3.0), 0.0]
    assert rows[2] == [pytest.approx(0.0, abs=1e-15), pytest.approx(0.0, abs=1e-15), pytest.approx(4.0)]
    hexa = I.lattice_rows(2, 2, 5, 90, 90, 120)
    assert hexa[1] == [pytest.approx(-1.0), pytest.approx(math.sqrt(3)), 0.0]


def test_frac_to_cart_two_atom_cell():
    rows = [[4.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 6.0]]
    assert I.frac_to_cart([0.25, 0.5, 0.5], rows) == [1.0, 2.5, 3.0]
    assert I.frac_to_cart([0.0, 0.0, 0.0], rows) == [0.0, 0.0, 0.0]


def test_mixed_to_cart_slab_polymer_molecule():
    rows = [[4.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 600.0]]
    assert I.mixed_to_cart([0.5, 0.5, 1.5], rows, [True, True, False]) == [2.0, 2.5, 1.5]
    assert I.mixed_to_cart([0.5, 1.0, 2.0], rows, [True, False, False]) == [2.0, 1.0, 2.0]
    assert I.mixed_to_cart([1.0, 2.0, 3.0], rows, [False] * 3) == [1.0, 2.0, 3.0]


def _rec(species, positions, rows, status="ok"):
    pbc = [r is not None for r in rows] if rows else None
    return I.record(status, lattice=rows, pbc=pbc, species=species, positions=positions)


CUBE = [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]]


def test_matching_over_a_translation_and_swapped_order():
    a = _rec(["C", "O"], [[0.1, 0.1, 0.1], [2.0, 2.0, 2.0]], CUBE)
    b = _rec(["O", "C"], [[2.0, 2.0, 2.0], [4.1, -3.9, 0.1]], CUBE)       # C moved by (1, -2, 0) cells
    assert I.matched_diff(a, b) == pytest.approx(0.0, abs=1e-12)
    c = _rec(["C", "O"], [[0.1, 0.1, 0.1], [2.0, 2.0, 2.5]], CUBE)
    assert I.matched_diff(a, c) == pytest.approx(0.5)


def test_matching_non_periodic_and_species_mismatch():
    flat = [CUBE[0], CUBE[1], None]
    a = _rec(["C", "N"], [[0.0, 0.0, 0.0], [1.0, 1.0, 0.0]], flat)
    b = _rec(["C", "N"], [[4.0, 0.0, 3.0], [1.0, 1.0, 0.0]], flat)
    assert I.matched_diff(a, b) == pytest.approx(3.0)           # z is not periodic: no translation helps
    assert I.matched_diff(a, _rec(["C", "O"], [[0, 0, 0], [1, 1, 0]], flat)) is None
    assert I.matched_diff(a, _rec(None, None, None, status="none")) is None


def test_lattice_diff_uses_rows_both_give():
    a = _rec(["C"], [[0, 0, 0]], [CUBE[0], CUBE[1], None])
    b = _rec(["C"], [[0, 0, 0]], [[4.5, 0.0, 0.0], CUBE[1], CUBE[2]])
    assert I.lattice_diff(a, b) == pytest.approx(0.5)


def test_compare_lists_readers_with_nothing():
    ok = _rec(["C"], [[0, 0, 0]], CUBE)
    got = I.compare({"cif": ok, "recovery": I.record("none", "x"), "bz": ok,
                     "ions": I.record("raised", "E: x"), "gui": ok})
    assert got["nothing"] == ["recovery", "ions"]
    assert got["pairs"]["cif-bz"]["same_n_atoms"] is True and got["pairs"]["cif-bz"]["position_max_diff"] == 0.0
    assert got["pairs"]["cif-ions"]["both_ok"] is False and len(got["pairs"]) == 10


def test_pin_rounds_to_nine_decimals_and_sum_is_left_to_right():
    assert I.pin([[2.2714364187126272, -3.3375754284007173, 0.0]]) == [[2.271436419, -3.337575428, 0.0]]
    assert I.pin([[2.271436418712627]]) == I.pin([[2.2714364187126272]])
    assert str(I.pin([[-1.5e-16, 2.2e-16]])) == "[[0.0, 0.0]]"
    assert I._sum([0.1, 0.2, 0.3]) == (0.1 + 0.2) + 0.3          # builtin sum() on 3.12 gives 0.6
