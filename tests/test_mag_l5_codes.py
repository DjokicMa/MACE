"""MAG-L5: what differs per code in ``mace.magnetic`` is reached through the code's backend (CODES L5).

The typing of a magnetic cell for spglib is the backend's ``magnetic_types``, which calls the code's own function
(CRYSTAL: ``handoff_in._types`` on (Z, sign); Quantum ESPRESSO: ``write._types`` on the signed moments); T-13 is
added where the backend says ``magnetic_without_symmetry_below_3d`` (CRYSTAL). Every other code, a name no code has
and no code at all keep what they gave before: the neutral typing for None, the same ValueError otherwise, and no
T-13. The texts that differ per code are pinned in ``test_mag_b_texts.py``.
"""
import pytest

from mace.magnetic import code_backend, study, symmetry, texts

NUMBERS = (28, 28, 8, 8)
SIGNS = (1, -1, 1, 1)
MOMENTS = (2.0, 2.0, 0.5, 0.25)


def test_each_code_types_the_atoms_with_its_own_function():
    from mace.codes.crystal.handoff_in import _types as crystal_types
    from mace.codes.qe.write import _types as qe_types
    assert symmetry._typed(NUMBERS, SIGNS, MOMENTS, "crystal") == crystal_types(list(NUMBERS), list(SIGNS))[0]
    signed = [s * m for s, m in zip(SIGNS, MOMENTS)]
    assert symmetry._typed(NUMBERS, SIGNS, MOMENTS, "qe") == qe_types(list(NUMBERS), signed)[0]
    assert symmetry._typed(NUMBERS, SIGNS, MOMENTS, "crystal") == [1, 2, 3, 3]
    assert symmetry._typed(NUMBERS, SIGNS, MOMENTS, "qe") == [1, 2, 3, 4]
    assert symmetry._typed(NUMBERS, SIGNS, MOMENTS, None) == [1, 2, 3, 4]


@pytest.mark.parametrize("code", ["lammps", "no-such-code"])
def test_another_code_has_no_typing(code):
    with pytest.raises(ValueError, match=r"^the code is crystal, qe or None, not '%s'$" % code):
        symmetry._typed(NUMBERS, SIGNS, MOMENTS, code)


def test_code_backend_is_the_registry_and_none_for_no_code():
    from mace import codes
    assert code_backend("crystal") is codes.get("crystal") and code_backend("qe") is codes.get("qe")
    assert code_backend(None) is None and code_backend("no-such-code") is None


def test_t13_only_where_the_backend_says_so():
    """A CrI3 monolayer's ferromagnetic entry: CRYSTAL adds T-13, Quantum ESPRESSO and no code do not."""
    pytest.importorskip("spglib")
    from test_mag_a_enumeration import cri3
    req = study.Request(order="ferromagnetic")
    notes = {code: study.plan(cri3(), req, code=code).orderings[0]["notes"] for code in ("crystal", "qe")}
    assert texts.T13 in notes["crystal"] and texts.T13 not in notes["qe"]
    planned = study.plan(cri3(), req, code="crystal")
    for code in (None, "lammps", "no-such-code"):
        planned.code = code
        assert texts.T13 not in study._entry_notes(planned, planned.orderings[0])
    assert study._drops_symmetry_below_3d("crystal") and not study._drops_symmetry_below_3d("qe")
