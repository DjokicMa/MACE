"""What the setting reader and the deck writer do when ase or spglib cannot take the input: each handler
catches the errors its call raises for bad input and nothing else.

Sources of the expected errors: S-ase, ``ase.spacegroup.spacegroup.parse_sitesym`` (3.25.0 and 3.29.0 run on
the inputs below: a fourth component is an IndexError, a division by zero a ZeroDivisionError) and
``ase.io.cif.convert_value`` (a "?" stays a string, so ``float`` of it is a ValueError); S-spglib, spglib
2.6.0 and 2.8.0 run on the cells below: a failed search returns None with the old error handling and raises
``spglib.error.SpglibError`` with the new one (2.7 and later), a cell whose lists differ in length is a
TypeError up to 2.6 and a SpglibError from 2.7.
"""
import io
import sys

import numpy as np
import pytest

pytest.importorskip("ase", reason="CIF reading needs ase")
spglib = pytest.importorskip("spglib", reason="the checks read symmetry with spglib")

from mace.codes.crystal.d12 import NewCifToD12 as c2d  # noqa: E402
from mace.utils import cif_symbols, setting  # noqa: E402

PBNM = """data_t
_cell_length_a 5.0
_cell_length_b 6.0
_cell_length_c 7.0
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_space_group_name_H-M 'P b n m'
_symmetry_Int_Tables_number 62
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Ca1 Ca 0.01 0.03 0.25
Ti1 Ti 0.5 0.0 0.0
O1 O 0.07 0.48 0.25
O2 O 0.71 0.29 0.04
"""
OPERATORS = "_symmetry_Int_Tables_number 62\nloop_\n_symmetry_equiv_pos_as_xyz\n'x,y,z'\n%s\n"


def block(tmp_path, text):
    from ase.io.cif import parse_cif
    path = tmp_path / "t.cif"
    path.write_text(text)
    return list(parse_cif(str(path)))[0]


def spglib_error():
    """The class spglib raises for a failed search: its own from 2.7, TypeError (a malformed cell) before."""
    own = getattr(getattr(spglib, "error", None), "SpglibError", None)
    return own if isinstance(own, type) and issubclass(own, Exception) else TypeError


def test_spglib_errors_are_exception_classes_and_hold_spglib_s_own():
    errors = setting.spglib_errors()
    assert TypeError in errors and all(issubclass(e, Exception) for e in errors)
    assert spglib_error() in errors


def test_a_note_survives_a_closed_stderr(monkeypatch):
    closed = io.StringIO()
    closed.close()                      # print raises ValueError: I/O operation on closed file
    monkeypatch.setattr(sys, "stderr", closed)
    cif_symbols.notes()
    cif_symbols._say("a note for a closed stream (test_symmetry_error_paths)")
    assert cif_symbols.notes() == ["a note for a closed stream (test_symmetry_error_paths)"]


def test_a_coordinate_that_is_no_number_leaves_the_block_to_ase(tmp_path):
    b = block(tmp_path, PBNM.replace("Ti1 Ti 0.5 0.0 0.0", "Ti1 Ti 0.5 ? 0.0"))
    assert cif_symbols._records(b) is None
    assert cif_symbols.normalize_block(b) is b


@pytest.mark.parametrize("line, new", [("_cell_length_b 6.0\n", ""), ("_cell_length_b 6.0", "_cell_length_b ?")])
def test_a_missing_or_unreadable_cell_leaves_the_block_as_it_is(tmp_path, line, new):
    b = block(tmp_path, PBNM.replace(line, new))
    assert cif_symbols.normalize_block(b) is b


@pytest.mark.parametrize("operator", ["'-x+1/2,-y,-z,1'", "'-x+1/0,-y,-z'", "'-x+1/,-y,-z'"])
def test_an_operator_ase_cannot_parse_is_not_taken_for_an_inversion_off_the_origin(tmp_path, operator):
    b = block(tmp_path, PBNM.replace("_symmetry_Int_Tables_number 62\n", OPERATORS % operator))
    assert cif_symbols._center_off_origin(b, cif_symbols._operator_tags(b), 62) is False


def test_a_slab_spglib_does_not_take_has_no_layer_setting():
    if setting._layer_finder() is None:
        pytest.skip("this spglib has no layer groups")
    lattice = np.diag([3.0, 3.0, 20.0])
    # two positions, one atomic number
    assert setting.layer_setting_of(lattice, [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], [6]) is None
    # two atoms on one point: no group is found
    assert setting.layer_setting_of(lattice, [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], [6, 6]) is None


def kept_cif_data():
    """A P -1 cell (No. 2) whose CIF lists only x,y,z: the deck's inversion is not among its operators."""
    return {"spacegroup": 2, "cif_symops": [(np.eye(3, dtype=int), np.zeros(3))], "cif_lists_symops": True,
            "a": 4.0, "b": 5.0, "c": 6.0, "alpha": 80.0, "beta": 85.0, "gamma": 75.0,
            "positions": [[0.1, 0.2, 0.3], [0.6, 0.1, 0.8]], "atomic_numbers": [6, 8]}


@pytest.mark.parametrize("how", ["returns None", "raises"])
def test_a_kept_group_is_refused_alike_however_spglib_reports_no_group(monkeypatch, how):
    """spglib up to 2.6 returns None for a failed search, later ones raise: the refusal is the same."""
    def no_group(cell, symprec=1e-5, **kwargs):
        if how == "raises":
            raise spglib_error()("spacegroup search failed")
        return None

    monkeypatch.setattr(c2d.spglib, "get_symmetry_dataset", no_group)
    assert c2d._kept_group_refusal(kept_cif_data()) == c2d.SETTING_KEPT_GROUP.format(deck="P -1", number=2)


def test_the_setting_check_reports_spglib_s_error_and_hides_no_other(monkeypatch, capsys):
    cif_data = dict(kept_cif_data(), symbols=["C", "O"])

    def refuse(*args, **kwargs):
        raise spglib_error()("spacegroup search failed")

    monkeypatch.setattr(setting, "setting_of", refuse)
    assert c2d.deck_setting_step(cif_data, {}) is cif_data
    said = capsys.readouterr()
    assert "The setting of this CIF was not checked (spacegroup search failed)." in said.out + said.err

    def broken(*args, **kwargs):
        raise RuntimeError("not spglib's")

    monkeypatch.setattr(setting, "setting_of", broken)
    with pytest.raises(RuntimeError, match="not spglib's"):
        c2d.deck_setting_step(cif_data, {})


def test_a_chain_spglib_finds_no_operators_for_is_still_checked_as_one_piece(monkeypatch):
    def refuse(*args, **kwargs):
        raise spglib_error()("too close distance between atoms")

    monkeypatch.setattr(c2d.spglib, "get_symmetry", refuse)
    # a C2 chain along x through y = z = 0 (in one piece), and the same chain about y = z = 1/2 (cut in four)
    on_axis = {"cell_atoms": ([6, 6], [[0.0, 0.02, 0.0], [0.5, -0.02, 0.0]]), "cif_symops": None,
               "a": 2.5, "b": 20.0, "c": 20.0, "alpha": 90.0, "beta": 90.0, "gamma": 90.0}
    off_axis = dict(on_axis, cell_atoms=([6, 6], [[0.0, 0.52, 0.5], [0.5, 0.48, 0.5]]))
    assert c2d.rod_deck_refusal(on_axis) is None
    assert c2d.rod_deck_refusal(off_axis) == c2d.ROD_OFF_AXIS
