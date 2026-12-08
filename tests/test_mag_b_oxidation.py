"""MAG-b row 2: the oxidation numbers of a CIF, ``mace.utils.mcif.oxidation_numbers`` (MAG-SPEC §3.1).

The question is not asked about an element whose every atom the file gives an ion without unpaired electrons
(Ti4+), so the file's own oxidation numbers are read: ``_atom_type_oxidation_number`` with ``_atom_type_symbol``,
and a charge in ``_atom_site_type_symbol`` (``Fe3+``, ``O2-``, ``Cu1+``, ``Fe+3``). Five small CIFs written here:
one per source, a mixed-valence one, one with a non-integer charge (and two sources that disagree), one without
either. With MAG-a's ``sites.asks``: the Ti4+ file asks nothing, the same file without the tags asks about Ti.
"""
import pytest

from mace.utils import mcif

pytest.importorskip("ase", reason="the oxidation numbers are read from the block ASE parses")

HEAD = """data_{name}
_cell_length_a 3.905
_cell_length_b 3.905
_cell_length_c 3.905
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_space_group_name_H-M 'P 1'
loop_
_symmetry_equiv_pos_as_xyz
x,y,z
"""
SITES = """loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
"""

TYPE_TABLE = HEAD.format(name="SrTiO3") + """loop_
_atom_type_symbol
_atom_type_oxidation_number
Sr 2
Ti 4
O -2
""" + SITES + """Sr1 Sr 0 0 0
Ti1 Ti 0.5 0.5 0.5
O1 O 0.5 0.5 0
O2 O 0.5 0 0.5
O3 O 0 0.5 0.5
"""

CHARGED = HEAD.format(name="charged") + SITES + """Cu1 Cu1+ 0 0 0
Fe1 Fe+3 0.5 0.5 0.5
Fe2 Fe3+ 0.5 0 0
O1 O2- 0 0.5 0.5
"""

MIXED = HEAD.format(name="mixed") + SITES + """Fe1 Fe2+ 0 0 0
Fe2 Fe3+ 0.5 0.5 0.5
Fe3 Fe3+ 0.5 0 0
O1 O2- 0 0.5 0.5
O2 O2- 0.5 0.5 0
"""

ODD = HEAD.format(name="odd") + """loop_
_atom_type_symbol
_atom_type_oxidation_number
Fe2.5+ 2.5
Mn2+ 3
O2- -2
""" + SITES + """Fe1 Fe2.5+ 0 0 0
Mn1 Mn2+ 0.5 0.5 0.5
O1 O2- 0 0.5 0.5
"""

PLAIN = HEAD.format(name="plain") + SITES + """Sr1 Sr 0 0 0
Ti1 Ti 0.5 0.5 0.5
O1 O 0.5 0.5 0
O2 O 0.5 0 0.5
O3 O 0 0.5 0.5
"""


def _file(tmp_path, text, name):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def test_the_atom_type_table(tmp_path):
    got = mcif.oxidation_numbers(_file(tmp_path, TYPE_TABLE, "SrTiO3.cif"))
    assert got == {"Sr": (2,), "Ti": (4,), "O": (-2, -2, -2), "Sr1": 2, "Ti1": 4, "O1": -2, "O2": -2, "O3": -2}


def test_charged_type_symbols(tmp_path):
    got = mcif.oxidation_numbers(_file(tmp_path, CHARGED, "charged.cif"))
    assert got == {"Cu": (1,), "Fe": (3, 3), "O": (-2,), "Cu1": 1, "Fe1": 3, "Fe2": 3, "O1": -2}


def test_mixed_valence(tmp_path):
    got = mcif.oxidation_numbers(_file(tmp_path, MIXED, "mixed.cif"))
    assert got == {"Fe": (2, 3, 3), "Fe1": 2, "Fe2": 3, "Fe3": 3, "O": (-2, -2), "O1": -2, "O2": -2}


def test_a_non_integer_and_two_sources_that_disagree(tmp_path):
    got = mcif.oxidation_numbers(_file(tmp_path, ODD, "odd.cif"))
    # Fe2.5+ is not an integer; Mn's table says 3 and its symbol 2+: both are None, and their labels left out
    assert got == {"Fe": (None,), "Mn": (None,), "O": (-2,), "O1": -2}


def test_a_file_without_the_tags(tmp_path):
    assert mcif.oxidation_numbers(_file(tmp_path, PLAIN, "plain.cif")) == {}


@pytest.mark.parametrize("text,asked", [(TYPE_TABLE, []), (PLAIN, ["Ti"])], ids=["Ti4+", "no-tags"])
def test_the_question_follows_the_file(tmp_path, text, asked):
    from mace.codes.cli import _read_cif
    from mace.core.structure import Structure
    from mace.magnetic import sites
    path = _file(tmp_path, text, "SrTiO3.cif")
    structure = Structure.from_ase(_read_cif(path), pbc=(True, True, True))
    assert sites.asks(structure, mcif.oxidation_numbers(path)) == asked


MAGNETITE = """data_magnetite
_cell_length_a 8.397
_cell_length_b 8.397
_cell_length_c 8.397
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_Int_Tables_number 227
_symmetry_space_group_name_H-M 'F d -3 m'
loop_
_atom_type_symbol
_atom_type_oxidation_number
Fe3+ 3
Fe2+ 2
O2- -2
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
Fe2 Fe2+ 0.625 0.625 0.625 1
Fe1 Fe3+ 0 0 0 1
O1 O2- 0.3799 0.3799 0.3799 1
"""


def test_a_file_expanded_with_symmetry_keeps_the_atom_order(tmp_path):
    """V1-MAG-b-3 (c), mutation M5: magnetite in Fd-3m (setting 1) with the 16d Fe2+ listed first: the element's
    tuple follows the expanded atoms, and the moments follow it (16d 4 μB, 8a 5 μB)."""
    from mace.codes.cli import _read_cif
    from mace.core.structure import Structure
    from mace.magnetic import sites
    path = _file(tmp_path, MAGNETITE, "magnetite.cif")
    ox = mcif.oxidation_numbers(path)
    assert ox["Fe"] == (2,) * 16 + (3,) * 8 and ox["Fe1"] == 3 and ox["Fe2"] == 2
    structure = Structure.from_ase(_read_cif(path), pbc=(True, True, True))
    table = sites.sites(structure, oxidation=ox)
    fe = [m for z, m in zip(structure.numbers, table.moments) if z == 26]
    assert fe == [4.0] * 16 + [5.0] * 8
