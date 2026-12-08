"""MAG-a row 1: the element table, ``ion_moment``, ``sites`` and ``asks`` (MAG-SPEC §3.1).

The element table is pinned element by element: ``test_listed_set_is_the_specs`` spells the listed set out,
``test_every_default_equals_its_formula`` and ``test_default_moments`` pin each listed element's default ion and
moment, ``test_unlisted_elements_have_no_default`` pins the rest, and ``test_ion_moment`` pins the ions the SPEC names.
"""
import pytest

from mace.core.structure import Structure
from mace.magnetic import sites

LISTED = {"Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu",
          "Mo", "Tc", "Ru", "Rh",
          "Re", "Os", "Ir",
          "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
          "U", "Np", "Pu", "Am", "Cm"}
DEFAULTS = {"Ti": 2, "V": 3, "Cr": 4, "Mn": 5, "Fe": 4, "Co": 3, "Ni": 2, "Cu": 1,
            "Mo": 2, "Tc": 3, "Ru": 2, "Rh": 1,
            "Re": 3, "Os": 2, "Ir": 1,
            "Ce": 1, "Pr": 2, "Nd": 3, "Pm": 4, "Sm": 5, "Eu": 6, "Gd": 7, "Tb": 6, "Dy": 5, "Ho": 4, "Er": 3,
            "Tm": 2, "Yb": 1,
            "U": 3, "Np": 4, "Pu": 5, "Am": 6, "Cm": 7}
DEFAULT_CHARGE = {"3d": 2, "4d": 4, "5d": 4, "4f": 3, "5f": 3}
ROWS = {"3d": "Sc Ti V Cr Mn Fe Co Ni Cu Zn", "4d": "Y Zr Nb Mo Tc Ru Rh Pd Ag Cd", "5d": "Hf Ta W Re Os Ir Pt Au Hg",
        "4f": "La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu",
        "5f": "Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr"}


def _structure(symbols, magmoms=None, labels=None):
    nums = [sites.number(s) for s in symbols]
    pos = [[1.5 * i, 0.3 * i, 0.7 * i] for i in range(len(nums))]
    fields = {}
    if magmoms is not None:
        fields["magmoms"] = magmoms
    if labels is not None:
        fields["labels"] = labels
    return Structure.from_cell(nums, pos, [[20.0, 0, 0], [0, 20.0, 0], [0, 0, 20.0]], pbc=(True, True, True),
                               **fields)


def test_table_rows_are_the_five_blocks():
    got = {}
    for sym, block, _, _, _ in sites.ELEMENTS:
        got.setdefault(block, []).append(sym)
    assert {k: " ".join(v) for k, v in got.items()} == ROWS


def test_listed_set_is_the_specs():
    assert {row[0] for row in sites.ELEMENTS if row[2]} == LISTED
    assert set(sites.DEFAULT_MOMENT_MUB) == LISTED


def test_default_moments():
    assert sites.DEFAULT_MOMENT_MUB == DEFAULTS


@pytest.mark.parametrize("row", [r for r in sites.ELEMENTS if r[2]], ids=lambda r: r[0])
def test_every_default_equals_its_formula(row):
    sym, block, _, charge, moment = row
    assert charge == DEFAULT_CHARGE[block]
    assert moment == sites.ion_moment(sym, charge)


def test_unlisted_elements_have_no_default():
    for sym, _, listed, _, moment in sites.ELEMENTS:
        if not listed:
            assert moment is None, sym


@pytest.mark.parametrize("sym,charge,expected", [
    ("Fe", 3, 5), ("Mn", 4, 3), ("Cr", 3, 3), ("Ni", 3, 3), ("Co", 3, 4), ("Fe", 2, 4), ("Cu", 1, 0), ("Cu", 2, 1),
    ("Ti", 4, 0), ("Ti", 3, 1), ("V", 5, 0), ("Ru", 4, 2), ("Ru", 3, 1), ("Ru", 5, 3), ("Ru", 2, 0), ("Rh", 3, 0),
    ("Rh", 4, 1), ("Ir", 3, 0), ("Ir", 4, 1), ("Os", 5, 3), ("Re", 6, 1), ("Mo", 6, 0), ("Mo", 4, 2), ("Ce", 4, 0),
    ("Ce", 3, 1), ("Eu", 2, 7), ("Eu", 3, 6), ("Gd", 3, 7), ("Yb", 2, 0), ("Yb", 3, 1), ("U", 6, 0), ("U", 4, 2),
])
def test_ion_moment(sym, charge, expected):
    assert sites.ion_moment(sym, charge) == expected


@pytest.mark.parametrize("charge", [1, 2, -2, 0, 3])
def test_ion_moment_of_oxygen_is_none(charge):
    assert sites.ion_moment("O", charge) is None


@pytest.mark.parametrize("charge", [0, -1, 2.0, 2.5, None, True])
def test_ion_moment_needs_a_positive_integer(charge):
    assert sites.ion_moment("Fe", charge) is None


@pytest.mark.parametrize("symbols,oxidation,expected", [
    (["Ni", "O"], None, ["Ni"]),
    (["Ti", "O", "O"], None, ["Ti"]),
    (["Ti", "O", "O"], {"Ti": (4,)}, []),
    (["Ti", "Ti", "O", "O", "O", "O"], {"Ti": (4, None)}, ["Ti"]),
    (["Ti", "Ti", "O", "O", "O", "O"], {"Ti": (3, 4)}, ["Ti"]),
    (["Cu", "Cl"], {"Cu": (1,)}, []),
    (["Li", "Co", "O", "O"], {"Co": (3,)}, ["Co"]),
    (["Fe", "S", "S"], {"Fe": (2,)}, ["Fe"]),
    (["Rh", "Cl", "Cl", "Cl"], {"Rh": (3,)}, []),
    (["Ni"], {"Ni": (0,)}, ["Ni"]),
    (["Ag", "Cl"], None, []),
    (["K", "Nb", "O", "O", "O"], None, []),
    (["Zn", "O"], None, []),
    (["W", "S", "S"], None, []),
    (["Pt", "Cl", "Cl"], None, []),
    (["C", "C"], None, []),
    (["Sr", "Ru", "O", "O", "O"], None, ["Ru"]),
])
def test_asks(symbols, oxidation, expected):
    assert sites.asks(_structure(symbols), oxidation) == expected


def test_asks_a_file_moment_on_any_element():
    st = _structure(["Mg", "O"], magmoms=[0.0, 0.5])
    assert sites.asks(st) == ["O"]


def test_asks_by_site_label():
    st = _structure(["Ti", "Ti", "O"], labels=["Ti1", "Ti2", "O1"])
    assert sites.asks(st, {"Ti": (None, None), "Ti1": 4, "Ti2": 4}) == []
    assert sites.asks(st, {"Ti": (None, None), "Ti1": 4, "Ti2": 3}) == ["Ti"]


def _row(table, element, label=None):
    rows = [r for r in table.rows if r.element == element and r.label == label]
    assert len(rows) == 1, table.rows
    return rows[0]


def test_sources_of_the_table():
    t = sites.sites(_structure(["Ni", "Ru", "Gd", "Ag", "O"]))
    assert _row(t, "Ni").source == "MACE's table: high-spin Ni2+" and _row(t, "Ni").moment == 2.0
    assert _row(t, "Ru").source == "MACE's table: low-spin Ru4+" and _row(t, "Ru").moment == 2.0
    assert _row(t, "Gd").source == "MACE's table: Gd3+" and _row(t, "Gd").moment == 7.0
    assert _row(t, "Ag").source == "MACE's table: not magnetic by default" and not _row(t, "Ag").magnetic
    assert _row(t, "O").source == "not magnetic" and not _row(t, "O").magnetic
    assert t.marks() == ((28, 2.0), (44, 2.0), (64, 7.0), (47, 0.0), (8, 0.0))


def test_oxidation_numbers_set_the_moment():
    t = sites.sites(_structure(["Fe", "Ru", "Gd", "O"]), oxidation={"Fe": (3,), "Ru": (4,), "Gd": (3,)})
    assert (_row(t, "Fe").moment, _row(t, "Fe").source) == (5.0, "the file's oxidation number: high-spin Fe3+")
    assert (_row(t, "Ru").moment, _row(t, "Ru").source) == (2.0, "the file's oxidation number: low-spin Ru4+")
    assert (_row(t, "Gd").moment, _row(t, "Gd").source) == (7.0, "the file's oxidation number: Gd3+")


def test_a_d0_oxidation_number_turns_the_element_off():
    t = sites.sites(_structure(["Ti", "O", "O"]), oxidation={"Ti": (4,)})
    assert not _row(t, "Ti").magnetic and _row(t, "Ti").source == "the file's oxidation number: high-spin Ti4+"


def test_the_files_moments_win_over_the_table():
    t = sites.sites(_structure(["Ni", "Ni", "O", "O"], magmoms=[1.7, -1.7, 0.0, 0.0]))
    row = _row(t, "Ni")
    assert (row.moment, row.source, row.atoms) == (1.7, "the file's moments", (1, 2))


def test_a_user_value_wins_over_the_file_and_the_table():
    st = _structure(["Ni", "Ni", "O", "O"], magmoms=[1.7, -1.7, 0.0, 0.0])
    row = _row(sites.sites(st, {"Ni": 3}), "Ni")
    assert (row.moment, row.source, row.magnetic) == (3.0, "yours", True)
    row = _row(sites.sites(st, {"Ni": -3}), "Ni")
    assert row.moment == 3.0


def test_zero_turns_an_element_off():
    t = sites.sites(_structure(["Ni", "O"]), {"Ni": 0})
    assert not _row(t, "Ni").magnetic and _row(t, "Ni").moment == 0.0
    assert t.magnetic_atoms() == ()


def test_turned_on_without_a_value_is_one_mub():
    t = sites.sites(_structure(["Ag", "Cl"]), {"Ag": None})
    row = _row(t, "Ag")
    assert (row.magnetic, row.moment, row.source) == (True, 1.0, "yours")


def test_rows_split_per_label_where_values_differ():
    st = _structure(["Fe", "Fe", "Fe", "O"], labels=["Fe1", "Fe2", "Fe2", "O1"])
    t = sites.sites(st, oxidation={"Fe": (3, 2, 2), "Fe1": 3, "Fe2": 2})
    assert [(r.element, r.label, r.atoms, r.moment) for r in t.rows] == [
        ("Fe", "Fe1", (1,), 5.0), ("Fe", "Fe2", (2, 3), 4.0), ("O", None, (4,), 0.0)]
    st = _structure(["Ni", "Ni", "O"])
    t = sites.sites(st, {1: 2.0, 2: 3.0})
    assert [(r.label, r.atoms, r.moment) for r in t.rows][:2] == [("Ni1", (1,), 2.0), ("Ni2", (2,), 3.0)]


def test_marks_round_to_a_hundredth():
    t = sites.sites(_structure(["Fe", "O"]), {"Fe": 4.444})
    assert t.marks()[0] == (26, 4.44)


@pytest.mark.parametrize("symbols,element,charge", [
    (["Pd", "Cl", "Cl"], "Pd", 2), (["Ag", "F", "F"], "Ag", 2), (["Au", "Cl", "Cl", "Cl"], "Au", 3),
    (["Nb", "O", "O"], "Nb", 4), (["W", "Cl", "Cl", "Cl", "Cl", "Cl"], "W", 5),
])
def test_an_oxidation_number_never_turns_an_unlisted_element_on(symbols, element, charge):
    """Rounds 233 and 236: an element out of the table is not asked about and gets no moment unless the user sets
    one, whatever the file's oxidation number."""
    st = _structure(symbols)
    ox = {element: (charge,)}
    row = _row(sites.sites(st, oxidation=ox), element)
    assert (row.magnetic, row.moment, row.source) == (False, 0.0, "MACE's table: not magnetic by default")
    assert sites.asks(st, ox) == []
    row = _row(sites.sites(st, {element: None}, oxidation=ox), element)
    assert (row.magnetic, row.moment, row.source) == (True, 1.0, "yours")
