"""Units as symbols and the words of an empty list (U-098, G2-29; class UXR2-I-ROWS: text only, no value moves).

A stored unit "1/K" shows as K⁻¹, "Hartree" as Ha, "seconds" as s, "degrees" as °; an electronic ZT says it is an
upper bound (the lattice's κ is left out); an empty list prints "no items". Through the Properties tab's route and
``mace database --action properties`` on diamond's SP run of the example suite.
"""
from pathlib import Path
from types import SimpleNamespace

import pytest

from test_uxr2_i1_util import suite, suite_db, cli, calc_by_type, rows  # noqa: F401


@pytest.mark.parametrize("unit, shown", [("1/K", "K⁻¹"), ("Hartree", "Ha"), ("seconds", "s"), ("degrees", "°"),
                                         ("eV", "eV"), ("dimensionless", "")])
def test_a_unit_as_its_symbol(unit, shown):
    from mace.properties import display
    assert display.unit_text(unit) == shown


def test_an_empty_list_and_the_upper_bound():
    from mace.properties import display
    assert display.format_value([]) == "no items" and display.format_value([1, 2]) == "list of 2 items"
    for k in ("transport_zt_electronic_max_avg", "transport_zt_electronic_max_xx"):
        assert "upper bound" in display.describe(k)["label"], k


def test_the_route_and_the_cli_print_the_symbols(suite):
    root, db = suite
    from mace.gui import properties_routes
    sp = calc_by_type(db, "diamond", "SP")
    top = Path(root).resolve()
    st = SimpleNamespace(root=top, rel=lambda p: Path(p).resolve().relative_to(top).as_posix(),
                         resolve=lambda p: (top / p).resolve())
    got = {r["name"]: r for r in properties_routes.run_view(st, None, hint=st.rel(db), calc_id=sp)["rows"]}
    stored = {r["property_name"]: r["property_value"] for r in rows(
        db, "SELECT property_name, property_value FROM properties WHERE calc_id = ?", (sp,))}
    assert got["total_energy_au"]["unit_text"] == "Ha" and got["total_energy_au"]["unit"] == "Hartree"
    assert got["total_energy_au"]["value"] == stored["total_energy_au"]                 # no value moves
    assert not [r["name"] for r in got.values() if r["unit_text"] in ("Hartree", "seconds", "1/K", "degrees")]
    text = cli(root, "database", "--action", "properties", "--calc-id", sp, "--db-path", db).stdout
    assert " Ha" in text and " Hartree" not in text, text
