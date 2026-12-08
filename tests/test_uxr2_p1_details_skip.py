"""U-434 (a's row 7, measured: half of a cold Explorer listing went to the low-dimensional group finder): the
Explorer's details (builders.file_details) show a space group only, so they skip the rod and point group search;
every other caller of lowdim_groups.find searches as before, and a structure opened after its details were read
still has its point group."""
import pytest

pytest.importorskip("ase")
pytest.importorskip("spglib")

WATER = "3\nwater\nO 0.000 0.000 0.117\nH 0.000 0.757 -0.467\nH 0.000 -0.757 -0.467\n"


def test_details_skip_the_search_and_nothing_else_does(tmp_path, monkeypatch):
    from mace.gui import builders, structures
    from mace.utils import lowdim_groups as lg
    p = tmp_path / "water.xyz"
    p.write_text(WATER)
    calls = []
    real = lg._molecule_operations
    monkeypatch.setattr(lg, "_molecule_operations", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    d = builders.file_details(None, [str(p)])[str(p)]
    assert d["formula"] in ("H2O", "OH2") and d["n"] == 3 and d["sg"] is None, d
    assert calls == [], "the details searched for a point group"
    # outside the details: the search runs, and the opened structure has its group
    s = structures.read_structure(p)
    assert calls, "read_structure did not search"
    assert s["symmetry"]["point_group"].get("found") == lg.find(
        [[0, 0, 0.117], [0, 0.757, -0.467], [0, -0.757, -0.467]], [8, 1, 1]).number


def test_the_skip_is_scoped():
    from mace.utils import lowdim_groups as lg
    with lg.search_skipped():
        with pytest.raises(ValueError):
            lg.find([[0, 0, 0]], [1])
    assert lg.find([[0, 0, 0]], [1]).number >= 1
