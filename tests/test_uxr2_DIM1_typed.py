"""A typed SLAB, POLYMER or MOLECULE on a cell CRYSTAL's writer cannot take as it is is turned first, as a detected
one is (Upgrading sentence S-52).

Before: a kind answered at the dimensionality question, read from an options file or a template was written from
the CIF's cell as it is: a molecule's positions as fraction x (a, b, c) and a slab's heights as c x z, so a molecule
in a slanted box or a slab whose vacuum is not along c came out with wrong interatomic distances.

Now: the cell is turned with GUI Setup's orienter (every distance kept) and the deck says so in one note; a cell the
writer takes as it is is written as before. Every conversion is `mace_cli convert` as a subprocess; the expected
distances come from the CIF the test wrote.
"""
import numpy as np
import pytest

from test_uxr2_DIM1_convert import (CUSTOM, ENTER, HBN, _cif_text, assert_same_distances, convert,
                                    graphene_vacuum_along_a, saved, water_triclinic)

pytest.importorskip("ase")
pytest.importorskip("spglib")


def test_a_molecule_answered_at_the_question_is_turned(tmp_path):
    water = water_triclinic()
    proc, out, decks, folder = convert(tmp_path, "water-4", {"water.cif": _cif_text(water)},
                                       "--low-dim-symmetry", "none", stdin=CUSTOM + "4\n" + ENTER)
    assert proc.returncode == 0 and list(decks) == ["water_MOLECULE_OPT_symm_HSE06-D3_POB-TZVP-REV2.d12"], out
    assert "Note: water.cif: moved into a cubic box (every distance kept) for its 0D molecule deck." in out
    assert_same_distances(next(iter(decks.values())), water)
    assert saved(folder)["dimensionality"] == "MOLECULE"


def test_a_slab_from_an_options_file_is_turned(tmp_path):
    layer = graphene_vacuum_along_a()
    proc, out, _, folder = convert(tmp_path, "enter", {"graphene_a.cif": _cif_text(layer)})
    options = dict(saved(folder), dimensionality="SLAB")
    proc, out, decks, _ = convert(tmp_path, "typed", {"graphene_a.cif": _cif_text(layer)}, options=options)
    assert proc.returncode == 0 and list(decks) == ["graphene_a_SLAB_OPT_symm_HSE06-D3_POB-TZVP-REV2.d12"], out
    assert ("Note: graphene_a.cif: turned so the vacuum is along c (every distance kept) for its 2D slab deck."
            in out.splitlines())
    assert_same_distances(next(iter(decks.values())), layer)


def test_hbn_given_as_a_molecule_is_put_in_a_cubic_box(tmp_path):
    proc, out, _, folder = convert(tmp_path, "enter", {"hBN.cif": HBN})
    options = dict(saved(folder), dimensionality="MOLECULE", low_dim_symmetry="NONE")
    proc, out, decks, _ = convert(tmp_path, "typed", {"hBN.cif": HBN}, options=options)
    assert proc.returncode == 0 and list(decks) == ["hBN_MOLECULE_OPT_symm_HSE06-D3_POB-TZVP-REV2.d12"], out
    assert "Note: hBN.cif: moved into a cubic box (every distance kept) for its 0D molecule deck." in out
    lines = next(iter(decks.values())).splitlines()
    assert lines[1:4] == ["MOLECULE", "1", "2"]
    xyz = np.array([[float(v) for v in ln.split()[1:4]] for ln in lines[4:6]])
    # B and N one bond apart, as in the CIF (a = 2.504 Å, the bond a / sqrt(3)); before, the hexagonal cell's
    # fractions times its lengths put them 2.504 Å apart
    assert abs(float(np.linalg.norm(xyz[1] - xyz[0])) - 2.504 / 3 ** 0.5) < 1e-4


def test_a_typed_kind_on_a_cell_the_writer_takes_is_written_as_before(tmp_path):
    proc, out, _, folder = convert(tmp_path, "enter", {"hBN.cif": HBN})
    deck_enter = next(iter(_decks(folder).values()))
    options = dict(saved(folder), dimensionality="SLAB")
    proc, out, decks, _ = convert(tmp_path, "typed", {"hBN.cif": HBN}, options=options)
    assert proc.returncode == 0 and list(decks.values()) == [deck_enter], out
    assert "turned" not in out and "moved into" not in out


def _decks(folder):
    return {p.name: p.read_text(encoding="utf-8") for p in sorted(folder.glob("*.d12"))}
