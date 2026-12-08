"""A gap read from a properties run's own NEWK mesh says so (U-373, EXT-21).

hBN's ORBITALS run restarts on a 2 x 2 k mesh ("RESTART WITH NEW K POINTS NET", "SHRINK FACTORS(MONK.) 2 2 1") and
prints "DIRECT ENERGY BAND GAP: 7.2833 eV" for it: the stored band gap was that mesh's, beside the SCF's 6.1238, with
nothing saying so. A stored property has no note field, so the note is a companion key, ``band_gap_mesh_note``
("from this run's 2 × 2 k mesh"); the gap itself is unchanged. CRYSTAL writes each mesh factor in three columns, so
hBN's TRANSPORT mesh prints "194194  1" (194 × 194). An SCF's gap has no note. Through mace_cli on the example
suite's outputs; each mesh and gap is read here from the output's own text.
"""
import re

import pytest

from test_uxr2_aa_util import suite_rows, suite_text

NOTE = "band_gap_mesh_note"


def _printed(*parts):
    """The output's NEWK mesh line (its three factors as printed) and the last gap it prints after it."""
    text = suite_text(*parts)
    after = text[text.rindex("RESTART WITH NEW K POINTS NET"):]
    mesh = re.search(r"SHRINK FACTORS\(MONK\.\)(.*?) SHRINK FACTOR\(GILAT\)", after).group(1)[-9:]
    gaps = re.findall(r"BAND GAP:\s*([\d.]+)\s*eV", after)
    return [int(mesh[i:i + 3]) for i in (0, 3, 6)], (float(gaps[-1]) if gaps else None)


@pytest.mark.parametrize("parts, note", [
    (("3-slab-2d", "hBN", "ORBITALS"), "from this run's 2 × 2 k mesh"),
    (("3-slab-2d", "hBN", "TRANSPORT"), "from this run's 194 × 194 k mesh"),
    (("4-polymer-1d", "polyacetylene", "ORBITALS"), "from this run's 2-point k mesh"),
    (("1-porous", "SOD", "DOSS"), "from this run's 5 × 5 × 5 k mesh"),
])
def test_a_newk_gap_names_its_mesh(tmp_path, parts, note):
    mesh, gap = _printed(*parts)
    got, _ = suite_rows(tmp_path, *parts)
    assert got["band_gap"] == pytest.approx(gap, abs=1e-9)
    assert note.startswith("from this run's " + " × ".join(str(n) for n in mesh if n > 1)) or "-point" in note
    assert got[NOTE] == note


def test_a_conducting_newk_block_too(tmp_path):
    # graphene's DOSS mesh ends "POSSIBLY CONDUCTING STATE": its stored gap 0 is that mesh's
    got, _ = suite_rows(tmp_path, "3-slab-2d", "graphene", "DOSS")
    assert (got["band_gap"], got[NOTE]) == (0.0, "from this run's 12 × 12 k mesh")


def test_an_scf_gap_has_no_note(tmp_path):
    got, _ = suite_rows(tmp_path, "3-slab-2d", "hBN", "SP")
    assert got["band_gap"] == pytest.approx(6.1238) and NOTE not in got


def test_the_key_is_registered():
    from mace.properties import display, inventory
    from mace.utils import property_keys
    k = property_keys.key(NOTE)
    assert (k.category, k.unit, k.type) == ("electronic", "category", "text")
    assert display.describe(NOTE)["label"] != NOTE
    row = next(r for r in inventory.stored() if r["name"] == NOTE)
    assert {"DOSS", "TRANSPORT", "ORBITALS"} <= set(row["calc_types"])
