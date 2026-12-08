"""Batch Setup's server functions for a magnetic order rule (MAG-SPEC §11.2), without a server or a browser.

* CRYSTAL's scan lists magnetic CIFs (``.mcif``) as every other code's does; a folder without one is listed in the
  walk's own order, as before.
* "Settings for all files" takes the Magnetic order rows of one rule for every structure: the order, where to
  search, all or the first N, the two "also write" switches and starting moments (no supercell, no ids, no lock).
* A file's settings file gets the rule's saved keys (``Request.saved`` in CRYSTAL's spelling), and a file without a
  rule keeps its settings file as it was; Antiferromagnetic without a pick is "All", as the list shows it.
"""
import json

import pytest

from mace.gui import batch
from mace.magnetic import study

RULE = {"magnetic.order": "antiferromagnetic", "magnetic.cell": "2x", "magnetic.pick": "first:2",
        "magnetic.with_fm": True}


def _cifs(folder, names):
    folder.mkdir(parents=True, exist_ok=True)
    for n in names:
        (folder / n).write_text("data_x\n")
    return folder


def test_crystal_scan_lists_magnetic_cifs(tmp_path):
    d = _cifs(tmp_path / "six", ["NiO.cif", "NiO_afm_R-3m.mcif"])
    r = batch.scan(tmp_path, d, "cif", None, False)
    assert [x["rel"] for x in r["rows"]] == ["six/NiO.cif", "six/NiO_afm_R-3m.mcif"], r
    assert all(x["eligible"] for x in r["rows"])


def test_a_folder_without_magnetic_cifs_is_listed_as_before(tmp_path):
    d = _cifs(tmp_path / "f", ["b.cif", "a.cif"])
    _cifs(d / "sub", ["c.cif"])
    r = batch.scan(tmp_path, d, "cif", None, True)
    assert [x["rel"] for x in r["rows"]] == ["f/a.cif", "f/b.cif", "f/sub/c.cif"], r


def test_the_rows_are_one_rule_for_every_structure():
    fields = batch.magnetic_fields()
    assert [f["key"] for f in fields] == list(batch.MAGNETIC_ROWS)
    assert all(f["section"] == "method" for f in fields)
    pick = next(f for f in fields if f["key"] == "magnetic.pick")
    assert pick["type"] == "orderings" and pick["source"] == "magnetic"


def test_a_settings_file_gets_the_rules_saved_keys():
    text = json.dumps({"basis_set": "POB-TZVP-REV2", "is_spin_polarized": True}, indent=2) + "\n"
    values = batch.magnetic_values(RULE)
    out = batch.with_rule(text, batch.magnetic_request(values))
    data = json.loads(out)
    saved = study.Request.from_mapping(values).saved("_")[0]
    assert {k: v for k, v in data.items() if k.startswith("magnetic_")} == saved
    assert saved["magnetic_order"] == "antiferromagnetic" and saved["magnetic_pick"] == "first:2"
    assert data["basis_set"] == "POB-TZVP-REV2" and out.endswith("}\n")
    assert batch.with_rule(text, batch.magnetic_request({})) == text


def test_antiferromagnetic_without_a_pick_is_all():
    values = batch.magnetic_values({"magnetic.order": "antiferromagnetic", "basis_set": "x"})
    assert values == {"magnetic.order": "antiferromagnetic", "magnetic.pick": "all"}
    assert batch.magnetic_values({"basis_set": "x"}) == {}


def test_an_order_that_is_not_one_is_refused():
    with pytest.raises(batch.BatchError):
        batch.magnetic_values({"magnetic.order": "sideways"})
