"""docs/versions.md says which CRYSTAL 17 features its table cannot hold (R456-E-5; FIX-P456g3).

The CRYSTAL17 manual marks DFT-D3, gCP and ROHF as new with respect to CRYSTAL14 (its "new features" list, p. 10,
bold italics; REVIEW-P456-E read it from the PDF whose sha256 ``tests/data/code_versions/manual_rows.json`` records).
The version checks read a selection's calculation type, method, dimensionality, ensemble and spin mode
(``mace.codes.base._FEATURE_AXES``): no axis holds a dispersion correction, a gCP term or ROHF, so none of the three can
be a row, and a CRYSTAL 14 site gets no refusal or note for a -D3 deck. The page says so where it says the CRYSTAL 14
rows are the manual's new features."""
from mace.codes import base

from helpers import REPO_ROOT


def test_the_crystal_14_line_names_what_the_table_leaves_out():
    assert "dispersion" not in base._FEATURE_AXES and "correction" not in base._FEATURE_AXES
    text = (REPO_ROOT / "docs" / "versions.md").read_text(encoding="utf-8")
    line = text[text.index("- **CRYSTAL 14**"):]
    line = line[:line.index("\n- **")]
    for word in ("D3", "gCP", "ROHF"):
        assert word in line, word
    assert "-D3 deck" in line
