"""The items placed with UXR2-SF2 (LAUNCH-W7 notes section 2, SF2 (2)), each on the server's side of Setup; no browser.

- (c) point 5's server half: a dimensionality the server answered from the structure (``default_sources``
  "detected") says so in its line also when the CLI's own default is that kind (the converter-first run on a slab:
  "2D (slab): SLAB · detected from the structure", never "Default 2D (slab): SLAB · MACE"; p3's note).
- SF1's row 3 (U-029): the CIF/spglib space-group menu (its prompt "Enter your choice:") is titled by its question,
  "Space group (CIF and spglib differ)" with a hint, never "Options (asked 1)"; it stays under Other questions.
- (d) SPOLBP's Reference structure lists an output only when SPOLBP can read its wavefunction: ``<stem>.f9`` or
  ``<stem>.f98`` beside it (``properties.spolbp.wavefunction_of``), never a bare ``fort.9`` (NAMES-d1a's note)."""
import sys

import pytest

import guiharness as H

sys.path.insert(0, str(H.REPO_ROOT))
from mace.gui import setup as S  # noqa: E402


# ------------------------------------------------------------ (d) reference_candidates by SPOLBP's own rule
def test_the_reference_candidates_are_the_outputs_spolbp_reads(tmp_path):
    root = tmp_path / "served"
    for d in ("own", "f98", "bare", "empty", "other"):
        (root / d).mkdir(parents=True)
    me = root / "own" / "Si_sp.out"
    me.write_text("structure\n")
    (root / "own" / "Si_sp.f9").write_text("x")             # the structure's own output: left out
    (root / "f98" / "ref.out").write_text("ref\n")
    (root / "f98" / "ref.f98").write_text("x")
    (root / "bare" / "ref.out").write_text("ref\n")
    (root / "bare" / "fort.9").write_text("x")               # a bare fort.9: not this output's for SPOLBP
    (root / "empty" / "ref.out").write_text("ref\n")
    (root / "empty" / "ref.f9").write_text("")               # an empty wavefunction: none
    (root / "other" / "a.out").write_text("a\n")
    (root / "other" / "a.f9").write_text("x")
    (root / "other" / "b.out").write_text("b\n")
    (root / "other" / "b_sp.f9").write_text("x")             # another name's wavefunction: not b's
    assert S.reference_candidates(me, "own/Si_sp.out") == ["f98/ref.out", "other/a.out"]


# ------------------------------------------------------------ (c) point 5: the detected dimensionality's line
DIM = {"id": "dimensionality", "label": "Dimensionality", "section": "Structure", "kind": "menu", "how": "cli",
       "source": "MACE", "default": "SLAB", "value": "SLAB",
       "options": [{"head": "CRYSTAL", "num": 1, "text": "3D (bulk): CRYSTAL"}, {"head": "SLAB", "num": 2, "text": "2D (slab): SLAB"}]}


@pytest.mark.parametrize("changed", [False, True], ids=["the-cli-default", "an-answer"])
def test_a_detected_dimensionality_says_so(changed):
    row = {**DIM, "changed": changed}
    doc, _ = S.to_optionform([row], "cif2d12", "OPT", default_sources={"dimensionality": S.DETECTED})
    f = next(x for x in doc["fields"] if x["key"] == "dimensionality")
    assert f["default"]["line"] == "2D (slab): SLAB · detected from the structure", f["default"]
    # the page's own answer, or no source: the usual lines
    doc, _ = S.to_optionform([row], "cif2d12", "OPT")
    f = next(x for x in doc["fields"] if x["key"] == "dimensionality")
    assert f["default"]["line"] == ("Default 2D (slab): SLAB · yours" if changed else "Default 2D (slab): SLAB · MACE")


# ------------------------------------------------------------ SF1 row 3 (U-029): the space-group menu's title
def test_the_space_group_menu_has_a_title(tmp_path):
    pytest.importorskip("ase")
    from test_uxr2_SF1b_rows_api import _run
    cif = H.REPO_ROOT / "examples" / "suite" / "4-polymer-1d" / "polyacetylene" / "structure" / "polyacetylene.cif"
    r = _run(tmp_path, "cif2d12", "OPT", cif, {"dimensionality": "POLYMER"})
    rows = [x for x in r["form"] if x["id"].startswith("q:Enter your choice:")]
    assert rows, [x["id"] for x in r["form"]]
    for x in rows:
        # its words, not the prompt's "Options (asked 1)"; the key (what is posted) is the question's, as before
        assert (x["label"], x["section"]) == ("Space group (CIF and spglib differ)", "Other questions"), x
        assert x["hint"].startswith("the CIF's space group and the one spglib finds differ"), x
        assert [o["head"] for o in x["options"]][:1] and x["kind"] == "menu", x
