"""U-412: the example suite's "Not working yet" list names only what still does not work (UXR2-ad row 13).

Re-run at this package's head (its hand-off has each command and what it printed): ``mace build save`` takes
``cell/mgo-supercell``'s CIF and ``enumerate/copper-gold-sqs``' candidate; the hand-off deck writer takes both
slabs (``cell/mgo-001-slab``, ``surfaces/twisted-bilayer-graphene``) into CRYSTAL; ``mace build rebuild
dedupe.build.json --compare dedupe.json --root <its folder>`` says same. Those notes are gone from the recipes'
table (``examples/gui/build_recipes.py`` NOTES), from the manifest and from the README; the notes of the Build tab
(not re-run here) and the ones still true stay.
"""
import importlib.util
import json
import sys

from helpers import REPO_ROOT

SUITE = REPO_ROOT / "examples" / "suite"
GONE = ("taking the slab into CRYSTAL is refused", "says different; run it inside the recipe folder",
        "refuses the candidate (a stored result is not checked)")


def _recipes():
    sys.path.insert(0, str(REPO_ROOT / "examples" / "gui"))
    spec = importlib.util.spec_from_file_location("build_recipes", REPO_ROOT / "examples" / "gui" / "build_recipes.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _notes(man):
    return {r["id"]: r.get("notes", []) for f in man["sections"]["builder"]["families"] for r in f["recipes"]}


def test_the_notes_of_what_works_now_are_gone():
    man = json.loads((SUITE / "MANIFEST.json").read_text(encoding="utf-8"))
    readme = (SUITE / "README.md").read_text(encoding="utf-8")
    for text in GONE:
        assert text not in readme, text
        assert not any(text in n for notes in _notes(man).values() for n in notes), text
    assert not any("Save… refuse" in n for n in _notes(man)["mgo-supercell"])
    assert any("Save… refuse" in n for n in _notes(man)["hkust-1"])          # not shown working: kept


def test_the_manifest_holds_the_tables_notes():
    br = _recipes()
    man = json.loads((SUITE / "MANIFEST.json").read_text(encoding="utf-8"))
    assert _notes(man) == {rid: list(br.NOTES.get(rid, [])) for rid in _notes(man)}
