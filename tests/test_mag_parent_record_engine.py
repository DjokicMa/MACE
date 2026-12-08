"""The parent record of a workflow step's deck when a material has several magnetic orderings (MAG-SPEC §12.3 item 7;
every CRYSTAL follow-up deck has its parent's record, ``<deck stem>.handoff/handoff.json``).

A follow-up step whose deck was written without its ordering's starting spins is refused before its row is made: no
row, no parent record, no lineage, and nothing of the step is left in its folder (no deck, no job script), as a deck
that misses its 2c matrix is not kept. A step that is not refused has its record and lineage: the record names its own
first step's output and calc id, and its row stores the edge and ``settings_json.parent`` that record gives.

The workflow is the one of ``tests/test_mag_m_branches.py`` (the example suite's NiO in CRYSTAL, ``SP, SP2``, the
orderings FM, AFM-1 and AFM-2); AFM-2's first step ends with the FM run's output, so its SP2 deck cannot carry
AFM-2's ATOMSPIN record and the step is refused.
"""
import os
from pathlib import Path

import pytest

from mag_callback import output_path
from test_mag_m_branches import crystal, finish_crystal_sps, of_step, ordering


@pytest.fixture(scope="module")
def refused(tmp_path_factory):
    """The workflow after every first step ended, AFM-2's with the FM run's output: (workflow, completion texts)."""
    w = crystal(tmp_path_factory.mktemp("mag_records"))
    texts = finish_crystal_sps(w, wrong={"AFM-2": "FM"})
    return w, texts


def _resolved(path) -> str:
    return os.path.realpath(str(path))


def test_a_refused_step_leaves_no_row_no_record_and_no_deck(refused):
    w, texts = refused
    (sp3,) = [r for r in of_step(w, "SP") if ordering(r) == "AFM-2"]
    said = f"SP2_2: not started from {sp3['calc_id']}: the ordering's starting spins were not carried"
    assert said in texts[-1], texts[-1][-6000:]
    folder = w.outputs / "step_002_SP2" / "NiO_sp2_f3"
    left = sorted(p.relative_to(w.outputs).as_posix() for p in folder.rglob("*")) if folder.exists() else []
    assert left == [], left
    rows = w.rows()
    assert not [r for r in rows if str(folder) in (r["input_file"] or "")]
    assert not [r for r in rows if sp3["calc_id"] in (r["settings"].get("parent_calc_id"),
                                                      (r["settings"].get("parent") or {}).get("calc_id"),
                                                      r.get("geometry_source_calc_id"))]


def test_a_step_that_is_not_refused_has_its_record_and_lineage(refused):
    from mace.codes import parent_run
    w, _ = refused
    sps = {r["settings"]["frame_branch"]: w.row(r["calc_id"]) for r in of_step(w, "SP")}
    sp2 = of_step(w, "SP2")
    assert [ordering(r) for r in sp2] == ["FM", "AFM-1"]
    for r in sp2:
        parent = sps[r["settings"]["frame_branch"]]
        deck = Path(r["input_file"])
        rec = parent_run.load_record(deck)
        assert rec is not None, sorted(p.name for p in deck.parent.iterdir())
        assert _resolved(deck.parent / rec["parent"]["path"]) == _resolved(output_path(parent)), rec
        assert rec["parent"]["calc_id"] == parent["calc_id"], rec
        assert r["settings"]["parent"]["calc_id"] == parent["calc_id"], r["settings"]
        assert r["geometry_source_calc_id"] == parent["calc_id"]
