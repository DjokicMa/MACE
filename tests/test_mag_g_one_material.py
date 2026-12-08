"""MAG-g rows 4 and 5: one study is one material on every recording route, and each run stores the group it ran in
(MAG-SPEC §5.2, §5.3; CM-09, C2M-01, C2M-25; U-385).

The three NiO orderings of a study (FM, AFM-1, AFM-2: three space groups, 225, 123 and 166, and in CRYSTAL the same
deck name in three folders) are three calculations of the material ``NiO`` through ``mace run --track``'s recording
(``local_run.Tracker``: the GUI's Run on This Node runs the same command) and through the database build
(``mace analyze --extract-properties --register``), for CRYSTAL and Quantum ESPRESSO. The database build used to
split them by space group (``distinct_material_id``): the same three files without the study file are still split
(nothing else changed); a run of another formula that a study lists is not captured (a warning, recorded as today);
CRYSTAL follow-ups linked by ``study.carry`` and the Quantum ESPRESSO follow-ups of row 3 are calculations of
``NiO`` too. A recorded study run's ``settings_json`` carries ``magnetic``. Row 5: the stored group is the group as
run (166 for the antiferromagnetic NiO runs of both codes).

These are test 0 of ``mace.core.names.material_for``: the study's material on every recording route.
"""
import contextlib
import io
import json
import os
import re
import shutil
import sqlite3
from pathlib import Path

import pytest

from test_mag_g_extract import (AG2S, CRY_GROUPS, CRY_OUT, DECK, build, crystal_tree, out_of, qe_tree,
                                stored)

from mace.magnetic import study

STUDY_KEYS = {"study", "id", "class", "fingerprint", "multiple", "parent_space_group"}


def calcs(db):
    with sqlite3.connect(str(db)) as conn:
        return {Path(o).resolve(): (m, json.loads(s or "{}"))
                for m, o, s in conn.execute("SELECT material_id, output_file, settings_json FROM calculations")}


def by_id(db, inputs):
    rows = calcs(db)
    return {oid: rows[out_of(inp).resolve()] for oid, inp in inputs.items()}


class _Opts:
    cores = 1


def track(cwd, inputs):
    """``mace run --track``'s recording of finished runs: ``Tracker.start`` then ``Tracker.finish`` per input."""
    from mace.submission import local_run
    here = os.getcwd()
    os.chdir(cwd)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            tracker = local_run.Tracker("test-host")
            for inp in inputs.values():
                deck = local_run.Deck(Path(inp), local_run.input_backend(Path(inp)))
                calc_id = tracker.start(deck, _Opts())
                deck.status, deck.out_fresh = "completed", True
                tracker.finish(calc_id, deck)
    finally:
        os.chdir(here)
    return Path(cwd) / "materials.db"


def test_the_crystal_build_keeps_one_material(tmp_path):
    decks = crystal_tree(tmp_path)
    db = tmp_path / "materials.db"
    build(tmp_path, "setup", db)
    got = by_id(db, decks)
    assert {oid: m for oid, (m, _s) in got.items()} == {"FM": "NiO", "AFM-1": "NiO", "AFM-2": "NiO"}
    head = json.loads((tmp_path / "setup" / "NiO" / study.STUDY_FILE).read_text())
    for oid, (_m, settings) in got.items():
        magnetic = settings["magnetic"]
        assert set(magnetic) == STUDY_KEYS
        assert (magnetic["study"], magnetic["id"], magnetic["parent_space_group"]) == (head["study"], oid, 225)
        assert magnetic["class"] == ("ferromagnetic" if oid == "FM" else "antiferromagnetic")
    with sqlite3.connect(str(db)) as conn:
        assert [r[0] for r in conn.execute("SELECT material_id FROM materials")] == ["NiO"]
    # row 5: each calculation stores the group it ran in (CRYSTAL: the deck's, as the output prints it)
    for oid, deck in decks.items():
        assert stored(db, out_of(deck))[0]["space_group_number"][0] == CRY_GROUPS[oid][1]


def test_without_the_study_file_the_orderings_of_one_structure_are_one_material(tmp_path):
    pytest.importorskip("ase", reason="the build compares structures through ASE (formula_extractor)")
    decks = crystal_tree(tmp_path)
    (tmp_path / "setup" / "NiO" / study.STUDY_FILE).unlink()
    db = tmp_path / "materials.db"
    p = build(tmp_path, "setup", db)
    got = {oid: m for oid, (m, _s) in by_id(db, decks).items()}
    assert got == {"AFM-1": "NiO", "AFM-2": "NiO", "FM": "NiO"}
    assert "a different structure (NiO) from material NiO" not in p.stdout
    assert not [s for _m, s in calcs(db).values() if "magnetic" in s]


def test_a_study_does_not_capture_a_run_of_another_formula(tmp_path):
    pytest.importorskip("ase", reason="the build compares structures through ASE (formula_extractor)")
    decks = crystal_tree(tmp_path)
    other = tmp_path / "setup" / "NiO" / "AFM-2b"
    other.mkdir()
    shutil.copyfile(AG2S, other / (DECK + ".out"))
    shutil.copyfile(decks["AFM-2"], other / (DECK + ".d12"))
    study.add_inputs(other.parent, "AFM-2", [other / (DECK + ".d12")])
    db = tmp_path / "materials.db"
    p = build(tmp_path, "setup", db)
    rows = calcs(db)
    assert rows[(other / (DECK + ".out")).resolve()][0] == "NiO_AFM-2b"
    assert "a magnetic study of NiO (NiO) lists it, but it is Ag2S" in p.stdout
    assert {m for oid, (m, _s) in by_id(db, decks).items()} == {"NiO"}


def test_crystal_follow_ups_are_calculations_of_the_study(tmp_path):
    """OPT folders outside the study's tree, linked by ``study.carry``: a pointer file names the ordering."""
    decks = crystal_tree(tmp_path)
    follow = {}
    for oid in ("FM", "AFM-2"):
        folder = tmp_path / "opt" / oid
        folder.mkdir(parents=True)
        name = "NiO_opt_" + oid
        shutil.copyfile(out_of(decks[oid]), folder / (name + ".out"))
        shutil.copyfile(decks[oid], folder / (name + ".d12"))
        study.carry(decks[oid], folder, inputs=[name + ".d12"])
        follow[oid] = folder / (name + ".d12")
    db = tmp_path / "materials.db"
    build(tmp_path, ".", db)
    rows = calcs(db)
    assert {rows[out_of(d).resolve()][0] for d in list(decks.values()) + list(follow.values())} == {"NiO"}
    assert rows[out_of(follow["AFM-2"]).resolve()][1]["magnetic"]["id"] == "AFM-2"


def test_the_crystal_track_route_keeps_one_material(tmp_path):
    decks = crystal_tree(tmp_path)
    db = track(tmp_path, decks)
    got = by_id(db, decks)
    assert {oid: m for oid, (m, _s) in got.items()} == {"FM": "NiO", "AFM-1": "NiO", "AFM-2": "NiO"}
    assert len({out_of(d).resolve() for d in decks.values()}) == 3 == len(calcs(db))


@pytest.mark.parametrize("route", ["track", "build"])
def test_quantum_espresso_routes_keep_one_material(tmp_path, route):
    inputs = qe_tree(tmp_path, ids=("FM", "AFM-1", "AFM-2"))
    db = tmp_path / "materials.db"
    if route == "track":
        track(tmp_path, inputs)
    else:
        build(tmp_path, "setup", db)
    got = by_id(db, inputs)
    assert {oid: m for oid, (m, _s) in got.items()} == {"FM": "NiO", "AFM-1": "NiO", "AFM-2": "NiO"}
    # row 5: the antiferromagnetic runs store the group of their cell with its species (U-385): R-3m
    for oid in ("AFM-1", "AFM-2"):
        assert stored(db, out_of(inputs[oid]))[0]["space_group_number"][0] == 166


def test_quantum_espresso_follow_ups_are_calculations_of_the_study(tmp_path):
    from test_mag_g_extract import QE_RUNS, copy_run
    inputs = qe_tree(tmp_path, ids=("FM", "AFM-2"))
    db = tmp_path / "materials.db"
    build(tmp_path, "setup", db)
    follow = []
    for oid in ("FM", "AFM-2"):
        inp = copy_run(*QE_RUNS[oid], tmp_path / "opt" / oid, "NiO_dft_qe_opt_PBE_pdnc04_" + oid, material="NiO")
        study.carry(inputs[oid], inp.parent, inputs=[inp.name])
        follow.append(inp)
    build(tmp_path, "opt", db)
    rows = calcs(db)
    assert {rows[out_of(i).resolve()][0] for i in list(inputs.values()) + follow} == {"NiO"}


def test_the_space_group_line_is_what_the_tree_edits():
    """The tree's copies differ from the real output in the space-group line alone."""
    text = CRY_OUT.read_text()
    assert len(re.findall(r"SPACE GROUP \(CENTROSYMMETRIC\)\s+:\s+R -3 M", text)) == 1
