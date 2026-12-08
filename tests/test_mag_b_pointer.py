"""MAG-b row 5: which study a run belongs to: ``study.find`` (two rules), ``study.point`` and ``study.carry``
(MAG-SPEC §5.3, §7.1, §11.3; C2M-01, C2M-25).

Rule 1 on every input of a tree ``write`` made; rule 2 through a pointer file in a follow-up's folder beside the
study (``step_001_SP/NiO_sp_f2/`` next to ``step_001_SP/NiO/``), with the study file present and after it is
deleted; ``"*"`` and a named entry; a second input of the same folder; ``carry`` through two follow-ups; ``carry``
from an input in no study writes nothing; a broken pointer is None, never an exception; the pointer's bytes are
canonical and no temporary file is left; and the material id of an input does not depend on the pointer beside it.
"""
import json
from pathlib import Path

import pytest

from mace.magnetic import study
from test_mag_b_study import nio_file, read


@pytest.fixture()
def tree(tmp_path):
    src = nio_file(tmp_path)
    structure = read(src)                       # the conventional cell, without ASE (V1-MAG-b-12)
    req = study.Request(order="antiferromagnetic", cell="2x", pick="all", with_fm=True, with_nm=True)
    st = study.plan(structure, req, code="crystal", source=src)
    steps = tmp_path / "step_001_SP"
    written = study.write(st, study.pick(st), steps, name="NiO")
    decks = {}
    for entry, mcif_path, folder in written:
        deck = folder / "NiO_CRYSTAL_SP_symm_HSESOL3C_SOLDEF2MSVP.d12"
        deck.write_text("deck\n", encoding="utf-8")
        study.add_inputs(folder.parent, entry["id"], [deck])
        decks[entry["id"]] = (deck, mcif_path)
    return steps, decks


def test_rule_1_finds_every_input_of_the_tree(tree):
    steps, decks = tree
    for ident, (deck, mcif_path) in decks.items():
        found = study.find(deck)
        assert found is not None, ident
        st, o = found
        assert o["id"] == ident and st["study"] and st["parent"]["space_group"] == 225
        assert {"id", "class", "fingerprint", "multiple"} <= set(o)
        if mcif_path is not None:
            assert study.find(mcif_path)[1]["id"] == ident
    assert study.find(steps / "NiO" / "AFM-1" / "other.d12") is None


def test_rule_2_through_a_pointer_beside_the_study(tree):
    steps, decks = tree
    folder = steps / "NiO_sp_f2"
    deck = folder / "NiO_sp_f2.d12"
    folder.mkdir()
    deck.write_text("deck\n", encoding="utf-8")
    assert study.find(deck) is None
    st, afm1 = study.find(decks["AFM-1"][0])
    written = study.point(folder, st, afm1, inputs=["NiO_sp_f2.d12"], study_file="../NiO/magnetic_orderings.json")
    assert written == folder / "magnetic_ordering.json"
    got_study, got = study.find(deck)
    assert got_study == json.loads((steps / "NiO" / "magnetic_orderings.json").read_text(encoding="utf-8"))
    assert {k: v for k, v in got.items() if k != "carried_from"} == afm1 and got["carried_from"] is None
    (steps / "NiO" / "magnetic_orderings.json").unlink()
    alone_study, alone = study.find(deck)
    assert alone_study["study"] == st["study"] and alone_study["parent"]["space_group"] == 225
    assert {k: alone[k] for k in ("id", "class", "fingerprint", "multiple")} == {
        k: afm1[k] for k in ("id", "class", "fingerprint", "multiple")}
    assert "carried_from" in alone


def test_star_answers_any_file_and_a_named_entry_wins(tree, tmp_path):
    steps, decks = tree
    st, afm1 = study.find(decks["AFM-1"][0])
    _, afm2 = study.find(decks["AFM-2"][0])
    folder = tmp_path / "wf" / "NiO_opt"
    study.point(folder, st, afm1)
    assert study.find(folder / "anything.d12")[1]["id"] == "AFM-1"
    study.point(folder, st, afm2, inputs=["NiO_opt.d12"])
    assert study.find(folder / "NiO_opt.d12")[1]["id"] == "AFM-2"
    assert study.find(folder / "other.d12")[1]["id"] == "AFM-1"
    # a second point for another name keeps the first entry
    study.point(folder, st, afm1, inputs=["NiO_opt2.d12"])
    data = json.loads((folder / "magnetic_ordering.json").read_text(encoding="utf-8"))
    assert sorted(data["inputs"]) == ["*", "NiO_opt.d12", "NiO_opt2.d12"]
    assert data["inputs"]["NiO_opt.d12"]["id"] == "AFM-2"


def test_carry_through_two_follow_ups(tree, tmp_path):
    steps, decks = tree
    sp = steps / "NiO_sp_f2"
    sp.mkdir()
    sp_deck = sp / "NiO_sp_f2.d12"
    sp_deck.write_text("deck\n", encoding="utf-8")
    st, afm1 = study.find(decks["AFM-1"][0])
    study.point(sp, st, afm1, inputs=["NiO_sp_f2.d12"], study_file="../NiO/magnetic_orderings.json")
    opt = tmp_path / "step_002_OPT" / "NiO_opt_f2"
    entry = study.carry(sp_deck, opt, inputs=["NiO_opt_f2.d12"])
    assert entry["id"] == "AFM-1" and entry["carried_from"] == "../../step_001_SP/NiO_sp_f2/NiO_sp_f2.d12"
    assert entry["study_file"] == "../../step_001_SP/NiO/magnetic_orderings.json"
    _, got = study.find(opt / "NiO_opt_f2.d12")
    assert got["id"] == "AFM-1" and got["carried_from"] == entry["carried_from"]
    third = tmp_path / "step_003_FREQ" / "NiO_freq_f2"
    again = study.carry(opt / "NiO_opt_f2.d12", third, inputs=["NiO_freq_f2.d12"])
    assert again["id"] == "AFM-1" and study.find(third / "NiO_freq_f2.d12")[1]["id"] == "AFM-1"
    # an input in no study: nothing written
    lone = tmp_path / "lone"
    lone.mkdir()
    (lone / "x.d12").write_text("deck\n", encoding="utf-8")
    assert study.carry(lone / "x.d12", tmp_path / "child") is None
    assert not (tmp_path / "child").exists()


def test_broken_pointers_are_none_and_the_bytes_canonical(tree, tmp_path):
    steps, decks = tree
    folder = tmp_path / "broken"
    folder.mkdir()
    (folder / "magnetic_ordering.json").write_text("{not json", encoding="utf-8")
    assert study.find(folder / "a.d12") is None
    (folder / "magnetic_ordering.json").write_text(json.dumps({"schema": "other/1", "inputs": {}}), encoding="utf-8")
    assert study.find(folder / "a.d12") is None
    st, afm1 = study.find(decks["AFM-1"][0])
    good = tmp_path / "good"
    path = study.point(good, st, afm1, inputs=["a.d12"])
    raw = path.read_bytes()
    assert raw == (json.dumps(json.loads(raw), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
                   + "\n").encode("utf-8")
    assert raw.endswith(b"}\n") and not raw.endswith(b"\n\n") and b"\r" not in raw
    assert sorted(p.name for p in good.iterdir()) == ["magnetic_ordering.json"]
    entry = json.loads(raw)["inputs"]["a.d12"]
    assert set(entry) == {"study", "id", "class", "fingerprint", "multiple", "parent_space_group", "study_file",
                          "carried_from"}
    assert json.loads(raw)["schema"] == "mace.magnetic-ordering/1"


def test_the_material_id_does_not_depend_on_the_pointer(tree, tmp_path):
    from mace.database.materials import create_material_id_from_file
    steps, decks = tree
    folder = tmp_path / "NiO_sp_f2"
    folder.mkdir()
    deck = folder / "NiO_sp_f2_CRYSTAL_SP_symm_HSESOL3C_SOLDEF2MSVP.d12"
    deck.write_text("deck\n", encoding="utf-8")
    before = create_material_id_from_file(str(deck))
    st, afm1 = study.find(decks["AFM-1"][0])
    study.point(folder, st, afm1, inputs=[deck.name])
    assert create_material_id_from_file(str(deck)) == before
    assert create_material_id_from_file(str(decks["AFM-1"][0])) == "NiO"


def test_a_pointer_to_another_study_file_keeps_its_own_study(tree, tmp_path):
    """V1-MAG-b-3 (a), mutation M1: a study_file that holds another study is not taken."""
    from test_mag_b_study import read
    steps, decks = tree
    st, afm1 = study.find(decks["AFM-1"][0])
    (tmp_path / "elsewhere").mkdir()
    other_src = nio_file(tmp_path / "elsewhere")
    other_src.write_text(other_src.read_text(encoding="utf-8") + "# another source\n", encoding="utf-8")
    other = study.plan(read(other_src), study.Request(order="antiferromagnetic", cell="2x"), code="qe",
                       source=other_src)
    study.write(other, study.pick(other, "AFM-1"), tmp_path / "elsewhere", name="NiO")   # it has an AFM-1 too
    folder = tmp_path / "child"
    study.point(folder, st, afm1, inputs=["c.d12"], study_file="../elsewhere/NiO/magnetic_orderings.json")
    got_study, got = study.find(folder / "c.d12")
    assert got_study["study"] == st["study"] != other.study
    assert "material" not in got_study and got["id"] == "AFM-1"


def test_point_replaces_the_entry_of_the_same_name(tree, tmp_path):
    """V1-MAG-b-3 (d), mutation M6."""
    steps, decks = tree
    st, afm1 = study.find(decks["AFM-1"][0])
    _, afm2 = study.find(decks["AFM-2"][0])
    folder = tmp_path / "again"
    study.point(folder, st, afm1, inputs=["a.d12"])
    study.point(folder, st, afm2, inputs=["a.d12"])
    assert study.find(folder / "a.d12")[1]["id"] == "AFM-2"
    data = json.loads((folder / "magnetic_ordering.json").read_text(encoding="utf-8"))
    assert list(data["inputs"]) == ["a.d12"]


def test_carry_with_no_input_names_writes_nothing(tree, tmp_path):
    """V1-MAG-b-4: inputs=[] names no input: carry returns None and writes nothing; point refuses it."""
    steps, decks = tree
    assert study.carry(decks["AFM-1"][0], tmp_path / "child", inputs=[]) is None
    assert not (tmp_path / "child").exists()
    st, afm1 = study.find(decks["AFM-1"][0])
    with pytest.raises(ValueError):
        study.point(tmp_path / "child2", st, afm1, inputs=[])
    assert not (tmp_path / "child2").exists()
