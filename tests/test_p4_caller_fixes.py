"""P4-D2, gate I (c): both naming rules stay; their two callers are fixed.

Q1, the planner's copy step (`execute_calculation_sequence`, reached when a launch falls back to the
planner's own submission): a first-step deck whose copy name `<create_clean_material_id>_opt.d12`
was already taken was skipped silently, an earlier copy with other content was submitted in its
place, and the message counted every deck. Now, in name order, the later deck of a pair keeps its
own name, an identical earlier copy is reused, an earlier copy with other content is neither
overwritten nor submitted (no queue call that run), and the message counts what was prepared.

Q2, the engine's folder lookup (`get_workflow_output_base`'s last fallback, no workflow id
anywhere): `extract_core_material_name(id) in folder name` matched `1_dia` in `11_dia_sp`. Now a
step folder matches on the material id its `.workflow_metadata.json` records, or, without one, on
the exact folder name (`<core>_<calc>[n]`, the id or its core: 1.1.6 deck starts have none).

No corpus, no SLURM: the queue is a stub, the planner's ui is collected.
"""
import json
import os
import tarfile
from pathlib import Path

import pytest

from helpers import REPO_ROOT
from listed_p4_caller_fixes import build_tree, find_workflow, prepared_count, run_copy_step

PAIR = ("1_dia_opt_BULK_OPTGEOM.d12", "1_dia_opt_BULK_OPTGEOM_PBE.d12")   # both copy as 1_dia_opt_opt.d12
FIXTURES = REPO_ROOT / "tests" / "data" / "workflow_116" / "fixtures.tar.xz"


def _decks(folder, decks):
    folder.mkdir(parents=True, exist_ok=True)
    for name, text in decks.items():
        (folder / name).write_text(text)
    return folder


def _names(folder):
    return sorted(p.name for p in folder.iterdir() if p.suffix == ".d12")


def test_two_decks_with_one_copy_name_both_kept(tmp_path):
    inp = _decks(tmp_path / "in", {PAIR[0]: "deck one\n", PAIR[1]: "deck two\n"})
    work = _decks(tmp_path / "work", {})
    lines, calls = run_copy_step(inp, work)
    assert _names(work) == ["1_dia_opt_BULK_OPTGEOM_PBE.d12", "1_dia_opt_opt.d12"]
    assert (work / "1_dia_opt_opt.d12").read_text() == "deck one\n"          # the earlier name wins
    assert (work / PAIR[1]).read_text() == "deck two\n"
    assert calls == 1 and prepared_count(lines) == 2
    text = "\n".join(lines)
    assert "one job per material" in text and "1_dia" in text
    assert "Job submission completed!" in text


def test_an_identical_copy_is_reused(tmp_path):
    inp = _decks(tmp_path / "in", {PAIR[0]: "deck one\n"})
    work = _decks(tmp_path / "work", {"1_dia_opt_opt.d12": "deck one\n"})
    os.utime(work / "1_dia_opt_opt.d12", (1_000_000_000, 1_000_000_000))
    lines, calls = run_copy_step(inp, work)
    assert (work / "1_dia_opt_opt.d12").stat().st_mtime == 1_000_000_000
    assert _names(work) == ["1_dia_opt_opt.d12"]
    assert calls == 1 and prepared_count(lines) == 1
    assert any("1 reused" in line for line in lines)


def test_a_different_copy_is_neither_overwritten_nor_submitted(tmp_path):
    inp = _decks(tmp_path / "in", {PAIR[0]: "deck one\n", "graphene_SLAB.d12": "graphene\n"})
    work = _decks(tmp_path / "work", {"1_dia_opt_opt.d12": "an older deck\n"})
    lines, calls = run_copy_step(inp, work)
    assert (work / "1_dia_opt_opt.d12").read_text() == "an older deck\n"
    assert calls == 0
    text = "\n".join(lines)
    assert str(inp / PAIR[0]) in text and str(work / "1_dia_opt_opt.d12") in text
    assert "Job submission completed!" not in text
    assert prepared_count(lines) == 1 and "not prepared: 1" in text
    assert _names(work) == ["1_dia_opt_opt.d12", "graphene_opt.d12"]


def test_the_count_is_the_decks_prepared(tmp_path):
    decks = {PAIR[0]: "a\n", PAIR[1]: "b\n", "graphene_SLAB.d12": "g\n", "hBN_SP.d12": "h\n"}
    inp = _decks(tmp_path / "in", decks)
    work = _decks(tmp_path / "work", {"hBN_opt.d12": "h\n"})
    lines, calls = run_copy_step(inp, work)
    assert prepared_count(lines) == len(_names(work)) == 4
    assert any("(1 reused)" in line for line in lines)
    assert calls == 1


def test_input_folder_is_the_working_folder(tmp_path):
    work = _decks(tmp_path / "work", {"test1_opt.d12": "t\n", "graphene_SLAB.d12": "g\n"})
    lines, calls = run_copy_step(work, work)      # test1_opt.d12 copies onto itself: reused
    assert (work / "test1_opt.d12").read_text() == "t\n"
    assert calls == 1 and prepared_count(lines) == 2
    assert not any("Error during job submission" in line for line in lines)


def test_a_clash_inside_one_plan_is_not_an_existing_copy(tmp_path):
    """FIX-W11b (REV-W11 finding 1): test1.d12 and test1_opt.d12 both copy as test1_opt.d12, and the
    later deck's own name is the copy this run just wrote. It takes the first free name
    (test1_opt_2.d12) and is submitted; a second launch reuses both files. Before the fix the plan was
    refused on every launch."""
    from mace.database.materials import create_material_id_from_file as stored_id
    inp = _decks(tmp_path / "in", {"test1.d12": "deck one\n", "test1_opt.d12": "deck two\n"})
    work = _decks(tmp_path / "work", {})
    for launch in (1, 2):
        lines, calls = run_copy_step(inp, work)
        text = "\n".join(lines)
        assert calls == 1, (launch, text)
        assert _names(work) == ["test1_opt.d12", "test1_opt_2.d12"], launch
        assert (work / "test1_opt.d12").read_text() == "deck one\n"
        assert (work / "test1_opt_2.d12").read_text() == "deck two\n"
        assert prepared_count(lines) == 2, (launch, text)
        assert "already exists" not in text and "Nothing submitted" not in text, launch
        assert "Job submission completed!" in text
        assert any("test1_opt.d12, test1_opt_2.d12" in line and "one material" in line for line in lines)
        if launch == 1:
            assert any("test1_opt.d12" in line and "test1_opt_2.d12" in line and "Prepared:" in line
                       for line in lines), text
        else:
            assert any("(2 reused)" in line for line in lines), text
    assert stored_id("test1_opt_2.d12") == stored_id("test1_opt.d12") == stored_id("test1.d12")


def test_a_different_file_at_the_free_name_is_an_existing_copy(tmp_path):
    """The free-name order is deterministic (_2, _3, ...), and a different file already at the free
    name still behaves as an existing copy: neither overwritten nor submitted, both files named."""
    inp = _decks(tmp_path / "in", {"test1.d12": "one\n", "test1_opt.d12": "two\n"})
    work = _decks(tmp_path / "work", {"test1_opt_2.d12": "an older deck\n"})
    lines, calls = run_copy_step(inp, work)
    text = "\n".join(lines)
    assert (work / "test1_opt_2.d12").read_text() == "an older deck\n"
    assert calls == 0 and "not prepared: 1" in text
    assert str(inp / "test1_opt.d12") in text and str(work / "test1_opt_2.d12") in text


def _lookup(tmp_path, name, tree, query):
    base = tmp_path / name
    build_tree(base, tree)
    return find_workflow(base, query)


@pytest.mark.parametrize("tree,query", [
    (["workflow_A/step_002_SP/11_dia_sp\t11_dia"], "1_dia"),
    (["workflow_A/step_002_SP/SOD2_sp\t-"], "SOD"),
    (["workflow_A/step_003_BAND/diamond_slab_band\t-"], "diamond"),
    (["workflow_A/step_002_SP/1_dia_sp\t1_dia_x"], "1_dia"),        # the record names another material
], ids=["1_dia-in-11_dia_sp", "SOD-in-SOD2_sp", "diamond-in-diamond_slab_band", "metadata-wins"])
def test_lookup_does_not_join_another_material(tmp_path, tree, query):
    assert _lookup(tmp_path, "w", tree, query) is None


@pytest.mark.parametrize("tree,query", [
    (["workflow_A/step_002_SP/11_dia_sp\t11_dia"], "11_dia"),
    (["workflow_A/step_002_SP/SOD2_sp\t-"], "SOD2"),
    (["workflow_A/step_001_OPT/diamond\t-"], "diamond"),
    (["workflow_A/step_003_BAND/diamond_band2\t-"], "diamond"),
    (["workflow_A/step_002_OPT2/diamond_opt2\tdiamond"], "diamond"),
    (["workflow_A/step_001_OPT/1_dia\t-"], "1_dia"),
], ids=["metadata", "SOD2_sp", "deck-start", "band2", "opt2-metadata", "1_dia"])
def test_lookup_finds_its_own_material(tmp_path, tree, query):
    assert _lookup(tmp_path, "w", tree, query) == "workflow_A"


def test_lookup_takes_the_newest_matching_workflow(tmp_path):
    tree = ["workflow_old/step_002_SP/1_dia_sp\t-", "workflow_new/step_002_SP/11_dia_sp\t11_dia"]
    base = tmp_path / "w"
    build_tree(base, tree)
    os.utime(base / "workflow_outputs" / "workflow_old", (1_000_000_000, 1_000_000_000))
    assert find_workflow(base, "1_dia") == "workflow_old"
    assert find_workflow(base, "11_dia") == "workflow_new"


def test_a_116_deck_start_fixture_still_finds_its_workflow(tmp_path):
    """A 1.1.6 d12 launch: step_001_OPT/diamond has no .workflow_metadata.json."""
    with tarfile.open(FIXTURES) as tar:
        members = [m for m in tar.getmembers() if m.name.startswith("basic_opt-d12-launched/")]
        tar.extractall(tmp_path, members=members,
                       **({"filter": "data"} if hasattr(tarfile, "data_filter") else {}))
    base = tmp_path / "basic_opt-d12-launched" / "in"
    steps = sorted((base / "workflow_outputs").glob("workflow_*/step_001_OPT/diamond"))
    assert len(steps) == 1 and not (steps[0] / ".workflow_metadata.json").exists()
    assert find_workflow(base, "diamond") == steps[0].parent.parent.name
    assert find_workflow(base, "dia") is None
