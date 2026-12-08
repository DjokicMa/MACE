"""``mace manager`` submits every deck that has no calculation of its own (N-08; S-60; round 252 B and C; C2N-36,
C2N-220, C2N-221).

A deck is left alone only when a calculation records it (by any spelling of its path: a deck reached through a
symlink is the file it points to), or records its organized copy (``<type>/<material>/<material>_<type>.d12``), or
when its own output beside it is complete; a workflow's deck (its folder's ``.workflow_metadata.json`` names a row)
is never submitted by ``mace manager``. The new decks of one name are named together as a build of the tree names
them (``NiO_A``, ``NiO_B``), an OPT and an SP deck of one structure are one material, and before the first job the
decks 1.1.6 skipped (another deck of their name had a calculation) are listed; ``--max-jobs`` still limits a pass.

Every case runs ``mace manager`` through ``mace_cli`` on the logging fake SLURM (tests/fake_slurm.py) and reads
``./materials.db`` back. The decks are the example suite's diamond OPT deck, an SP deck made from it (its OPTGEOM
block left out), the NiO deck MACE wrote (tests/data/handoff_structures) and the CRYSTAL NiO study of
tests/test_mag_g_extract.py.
"""
import json
import re
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import REPO_ROOT
from fake_slurm import FakeSlurm
from test_names_manager_outputs import put

MACE_CLI = REPO_ROOT / "mace_cli"
OPT = REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond" / "OPT"
OPT_DECK = OPT / "diamond_opt.d12"
NIO_DECK = REPO_ROOT / "tests" / "data" / "handoff_structures" / "nio_afm.d12"
BRANCHES = REPO_ROOT / "tests" / "data" / "mag_golden" / "workflow" / "branches"


def sp_of(text):
    """The SP deck of an OPT deck: the same deck without its OPTGEOM block."""
    sp, n = re.subn(r"(?ms)^OPTGEOM[ \t]*\n.*?^ENDOPT[ \t]*\n", "", text, count=1)
    assert n == 1 and "OPTGEOM" not in sp.splitlines()[1:], text
    return sp


class Tree:
    """A working folder of decks, the fake SLURM and ``mace manager`` run in it."""

    def __init__(self, tmp):
        self.fake = FakeSlurm(tmp / "fs")
        env = dict(self.fake.env)
        home = tmp / "home"
        home.mkdir()
        env.update(HOME=str(home), USER="tester", MACE_SITE_CONFIG="none",
                   MACE_QUEUE_STATE_DIR=str(tmp / "queue_state"), XDG_CACHE_HOME=str(tmp / "cache"))
        for var in ("MACE_HOME", "PYTHONPATH"):
            env.pop(var, None)
        self.env = env
        self.work = tmp / "work"
        self.work.mkdir()

    def deck(self, rel, src=OPT_DECK, text=None):
        p = self.work / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(Path(src).read_text() if text is None else text)
        return p

    def jobs(self):
        return [c for c in self.fake.calls("sbatch") if "--test-only" not in c["argv"]]

    def manager(self, *args, cwd=None):
        """One ``mace manager`` pass; ``.sbatch``: the jobs it submitted."""
        if "--max-jobs" not in args:
            args += ("--max-jobs", "50", "--reserve", "0")
        before = len(self.jobs())
        p = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "manager", "--d12-dir", ".", *args],
                           cwd=str(cwd or self.work), env=self.env, capture_output=True, text=True, timeout=900)
        assert p.returncode == 0, p.stdout + p.stderr
        p.sbatch = len(self.jobs()) - before
        return p

    def materials(self):
        """{input file as the row records it, resolved: material id}."""
        with sqlite3.connect(str(self.work / "materials.db")) as conn:
            return {str(Path(i).resolve()): m for i, m in conn.execute("SELECT input_file, material_id "
                                                                         "FROM calculations")}

    def real(self, rel):
        return str((self.work / rel).resolve())


def listed(text, header):
    """The decks T-N15 lists under ``header`` (one per line, two columns in)."""
    lines = text.splitlines()
    assert header in lines, text
    out = []
    for line in lines[lines.index(header) + 1:]:
        if not re.fullmatch(r"  \S+\.d12", line):
            break
        out.append(line.strip())
    return out


def files_under(folder):
    """{path relative to ``folder``: bytes} of every file below it."""
    return {f.relative_to(folder).as_posix(): f.read_bytes() for f in folder.rglob("*") if f.is_file()}


def test_two_folders_of_one_name_are_both_submitted_and_named_as_a_build_names_them(tmp_path):
    t = Tree(tmp_path)
    t.deck("A/NiO.d12")
    t.deck("B/NiO.d12", NIO_DECK)
    p = t.manager()
    assert p.sbatch == 2, p.stdout + p.stderr
    assert listed(p.stdout, "1 deck not submitted before is submitted now:") == ["B/NiO.d12"]
    assert t.materials() == {t.real("A/NiO.d12"): "NiO_A", t.real("B/NiO.d12"): "NiO_B"}
    assert t.manager().sbatch == 0


def test_an_opt_and_an_sp_deck_of_one_name_in_one_folder_are_both_submitted(tmp_path):
    t = Tree(tmp_path)
    t.deck("NiO_opt.d12")
    t.deck("NiO_sp.d12", text=sp_of(OPT_DECK.read_text()))
    p = t.manager()
    assert p.sbatch == 2, p.stdout + p.stderr
    assert listed(p.stdout, "1 deck not submitted before is submitted now:") == ["NiO_sp.d12"]
    assert t.manager().sbatch == 0


def test_an_opt_and_an_sp_deck_of_one_structure_are_one_material(tmp_path):
    pytest.importorskip("ase")          # a CRYSTAL deck's structure is read through ase
    t = Tree(tmp_path)
    t.deck("NiO_opt.d12")
    t.deck("NiO_sp.d12", text=sp_of(OPT_DECK.read_text()))
    assert t.manager().sbatch == 2
    assert sorted(t.materials().values()) == ["NiO", "NiO"]


def test_a_tree_reached_through_a_symlink_submits_nothing_again(tmp_path):
    """The decks are symlinks to another folder's files (submitted in place: the files they point to), and the
    second pass reaches the folder through a symlink too."""
    t = Tree(tmp_path)
    for sub, src in (("A", OPT_DECK), ("B", NIO_DECK)):
        (tmp_path / "store" / sub).mkdir(parents=True)
        shutil.copyfile(src, tmp_path / "store" / sub / "run.d12")
        (t.work / sub).mkdir()
        (t.work / sub / "NiO.d12").symlink_to(tmp_path / "store" / sub / "run.d12")
    assert t.manager().sbatch == 2
    (tmp_path / "link").symlink_to(t.work)
    p = t.manager(cwd=tmp_path / "link")
    assert p.sbatch == 0, p.stdout + p.stderr


def test_organized_mode_submits_nothing_on_its_second_cycle(tmp_path):
    t = Tree(tmp_path)
    t.deck("A/NiO.d12")
    t.deck("B/NiO.d12", NIO_DECK)
    assert t.manager("--organize").sbatch == 2
    p = t.manager("--organize")
    assert p.sbatch == 0, p.stdout + p.stderr


def test_a_deck_whose_own_output_is_complete_is_not_submitted(tmp_path):
    t = Tree(tmp_path)
    t.deck("NiO.d12")
    put(OPT / "diamond_opt.out", t.work / "NiO.out")
    p = t.manager()
    assert p.sbatch == 0, p.stdout + p.stderr


def test_each_ordering_of_a_magnetic_study_is_submitted_once(tmp_path):
    pytest.importorskip("ase")          # the study is planned from NiO.cif read through ase
    from test_mag_g_extract import CRY_D12, DECK, nio_study
    from mace.magnetic import study
    t = Tree(tmp_path)
    for oid, folder in nio_study(t.work, "crystal").items():
        deck = folder / (DECK + ".d12")
        shutil.copyfile(CRY_D12, deck)
        study.add_inputs(folder.parent, oid, [deck])
    p = t.manager()
    assert p.sbatch == 3, p.stdout + p.stderr
    assert sorted(t.materials().values()) == ["NiO", "NiO", "NiO"]
    assert t.manager().sbatch == 0


def test_a_workflow_step_deck_is_never_submitted(tmp_path):
    t = Tree(tmp_path)
    deck = t.deck("step_001_OPT/NiO/NiO_opt.d12")
    (deck.parent / ".workflow_metadata.json").write_text(json.dumps(
        {"workflow_id": "workflow_20260101_000000", "step_num": 1, "calc_type": "OPT", "material_id": "NiO",
         "calc_id": "calc_0001"}))
    p = t.manager()
    assert p.sbatch == 0, p.stdout + p.stderr


def test_the_branch_decks_of_a_workflow_with_several_orderings_are_never_submitted(tmp_path):
    """The first step of a workflow with three NiO orderings as ``--execute`` writes it: the study folder and one
    branch folder per ordering (``NiO_sp_f<i>/``: the deck, ``.workflow_metadata.json`` naming the branch's row and
    the pointer ``magnetic_ordering.json``). The workflow submits those decks; ``mace manager`` submits none and
    adds no row."""
    t = Tree(tmp_path)
    shutil.copytree(BRANCHES, t.work, dirs_exist_ok=True)
    decks = sorted(t.work.glob("step_001_SP/*/*.d12"))
    assert [d.relative_to(t.work).as_posix() for d in decks] == \
        [f"step_001_SP/NiO_sp_f{i}/NiO_sp_f{i}.d12" for i in (1, 2, 3)]
    for d in decks:
        assert json.loads((d.parent / ".workflow_metadata.json").read_text())["calc_id"]
        assert (d.parent / "magnetic_ordering.json").is_file()
    before = files_under(t.work / "step_001_SP")
    p = t.manager()
    assert p.sbatch == 0, p.stdout + p.stderr
    with sqlite3.connect(str(t.work / "materials.db")) as conn:
        assert conn.execute("SELECT COUNT(*) FROM calculations").fetchone()[0] == 0
    assert files_under(t.work / "step_001_SP") == before


def test_a_branch_deck_whose_row_is_not_written_yet_is_not_submitted(tmp_path):
    """While the workflow writes a branch (the pointer, then the deck, then the row and its
    ``.workflow_metadata.json``), a ``mace manager`` pass over the step sees a deck with only the pointer beside it:
    it is the workflow's, and is not submitted."""
    t = Tree(tmp_path)
    shutil.copytree(BRANCHES, t.work, dirs_exist_ok=True)
    for m in sorted(t.work.glob("step_001_SP/*/.workflow_metadata.json")):
        m.unlink()
    before = files_under(t.work / "step_001_SP")
    p = t.manager()
    assert p.sbatch == 0, p.stdout + p.stderr
    assert files_under(t.work / "step_001_SP") == before


def test_a_deck_beside_a_pointer_outside_a_workflow_step_is_still_submitted(tmp_path):
    """The pointer alone is not enough: a deck beside ``magnetic_ordering.json`` in a folder that is not a step's
    (``step_<n>_<TYPE>/<run>/``), and a deck in a step's folder with neither pointer nor metadata, are submitted."""
    t = Tree(tmp_path)
    branch = BRANCHES / "step_001_SP" / "NiO_sp_f1"
    for rel in ("study/NiO_sp_f1", "step_001_SP/NiO_sp_f1"):
        (t.work / rel).mkdir(parents=True)
        shutil.copyfile(branch / "NiO_sp_f1.d12", t.work / rel / "NiO_sp_f1.d12")
    shutil.copyfile(branch / "magnetic_ordering.json", t.work / "study" / "NiO_sp_f1" / "magnetic_ordering.json")
    p = t.manager()
    assert p.sbatch == 2, p.stdout + p.stderr


def test_max_jobs_one_submits_one_deck_and_lists_every_deck_1_1_6_skipped(tmp_path):
    t = Tree(tmp_path)
    t.deck("X/NiO.d12")
    assert t.manager().sbatch == 1
    for record in t.fake.records():           # the queue is empty again
        t.fake.remove_record(record["id"])
    for sub in ("P", "Q", "R"):
        t.deck(f"{sub}/NiO.d12", NIO_DECK)
    p = t.manager("--max-jobs", "1", "--reserve", "0")
    assert p.sbatch == 1, p.stdout + p.stderr
    assert listed(p.stdout, "3 decks not submitted before are submitted now:") == \
        ["P/NiO.d12", "Q/NiO.d12", "R/NiO.d12"]
