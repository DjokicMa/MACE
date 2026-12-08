"""MOLECULE and POLYMER decks in a point or rod group above 1 are read as the whole molecule or cell.

Decks: tests/data/lowdim_groups/decks/ (the CRYSTAL23 manual's methane, urea and (SN)x; benzene), with their
every-atom twins. Source of the expected atoms (S3): what CRYSTAL23 printed for the same records in a
geometry-test run, tests/data/lowdim_groups/crystal/ (rm_methane, rm_urea, rm_benzene_x, rc_snx).
Every reader of a deck's atoms is covered: the function itself and each of its callers.
"""
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from mace.utils import lowdim_groups as lg

DATA = Path(__file__).parent / "data" / "lowdim_groups"
BASE = json.loads((DATA / "base_reads.json").read_text())
PARENTS = DATA / "parents"


class _Decks:
    """The decks of tests/data/lowdim_groups/decks (stored as NAME.deck) as NAME.d12 in a scratch folder."""
    folder = None

    def __truediv__(self, name):
        return self.folder / name


DECKS = _Decks()


@pytest.fixture(scope="module", autouse=True)
def _decks_as_d12(tmp_path_factory):
    DECKS.folder = tmp_path_factory.mktemp("decks")
    for src in sorted((DATA / "decks").glob("*.deck")):
        shutil.copy(src, DECKS.folder / (src.stem + ".d12"))
    yield

# deck, CRYSTAL's run of the same records, atoms (5, 8, 12, 4), the chain's cell (Å)
GROUP_DECKS = [("methane44", "rm_methane", 5, None), ("urea15", "rm_urea", 8, None),
               ("benzene40", "rm_benzene_x", 12, None), ("snx4", "rc_snx", 4, 4.431)]


def crystal_atoms(name):
    lines = (DATA / "crystal" / f"{name}.txt").read_text().splitlines()
    start = next(i for i, ln in enumerate(lines) if "COORDINATES OF THE EQUIVALENT ATOMS" in ln)
    z, pos = [], []
    for ln in lines[start + 1:]:
        if "NUMBER OF SYMMETRY OPERATORS" in ln:
            break
        p = ln.split()
        if len(p) == 8 and p[0].isdigit():
            z.append(int(p[3]))
            pos.append([float(x) for x in p[5:8]])
    return np.array(z), np.array(pos)


def same_set(a, b, za, zb, tol, period=None):
    if len(a) != len(b):
        return False
    d = np.asarray(a)[:, None, :] - np.asarray(b)[None, :, :]
    if period:
        d[:, :, 0] -= period * np.round(d[:, :, 0] / period)
    dist = np.linalg.norm(d, axis=2)
    dist[np.asarray(za)[:, None] != np.asarray(zb)[None, :]] = 1e9
    return dist.min(axis=1).max() <= tol and dist.min(axis=0).max() <= tol


def d12_atoms(path):
    pytest.importorskip("ase")
    from mace.preopt.structure_util import d12_atoms as read
    return read(Path(path))


# ----------------------------------------------------------------------------------- the reader itself
@pytest.mark.parametrize("deck,run,count,period", GROUP_DECKS)
def test_d12_atoms_reads_a_deck_in_a_proved_group(deck, run, count, period):
    atoms, sg = d12_atoms(DECKS / f"{deck}.d12")
    cz, cpos = crystal_atoms(run)                                   # S3
    assert len(atoms) == count == len(cpos) and sg == 1
    assert same_set(atoms.positions, cpos, atoms.numbers, cz, 1e-6, period)
    assert [bool(x) for x in atoms.pbc] == [period is not None, False, False]
    if period:
        assert np.allclose(atoms.cell.array[0], [period, 0.0, 0.0])


@pytest.mark.parametrize("deck,twin,period", [("methane44", "methane1", None), ("snx4", "snx1", 4.431)])
def test_group_deck_reads_as_its_every_atom_twin(deck, twin, period):
    a, _ = d12_atoms(DECKS / f"{deck}.d12")
    b, _ = d12_atoms(DECKS / f"{twin}.d12")
    assert same_set(a.positions, b.positions, a.numbers, b.numbers, 1e-6, period)
    assert np.allclose(a.cell.array, b.cell.array) and list(a.pbc) == list(b.pbc)
    assert np.allclose(a.info["mace_origin"], b.info["mace_origin"])


@pytest.mark.parametrize("deck", ["methane1", "snx1", "slab1"])
def test_group_1_decks_read_as_before(deck):
    atoms, sg = d12_atoms(DECKS / f"{deck}.d12")
    want = BASE[deck]
    assert sg == want["sg"] and atoms.numbers.tolist() == want["numbers"]
    assert atoms.positions.tolist() == want["positions"] and atoms.cell.array.tolist() == want["cell"]
    assert [bool(x) for x in atoms.pbc] == want["pbc"] and atoms.info["mace_origin"] == want["origin"]


def _renamed(sentence, old, new):
    return sentence.replace(old, new)


@pytest.mark.parametrize("deck,kind", [("methane44", "point"), ("snx4", "rod")])
def test_unproved_group_is_refused_with_the_same_sentence(deck, kind, monkeypatch):
    name = "POINT_GROUP_PROVED" if kind == "point" else "ROD_GROUP_PROVED"
    monkeypatch.setattr(lg, name, frozenset({1}))
    with pytest.raises(ValueError) as err:
        d12_atoms(DECKS / f"{deck}.d12")
    assert [type(err.value).__name__, str(err.value)] == BASE[f"{deck}_refusal"]


def test_unproved_group_still_points_at_the_output_beside_it(tmp_path, monkeypatch):
    from mace.preopt.structure_util import OpenInstead
    monkeypatch.setattr(lg, "POINT_GROUP_PROVED", frozenset({1}))
    shutil.copy(DECKS / "methane44.d12", tmp_path / "m.d12")
    (tmp_path / "m.out").write_text("an output\n")
    with pytest.raises(OpenInstead) as err:
        d12_atoms(tmp_path / "m.d12")
    assert err.value.path == tmp_path / "m.out"
    assert "m.d12 is a MOLECULE deck in point group 44" in str(err.value)


def test_a_slab_in_a_layer_group_is_refused_as_before(monkeypatch):
    """slab2.d12 (layer group 2, proved by its recorded TESTGEOM run: LG) is read as its two atoms; with group 2
    taken out of the proved set it is refused as before."""
    from mace.utils import lowdim_groups
    atoms, _sg = d12_atoms(DECKS / "slab2.d12")
    assert len(atoms) == 2
    monkeypatch.setattr(lowdim_groups, "LAYER_GROUP_PROVED", lowdim_groups.LAYER_GROUP_PROVED - {2})
    with pytest.raises(ValueError) as err:
        d12_atoms(DECKS / "slab2.d12")
    assert [type(err.value).__name__, str(err.value)] == BASE["slab2_refusal"]


def test_group_number_out_of_the_table_is_refused(tmp_path):
    text = (DECKS / "methane44.d12").read_text().replace("\n44\n", "\n48\n", 1)
    (tmp_path / "m48.d12").write_text(text)
    with pytest.raises(ValueError) as err:
        d12_atoms(tmp_path / "m48.d12")
    assert "m48.d12 is a MOLECULE deck in point group 48" in str(err.value)


def test_ecp_numbers_keep_their_element(tmp_path):
    """A record written with CRYSTAL's 200 + Z convention is the same element after the expansion."""
    text = (DECKS / "methane44.d12").read_text().replace("\n6 0.0 0.0 0.0\n", "\n206 0.0 0.0 0.0\n", 1)
    (tmp_path / "m.d12").write_text(text)
    atoms, _ = d12_atoms(tmp_path / "m.d12")
    assert sorted(atoms.numbers.tolist()) == [1, 1, 1, 1, 6]


# ---------------------------------------------------------------------------------------- its callers
def test_the_gui_opens_the_deck():
    """mace/gui/structures.py read_d12 and read_structure (the viewer, Setup's structure, the server)."""
    pytest.importorskip("ase")
    from mace.gui import structures
    payload = structures.read_d12(DECKS / "methane44.d12")
    assert payload["numbers"] == [6, 1, 1, 1, 1] and payload["formula"] == structures.read_d12(DECKS / "methane1.d12")["formula"]
    assert payload["pbc"] == [False, False, False] and payload["source"]["deck_spacegroup"] == 1
    chain = structures.read_structure(DECKS / "snx4.d12")
    assert sorted(chain["numbers"]) == [7, 7, 16, 16] and chain["pbc"] == [True, False, False]
    assert chain["dimensionality"] == structures.read_structure(DECKS / "snx1.d12")["dimensionality"]
    assert len(structures.read_structure(DECKS / "benzene40.d12")["numbers"]) == 12


def test_the_crystal_backend_reads_the_deck():
    """mace/codes/crystal/read.py input_structure."""
    pytest.importorskip("ase")
    from mace.codes.crystal.read import CrystalRead
    reader = CrystalRead()
    assert reader.input_structure(DECKS / "methane44.d12").n_sites == 5
    assert reader.input_structure(DECKS / "urea15.d12").n_sites == 8
    assert reader.input_structure(DECKS / "snx4.d12").n_sites == 4


def test_formula_and_material_info():
    """mace/codes/crystal/formula_extractor.py _info_from_d12 and material_info."""
    pytest.importorskip("ase")
    from mace.codes.crystal.formula_extractor import _info_from_d12, material_info
    assert _info_from_d12(DECKS / "methane44.d12") == _info_from_d12(DECKS / "methane1.d12")
    assert _info_from_d12(DECKS / "methane44.d12")["formula"] == "CH4"
    assert _info_from_d12(DECKS / "snx4.d12") == _info_from_d12(DECKS / "snx1.d12")
    assert material_info(d12_file=DECKS / "urea15.d12")["dimensionality"] == "MOLECULE"
    assert material_info(d12_file=DECKS / "benzene40.d12")["formula"] == "C6H6" or \
        material_info(d12_file=DECKS / "benzene40.d12")["cell_formula"] == "C6H6"


def test_mace_preopt_reads_the_deck():
    """mace/preopt/cli.py read_input."""
    pytest.importorskip("ase")
    from mace.preopt.cli import read_input
    atoms = read_input(DECKS / "methane44.d12")[0]
    assert sorted(atoms.numbers.tolist()) == [1, 1, 1, 1, 6]
    assert len(read_input(DECKS / "snx4.d12")[0]) == 4


def test_resource_suggestion_counts_every_atom():
    """mace/submission/resources_suggest.py: a deck in a point or rod group is sized by the whole molecule
    or cell. By hand: methane has 5 atoms; with STO-3G carbon has 5 functions (1s, 2s, three 2p) and each
    hydrogen 1, so 5 + 4 = 9 atomic orbitals. (SN)x has 4 atoms in the cell."""
    pytest.importorskip("ase")          # the deck reader needs ase; without it the records are counted
    from mace.submission.resources_suggest import deck_size
    group, twin = deck_size(DECKS / "methane44.d12"), deck_size(DECKS / "methane1.d12")
    assert (group.natoms, group.nao) == (5, 9)
    assert (twin.natoms, twin.nao) == (5, 9)
    assert (group.nirr, twin.nirr) == (2, 5)                    # the irreducible atoms are the deck's records
    chain, chain_twin = deck_size(DECKS / "snx4.d12"), deck_size(DECKS / "snx1.d12")
    assert (chain.natoms, chain.nao, chain.nk) == (chain_twin.natoms, chain_twin.nao, chain_twin.nk)
    assert deck_size(DECKS / "snx4.d12").natoms == 4 and deck_size(DECKS / "benzene40.d12").natoms == 12


def test_text_formula_counts_every_atom():
    """mace/codes/crystal/formula_extractor.py extract_formula_from_d12 (the queue manager's material
    info, mace/queue/manager.py): the formula of the whole molecule or cell. By hand: methane CH4, benzene
    C6H6, urea CO(NH2)2 = C N2 H4 O, (SN)x two S and two N in the cell."""
    pytest.importorskip("ase")          # the deck reader needs ase; without it the records are counted
    from mace.codes.crystal.formula_extractor import extract_formula_from_d12
    assert extract_formula_from_d12(DECKS / "methane1.d12") == "CH4"
    assert extract_formula_from_d12(DECKS / "methane44.d12") == "CH4"
    assert extract_formula_from_d12(DECKS / "benzene40.d12") == "C6H6"
    assert extract_formula_from_d12(DECKS / "urea15.d12") == "CN2H4O"
    assert extract_formula_from_d12(DECKS / "snx4.d12") == extract_formula_from_d12(DECKS / "snx1.d12") == "N2S2"
    assert extract_formula_from_d12(str(DECKS / "slab2.d12")) == "C"        # a SLAB deck: its records, as before


def test_the_deck_parser_reads_the_group_records():
    """mace/codes/crystal/d12/d12_input_parser.py: the group is the deck's own record."""
    from mace.codes.crystal.d12.d12_parsers import CrystalInputParser
    molecule = CrystalInputParser(str(DECKS / "methane44.d12")).parse()
    assert (molecule["dimensionality"], molecule["point_group"], len(molecule["atoms"])) == ("MOLECULE", 44, 2)
    chain = CrystalInputParser(str(DECKS / "snx4.d12")).parse()
    assert (chain["dimensionality"], chain["rod_group"], len(chain["atoms"])) == ("POLYMER", 4, 2)
    assert chain["cell_parameters"]["a"] == 4.431


def test_the_workflow_deck_settings_do_not_use_the_atoms():
    """mace/workflow/dummy_file_creator.py reads a deck's settings for its stand-in files; its group and
    atoms fields are the same for a deck in a group and for its every-atom twin's dimensionality."""
    from mace.workflow.dummy_file_creator import DummyFileCreator
    creator = DummyFileCreator()
    for deck, twin in (("methane44", "methane1"), ("snx4", "snx1")):
        got, base = creator.extract_d12_settings(DECKS / f"{deck}.d12"), creator.extract_d12_settings(DECKS / f"{twin}.d12")
        assert got["dimensionality"] == base["dimensionality"] and got["spacegroup"] == base["spacegroup"] == 1
        assert got["basis_set"] == base["basis_set"]


def test_preflight_takes_the_deck_as_text():
    """mace/submission/preflight.py adds its test keyword to the text and lets CRYSTAL read the geometry."""
    from mace.submission import preflight
    text = (DECKS / "methane44.d12").read_text()
    probe = preflight.insert_testpdim(text)
    assert "TESTPDIM" in probe and "\n44\n2\n6 0.0 0.0 0.0\n1 0.629 0.629 0.629\n" in probe


def test_mace_cli_reads_the_deck(tmp_path):
    """The real invocation path: `mace preopt` on a deck in a point group reads the whole molecule (it
    stopped at the reader before) and writes its five atoms."""
    import os
    import subprocess
    import sys
    pytest.importorskip("ase")
    from ase.io import read
    repo = Path(__file__).parent.parent
    env = dict(os.environ, XDG_DATA_HOME=str(tmp_path / "d"), XDG_CONFIG_HOME=str(tmp_path / "c"),
               XDG_CACHE_HOME=str(tmp_path / "k"), MACE_CONFIG_DIR=str(tmp_path / "c" / "mace"),
               MACE_QE_PSEUDO_ROOT=str(tmp_path / "p"))
    env.pop("PYTHONPATH", None)
    shutil.copy(DECKS / "methane44.d12", tmp_path)
    out = subprocess.run([sys.executable, str(repo / "mace_cli"), "preopt", "methane44.d12", "-o", "out", "--json"],
                         cwd=str(tmp_path), env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    assert out.returncode == 0, out.stdout + out.stderr
    atoms = read(str(tmp_path / "out" / "methane44_preopt.extxyz"))
    assert sorted(atoms.numbers.tolist()) == [1, 1, 1, 1, 6] and not any(atoms.pbc)


def test_a_point_group_deck_as_its_own_parent_keeps_its_structure(tmp_path):
    import os
    import subprocess
    import sys
    pytest.importorskip("ase")
    repo = Path(__file__).parent.parent
    env = dict(os.environ, XDG_DATA_HOME=str(tmp_path / "d"), XDG_CONFIG_HOME=str(tmp_path / "c"),
               XDG_CACHE_HOME=str(tmp_path / "k"), MACE_CONFIG_DIR=str(tmp_path / "c" / "mace"),
               MACE_QE_PSEUDO_ROOT=str(tmp_path / "p"))
    env.pop("PYTHONPATH", None)
    shutil.copy(DECKS / "methane44.d12", tmp_path / "m44.d12")
    out = subprocess.run([sys.executable, str(repo / "mace_cli"), "opt2d12", "--d12-file", "m44.d12",
                          "--non-interactive", "--calc-type", "SP"], cwd=str(tmp_path), env=env,
                         capture_output=True, text=True, stdin=subprocess.DEVNULL)
    assert out.returncode == 0, out.stdout + out.stderr
    new = [p for p in tmp_path.glob("*.d12") if p.name != "m44.d12"]
    assert len(new) == 1
    atoms, _ = d12_atoms(new[0])
    assert sorted(atoms.numbers.tolist()) == [1, 1, 1, 1, 6]


def test_recorded_follow_ups_of_the_base():
    """What follow-ups wrote before they carried a point group (tests/data/lowdim_groups/parents): from the
    output of a run in point group 44 the base wrote group 1 with the five atoms CRYSTAL printed; from a
    run in rod group 4 it kept the group and the two unique atoms."""
    methane = (PARENTS / "ru_methane44_sp_RHF_optimized.base.deck").read_text().splitlines()
    assert methane[1:4] == ["MOLECULE", "1", "5"]
    chain = (PARENTS / "ru_snx4_sp_RHF_optimized.base.deck").read_text().splitlines()
    assert chain[1:3] == ["POLYMER", "4"] and chain[4] == "2"
    wrong = (PARENTS / "deck_parent_methane44_sp_RHF.base.deck").read_text().splitlines()
    assert wrong[1:4] == ["MOLECULE", "1", "2"]                 # the defect the test above was written for
    out = (PARENTS / "ru_methane44.out.txt").read_text()
    assert " POINT  GROUP  N. 44                  :  -43M   OR  TD" in out      # CRYSTAL's line in a real output
    assert " POLYMER GROUP N.  4                  :  P 21 1 1" in (PARENTS / "ru_snx4.out.txt").read_text()
