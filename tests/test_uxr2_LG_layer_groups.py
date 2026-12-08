"""CRYSTAL's 80 layer groups in mace.utils.lowdim_groups, and the SLAB branch of the deck reader.

The operations of layer group n are the Hall entry ``mace.utils.setting.LAYER_SETTING_PROVED[n]``. Source of the
expected atoms: the CRYSTAL23 TESTGEOM runs of tests/data/sym_settings/crystal_layer/ (re3_<n>: three species on
general positions, every group), read here from CRYSTAL's printed tables, never from the Hall table. A SLAB deck
is read only in a group of ``LAYER_GROUP_PROVED`` (every group whose recorded TESTGEOM run passes here); a group
taken out of it is refused with the sentence of before.
"""
import json
import math
import re
import shutil
from pathlib import Path

import numpy as np
import pytest

from mace.utils import lowdim_groups as lg

DATA = Path(__file__).parent / "data"
RECORDED = DATA / "sym_settings" / "crystal_layer"
BASE = json.loads((DATA / "lowdim_groups" / "base_reads.json").read_text())
SUITE = Path(__file__).parent.parent / "examples" / "suite"


def _recorded(n):
    """(cell record, deck records, CRYSTAL's atoms) of run re3_<n>. The records and the atoms are (Z, x, y, z Å);
    a centered group's crystallographic table lists the primitive cell's atoms, so its (1/2, 1/2) copies are
    added (tests/data/sym_settings/crystal_layer/README.md)."""
    deck = (RECORDED / f"re3_{n:02d}.deck").read_text().splitlines()
    cell = [float(v) for v in deck[3].split()]
    records = [(int(w[0]), float(w[1]), float(w[2]), float(w[3])) for w in (ln.split() for ln in deck[5:8])]
    lines = (RECORDED / f"re3_{n:02d}.testgeom").read_text().splitlines()
    tables = {}
    for i, line in enumerate(lines):
        key = ("cell" if "ATOMS IN THE ASYMMETRIC UNIT" in line else
               "centered" if "COORDINATES IN THE CRYSTALLOGRAPHIC CELL" in line else None)
        if key:
            rows, j = [], i + 3
            while j < len(lines) and re.match(r"\s+\d+ [TF]\s+\d+", lines[j]):
                w = lines[j].split()
                rows.append((int(w[2]), float(w[4]), float(w[5]), float(w[6])))
                j += 1
            tables[key] = rows
    atoms = tables.get("centered", tables["cell"])
    if "centered" in tables:
        atoms = atoms + [(z, x + 0.5, y + 0.5, h) for z, x, y, h in atoms]
    return cell, records, atoms


def _abg(n, cell):
    """(a, b, gamma) of a layer group's cell record (oblique a b gamma; rectangular a b; square and hexagonal a)."""
    if n <= 7:
        return cell[0], cell[1], cell[2]
    if n <= 48:
        return cell[0], cell[1], 90.0
    return cell[0], cell[0], 90.0 if n <= 64 else 120.0


def _same_slab(got, want, a, b, gamma, tol=1e-6):
    """Two lists of (Z, x, y, z Å) are one set of atoms: each atom of one within ``tol`` Å of an atom of the same Z
    of the other, x and y modulo the cell, one to one."""
    if len(got) != len(want):
        return False
    g = math.radians(gamma)
    rows = np.array([[a, 0.0], [b * math.cos(g), b * math.sin(g)]])
    left = list(want)
    for z, x, y, h in got:
        best = None
        for k, (z2, x2, y2, h2) in enumerate(left):
            if z != z2:
                continue
            d = np.array([x - x2, y - y2])
            d -= np.round(d)
            dist = min(math.hypot(float(np.linalg.norm((d + (i, j)) @ rows)), h - h2)
                       for i in (-1, 0, 1) for j in (-1, 0, 1))
            if dist <= tol and (best is None or dist < best[1]):
                best = (k, dist)
        if best is None:
            return False
        left.pop(best[0])
    return not left


# ----------------------------------------------------------------------------------- the table
@pytest.mark.parametrize("n", range(1, 81))
def test_the_operations_expand_crystals_records_to_crystals_atoms(n):
    """For every group, the deck's three records expanded by layer_group_operations(n) are exactly the atoms
    CRYSTAL printed for them in its TESTGEOM run (positions within 1e-6 Å, as a set)."""
    pytest.importorskip("spglib")
    cell, records, atoms = _recorded(n)
    a, b, gamma = _abg(n, cell)
    species, coords = lg.expand_layer(n, [r[0] for r in records], [r[1:] for r in records], a, b, gamma)
    got = [(int(s), float(p[0]), float(p[1]), float(p[2])) for s, p in zip(species, coords)]
    assert _same_slab(got, atoms, a, b, gamma), (n, len(got), len(atoms))
    mats, shifts = lg.layer_group_operations(n)
    assert len(mats) == len(shifts) == len(atoms) // 3          # general positions: one image per operation
    assert np.all(np.abs(mats[:, 2, :2]) == 0) and np.all(np.abs(mats[:, :2, 2]) == 0)
    assert set(np.abs(mats[:, 2, 2]).tolist()) == {1.0}         # z goes to +z or -z alone
    assert np.all((coords[:, :2] >= 0.0) & (coords[:, :2] < 1.0))


def test_the_table_takes_crystals_numbers_only():
    with pytest.raises(ValueError, match="CRYSTAL numbers layer groups 1 to 80"):
        lg.layer_group_operations(81)
    with pytest.raises(ValueError, match="CRYSTAL numbers layer groups 1 to 80"):
        lg.layer_group_operations(0)


def test_an_atom_on_a_symmetry_element_is_one_atom():
    """hBN's boron at (1/3, 2/3, 0) in P -6 m 2 (group 78, 12 operations) sits on the threefold axis and the
    mirror plane: one atom in the cell, as CRYSTAL prints ("ATOMS IN THE UNIT CELL: 2" for B and N)."""
    pytest.importorskip("spglib")
    species, coords = lg.expand_layer(78, [5, 7], [[1 / 3, 2 / 3, 0.0], [2 / 3, 1 / 3, 0.0]], 2.49486, 2.49486, 120.0)
    assert list(species) == [5, 7] and np.allclose(coords, [[1 / 3, 2 / 3, 0.0], [2 / 3, 1 / 3, 0.0]])


def test_only_groups_with_a_proof_are_read():
    """Every proved group has its recorded TESTGEOM run, and that run passes the test above."""
    pytest.importorskip("spglib")
    assert lg.LAYER_GROUP_PROVED == frozenset(range(1, 81))
    for n in lg.LAYER_GROUP_PROVED:
        cell, records, atoms = _recorded(n)
        a, b, gamma = _abg(n, cell)
        species, coords = lg.expand_layer(n, [r[0] for r in records], [r[1:] for r in records], a, b, gamma)
        got = [(int(s), float(p[0]), float(p[1]), float(p[2])) for s, p in zip(species, coords)]
        assert _same_slab(got, atoms, a, b, gamma), n
    assert lg.is_proved("layer", 2) and not lg.is_proved("layer", 81)
    assert lg.is_proved("point", 44) and lg.is_proved("rod", 4)        # the other kinds are unchanged


# ----------------------------------------------------------------------------------- the reader
def _d12_atoms(path):
    pytest.importorskip("ase")
    from mace.preopt.structure_util import d12_atoms
    return d12_atoms(Path(path))


def _suite_deck(tmp_path, rel):
    src = SUITE / rel
    shutil.copy(src, tmp_path / src.name)
    return tmp_path / src.name


@pytest.mark.parametrize("rel,numbers", [("3-slab-2d/hBN/SP/hBN_sp.d12", [5, 7]),
                                         ("3-slab-2d/graphene/OPT/graphene_opt.d12", [6, 6])])
def test_a_slab_deck_in_a_proved_group_is_read_as_every_atom(tmp_path, rel, numbers):
    atoms, sg = _d12_atoms(_suite_deck(tmp_path, rel))
    assert sorted(atoms.numbers.tolist()) == numbers and sg == 1
    assert [bool(x) for x in atoms.pbc] == [True, True, False]
    assert np.isclose(atoms.cell.cellpar()[5], 120.0)


def test_the_crystal_backend_reads_the_slab_deck(tmp_path):
    """mace/codes/crystal/read.py input_structure: what the join of a run to its material reads first."""
    pytest.importorskip("ase")
    from mace.codes.crystal.read import CrystalRead
    got = CrystalRead().input_structure(_suite_deck(tmp_path, "3-slab-2d/graphene/SP/graphene_sp.d12"))
    assert got is not None and got.n_sites == 2


def test_an_unproved_layer_group_is_refused_with_the_sentence_of_before(tmp_path, monkeypatch):
    """slab2.deck (layer group 2) taken out of the proved set is refused with the sentence of before; in the set,
    it is read as its two images (by hand: P -1 sends (0.13, 0.27, 1.1) to (0.87, 0.73, -1.1))."""
    deck = tmp_path / "slab2.d12"
    shutil.copy(DATA / "lowdim_groups" / "decks" / "slab2.deck", deck)
    atoms, _sg = _d12_atoms(deck)
    assert atoms.numbers.tolist() == [6, 6] and sorted(np.round(atoms.positions[:, 2], 6).tolist()) == [-1.1, 1.1]
    monkeypatch.setattr(lg, "LAYER_GROUP_PROVED", lg.LAYER_GROUP_PROVED - {2})
    with pytest.raises(ValueError) as err:
        _d12_atoms(deck)
    assert [type(err.value).__name__, str(err.value)] == BASE["slab2_refusal"]


def test_a_proved_group_taken_out_is_refused_again(tmp_path, monkeypatch):
    monkeypatch.setattr(lg, "LAYER_GROUP_PROVED", frozenset())
    deck = _suite_deck(tmp_path, "3-slab-2d/hBN/SP/hBN_sp.d12")
    with pytest.raises(ValueError) as err:
        _d12_atoms(deck)
    assert str(err.value).startswith("hBN_sp.d12 is a SLAB deck in layer group 78: MACE reads a SLAB deck only in one of CRYSTAL's layer "
                                     "groups 1 to 80 that it has checked against CRYSTAL")


def test_mace_preopt_reads_the_slab_deck(tmp_path):
    """The real invocation path: `mace preopt` on the suite's graphene OPT deck (layer group 80) was refused;
    it now reads the two carbons and writes them."""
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
    _suite_deck(tmp_path, "3-slab-2d/graphene/OPT/graphene_opt.d12")
    out = subprocess.run([sys.executable, str(repo / "mace_cli"), "preopt", "graphene_opt.d12", "-o", "out",
                          "--json"], cwd=str(tmp_path), env=env, capture_output=True, text=True,
                         stdin=subprocess.DEVNULL)
    assert out.returncode == 0, out.stdout + out.stderr
    atoms = read(str(tmp_path / "out" / "graphene_opt_preopt.extxyz"))
    assert atoms.numbers.tolist() == [6, 6] and [bool(x) for x in atoms.pbc] == [True, True, False]
