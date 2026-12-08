"""A follow-up deck of a MOLECULE parent keeps the parent's point group (``mace opt2d12`` as a subprocess).

The parents are real CRYSTAL23 runs (HF, STO-3G), ``tests/data/lowdim_groups/parents/``:

* ``ru_methane44``: methane optimized in point group 44. Its output's lines (the source of every number
  here, quoted): `` POINT  GROUP  N. 44                  :  -43M   OR  TD`` and, under "FINAL OPTIMIZED
  GEOMETRY", `` ATOMS IN THE ASYMMETRIC UNIT    2 - ATOMS IN THE UNIT CELL:    5`` with
  ``1 T   6 C     0.000000000000E+00  0.000000000000E+00  0.000000000000E+00`` and
  ``2 T   1 H     6.252794027392E-01  6.252794027392E-01  6.252794027392E-01``.
* ``ru_methane1``: the same molecule optimized in point group 1; ``ru_snx4``: (SN)x in rod group 4.

``*.base.deck`` are the follow-ups written before follow-ups carried a point group: from the group-44
parent a deck in point group 1 with the five atoms; from the deck used as its own parent a deck in
point group 1 with only the two records (CH, not methane).
"""
import shutil
from pathlib import Path

import numpy as np
import pytest

from helpers import REPO_ROOT, mace_env, run_mace

PARENTS = REPO_ROOT / "tests" / "data" / "lowdim_groups" / "parents"
DECKS = REPO_ROOT / "tests" / "data" / "lowdim_groups" / "decks"


def env(tmp):
    return mace_env(tmp, XDG_DATA_HOME=str(tmp / "data"), MACE_QE_PSEUDO_ROOT=str(tmp / "pseudo"),
                    MACE_CONFIG_DIR=str(tmp / "config"))


def follow_up(tmp, name, calc="SP", deck=True, extra=()):
    """``mace opt2d12 --out-file <name>.out --non-interactive --calc-type <calc>`` in a folder holding the
    parent's output (and its deck when ``deck``); (process, output, the new deck's lines)."""
    folder = tmp / "work"
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy(PARENTS / f"{name}.out.txt", folder / f"{name}.out")
    if deck:
        shutil.copy(PARENTS / f"{name}.deck", folder / f"{name}.d12")
    proc = run_mace("opt2d12", "--out-file", f"{name}.out", "--non-interactive", "--calc-type", calc, *extra,
                    cwd=folder, env=env(tmp), stdin=None)
    new = sorted(p for p in folder.glob("*.d12") if p.name != f"{name}.d12")
    return proc, proc.stdout + proc.stderr, (new[0].read_text().splitlines() if new else None)


@pytest.mark.parametrize("deck", [True, False], ids=["deck-beside-the-output", "output-alone"])
def test_a_follow_up_of_the_point_group_44_parent_keeps_the_group(tmp_path, deck):
    """The first defect recorded for this change: the follow-up was MOLECULE / 1 with all five atoms."""
    proc, out, lines = follow_up(tmp_path, "ru_methane44", deck=deck)
    assert proc.returncode == 0 and lines, out
    assert lines[1:4] == ["MOLECULE", "44", "2"]
    assert lines[4] == "6 0.0000000000 0.0000000000 0.0000000000 Biso 1.000000 C"
    assert lines[5] == "1 0.6252794027 0.6252794027 0.6252794027 Biso 1.000000 H"
    assert lines[6] == "BASISSET"                      # nothing but the two unique atoms


@pytest.mark.parametrize("calc", ["SP", "OPT", "FREQ"])
def test_every_calculation_type_keeps_it(tmp_path, calc):
    proc, out, lines = follow_up(tmp_path, "ru_methane44", calc=calc)
    assert proc.returncode == 0 and lines, out
    assert lines[1:4] == ["MOLECULE", "44", "2"]


def test_the_follow_up_reads_as_methane(tmp_path):
    pytest.importorskip("ase")
    from mace.preopt.structure_util import d12_atoms
    proc, out, lines = follow_up(tmp_path, "ru_methane44")
    assert proc.returncode == 0, out
    new = next(p for p in (tmp_path / "work").glob("*.d12") if p.name != "ru_methane44.d12")
    atoms, _ = d12_atoms(new)
    assert sorted(atoms.numbers.tolist()) == [1, 1, 1, 1, 6]
    # C-H = 0.6252794027 x sqrt(3) = 1.083016 Å (the output's final geometry, above)
    d = sorted(atoms.get_distances(int(atoms.numbers.tolist().index(6)),
                                   [i for i, z in enumerate(atoms.numbers) if z == 1]))
    assert d == pytest.approx([1.083016] * 4, abs=1e-6)


@pytest.mark.parametrize("name", ["ru_methane1", "ru_snx4"])
def test_a_group_1_parent_and_a_rod_group_parent_give_the_follow_up_written_before(tmp_path, name):
    proc, out, lines = follow_up(tmp_path, name)
    assert proc.returncode == 0 and lines, out
    assert lines == (PARENTS / f"{name}_sp_RHF_optimized.base.deck").read_text().splitlines()
    assert "point group" not in out.lower()


def test_a_point_group_deck_as_its_own_parent(tmp_path):
    """``mace opt2d12 --d12-file`` on the manual's methane deck (point group 44, two records): the new deck is
    in point group 44 with the same two records, not MOLECULE / 1 / 2 (which is CH)."""
    folder = tmp_path / "work"
    folder.mkdir()
    shutil.copy(DECKS / "methane44.deck", folder / "m44.d12")
    proc = run_mace("opt2d12", "--d12-file", "m44.d12", "--non-interactive", "--calc-type", "SP", cwd=folder,
                    env=env(tmp_path), stdin=None)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    new = [p for p in folder.glob("*.d12") if p.name != "m44.d12"]
    assert len(new) == 1
    lines = new[0].read_text().splitlines()
    assert lines[1:4] == ["MOLECULE", "44", "2"]
    parent = [ln.split() for ln in (folder / "m44.d12").read_text().splitlines()[4:6]]
    got = [ln.split() for ln in lines[4:6]]
    assert [g[0] for g in got] == [p[0] for p in parent]
    assert [[float(v) for v in g[1:4]] for g in got] == [[float(v) for v in p[1:4]] for p in parent]


def test_a_group_1_deck_as_its_own_parent_is_written_as_before(tmp_path):
    folder = tmp_path / "work"
    folder.mkdir()
    shutil.copy(DECKS / "methane1.deck", folder / "m1.d12")
    proc = run_mace("opt2d12", "--d12-file", "m1.d12", "--non-interactive", "--calc-type", "SP", cwd=folder,
                    env=env(tmp_path), stdin=None)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    new = [p for p in folder.glob("*.d12") if p.name != "m1.d12"]
    lines = new[0].read_text().splitlines()
    assert lines[1:4] == ["MOLECULE", "1", "5"]
    assert all(len(ln.split()[1].split(".")[1]) == 6 for ln in lines[4:9])      # six decimals, as before


def test_a_follow_up_lists_the_atom_on_a_coordinate_plane(tmp_path):
    """``ammonia29_image_opt``: a real optimization (HF/STO-3G) in point group 29 whose deck, and so CRYSTAL's
    asymmetric unit, lists the H at 120 degrees: its last geometry prints
    ``2 T   1 H    -4.702805979...E-01  8.145498894...E-01 -1.064918709...E-01``. The follow-up lists the
    orbit's atom on the xz plane instead, as mace convert does: x = 2 x 0.4702805979 = 0.9405611958 (the
    three H are 120 degrees apart at the same distance from the axis), y = 0, the same z."""
    proc, out, lines = follow_up(tmp_path, "ammonia29_image_opt", calc="FREQ")
    assert proc.returncode == 0 and lines, out
    assert lines[1:4] == ["MOLECULE", "29", "2"]
    n, h = lines[4].split(), lines[5].split()
    assert n[0] == "7" and [float(v) for v in n[1:3]] == [0.0, 0.0] and not n[1].startswith("-")
    assert h[0] == "1" and float(h[2]) == 0.0
    assert float(h[1]) == pytest.approx(0.9405611958, abs=2e-9) and float(h[3]) == pytest.approx(-0.1064918709, abs=2e-9)


# --- a chain in the rod group MACE found (PB-SYM-c2) --------------------------------------------------------
# ``c2_polyacetylene14_opt``: the suite's polyacetylene written by mace convert in rod group 14 and optimized
# in it by CRYSTAL23 (HF/STO-3G, PB-SYM-c2's comparison run C). Its output's lines, quoted: `` POLYMER GROUP N.
# 14                  :  P 1 2/M 1`` and, under "FINAL OPTIMIZED GEOMETRY", ``ATOMS IN THE ASYMMETRIC UNIT    2 -
# ATOMS IN THE UNIT CELL:    4`` with ``1 T   6 C    -2.325485728855E-01 -5.505942367156E-17  3.278254079447E-01``
# and ``3 T   1 H    -2.340235048017E-01 -1.215237058613E-16  1.411944752764E+00``.
@pytest.mark.parametrize("calc", ["SP", "OPT"])
@pytest.mark.parametrize("deck", [True, False], ids=["deck-beside-the-output", "output-alone"])
def test_a_follow_up_of_a_chain_in_its_rod_group_keeps_the_group(tmp_path, calc, deck):
    proc, out, lines = follow_up(tmp_path, "c2_polyacetylene14_opt", calc=calc, deck=deck)
    assert proc.returncode == 0 and lines, out
    assert lines[1:3] == ["POLYMER", "14"] and lines[4] == "2"
    c, h = lines[5].split(), lines[6].split()
    assert (c[0], h[0]) == ("6", "1")
    assert float(c[1]) == pytest.approx(-0.2325485728855, abs=1e-12) and float(c[2]) == 0.0
    assert float(c[3]) == pytest.approx(0.3278254079447, abs=5e-7)
    assert float(h[1]) == pytest.approx(-0.2340235048017, abs=1e-12) and float(h[2]) == 0.0


#: the line a chain's frequency deck prints (NewCifToD12.ROD_FREQ_GROUP1)
FREQ_LINE = ("Frequencies: written in rod group 1 with every atom (rod group 14's 2 unique atoms expanded by its "
             "operations to 4): CRYSTAL23's frequency calculation in a rod group was found to give wrong modes "
             "(tests/data/lowdim_groups/freq_chains)")


@pytest.mark.parametrize("calc", ["FREQ", "QHA"])
@pytest.mark.parametrize("deck", [True, False], ids=["deck-beside-the-output", "output-alone"])
def test_a_frequency_follow_up_of_a_chain_in_its_rod_group_is_written_in_rod_group_1(tmp_path, calc, deck):
    """The parent's four atoms, by hand from its output's last geometry (quoted above, F rows by the twofold axis
    on y: (x, y, z) -> (-x, y, -z)): C at x = +-0.2325485728855, z = +-0.3278254079; H at x = +-0.2340235048,
    z = +-1.411944752764; written in rod group 1 (x wrapped into [0, 1)), without NUMDERIV."""
    proc, out, lines = follow_up(tmp_path, "c2_polyacetylene14_opt", calc=calc, deck=deck)
    assert proc.returncode == 0 and lines, out
    assert lines[1:3] == ["POLYMER", "1"] and lines[4] == "4"
    rows = sorted((int(w[0]), round(float(w[1]), 9), round(float(w[2]), 6), round(float(w[3]), 6))
                  for w in (ln.split() for ln in lines[5:9]))
    assert rows == sorted([(6, round(1 - 0.2325485728855, 9), 0.0, 0.327825), (6, 0.232548573, 0.0, -0.327825),
                           (1, round(1 - 0.2340235048017, 9), 0.0, 1.411945), (1, 0.234023505, 0.0, -1.411945)])
    assert FREQ_LINE in " ".join(out.split())
    assert "NUMDERIV" not in lines


def test_the_follow_up_of_the_chain_reads_as_its_cell(tmp_path):
    pytest.importorskip("ase", reason="d12_atoms builds ase Atoms")
    from mace.preopt.structure_util import d12_atoms
    _, _, lines = follow_up(tmp_path, "c2_polyacetylene14_opt")
    deck = tmp_path / "followup.d12"
    deck.write_text("\n".join(lines) + "\n")
    atoms = d12_atoms(deck)[0]
    assert len(atoms) == 4 and atoms.get_chemical_formula() == "C2H2"


def test_a_rod_group_deck_as_its_own_parent(tmp_path):
    """``mace opt2d12 --d12-file`` on the deck mace convert wrote in rod group 14 (two records): the new deck
    is in rod group 14 with the same two records."""
    folder = tmp_path / "work"
    folder.mkdir()
    shutil.copy(PARENTS / "c2_polyacetylene14_opt.deck", folder / "pa14.d12")
    proc = run_mace("opt2d12", "--d12-file", "pa14.d12", "--non-interactive", "--calc-type", "SP", cwd=folder,
                    env=env(tmp_path), stdin=None)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    new = [p for p in folder.glob("*.d12") if p.name != "pa14.d12"]
    assert len(new) == 1
    lines = new[0].read_text().splitlines()
    assert lines[1:3] == ["POLYMER", "14"] and lines[4] == "2"
    parent = [ln.split() for ln in (folder / "pa14.d12").read_text().splitlines()[5:7]]
    got = [ln.split() for ln in lines[5:7]]
    assert [g[0] for g in got] == [p[0] for p in parent]
    assert np.abs(np.array([[float(v) for v in g[1:4]] for g in got])
                  - np.array([[float(v) for v in p[1:4]] for p in parent])).max() < 5e-7
