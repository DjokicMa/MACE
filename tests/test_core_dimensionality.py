"""`mace.core.dimensionality.detect` (decision 4; CORE §1.6): periodic axes from the vacuum in a geometry.

The rule is 1.1.6's `mace calc`/`mace preopt` surface rule (A3, M-1): per lattice vector, the widest empty
gap between atom surfaces (center gap minus the two bounding atoms' covalent radii, at least 0), operation
for operation with `mace.preopt.core._gaps`; an axis with at least `DIM_VACUUM_A` (5 Å) of it is
non-periodic. With every radius 0 it is the center-gap rule. The parity part compares `detect` with the
GUI hint (which takes its axes from `detect`, `numbers` giving the radii) on every CIF of examples/suite and
test/ (when present) and on every suite output's final geometry, and with `_gaps` on seeded cells near the
threshold. The module stays standard library at import (C1) and holds none of C2's CRYSTAL words outside
`DIM_LABELS`.
"""
import inspect
import json
import math
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from mace.core import dimensionality as cd
from mace.core.dimensionality import DIM_VACUUM_A, detect

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
CORPUS_CIF_FLOOR = 261         # .cif files under test/ (*/*.cif) at 81e78b0b

CUBE = ((10.0, 0.0, 0.0), (0.0, 10.0, 0.0), (0.0, 0.0, 10.0))
ATOM = [(1.0, 1.0, 1.0)]


def _box(a, b, c):
    return ((a, 0.0, 0.0), (0.0, b, 0.0), (0.0, 0.0, c))


# -- 1. signature and refusals --------------------------------------------------------------------------

def test_signature_and_result_type():
    params = inspect.signature(detect).parameters
    assert list(params) == ["cell", "positions", "radii", "vacuum_A"]
    assert params["vacuum_A"].default == DIM_VACUUM_A == 5.0
    got = detect(CUBE, ATOM, [0.0])
    assert isinstance(got, tuple) and len(got) == 3 and all(type(x) is bool for x in got)
    assert "detect" in cd.__all__ and "DIM_VACUUM_A" in cd.__all__


@pytest.mark.parametrize("vac", [0, 0.0, -1, -1.0, float("nan"), float("inf"), float("-inf"), "x", None])
def test_bad_vacuum_raises(vac):
    with pytest.raises(ValueError, match="vacuum_A must be a finite number > 0"):
        detect(CUBE, ATOM, [0.0], vac)


@pytest.mark.parametrize("cell", [
    None,
    ((10.0, 0.0, 0.0), None, (0.0, 0.0, 10.0)),
    ((10.0, 0.0, 0.0), (0.0, 10.0, 0.0)),
    ((10.0, 0.0, 0.0), (20.0, 0.0, 0.0), (0.0, 0.0, 10.0)),
    ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
    ((10.0, 0.0), (0.0, 10.0, 0.0), (0.0, 0.0, 10.0)),
])
def test_bad_cell_raises(cell):
    with pytest.raises(ValueError):
        detect(cell, ATOM, [0.0])


@pytest.mark.parametrize("positions, radii", [
    (None, []),                                   # REV-W9 nit 12: None is refused with ValueError, not TypeError
    ([(0.0, 0.0)], [0.0]),
    ([None], [0.0]),
    (ATOM, []),
    (ATOM, [0.5, 0.5]),
    ([], [0.5]),
    (ATOM, None),
])
def test_bad_positions_or_radii_raise(positions, radii):
    with pytest.raises(ValueError):
        detect(CUBE, positions, radii)


# -- 2. hand-built cases ----------------------------------------------------------------------------------

def test_center_rule_when_every_radius_is_zero():
    zero = [0.0]
    assert detect(CUBE, ATOM, zero, 8.0) == (False, False, False)
    assert detect(CUBE, ATOM, zero, 12.0) == (True, True, True)
    assert detect(_box(3, 3, 20), ATOM, zero) == (True, True, False)          # a 2D layer
    assert detect(_box(3, 20, 20), ATOM, zero) == (True, False, False)        # a 1D chain along a
    assert detect(_box(3, 3, 3), ATOM, zero) == (True, True, True)            # dense 3D


def test_surface_gap_subtracts_the_bounding_radii():
    # one atom of radius 0.76 in a 10 Å cube: 10 - 2 x 0.76 = 8.48 Å between its surfaces
    assert detect(CUBE, ATOM, [0.76], 8.4) == (False, False, False)
    assert detect(CUBE, ATOM, [0.76], 8.5) == (True, True, True)
    # a 6 Å center gap: 6 Å between centers, 4.48 Å between the surfaces of two such atoms
    cell, pos = _box(3, 3, 12.0), [(0, 0, 0), (0, 0, 6.0)]
    assert detect(cell, pos, [0.0, 0.0]) == (True, True, False)
    assert detect(cell, pos, [0.76, 0.76]) == (True, True, True)
    assert detect(cell, pos, [0.76, 0.76], 4.4) == (True, True, False)


def test_widest_free_gap_not_the_widest_center_gap():
    # heights 0 (r 2.0), 7 (r 2.0), 13.5 (r 0.1) in a 20 Å cell: the widest center gap (7 Å) leaves 3 Å
    # between surfaces, the 6.5 Å gaps leave 4.4 Å; the axis's surface gap is 4.4
    cell, pos, rad = _box(3, 3, 20), [(0, 0, 0), (0, 0, 7.0), (0, 0, 13.5)], [2.0, 2.0, 0.1]
    assert detect(cell, pos, rad, 4.0) == (True, True, False)
    assert detect(cell, pos, rad, 4.5) == (True, True, True)


def test_overlapping_atoms_give_zero_not_negative():
    # every free width negative (radii wider than the cell): the surface gap is 0, so periodic at any value
    assert detect(_box(1, 1, 1), ATOM, [2.0], 1e-9) == (True, True, True)


def test_no_atoms_is_the_whole_height():
    # as _gaps: no atoms leave the cell's whole height empty
    assert detect(CUBE, [], []) == (False, False, False)
    assert detect(CUBE, (), (), 12.0) == (True, True, True)
    assert detect(_box(3, 3, 20), [], []) == (True, True, False)


def test_no_rounding_at_the_threshold():
    # the comparison is >= on the unrounded surface gap
    assert detect(_box(3, 3, 16.0), [(0, 0, 0), (0, 0, 8.0)], [0.0, 0.0], 8.0) == (True, True, False)
    assert detect(_box(3, 3, 16.0), [(0, 0, 0), (0, 0, 8.0)], [0.0, 0.0], 8.004) == (True, True, True)
    assert detect(_box(3, 3, 12.0), [(0, 0, 0), (0, 0, 6.0)], [0.5, 0.5], 5.0) == (True, True, False)
    assert detect(_box(3, 3, 12.0), [(0, 0, 0), (0, 0, 6.0)], [0.5, 0.5], 5.000001) == (True, True, True)


def test_oblique_cell_uses_the_height():
    # a hexagonal layer: the vacuum along c is measured perpendicular to a and b
    a = 2.5
    cell = ((a, 0.0, 0.0), (-a / 2, a * math.sqrt(3) / 2, 0.0), (0.0, 0.0, 15.0))
    pos = [(0.0, 0.0, 0.0), (0.0, a / math.sqrt(3), 0.0)]
    assert detect(cell, pos, [0.76, 0.76]) == (True, True, False)
    assert detect(cell, pos, [0.76, 0.76], 13.5) == (True, True, True)       # 15 - 1.52 = 13.48


def test_numpy_inputs():
    np = pytest.importorskip("numpy")
    assert detect(np.array(_box(3, 3, 20)), np.array([[0.0, 0.0, 0.0]]), np.array([0.76]),
                  np.float64(5.0)) == (True, True, False)
    assert detect(np.array(CUBE), np.zeros((0, 3)), np.zeros(0)) == (False, False, False)


# -- 3. parity with the GUI hint (it takes its axes from detect) and with preopt.core._gaps ---------------

def _hint_pbc(cell, cart, numbers):
    from mace.gui.structures import dimensionality_hint
    axes = dimensionality_hint(cell, cart, numbers=numbers)["vacuum_axes"]
    return tuple(a not in axes for a in "abc")


def _compare(label, pairs):
    """pairs: (name, cell, cart, numbers). Every case must agree; a singular cell must be refused by both."""
    from mace.preopt.structure_util import _covalent
    counts, differ = Counter(), []
    for name, cell, cart, numbers in pairs:
        try:
            mine = detect(cell, cart, _covalent(numbers), DIM_VACUUM_A)
        except ValueError:
            mine = "refused"
        try:
            hint = _hint_pbc(cell, cart, numbers)
        except ValueError:
            hint = "refused"
        if mine != hint:
            differ.append((name, mine, hint))
        counts["refused" if mine == "refused" else "%dD" % sum(mine)] += 1
    print("[core-dimensionality] %s: %d cases, %s, differ %d" % (label, len(pairs), dict(sorted(counts.items())),
                                                                 len(differ)))
    assert not differ, differ[:10]
    return counts


def _cif_pairs(files):
    from ase.io import read
    pairs, unreadable = [], 0
    for p in files:
        try:
            atoms = read(str(p))
        except (ValueError, KeyError, IndexError, StopIteration, RuntimeError, OSError):
            # a CIF ase cannot read is counted, not compared
            unreadable += 1
            continue
        if isinstance(atoms, list):
            atoms = atoms[-1]
        pairs.append((str(p), atoms.cell.array.tolist(), atoms.positions.tolist(), atoms.numbers.tolist()))
    return pairs, unreadable


def test_parity_on_suite_cifs():
    pytest.importorskip("ase")
    files = sorted((REPO_ROOT / "examples" / "suite").rglob("*.cif"))
    assert files
    pairs, unreadable = _cif_pairs(files)
    print("[core-dimensionality] suite CIFs: %d files, %d unreadable by ase" % (len(files), unreadable))
    _compare("suite CIFs", pairs)


def test_parity_on_suite_output_geometries(tmp_path):
    pytest.importorskip("ase")
    from mace.examples_suite import copy_suite
    from mace.gui.structures import read_out
    dest = tmp_path / "s"
    copy_suite(dest, hydrated=True)
    files = sorted(dest.rglob("*.out"))
    assert files
    pairs, no_geometry = [], 0
    for p in files:
        try:
            data = read_out(p)           # the last frame of read_out_frames, as item 11's outgeo reads it
        except ValueError:
            no_geometry += 1
            continue
        pairs.append((str(p.relative_to(dest)), data["cell"], data["cart"], data["numbers"]))
    print("[core-dimensionality] suite outputs: %d files, %d without a geometry" % (len(files), no_geometry))
    _compare("suite output geometries", pairs)


def test_parity_with_gaps_on_random_cells_near_the_threshold():
    # seeded oblique cells of carbon, hydrogen and oxygen whose widest surface gap lies within a few
    # hundredths of 5 Å: detect agrees with preopt.core._gaps' first element on both sides of the threshold
    import random
    pytest.importorskip("ase")
    from ase import Atoms
    from mace.preopt.core import _gaps
    from mace.preopt.structure_util import _covalent
    rng = random.Random(20261030)
    counts, differ = Counter(), []
    for n in range(3000):
        lengths = [rng.uniform(2.0, 6.0), rng.uniform(2.0, 6.0), rng.uniform(2.0, 6.0)]
        axis = rng.randrange(3)
        lengths[axis] = rng.uniform(8.5, 12.0)
        cell = [[lengths[i] if i == j else rng.uniform(-0.6, 0.6) for j in range(3)] for i in range(3)]
        count = rng.randrange(1, 6)
        numbers = [rng.choice((1, 6, 8)) for _ in range(count)]
        frac = [[rng.random() for _ in range(3)] for _ in range(count)]
        # squeeze the atoms along `axis` so the center gap is 5 Å plus about two radii (0.62-1.52 Å)
        width = 1.0 - (5.0 + rng.uniform(0.4, 1.7)) / lengths[axis]
        for f in frac:
            f[axis] = rng.uniform(0.0, max(0.0, width))
        frac[0][axis] = 0.0
        frac[-1][axis] = max(0.0, width)
        atoms = Atoms(numbers=numbers, cell=cell, scaled_positions=frac, pbc=True)
        want = tuple(not g >= DIM_VACUUM_A for g, _ in _gaps(atoms))
        got = detect(atoms.cell.array, atoms.positions, _covalent(atoms.numbers))
        if got != want:
            differ.append((n, got, want))
        counts["%dD" % sum(got)] += 1
    print("[core-dimensionality] random cells near 5 Å: %s, differ %d" % (dict(sorted(counts.items())), len(differ)))
    assert not differ, differ[:10]
    assert counts["3D"] and counts["2D"]


def test_parity_on_corpus_cifs():
    pytest.importorskip("ase")
    from helpers import CORPUS
    files = sorted(CORPUS.glob("*/*.cif")) if CORPUS.is_dir() else []
    if not files:
        pytest.skip("test/ corpus not present")
    assert len(files) >= CORPUS_CIF_FLOOR, "only %d corpus CIFs: is test/ mounted?" % len(files)
    pairs, unreadable = _cif_pairs(files)
    print("[core-dimensionality] corpus CIFs: %d files, %d unreadable by ase" % (len(files), unreadable))
    _compare("corpus CIFs", pairs)


# -- 4. import alone; no CRYSTAL words -------------------------------------------------------------------

def test_import_alone_is_standard_library():
    code = ("import json, sys\n"
            "sys.path.insert(0, sys.argv[1])\n"
            "before = set(sys.modules)\n"
            "import mace.core.dimensionality\n"
            "new = sorted(set(sys.modules) - before)\n"
            "std = sys.stdlib_module_names\n"
            "print(json.dumps({'outside': [m for m in new if m.split('.')[0] not in std\n"
            "                              and m not in ('mace', 'mace.core', 'mace.core.dimensionality')],\n"
            "                  'numpy': 'numpy' in sys.modules}))\n")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    r = subprocess.run([sys.executable, "-I", "-c", code, str(REPO_ROOT)], cwd=str(REPO_ROOT), env=env,
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout.strip().splitlines()[-1]) == {"outside": [], "numpy": False}


def test_no_crystal_words_outside_dim_labels():
    lines = [ln for ln in inspect.getsource(cd).splitlines() if not ln.startswith("DIM_LABELS = ")]
    for word in ("SLAB", "POLYMER", "MOLECULE", "SHRINK", ".d12"):
        hits = [ln for ln in lines if word in ln]
        assert not hits, (word, hits)


# -- 5. periodicity_from is unchanged ---------------------------------------------------------------------

def test_periodicity_from_carried_never_reads():
    def raising():
        raise AssertionError("read() must not be called when a value is carried")
    assert cd.periodicity_from(2, read=raising) == (2, "carried")
