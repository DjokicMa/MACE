"""A TESTGEOM proof of every layer group's operations, run by CRYSTAL itself (skipped when CRYSTAL is absent).

For each of CRYSTAL's 80 layer groups, the deck lg_testgeom_<nn>.d12 (a SLAB geometry block with three species on
general positions, a cell of the group's class other than the recorded runs' of tests/data/sym_settings/
crystal_layer/, then TESTGEOM) is run by the `crystal` executable on PATH, and the atoms CRYSTAL prints must be
the records expanded by mace.utils.lowdim_groups.layer_group_operations (within 1e-5 Å, as a set). A group that
passes here may join LAYER_GROUP_PROVED; nothing here changes that set.

As a script, `python tests/test_uxr2_LG_testgeom.py DIR` writes the 80 decks into DIR and lists them, for a run by
hand (`crystal < lg_testgeom_<nn>.d12 > lg_testgeom_<nn>.out` in DIR).
"""
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

#: (Z, x, y, z Å) of the three records: general positions, no two related by any group's operation
SEEDS = ((6, 0.211, 0.083, 0.9), (7, 0.437, 0.319, -0.45), (8, 0.074, 0.652, 1.7))


def cell_of(n):
    """The cell record of group n's class (oblique a b gamma; rectangular a b; square and hexagonal a) and
    (a, b, gamma)."""
    if n <= 7:
        return "3.2 4.1 70.0", (3.2, 4.1, 70.0)
    if n <= 48:
        return "3.2 4.1", (3.2, 4.1, 90.0)
    return "3.2", (3.2, 3.2, 90.0 if n <= 64 else 120.0)


def deck_name(n):
    return f"lg_testgeom_{n:02d}.d12"


def deck_text(n):
    record, _abg = cell_of(n)
    atoms = "".join(f"{z} {x} {y} {h}\n" for z, x, y, h in SEEDS)
    return f"lg_testgeom_{n:02d}\nSLAB\n{n}\n{record}\n{len(SEEDS)}\n{atoms}TESTGEOM\nEND\n"


def printed_atoms(text):
    """(Z, x, y, z Å) of every atom CRYSTAL printed for the cell: the crystallographic cell's table when it prints
    one (a centered group: the primitive cell's atoms, to which the (1/2, 1/2) copies are added), else the
    asymmetric unit's table of the unit cell."""
    lines = text.splitlines()
    tables = {}
    for i, line in enumerate(lines):
        key = ("cell" if "ATOMS IN THE ASYMMETRIC UNIT" in line else
               "centered" if "COORDINATES IN THE CRYSTALLOGRAPHIC CELL" in line else None)
        if key and key not in tables:
            rows, j = [], i + 3
            while j < len(lines) and re.match(r"\s+\d+ [TF]\s+\d+", lines[j]):
                w = lines[j].split()
                rows.append((int(w[2]) % 100, float(w[4]), float(w[5]), float(w[6])))
                j += 1
            tables[key] = rows
    atoms = tables.get("centered", tables.get("cell", []))
    if "centered" in tables:
        atoms = atoms + [(z, x + 0.5, y + 0.5, h) for z, x, y, h in atoms]
    return atoms


def same_atoms(got, want, a, b, gamma, tol=1e-5):
    if len(got) != len(want):
        return False
    g = math.radians(gamma)
    rows = np.array([[a, 0.0], [b * math.cos(g), b * math.sin(g)]])
    left = list(want)
    for z, x, y, h in got:
        hit = None
        for k, (z2, x2, y2, h2) in enumerate(left):
            d = np.array([x - x2, y - y2])
            d -= np.round(d)
            if z == z2 and min(math.hypot(float(np.linalg.norm((d + (i, j)) @ rows)), h - h2)
                               for i in (-1, 0, 1) for j in (-1, 0, 1)) <= tol:
                hit = k
                break
        if hit is None:
            return False
        left.pop(hit)
    return not left


def _crystal():
    return shutil.which("crystal")


@pytest.mark.skipif(_crystal() is None, reason="CRYSTAL (`crystal` on PATH) is absent")
@pytest.mark.parametrize("n", range(1, 81))
def test_crystal_builds_the_atoms_the_operations_give(tmp_path, n):
    pytest.importorskip("spglib")
    from mace.utils import lowdim_groups as lg
    deck = tmp_path / deck_name(n)
    deck.write_text(deck_text(n))
    with deck.open() as stdin:
        run = subprocess.run([_crystal()], stdin=stdin, cwd=str(tmp_path), capture_output=True, text=True,
                             timeout=300)
    text = run.stdout
    assert re.search(rf"TWO-SIDED PLANE GROUP N\.\s*{n}\b", text), text[-2000:]
    _record, (a, b, gamma) = cell_of(n)
    species, coords = lg.expand_layer(n, [s[0] for s in SEEDS], [s[1:] for s in SEEDS], a, b, gamma)
    got = [(int(s), float(p[0]), float(p[1]), float(p[2])) for s, p in zip(species, coords)]
    assert same_atoms(got, printed_atoms(text), a, b, gamma), n


def test_the_eighty_decks_are_written_as_listed(tmp_path):
    """The script's decks: one per group, each CRYSTAL's SLAB geometry block with TESTGEOM."""
    names = write_decks(tmp_path)
    assert names == [f"lg_testgeom_{n:02d}.d12" for n in range(1, 81)]
    lines = (tmp_path / "lg_testgeom_78.d12").read_text().splitlines()
    assert lines == ["lg_testgeom_78", "SLAB", "78", "3.2", "3", "6 0.211 0.083 0.9", "7 0.437 0.319 -0.45",
                     "8 0.074 0.652 1.7", "TESTGEOM", "END"]
    pytest.importorskip("spglib")
    from mace.utils import lowdim_groups as lg
    for n in range(1, 81):                     # general positions in every group: one image per operation
        _record, (a, b, gamma) = cell_of(n)
        species, _coords = lg.expand_layer(n, [s[0] for s in SEEDS], [s[1:] for s in SEEDS], a, b, gamma)
        assert len(species) == 3 * len(lg.layer_group_operations(n)[0]), n


def write_decks(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    names = []
    for n in range(1, 81):
        (folder / deck_name(n)).write_text(deck_text(n))
        names.append(deck_name(n))
    return names


if __name__ == "__main__":
    for name in write_decks(sys.argv[1] if len(sys.argv) > 1 else "."):
        print(name)
