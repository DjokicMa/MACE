"""UXR2-FIX6a row 3 (U6-EH-6): the cell a SLAB deck hands to its k mesh (``CrystalRead._primitive_cell``, read by
``kmesh_of`` into ``KMesh.cell``) is CRYSTAL's primitive cell in every layer group: for the nine centered groups
(c lattice) the cell spanned by (a + b)/2 and (b - a)/2, for the others the deck's own cell. Before, a deck the
reader expands in its layer group reported group 1, so a centered group's conventional cell (twice the area) was
taken as primitive and a follow-up's k density was computed on it.

Source of the expected cells: CRYSTAL23's own outputs, never MACE's tables: the TESTGEOM runs of the 80 layer
groups (the decks ``tests/data/sym_settings/crystal_layer/re3_<n>.deck``; their outputs' "LATTICE PARAMETERS ...
PRIMITIVE CELL" line, CRYSTAL23 public 1.0.1, 2026-11-18, copied into ``PRINTED`` below: a, b, gamma) and the
graphene deck in layer group 47 with its run's output (``tests/data/low_dim_groups/graphene_lg47.out``).
"""
import math
import re
import shutil
from pathlib import Path

import pytest

DATA = Path(__file__).parent / "data"
RECORDED = DATA / "sym_settings" / "crystal_layer"
LOW = DATA / "low_dim_groups"

#: the primitive cell (a, b in Angstrom, gamma in degrees) each TESTGEOM run printed: every centered group 2.5, 2.5,
#: 73.7398 (from its 3.0 x 4.0 rectangular cell); the others their deck's cell
CENTERED = (10, 13, 16, 22, 26, 35, 36, 47, 48)
PRINTED = {n: ((2.5, 2.5, 73.7398) if n in CENTERED else
               (3.0, 4.0, 80.0) if n <= 7 else (3.0, 4.0, 90.0) if n <= 48 else
               (3.0, 3.0, 90.0) if n <= 64 else (3.0, 3.0, 120.0)) for n in range(1, 81)}


def _cellpar(cell):
    (ax, ay, _), (bx, by, _) = cell[0], cell[1]
    a, b = math.hypot(ax, ay), math.hypot(bx, by)
    return a, b, math.degrees(math.acos((ax * bx + ay * by) / (a * b)))


def _primitive(deck, kind="SLAB"):
    pytest.importorskip("ase")
    from mace.codes.crystal.read import CrystalRead
    return CrystalRead()._primitive_cell(deck, kind)


def _deck(tmp_path, n):
    """A SLAB deck with run re3_<n>'s geometry block and graphene_lg47.d12's other blocks."""
    rest = (LOW / "graphene_lg47.d12").read_text().splitlines()
    path = tmp_path / f"re3_{n:02d}.d12"
    path.write_text("\n".join((RECORDED / f"re3_{n:02d}.deck").read_text().splitlines()[:8]
                              + rest[rest.index("BASISSET"):]) + "\n")
    return path


def test_the_cell_of_every_layer_group_is_the_one_crystal_printed(tmp_path):
    wrong = {}
    for n in range(1, 81):
        cell = _primitive(_deck(tmp_path, n))
        got = None if cell is None else tuple(round(x, 4) for x in _cellpar(cell))
        if got is None or any(abs(g - w) > 1e-3 for g, w in zip(got, PRINTED[n])):
            wrong[n] = (got, PRINTED[n])
    assert not wrong, wrong


def test_graphene_in_layer_group_47_hands_its_runs_primitive_cell_to_the_k_mesh(tmp_path):
    out = (LOW / "graphene_lg47.out").read_text(errors="replace").splitlines()
    i = next(j for j, ln in enumerate(out) if re.search(r"LATTICE PARAMETERS.*PRIMITIVE CELL", ln))
    a, b, _, _, _, gamma = (float(x) for x in out[i + 2].split()[:6])
    deck = tmp_path / "graphene_lg47.d12"
    shutil.copyfile(LOW / deck.name, deck)
    got = _cellpar(_primitive(deck))
    assert all(abs(g - w) < 1e-4 for g, w in zip(got, (a, b, gamma))), (got, (a, b, gamma))
    from mace.codes.crystal.read import CrystalRead
    mesh = CrystalRead().kmesh_of(deck)
    assert mesh.grid == (12, 12, 1) and mesh.cell == _primitive(deck)


def test_a_quantum_espresso_follow_up_of_graphene_in_layer_group_47_writes_the_parents_mesh(tmp_path):
    """``mace next --code qe`` from the graphene run (its output's cell is the primitive one): the child's mesh is
    the parent's 12 x 12 x 1, not one recomputed on the conventional cell's spacing (14 x 14 x 1)."""
    pytest.importorskip("ase", reason="the QE writer needs ASE")
    from test_cli_code_qe import child_env, mace
    run = tmp_path / "run"
    run.mkdir()
    for suffix in (".d12", ".out"):
        shutil.copyfile(LOW / ("graphene_lg47" + suffix), run / ("graphene_lg47" + suffix))
    folder = tmp_path / "next"
    folder.mkdir()
    proc = mace(child_env(tmp_path), "next", "--batch", "--code", "qe", "--calc-type", "SP",
                str(run / "graphene_lg47.out"), cwd=folder)
    assert proc.returncode == 0, proc.stderr[-3000:]
    assert re.search(r"(?m)^  k mesh 12×12×1 ", proc.stdout), proc.stdout[-3000:]
    (pwi,) = folder.glob("*.pwi")
    lines = pwi.read_text().splitlines()
    k = next(j for j, ln in enumerate(lines) if ln.startswith("K_POINTS"))
    assert lines[k + 1].split()[:3] == ["12", "12", "1"], lines[k:k + 2]
