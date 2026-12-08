"""FIX2-P456e rows F456-168 and F456-189: the dimensionality of a molecule or layer file without a full cell, on the
reader every route shares (mace.gui.structures.read_structure: the viewer, the Build menu, ``mace build``).

- F456-168: a plain XYZ molecule (no cell) reads as a molecule with its point group row, as a molecule in a box does
  (the extended XYZ with ``pbc="F F F"`` and a Lattice, read by the low-dimensional rule).
- F456-189: an extended XYZ layer with ``pbc="T T F"`` and a zero c vector (what ``ase.build.graphene()`` writes)
  reads as the layer (2D) it is, by the existing low-dimensional rule, and ``mace build run surface.adsorbate``
  takes it.

Sources (V2): graphene's lattice constant 2.46 A is the value the test gives ASE; its layer group is p6/mmm, No. 80
(International Tables for Crystallography, Vol. E, the honeycomb layer); water's point group is C2v (its two O-H bonds
of 0.9572 A at 104.52 degrees, the experimental gas-phase geometry, put in the file here).
"""
import math
import re

import pytest

from helpers import REPO_ROOT, mace_env, run_mace

A_GRAPHENE = 2.46
OH, HOH = 0.9572, math.radians(104.52)
WATER = [("O", (0.0, 0.0, 0.0)), ("H", (OH * math.sin(HOH / 2), 0.0, OH * math.cos(HOH / 2))),
         ("H", (-OH * math.sin(HOH / 2), 0.0, OH * math.cos(HOH / 2)))]


def write_water(folder):
    """water.xyz (no cell) and water_box.extxyz (the same atoms in a 10 A box, pbc F F F)."""
    rows = "".join(f"{s} {x:.6f} {y:.6f} {z:.6f}\n" for s, (x, y, z) in WATER)
    (folder / "water.xyz").write_text(f"3\nwater, no cell\n{rows}")
    (folder / "water_box.extxyz").write_text(
        f'3\nLattice="10.0 0.0 0.0 0.0 10.0 0.0 0.0 0.0 10.0" Properties=species:S:1:pos:R:3 pbc="F F F"\n{rows}')
    return folder / "water.xyz", folder / "water_box.extxyz"


def write_graphene(folder):
    """graphene_ase.extxyz as ASE writes ase.build.graphene() (c = 0, pbc T T F) and graphene_box.extxyz (the same
    layer with 10 A of vacuum along c)."""
    import ase.io
    from ase.build import graphene
    zero = graphene(a=A_GRAPHENE, vacuum=None)
    assert zero.cell.rank == 2 and list(zero.pbc) == [True, True, False]
    ase.io.write(str(folder / "graphene_ase.extxyz"), zero, format="extxyz")
    ase.io.write(str(folder / "graphene_box.extxyz"), graphene(a=A_GRAPHENE, vacuum=10.0), format="extxyz")
    return folder / "graphene_ase.extxyz", folder / "graphene_box.extxyz"


def test_a_molecule_without_a_cell_has_its_point_group(tmp_path):
    pytest.importorskip("ase")
    from mace.gui.structures import read_structure
    xyz, box = write_water(tmp_path)
    p, ref = read_structure(xyz), read_structure(box)
    assert p["pbc"] == [False, False, False] and p["dimensionality"] == "MOLECULE"
    assert "point_group" in ref["symmetry"], ref["symmetry"]
    # the group found and written as for the boxed copy; the rest of the row says where the atoms are (this reader
    # draws a cell-less molecule from its lowest corner, so it is "moved to CRYSTAL's axes")
    keys = ("found", "schoenflies", "written", "refusal")
    pg = p["symmetry"].get("point_group") or {}
    assert {k: pg.get(k) for k in keys} == {k: ref["symmetry"]["point_group"][k] for k in keys}, p["symmetry"]
    assert re.search(r"C_?2v", p["symmetry"]["point_group"]["label"]), p["symmetry"]["point_group"]


def test_a_layer_with_a_zero_c_vector_reads_as_the_layer(tmp_path):
    pytest.importorskip("ase")
    from mace.gui.structures import read_structure
    zero, box = write_graphene(tmp_path)
    p, ref = read_structure(zero), read_structure(box)
    assert ref["pbc"] == [True, True, False] and ref["dimensionality"] == "SLAB"
    assert p["pbc"] == [True, True, False] and p["dimensionality"] == "SLAB", (p["pbc"], p["dimensionality"])
    assert p["lattice"]["a"] == pytest.approx(A_GRAPHENE, abs=1e-9) and p["lattice"]["b"] == pytest.approx(A_GRAPHENE)
    assert p["lattice"]["gamma"] == pytest.approx(120.0) and len(p["numbers"]) == 2
    lg = p["symmetry"]["layer_group"]
    assert lg["number"] == 80 and lg["symbol"] == "p6/mmm", lg


def test_a_molecule_and_a_crystal_keep_their_reading(tmp_path):
    """Must not change: a 3D extended XYZ stays 3D, a molecule in a box stays a molecule."""
    pytest.importorskip("ase")
    import ase.io
    from ase.build import bulk
    from mace.gui.structures import read_structure
    ase.io.write(str(tmp_path / "si.extxyz"), bulk("Si", "diamond", a=5.431), format="extxyz")
    assert read_structure(tmp_path / "si.extxyz")["pbc"] == [True, True, True]
    _, box = write_water(tmp_path)
    assert read_structure(box)["dimensionality"] == "MOLECULE"


def test_build_run_surface_adsorbate_takes_the_zero_c_layer(tmp_path):
    """``mace build run surface.adsorbate`` on the layer ASE wrote: one H atom on top of graphene (2 + 1 atoms)."""
    pytest.importorskip("ase")
    pytest.importorskip("pymatgen", reason="the adsorbate's site finder is pymatgen's")
    zero, _ = write_graphene(tmp_path)
    r = run_mace("build", "run", "surface.adsorbate", "--input", zero, "--adsorbate-molecule", "[H]",
                 "--adsorbate-site", "ontop", "--no-input", "--out", "h.extxyz", cwd=tmp_path, env=mace_env(tmp_path))
    assert r.returncode == 0, (r.returncode, r.stdout[-1500:], r.stderr[-1500:])
    import ase.io
    a = ase.io.read(str(tmp_path / "h.extxyz"), format="extxyz")
    assert sorted(a.get_chemical_symbols()) == ["C", "C", "H"] and list(a.pbc) == [True, True, False]
