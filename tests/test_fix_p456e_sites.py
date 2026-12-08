"""FIX-P456e (e2), F456-80 (the ruling of 2026-11-20 on this row): a site whose nearest surface atoms are three or
more at one distance is a hollow site on every surface, and no bridge.

pymatgen's site finder (``AdsorbateSiteFinder``) labels graphene's and h-BN's hexagon centers and the fourfold sites
of Cu(100), Pt(110) and MgO(001) bridges, so at the base those surfaces offered no hollow site ("The surface has no
hollow site"). Surfaces where pymatgen already finds the hollows keep their lists (MoS2, Cu(111), Fe(110), Ru(0001)).

Sources (V2), none of them the rule under test:
- Cu(100), Pt(110), Cu(111): ASE's named adsorption sites of its slab builders, ``Atoms.info["adsorbate_info"]
  ["sites"]`` as ``ase.build.add_adsorbate`` places them (ASE documentation, "Surfaces",
  https://wiki.fysik.dtu.dk/ase/ase/build/surface.html: fcc100 ontop, bridge, hollow; fcc110 ontop, longbridge,
  shortbridge, hollow; fcc111 ontop, bridge, fcc, hcp). A pymatgen site equals a named one when it is the same
  in-plane point up to the slab's own symmetry (spglib's operations that keep the surface up) and a lattice vector,
  within ``SITE_TOL_A``;
- graphene and h-BN: the hexagon center by geometry, six atoms at a/√3 (1.421 Å for graphene's a = 2.4612 Å,
  the suite's deck; h-BN's a from its deck);
- MgO(001): the square's center, two Mg and two O at a·√2/4 in plane (a = 4.212 Å, test_fix_p3f_builder's MgO).
"""
import math

import numpy as np
import pytest

from mace.core.structure import Structure

SITE_TOL_A = 0.05
HEIGHT = 2.0
BRIDGES = {"bridge", "longbridge", "shortbridge"}
HOLLOWS = {"hollow", "fcc", "hcp"}


def _pmg():
    pytest.importorskip("pymatgen.analysis.adsorption")
    pytest.importorskip("ase")


def _two_d(atoms):
    atoms = atoms.copy()
    atoms.center(vacuum=0, axis=2)
    return Structure.from_cell(list(atoms.numbers), atoms.positions.tolist(), [atoms.cell[0], atoms.cell[1], None],
                               pbc=(True, True, False))


def _sites(structure, kind):
    from mace.builder import surfaces as S
    return [np.asarray(p, float) for p in S.sites(S.layer_of(structure), kind, HEIGHT)]


def _ops(atoms):
    """The slab's symmetry operations that keep its surface up (spglib, the slab with vacuum)."""
    import spglib
    a = atoms.copy()
    a.center(vacuum=8.0, axis=2)
    d = spglib.get_symmetry((a.cell[:], a.get_scaled_positions(), a.numbers), symprec=1e-3)
    return [(r, t) for r, t in zip(d["rotations"], d["translations"]) if r[2, 2] == 1 and r[2, 0] == 0 and r[2, 1] == 0]


def _same(p_xy, q_frac, atoms, ops):
    cell = atoms.cell[:2, :2]
    for r, t in ops:
        f = (r[:2, :2] @ np.asarray(q_frac, float)) + t[:2]
        d = p_xy - f @ cell
        for i in (-1, 0, 1, -2, 2):
            for j in (-1, 0, 1, -2, 2):
                if np.linalg.norm(d - (i * cell[0] + j * cell[1])) <= SITE_TOL_A:
                    return True
    return False


def _named(atoms, kinds):
    return [v for k, v in atoms.info["adsorbate_info"]["sites"].items() if k in kinds]


@pytest.mark.parametrize("builder, element", [("fcc100", "Cu"), ("fcc110", "Pt"), ("fcc111", "Cu")])
def test_hollow_and_bridge_lists_are_ases_named_sites(builder, element):
    _pmg()
    import ase.build
    atoms = getattr(ase.build, builder)(element, (1, 1, 3))
    s = _two_d(atoms)
    ops = _ops(atoms)
    for kinds, found in ((HOLLOWS, _sites(s, "hollow")), (BRIDGES, _sites(s, "bridge"))):
        named = _named(atoms, kinds)
        assert len(found) == len(named), (builder, sorted(kinds), [p.round(3).tolist() for p in found], named)
        for q in named:                                            # each named site found once
            assert sum(_same(p[:2], q, atoms, ops) for p in found) == 1, (builder, q, [p.round(3).tolist() for p in found])


@pytest.mark.parametrize("name", ["graphene", "hBN"])
def test_the_hexagon_center_is_the_hollow_site_and_no_bridge(name):
    _pmg()
    from test_bld_moire import _deck_a, _hex_layer
    s = _hex_layer(name)
    hollow, bridges = _sites(s, "hollow"), _sites(s, "bridge")
    a = _deck_a(name)
    r = a / math.sqrt(3.0)
    pos = np.asarray(s.positions, float)[:, :2]
    cell = np.asarray(s.lattice[:2], float)[:, :2]
    images = np.array([p + i * cell[0] + j * cell[1] for p in pos for i in range(-2, 3) for j in range(-2, 3)])

    def six(p):
        d = np.sort(np.linalg.norm(images - p[:2], axis=1))
        return bool(np.all(np.abs(d[:6] - r) < 0.01) and d[6] > r + 0.1)
    assert len(hollow) == 1 and six(hollow[0]), [p.round(3).tolist() for p in hollow]
    assert bridges and not any(six(p) for p in bridges)


def test_mgo_001_has_its_fourfold_hollow():
    _pmg()
    from ase.build import surface
    from ase.spacegroup import crystal
    a = 4.212
    atoms = surface(crystal(["Mg", "O"], [(0, 0, 0), (0.5, 0.5, 0.5)], spacegroup=225, cellpar=[a] * 3 + [90] * 3),
                    (0, 0, 1), 2)
    s = _two_d(atoms)
    hollow = _sites(s, "hollow")
    assert len(hollow) == 1, [p.round(3).tolist() for p in hollow]
    pos = np.asarray(s.positions, float)
    top = pos[:, 2] > pos[:, 2].max() - 0.1
    cell = np.asarray(s.lattice[:2], float)[:, :2]
    near = sorted((float(np.linalg.norm(p[:2] + i * cell[0] + j * cell[1] - hollow[0][:2])), z)
                  for p, z in zip(pos[top], np.asarray(s.numbers)[top]) for i in (-1, 0, 1) for j in (-1, 0, 1))
    assert [z for _, z in near[:4]].count(12) == 2 and [z for _, z in near[:4]].count(8) == 2, near[:5]
    assert near[3][0] - near[0][0] < 0.01 and near[0][0] == pytest.approx(a * math.sqrt(2.0) / 4.0, abs=0.01), near[:5]


@pytest.mark.parametrize("builder, element, n_bridge, n_hollow", [("fcc111", "Cu", 1, 2), ("bcc110", "Fe", 2, 1),
                                                                    ("hcp0001", "Ru", 1, 2)])
def test_surfaces_whose_hollows_pymatgen_finds_keep_their_lists(builder, element, n_bridge, n_hollow):
    """The counts at the base (364adaf8e), which the rule must not move."""
    _pmg()
    import ase.build
    s = _two_d(getattr(ase.build, builder)(element, (1, 1, 3)))
    assert (len(_sites(s, "bridge")), len(_sites(s, "hollow"))) == (n_bridge, n_hollow)


def test_mos2_keeps_its_two_hollows_and_one_bridge():
    _pmg()
    from ase.build import mx2
    s = _two_d(mx2("MoS2"))
    assert (len(_sites(s, "bridge")), len(_sites(s, "hollow"))) == (1, 2)
