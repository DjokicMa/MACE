"""The packing kinds (BUILDER §15.7, PB-N3): pack.box, pack.pore and pack.solvate_slab, placed by Packmol.

Sources of the expected values (VERIFY_RULES V2):
- "no overlaps": an all-pairs minimum-image distance check written here (numpy; every one of the 27 neighboring
  images of a periodic axis), never a helper of ``mace.builder.packing``; the bound is the kind's ``tolerance``
  less 0.01 Å, Packmol's documented default ``precision`` (user guide, "Change the precision required for the
  solution ... (Default: 0.01)");
- "inside the pores": ``mace.analysis.porosity`` called by the test on the result (``SurfaceDistance`` for
  d(x) >= r_p, and its ``Components`` on its own grid for the accessible components, rebuilt here);
- counts from a density: N = round(rho V N_A / M) worked out here with RDKit's molar mass of the SMILES
  (``Descriptors.MolWt``), V in cm³ (1 Å³ = 1e-24 cm³) and N_A = 6.02214076e23 /mol (the SI value);
- refusal texts: the contract's R-pack-1..R-pack-3 (BUILDER.md §15.7), typed here; the provisional refusals
  are read from ``mace.builder.packing``;
- ``PACK_TOL`` 0.5 Å is a design constant with no independent source (BK107, round 17): read from the kinds
  module and perturbed by half and twice it;
- h-BN: a = 2.49485643 Å, B at (1/3, -1/3, 0) and N at (-1/3, 1/3, 0), layer group 78, from
  ``examples/suite/3-slab-2d/hBN/SP/hBN_sp.d12`` (lines 4-7), on CRYSTAL's hexagonal axes (gamma = 120°);
- LTA: the IZA-SC framework file in ``tests/data/builder_packing`` (its README gives the source).

Cases that run Packmol skip with "needs packmol" without the program; cases that embed a guest need RDKit
(``importorskip``); the declaration, registry, import and supercell-search cases need neither.
"""
import json
import math
import os
import subprocess
import sys
import warnings
from pathlib import Path

import pytest

from mace.core.refusal import RefusedError
from mace.core.structure import Structure

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "tests" / "data" / "builder_packing"
SUITE = REPO / "examples" / "suite"
KIND_IDS = ("pack.box", "pack.pore", "pack.solvate_slab")
N_A = 6.02214076e23
PRECISION = 0.01            # Packmol's default precision (user guide), the slack of every distance bound
#: BUILDER.md §15.7, typed from the contract
R_PACK_1 = "Packmol did not reach the {tolerance} Å tolerance in {loops} loops; lower the count or enlarge the box"
R_PACK_2 = "The pores hold no accessible volume for probe {probe}"
R_PACK_3 = "{n} molecules at {d} g/cm³ do not fit this box"


def _b():
    from mace import builder
    return builder


def _rdkit():
    return pytest.importorskip("rdkit.Chem")


def _packmol():
    _rdkit()
    from mace.builder import deps
    deps.reset()
    if not deps.status("packmol")[0]:
        pytest.skip("needs packmol")


def _run(kind_id, values, source=None):
    b = _b()
    return b.run(b.get(kind_id), values=values, source=source)


def _np():
    import numpy as np
    return np


def _cell_rows(st):
    np = _np()
    return [np.asarray(v, float) if v is not None else None for v in st.lattice]


def _images(st):
    """The lattice translations of the 27 neighboring cells along the periodic axes (one along the others)."""
    np = _np()
    rows = _cell_rows(st)
    ranges = [(-1, 0, 1) if r is not None else (0,) for r in rows]
    out = []
    for i in ranges[0]:
        for j in ranges[1]:
            for k in ranges[2]:
                t = np.zeros(3)
                for n, r in zip((i, j, k), rows):
                    if r is not None:
                        t = t + n * r
                out.append(t)
    return np.array(out)


def _min_distance(st, groups_a, groups_b=None):
    """The smallest distance between an atom of ``groups_a`` and an atom of another group (``groups_b``: the
    groups the second atom may come from; default: any group but its own), over every neighboring image.
    ``groups`` give each atom's molecule (or -1 for the framework/slab)."""
    np = _np()
    pos = np.asarray(st.positions, float)
    g = np.asarray(groups_a)
    imgs = _images(st)
    best = math.inf
    for i in range(len(pos)):
        if g[i] == -1 and groups_b is None:
            continue
        d = pos[None, :, :] + imgs[:, None, :] - pos[i]
        r = np.linalg.norm(d, axis=2)
        other = g != g[i] if groups_b is None else np.isin(g, groups_b) & (g != g[i])
        if other.any():
            best = min(best, float(r[:, other].min()))
    return best


def _groups(n_source, n_guests, per):
    return [-1] * n_source + [m for m in range(n_guests) for _ in range(per)]


def _water_mass():
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    return Descriptors.MolWt(Chem.MolFromSmiles("O"))


def _hbn():
    """h-BN's hexagonal cell from the suite deck (see the module docstring)."""
    a = 2.49485643
    va = (a, 0.0, 0.0)
    vb = (-a / 2, a * math.sqrt(3) / 2, 0.0)
    frac = {5: (1 / 3, -1 / 3), 7: (-1 / 3, 1 / 3)}
    nums, pos = [], []
    for z, (u, v) in frac.items():
        nums.append(z)
        pos.append((u * va[0] + v * vb[0], u * va[1] + v * vb[1], 0.0))
    return Structure.from_cell(nums, pos, [va, vb, None], pbc=(True, True, False))


def _lta():
    pytest.importorskip("ase")
    from mace.gui.structures import cif_deck_origin
    from mace.utils.cif_symbols import read_cif
    path = DATA / "LTA.cif"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        atoms = cif_deck_origin(path, read_cif(path))
    return Structure.from_ase(atoms, pbc=(True, True, True))


def _diamond():
    from mace.gui.structures import read_d12
    p = read_d12(SUITE / "2-dense-3d" / "diamond" / "SP" / "diamond_sp.d12")
    return Structure.from_cell(p["numbers"], p["cart"], p["cell"], pbc=(True, True, True))


# --- 1-4. pack.box ------------------------------------------------------------------------------------------------

def test_box_water_count_no_overlap_by_minimum_image():
    _packmol()
    np = _np()
    s = _run("pack.box", {"box.guest": "O", "box.count": 20, "box.size": (15.0, 15.0, 15.0), "seed": 7}).structure
    assert s.n_sites == 60                       # 20 waters × 3 atoms
    assert s.pbc == (True, True, True)
    assert [list(v) for v in s.lattice] == [[15.0, 0.0, 0.0], [0.0, 15.0, 0.0], [0.0, 0.0, 15.0]]
    assert list(s.numbers) == [8, 1, 1] * 20
    assert _min_distance(s, _groups(0, 20, 3)) >= 2.0 - PRECISION
    pos = np.asarray(s.positions)
    assert pos.min() >= 0.0 and pos.max() <= 15.0          # every atom inside the box


def test_box_density_gives_the_count_of_the_arithmetic():
    _packmol()
    s = _run("pack.box", {"box.guest": "O", "box.amount_by": "density", "box.density": 1.0,
                          "box.size": (20.0, 20.0, 20.0), "seed": 3}).structure
    # N = round(1.0 g/cm³ × 8000 Å³ × 1e-24 cm³/Å³ × N_A / M(H2O)) = round(267.4) = 267
    n = round(1.0 * 20.0 ** 3 * 1e-24 * N_A / _water_mass())
    assert n == 267
    assert s.n_sites == 3 * n
    assert _min_distance(s, _groups(0, n, 3)) >= 2.0 - PRECISION


def test_r_pack_3_ten_thousand_waters_in_ten_angstroms():
    _rdkit()
    from mace.builder import packing
    # the kind function itself: the refusal comes before Packmol runs, so this case needs no Packmol
    with pytest.raises(RefusedError) as exc:
        packing.box(None, {"box.guest": "O", "box.count": 10000, "box.size": (10.0, 10.0, 10.0)}, seed=1)
    (r,) = exc.value.refusals
    # the density 10,000 molecules imply: 10000 × M / N_A / (1000 Å³ × 1e-24 cm³/Å³), three significant digits
    d = 10000 * _water_mass() / N_A / (1000 * 1e-24)
    assert r.reason == R_PACK_3.format(n="10,000", d=f"{d:.3g}") and r.axis == "box.count"


def test_r_pack_1_when_packmol_does_not_converge(monkeypatch):
    _rdkit()
    from mace.builder import packing
    monkeypatch.setattr(packing, "_packmol", lambda title: "packmol")
    # Packmol 21.2.3's exit status for "ENDED WITHOUT PERFECT PACKING" (src/exit_codes.f90:
    # exit_code_failed_to_converge = 173)
    monkeypatch.setattr(packing, "_run_packmol", lambda exe, folder, ctx: (173, "ENDED WITHOUT PERFECT PACKING"))
    with pytest.raises(RefusedError) as exc:
        packing.box(None, {"box.guest": "O", "box.count": 5, "box.size": (12.0, 12.0, 12.0)}, seed=1)
    assert [r.reason for r in exc.value.refusals] == [R_PACK_1.format(tolerance="2", loops=packing.NLOOP)]
    with pytest.raises(RefusedError) as exc:
        packing.box(None, {"box.guest": "O", "box.count": 5, "box.size": (12.0, 12.0, 12.0),
                           "box.tolerance": 2.5}, seed=1)
    assert exc.value.refusals[0].reason == R_PACK_1.format(tolerance="2.5", loops=packing.NLOOP)


def test_box_narrower_than_the_guest_is_refused():
    _rdkit()
    from mace.builder import packing
    with pytest.raises(RefusedError) as exc:
        packing.box(None, {"box.guest": "CCCCCCCCCCCCCCCC", "box.count": 1, "box.size": (5.0, 30.0, 30.0)}, seed=1)
    (r,) = exc.value.refusals
    assert r.axis == "box.size" and r.reason.startswith("The box is 5.0 Å across and one C16H34 needs ")


# --- 5-6. pack.pore -----------------------------------------------------------------------------------------------

def _accessible_grid(src, probe):
    """C(r_p) of ``src`` on porosity's grid and its accessible components, rebuilt here from porosity's names."""
    np = _np()
    from mace.analysis import porosity
    from mace.analysis.structure import Structure as AS
    cell = np.array([list(v) for v in src.lattice], float)
    st = AS(cell, np.asarray(src.positions, float) @ np.linalg.inv(cell), list(src.numbers), (True,) * 3).wrapped()
    r_p, _ = porosity.probe_radius(probe)
    radii = porosity.atom_radii(st)
    shape, _ = porosity._grid_shape(st, porosity.DEFAULT_SPACING, porosity.DEFAULT_MAX_POINTS)
    field = porosity.SurfaceDistance(st, radii)
    d = field(porosity._grid_frac(shape) @ st.cell, frac_in_cell=True).reshape(shape)
    comps = porosity.Components(d >= r_p, st.pbc)
    acc = np.isin(comps.label, comps.accessible_roots())
    return st, field, r_p, np.array(shape), acc, d >= r_p


def test_pore_methane_in_lta_lies_in_the_accessible_pores():
    _packmol()
    np = _np()
    from rdkit import Chem
    src = _lta()
    assert src.n_sites == 72                     # 24 Si + 48 O (IZA LTA, Pm-3m)
    s = _run("pack.pore", {"pore.guest": "C", "pore.count": 8, "seed": 5}, source=src).structure
    assert s.n_sites == 72 + 8 * 5 and s.pbc == (True, True, True)
    assert s.lattice == src.lattice and s.positions[:72] == src.positions          # the framework is kept
    groups = _groups(72, 8, 5)
    assert _min_distance(s, groups) >= 2.0 - PRECISION                            # guest-guest and guest-framework
    st, field, r_p, shape, acc, in_c = _accessible_grid(src, "N2")
    # LTA's sodalite cages are closed pockets for N2, so "accessible" is more than "d >= r_p" here
    assert (in_c & ~acc).any() and acc.any()
    pos = np.asarray(s.positions[72:], float).reshape(8, 5, 3)
    w = np.array([Chem.GetPeriodicTable().GetAtomicWeight(int(z)) for z in s.numbers[72:77]])
    com = (pos * w[None, :, None]).sum(axis=1) / w.sum()
    assert (field(com) >= r_p).all()
    frac = field.wrap_frac(com @ field.inv)
    base = np.floor(frac * shape).astype(int)
    inside = np.zeros(len(com), bool)
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                ijk = (base + np.array([dx, dy, dz])) % shape
                inside |= acc[ijk[:, 0], ijk[:, 1], ijk[:, 2]]
    assert inside.all()


def test_r_pack_2_dense_and_closed_frameworks():
    _rdkit()
    pytest.importorskip("ase")
    # diamond: no void a nitrogen probe fits; sodalite (the suite's SOD): pockets only, no channel for N2
    with pytest.raises(RefusedError) as exc:
        _b_pore_direct(_diamond(), "N2")
    assert [r.reason for r in exc.value.refusals] == [R_PACK_2.format(probe="N2")]
    assert exc.value.refusals[0].axis == "pore.probe"
    from mace.gui.structures import cif_deck_origin
    from mace.utils.cif_symbols import read_cif
    path = SUITE / "1-porous" / "SOD" / "structure" / "SOD.cif"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sod = Structure.from_ase(cif_deck_origin(path, read_cif(path)), pbc=(True, True, True))
    with pytest.raises(RefusedError) as exc:
        _b_pore_direct(sod, "He")
    assert [r.reason for r in exc.value.refusals] == [R_PACK_2.format(probe="He")]


def _b_pore_direct(src, probe):
    from mace.builder import packing
    return packing.pore(src, {"pore.guest": "C", "pore.count": 2, "pore.probe": probe}, seed=1)


# --- 7. pack.solvate_slab -------------------------------------------------------------------------------------------

def test_solvate_slab_water_on_hbn():
    _packmol()
    np = _np()
    hexagonal = _hbn()
    # Packmol's periodic box is rectangular: the refusal names the supercell; that supercell (cell.supercell,
    # the Build › Supercell kind), then the solvent
    from mace.builder import packing
    with pytest.raises(RefusedError) as exc:
        _run("pack.solvate_slab", {"seed": 2}, source=hexagonal)
    (r,) = exc.value.refusals
    assert r.axis == "source"
    # REVIEW-P2-A nit 30: the text names the Supercell builder for every surface (GUI path and command)
    assert r.reason.startswith("Packmol needs a rectangular cell; make the supercell [[")
    assert r.reason.endswith(" first with the Supercell builder (Build › Supercell › Matrix, or mace build run "
                             "cell.supercell)")
    matrix = json.loads(r.reason.split("supercell ", 1)[1].split(" first", 1)[0])
    slab = _run("cell.supercell", {"supercell.matrix": matrix}, source=hexagonal).structure
    a, b = (np.asarray(v) for v in slab.lattice[:2])
    assert abs(a @ b) < 1e-6
    n_slab = slab.n_sites
    s = _run("pack.solvate_slab", {"solvate.thickness": 10.0, "seed": 2}, source=slab).structure
    assert s.pbc == (True, True, False) and s.lattice[2] is None                    # 2D, no vacuum record
    assert s.lattice[:2] == slab.lattice[:2] and s.positions[:n_slab] == slab.positions
    area = float(np.linalg.norm(np.cross(a, b)))
    n = round(1.0 * area * 10.0 * 1e-24 * N_A / _water_mass())                     # the layer's density count
    assert s.n_sites == n_slab + 3 * n
    solvent = np.asarray(s.positions[n_slab:], float)
    top = max(p[2] for p in slab.positions)
    assert solvent[:, 2].min() >= top + 2.0 - PRECISION                            # +z, above the top layer
    # Packmol keeps "inside box" to its precision, not exactly: 0.25 Å over the layer's top is allowed (0.07 Å seen)
    assert solvent[:, 2].max() <= top + 2.0 + packing.EDGE_MARGIN + 10.0 + 0.25
    assert _min_distance(s, _groups(n_slab, n, 3)) >= 2.0 - PRECISION              # minimum image in x and y


def test_rectangular_supercell_search():
    np = _np()
    from mace.builder import packing
    a = 2.49485643
    hexagonal = [(a, 0.0, 0.0), (-a / 2, a * math.sqrt(3) / 2, 0.0)]
    # a and a + 2b are perpendicular on hexagonal axes: (a + 2b)·a = a² + 2 a² cos 120° = 0 (hand calculation)
    assert packing.rectangular_supercell(hexagonal) == [[1, 0, 0], [1, 2, 0], [0, 0, 1]]
    m = packing.rectangular_supercell(hexagonal, need=6.0)
    rows = np.asarray(m, float)[:2, :2] @ np.asarray(hexagonal)[:, :2]
    assert abs(rows[0] @ rows[1]) < 1e-9 and min(np.linalg.norm(rows, axis=1)) >= 6.0
    assert np.linalg.det(np.asarray(m, float)) > 0
    # an fcc primitive cell a = (0, 1, 1), b = (1, 0, 1), c = (1, 1, 0): its smallest rectangular supercell is the
    # body-centered tetragonal one, two primitive cells (hand calculation: a - b = (-1, 1, 0), a + b - c = (0, 0, 2)
    # and c = (1, 1, 0) are perpendicular, det [[1, -1, 0], [1, 1, -1], [0, 0, 1]] = 2; one primitive cell is not
    # rectangular), with sides sqrt 2, sqrt 2 and 2
    fcc = [(0.0, 1.0, 1.0), (1.0, 0.0, 1.0), (1.0, 1.0, 0.0)]
    m = packing.rectangular_supercell(fcc)
    cart = np.asarray(m, float) @ np.asarray(fcc)
    assert round(np.linalg.det(np.asarray(m, float))) == 2
    assert sorted(np.round(np.linalg.norm(cart, axis=1), 9).tolist()) == [round(math.sqrt(2), 9)] * 2 + [2.0]
    assert all(abs(cart[i] @ cart[j]) < 1e-9 for i in range(3) for j in range(i + 1, 3))
    assert packing.packing_frame(hexagonal) is None and packing.packing_frame(list(cart)) is not None


# --- 8. seeded replay ------------------------------------------------------------------------------------------------

def _shift_molecules(s, n_source, per, delta):
    """Half the molecules moved by +delta along x and half by -delta (an even count): the centroid stays, so the
    RMSD after centroid alignment is delta times sqrt(moved atoms / all atoms) (hand calculation)."""
    pos = [list(p) for p in s.positions]
    n = (s.n_sites - n_source) // per
    for m in range(n):
        sign = 1.0 if m % 2 == 0 else -1.0
        for i in range(n_source + m * per, n_source + (m + 1) * per):
            pos[i][0] += sign * delta
    return Structure(numbers=s.numbers, positions=tuple(tuple(p) for p in pos), lattice=s.lattice)


def test_seeded_replay_within_pack_tol():
    _packmol()
    np = _np()
    from mace.builder import record
    from mace.builder.kinds.packing import PACK_TOL
    values = {"box.guest": "O", "box.count": 20, "box.size": (15.0, 15.0, 15.0), "seed": 41}
    one = _run("pack.box", values).structure
    two = _run("pack.box", values).structure
    p1 = np.asarray(one.positions).reshape(20, 3, 3)
    p2 = np.asarray(two.positions).reshape(20, 3, 3)
    order1 = np.lexsort(p1[:, 0, :].T)
    order2 = np.lexsort(p2[:, 0, :].T)
    assert np.abs(p1[order1] - p2[order2]).max() <= PACK_TOL                       # atom by atom, by molecule
    other = _run("pack.box", {**values, "seed": 42}).structure
    assert np.abs(np.asarray(other.positions) - np.asarray(one.positions)).max() > PACK_TOL     # BK59
    assert record.rebuild(one.origin).verdict == "within_tolerance"
    # 20 waters, all moved: RMSD = delta
    assert record.rebuild(one.origin, compare_with=_shift_molecules(one, 0, 3, PACK_TOL / 2)).verdict == \
        "within_tolerance"
    assert record.rebuild(one.origin, compare_with=_shift_molecules(one, 0, 3, 2 * PACK_TOL)).verdict == "different"


# --- 9-11. registry, imports, declarations --------------------------------------------------------------------------

def test_three_kinds_declared_as_the_contract():
    from mace.builder.kinds import packing as kp
    b = _b()
    assert [k.id for k in kp.KINDS] == list(KIND_IDS)
    want = {"pack.box": ("Box of molecules", (), (3,), "box", "Box of Molecules…", 10, "always"),
            "pack.pore": ("Guests in pores", (3,), (3,), "pore", "Guests in Pores…", 20, "structure"),
            "pack.solvate_slab": ("Solvated slab", (2,), (2,), "solvate_slab", "Solvated Slab…", 30, "structure")}
    for kid in KIND_IDS:
        k = b.get(kid)
        title, acc, prod, fn, menu, order, when = want[kid]
        assert (k.title, k.accepts, k.produces, k.fn) == (title, acc, prod, "mace.builder.packing:" + fn)
        assert (k.group, k.placement.category, k.placement.menu_title, k.placement.order, k.placement.when) == (
            "packing", "Build: Packing", menu, order, when)
        assert (k.components, k.pool, k.seeded, k.replay, k.replay_tol, k.estimate) == (
            ("packmol", "rdkit"), True, True, "tolerance", kp.PACK_TOL, None)
    assert kp.PACK_TOL == 0.5
    specs = {s.key: s for k in kp.KINDS for s in k.params}
    # BUILDER.md §15.7's parameter rows: (type, default, min, max)
    rows = {"box.guest": ("text", None, None, None), "pore.guest": ("text", None, None, None),
            "solvate.guest": ("text", "O", None, None), "box.size": ("vec3f", (20.0, 20.0, 20.0), 5.0, 200.0),
            "box.amount_by": ("choice", "count", None, None), "pore.amount_by": ("choice", "count", None, None),
            "box.count": ("int", 10, 1, 100000), "pore.count": ("int", 10, 1, 100000),
            "box.density": ("float", 1.0, 0.01, 25.0), "solvate.density": ("float", 1.0, 0.01, 25.0),
            "pore.probe": ("choice", "N2", None, None), "solvate.thickness": ("float", 10.0, 2.0, 100.0),
            "box.tolerance": ("float", 2.0, 1.0, 4.0), "pore.tolerance": ("float", 2.0, 1.0, 4.0),
            "solvate.tolerance": ("float", 2.0, 1.0, 4.0)}
    assert set(specs) == set(rows)
    for key, (t, default, lo, hi) in rows.items():
        s = specs[key]
        assert (s.type, s.default, s.constraints.min, s.constraints.max) == (t, default, lo, hi), key
    assert specs["box.amount_by"].choices == ("count", "density")
    assert specs["pore.amount_by"].choices == ("count", "per_cell")
    assert specs["box.guest"].required and specs["pore.guest"].required and not specs["solvate.guest"].required
    assert all(specs[k].advanced for k in ("box.tolerance", "pore.tolerance", "solvate.tolerance"))


def test_probe_choices_are_porositys():
    from mace.analysis import porosity
    from mace.builder.kinds import packing as kp
    assert kp.PROBES == tuple(porosity.PROBES)
    for name, label in zip(kp.PROBES, kp.PROBE_LABELS):
        assert label.endswith(f"({porosity.PROBES[name]['kinetic_diameter']:.2f} Å)")
    assert porosity.DEFAULT_PROBE == "N2"


def test_registry_listing_wrong_input_and_missing_components(monkeypatch):
    from mace.builder import deps
    from mace.core.selection import OfferContext
    b = _b()
    man = {k["id"]: k for k in b.manifest()["kinds"]}
    assert all(kid in man for kid in KIND_IDS)
    assert all(man[kid]["pool"] for kid in KIND_IDS)
    bulk = Structure(numbers=(6,), positions=((0.0, 0.0, 0.0),),
                     lattice=((3.0, 0.0, 0.0), (0.0, 3.0, 0.0), (0.0, 0.0, 3.0)))
    mol = Structure(numbers=(6,), positions=((0.0, 0.0, 0.0),), lattice=(None, None, None))
    for kid, src, accepted, actual in (("pack.pore", mol, "3D", "0D"), ("pack.solvate_slab", bulk, "2D", "3D"),
                                       ("pack.solvate_slab", mol, "2D", "0D")):
        k = b.get(kid)
        reasons = [r.reason for r in b.availability(k, OfferContext(structure=src))]
        assert deps.WRONG_INPUT.format(kind=k.title, accepted=accepted, actual=actual) in reasons
    k = b.get("pack.pore")
    with pytest.raises(RefusedError) as exc:
        b.run(k, values={"pore.guest": "C"})
    assert exc.value.refusals[0].reason == deps.NO_SOURCE.format(kind=k.title)
    real = deps._probe                       # packmol and rdkit missing from here on, whatever is installed
    monkeypatch.setattr(deps, "_probe", lambda p: False if p.name in ("packmol", "rdkit") else real(p))
    deps.reset()
    for kid in KIND_IDS:
        k = b.get(kid)
        reasons = [r.reason for r in b.availability(k)]
        assert deps.MISSING_PROGRAM.format(kind=k.title, program="packmol", hint="pip install packmol") in reasons
        assert deps.MISSING_PACKAGE.format(kind=k.title, package="rdkit", hint="pip install rdkit") in reasons
    entry = {k["id"]: k for k in b.manifest()["kinds"]}["pack.box"]
    assert not entry["available"]


def test_no_packmol_or_rdkit_import_at_module_level():
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = str(REPO)
    code = ("import sys, mace.builder.packing, mace.builder.kinds.packing; "
            "print(sorted(m for m in ('rdkit', 'ase', 'scipy', 'mace.analysis.porosity', 'mace.builder.molecule') "
            "if m in sys.modules))")
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, env=env,
                          cwd=str(REPO))
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert proc.stdout.strip() == "[]"
    code = "import sys, mace.builder.kinds.packing; print('numpy' in sys.modules)"
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, env=env,
                          cwd=str(REPO))
    assert proc.returncode == 0 and proc.stdout.strip() == "False"


def test_count_from_density_and_the_refusal_texts():
    from mace.builder import packing
    # 1.0 g/cm³ of water (18.015 g/mol) in 1,000 Å³: 1e-21 cm³ × 6.02214076e23 / 18.015 = 33.43 -> 33
    assert packing.count_from_density(1.0, 1000.0, 18.015) == 33
    assert packing.AVOGADRO == N_A
    assert (packing.R_PACK_1, packing.R_PACK_2, packing.R_PACK_3) == (R_PACK_1, R_PACK_2, R_PACK_3)
    assert packing.packmol_seed(0) >= 1 and packing.packmol_seed(2 ** 31 - 1) >= 1
    assert packing.packmol_seed(5, 1) != packing.packmol_seed(5, 0)


# --- 12-14. REVIEW-P2-A minor 15 and nit 31 (the texts typed from the review), minor 16 (Packmol's work folder) ------

R_PACK_NONE_BOX = "This makes no molecule; raise the density or enlarge the box"
R_PACK_NONE_LAYER = "This makes no molecule; raise the density or the thickness"
R_PACK_PORES = "Packmol converged, but after 5 placements guests stayed outside the accessible pores; lower the count"


def _square_slab(a=10.0):
    return Structure.from_cell([6], [[0.0, 0.0, 0.0]], [[a, 0.0, 0.0], [0.0, a, 0.0], None], pbc=(True, True, False))


def test_no_molecule_names_what_can_change_it():
    """REVIEW-P2-A minor 15: box.count starts at 1, and the solvated slab has no count, so the text names the density
    and the box, or the density and the layer's thickness."""
    _rdkit()
    from mace.builder import packing
    # 0.01 g/cm³ of water in 125 Å³: round(0.01 × 125e-24 × N_A / 18.015) = round(0.042) = 0
    with pytest.raises(RefusedError) as exc:
        packing.box(None, {"box.guest": "O", "box.amount_by": "density", "box.density": 0.01,
                           "box.size": (5.0, 5.0, 5.0)}, seed=1)
    assert [(r.reason, r.axis) for r in exc.value.refusals] == [(R_PACK_NONE_BOX, "box.density")]
    # 0.01 g/cm³ in a 2 Å layer over 100 Å²: round(0.01 × 200e-24 × N_A / 18.015) = round(0.067) = 0
    with pytest.raises(RefusedError) as exc:
        packing.solvate_slab(_square_slab(), {"solvate.density": 0.01, "solvate.thickness": 2.0}, seed=1)
    assert [(r.reason, r.axis) for r in exc.value.refusals] == [(R_PACK_NONE_LAYER, "solvate.density")]


def test_guests_outside_the_pores_after_every_placement_have_their_own_text(monkeypatch):
    """REVIEW-P2-A nit 31: Packmol converged (stubbed), but each placement put the guests on a framework atom, outside
    the accessible pores; after PORE_TRIES placements the refusal says so, not R-pack-1's "did not reach"."""
    _rdkit()
    np = _np()
    from mace.builder import packing
    seeds = []

    def on_the_framework(title, structures, guest, n, tol, lo, hi, seed, ctx, region=None):
        seeds.append(seed)
        return np.tile(np.asarray(structures[0]["pos"][0], float), (n * guest.structure.n_sites, 1)), "21.2.3"
    monkeypatch.setattr(packing, "_pack", on_the_framework)
    with pytest.raises(RefusedError) as exc:
        packing.pore(_lta(), {"pore.guest": "C", "pore.count": 2}, seed=1)
    assert [(r.reason, r.axis) for r in exc.value.refusals] == [(R_PACK_PORES, "pore.count")]
    assert len(seeds) == len(set(seeds)) == packing.PORE_TRIES == 5


class _JobCtx:
    """A ctx with a work folder, as the GUI pool worker's, the CLI's and MCP's contexts have."""
    canceled = False

    def __init__(self, work_dir):
        self.work_dir = work_dir

    def progress(self, fraction, message="", force=False):
        pass

    def check(self):
        pass


def _stub_packmol(seen):
    """Packmol stubbed: the n copies of guest.xyz, 3 Å apart along x, and Packmol's success line; each run's folder
    (and whether it existed then) goes to ``seen``."""
    def run(exe, folder, ctx):
        folder = Path(folder)
        seen.append((folder, folder.is_dir()))
        n = int([ln.split()[1] for ln in (folder / "pack.inp").read_text().splitlines()
                 if ln.strip().startswith("number")][-1])
        rows = (folder / "guest.xyz").read_text().splitlines()[2:]
        out = []
        for k in range(n):
            for r in rows:
                s, x, y, z = r.split()
                out.append(f"{s} {float(x) + 3.0 * k + 2.0:.6f} {float(y) + 6.0:.6f} {float(z) + 6.0:.6f}")
        (folder / "packed.xyz").write_text(f"{len(out)}\npacked\n" + "\n".join(out) + "\n")
        return 0, "Version 21.2.3\nSuccess!"
    return run


def test_packmol_work_files_go_in_the_work_folder(tmp_path, monkeypatch):
    """REVIEW-P2-A minor 16: Packmol's folder is made in ctx.work_dir (``TemporaryDirectory(dir=...)``) and removed
    after the run; a ctx without one (a rebuild's) uses the current folder; never $TMPDIR. Packmol is stubbed."""
    _rdkit()
    import tempfile
    from mace.builder import packing
    monkeypatch.setattr(packing, "_packmol", lambda title: "packmol")
    dirs, seen = [], []
    real = tempfile.TemporaryDirectory

    def spy(*args, **kw):
        dirs.append(kw.get("dir"))
        return real(*args, **kw)
    monkeypatch.setattr(packing.tempfile, "TemporaryDirectory", spy)
    monkeypatch.setattr(packing, "_run_packmol", _stub_packmol(seen))
    monkeypatch.setenv("TMPDIR", str(tmp_path / "never"))
    values = {"box.guest": "O", "box.count": 3, "box.size": (12.0, 12.0, 12.0)}
    job = tmp_path / "job"
    job.mkdir()
    assert packing.box(None, values, ctx=_JobCtx(str(job)), seed=1).structure.n_sites == 9
    assert dirs == [str(job)] and seen[0][0].parent == job and seen[0][1]
    assert not seen[0][0].exists() and list(job.iterdir()) == []
    here = tmp_path / "here"
    here.mkdir()
    monkeypatch.chdir(here)
    packing.box(None, values, seed=1)
    assert dirs[1] == str(here) and seen[1][0].parent == here and list(here.iterdir()) == []
    assert not (tmp_path / "never").exists()
    # a work folder that cannot be written: a refusal that names it, nothing written elsewhere
    with pytest.raises(RefusedError) as exc:
        packing.box(None, values, ctx=_JobCtx(str(tmp_path / "missing")), seed=1)
    (r,) = exc.value.refusals
    assert r.reason.startswith(f"Packmol cannot write its work files in {tmp_path / 'missing'}: ")
    assert len(seen) == 2


def test_packmol_runs_in_the_job_folder(tmp_path, monkeypatch):
    """REVIEW-P2-A minor 16 with the real Packmol (skips without it): the run's folder is inside the job folder while
    Packmol runs, and gone after."""
    _packmol()
    from mace.builder import packing
    seen = []
    real = packing._run_packmol

    def watch(exe, folder, ctx):
        seen.append((Path(folder), Path(folder).is_dir()))
        return real(exe, folder, ctx)
    monkeypatch.setattr(packing, "_run_packmol", watch)
    job = tmp_path / "job"
    job.mkdir()
    s = packing.box(None, {"box.guest": "O", "box.count": 5, "box.size": (12.0, 12.0, 12.0)}, ctx=_JobCtx(str(job)),
                    seed=3).structure
    assert s.n_sites == 15
    assert len(seen) == 1 and seen[0][0].parent == job and seen[0][1]
    assert not seen[0][0].exists() and list(job.iterdir()) == []
