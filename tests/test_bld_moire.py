"""The twisted bilayer kind (BUILDER §15.7, PB-N1b): surface.moire's commensurate angles, atom counts, strain, refusals,
build, replay, estimate and registry routes.

Sources of the expected values (VERIFY_RULES V2):
- the commensurate angles and counts of a hexagonal lattice: cos θ(m, r) = (3m² + 3mr + r²/2) / (3m² + 3mr + r²) for
  coprime m, r, with N = 4 (3m² + 3mr + r²) atoms of twisted bilayer graphene when 3 does not divide r and
  N = 4 (m² + mr + r²/3) when it does (J. M. B. Lopes dos Santos, N. M. R. Peres, A. H. Castro Neto, Phys. Rev. Lett.
  99, 256802 (2007); E. J. Mele, Phys. Rev. B 81, 161405 (2010)), written out in ``_paper_hexagonal``; and,
  independently, ``_brute``: every pair of equal-length lattice vectors within a radius, the angle between them by
  atan2, and the coincidence lattice's index as the gcd of the 2 × 2 determinants of the vectors the rotation keeps
  on the lattice (no formula and no helper of ``mace.builder.moire``);
- a square lattice: the same brute force (and the hand values θ = 2 atan(1/2) = 53.130°, 2 atan(1/3) = 36.870° for
  5 cells, as 2² + 1² = 5 and (3² + 1²)/2 = 5);
- the lattice constants and atoms of graphene and h-BN: the example suite's decks and outputs, read here as text:
  ``graphene_sp.d12`` line 4 "2.46120000", ``hBN_sp.d12`` line 4 "2.49485643" (the SLAB decks' lattice lines), and
  the outputs' "ATOMS IN THE UNIT CELL" tables (``graphene_sp.out`` lines 117-121: C at ±(1/3, −1/3) of the 120° cell;
  ``hBN_sp.out`` lines 119-123: B at (1/3, −1/3), N at (−1/3, 1/3)); the strain |a_hBN − a_G| / a_G of those two
  numbers is 1.3675 % (shown as 1.37 %);
- the refusal texts: read from ``mace.builder.moire`` (BK104; R-moire-1 and R-moire-2 are the contract's §15.7 words),
  never copied, and ``deps.WRONG_INPUT``.
Cases that read a structure file or run the kind through the registry need ASE (``importorskip``); the search, the
choices, the estimate and the direct build use numpy only.
"""
import itertools
import json
import lzma
import math
import os
import subprocess
import sys
from functools import reduce
from pathlib import Path

import pytest

from mace.core.refusal import RefusedError

REPO = Path(__file__).resolve().parents[1]
SUITE = REPO / "examples" / "suite" / "3-slab-2d"
KIND = "surface.moire"
#: the first six choices of twisted bilayer graphene, sorted by atom count then angle over (0°, 60°): the papers'
#: formula with both branches ((m, r) = (1, 1), (1, 3), (2, 3), (1, 2), (2, 1), (1, 6)); recomputed below
GRAPHENE_FIRST_SIX = [(21.787, 28), (38.213, 28), (27.796, 52), (32.204, 52), (13.174, 76), (46.826, 76)]


# --- inputs read as text (no ASE) ----------------------------------------------------------------------------

def _deck_a(name):
    """The SLAB deck's lattice line (line 4): the hexagonal layer group's a."""
    return float((SUITE / name / "SP" / f"{name}_sp.d12").read_text().splitlines()[3].split()[0])


def _out_atoms(name):
    """(Z, x/a, y/b) of the output's "ATOMS IN THE UNIT CELL" table."""
    text = lzma.open(SUITE / name / "SP" / f"{name}_sp.out.xz", "rt").read().splitlines()
    i = next(k for k, line in enumerate(text) if "ATOMS IN THE UNIT CELL" in line)
    out = []
    for line in text[i + 3:]:
        parts = line.split()
        if len(parts) < 6:
            break
        out.append((int(parts[2]), float(parts[4]), float(parts[5])))
    return out


def _hex_layer(name):
    """The suite's layer as a Structure: the deck's a, the 120° cell and the output's fractional coordinates."""
    from mace.core.structure import Structure
    a = _deck_a(name)
    cell = [[a, 0.0, 0.0], [-a / 2.0, a * math.sqrt(3.0) / 2.0, 0.0], None]
    atoms = _out_atoms(name)
    pos = [[x * cell[0][0] + y * cell[1][0], x * cell[0][1] + y * cell[1][1], 0.0] for _, x, y in atoms]
    return Structure.from_cell([z for z, _, _ in atoms], pos, cell, pbc=(True, True, False))


def _square_layer(a=3.0):
    from mace.core.structure import Structure
    return Structure.from_cell([29], [[0.0, 0.0, 0.0]], [[a, 0.0, 0.0], [0.0, a, 0.0], None], pbc=(True, True, False))


def _rect_layer():
    from mace.core.structure import Structure
    return Structure.from_cell([6, 6], [[0.0, 0.0, 0.0], [1.5, 2.0, 0.0]], [[3.0, 0.0, 0.0], [0.0, 4.0, 0.0], None],
                               pbc=(True, True, False))


def _extxyz(path, structure, box=15.0):
    """A 2D layer in the extended XYZ form MACE's Builder writes for 2D results (pbc "T T F", a z box)."""
    a, b = structure.lattice[0], structure.lattice[1]
    lat = " ".join(str(x) for x in (*a, *b, 0.0, 0.0, box))
    from mace.utils.formula import ELEMENTS
    lines = [str(len(structure.numbers)), f'Lattice="{lat}" Properties=species:S:1:pos:R:3 pbc="T T F"']
    lines += [f"{ELEMENTS[z - 1]} {p[0]:.10f} {p[1]:.10f} {p[2] + box / 2:.10f}"
              for z, p in zip(structure.numbers, structure.positions)]
    Path(path).write_text("\n".join(lines) + "\n")
    return path


def _out_file(tmp_path, name):
    """The suite's output unpacked to ``tmp_path`` (MACE reads a CRYSTAL output's final geometry)."""
    target = tmp_path / f"{name}_sp.out"
    target.write_text(lzma.open(SUITE / name / "SP" / f"{name}_sp.out.xz", "rt").read())
    return target


def _offer(structure):
    from mace.core.selection import OfferContext
    return OfferContext(structure=structure)


def _m():
    from mace.builder import moire
    return moire


def _choices(source, **values):
    return _m().angle_choices({f"moire.{k}": v for k, v in values.items()}, _offer(source))


def _grayed(choices):
    """The reason of the one grayed entry a refused pair of layers lists (its label is the same text)."""
    assert len(choices) == 1 and not choices[0].offered and choices[0].label == choices[0].reason, choices
    assert choices[0].value == _m().NO_ANGLE
    return choices[0].reason


def _pairs(choices):
    """(θ, N) of each choice label "θ°, N atoms[, strain s %]"."""
    out = []
    for c in choices:
        head = c.label.split(", ")
        out.append((float(head[0].rstrip("°")), int(head[1].split()[0].replace(",", ""))))
    return out


# --- the two independent references ---------------------------------------------------------------------------

def _paper_hexagonal(max_cells):
    """(θ, cells) from the papers' formula, both branches of the count, sorted by cells then θ."""
    out = []
    for m in range(1, 200):
        for r in range(1, 400):
            if math.gcd(m, r) != 1:
                continue
            d = 3 * m * m + 3 * m * r + r * r
            n = d if math.gcd(r, 3) == 1 else (m * m + m * r + r * r // 3)
            if n <= max_cells:
                out.append((math.degrees(math.acos((3 * m * m + 3 * m * r + r * r / 2.0) / d)), n))
    return sorted(out, key=lambda t: (t[1], t[0]))


def _brute(kind, max_cells):
    """(θ, cells) by brute force: lattice vectors (integer i, j) of equal length within a radius that holds two
    independent coincidence vectors of every cell up to ``max_cells``; θ between two of them by atan2 (folded into
    (0°, period)); the coincidence lattice of θ = the vectors whose rotation by −θ has integer coordinates, its index
    = the gcd of their pairs' determinants."""
    import numpy as np
    if kind == "hexagonal":
        basis, period = np.array([[1.0, 0.0], [0.5, math.sqrt(3.0) / 2.0]]), 60.0
    else:
        basis, period = np.eye(2), 90.0
    r2 = 4 * max_cells
    lim = int(math.sqrt(4 * r2)) + 2
    ij = np.array([(i, j) for i in range(-lim, lim + 1) for j in range(-lim, lim + 1)], dtype=np.int64)
    xy = ij @ basis
    norm = np.rint((xy ** 2).sum(axis=1) * (4 if kind == "hexagonal" else 1)).astype(np.int64)
    keep = (norm > 0) & (norm <= r2 * (4 if kind == "hexagonal" else 1))
    ij, xy, norm = ij[keep], xy[keep], norm[keep]
    angles = set()
    for value in np.unique(norm):
        u = xy[norm == value]
        cross = u[:, None, 0] * u[None, :, 1] - u[:, None, 1] * u[None, :, 0]
        theta = np.degrees(np.arctan2(cross, u @ u.T)).ravel() % period
        angles.update(round(float(x), 7) for x in theta if 1e-7 < x < period - 1e-7)
    inv = np.linalg.inv(basis)
    out = []
    for theta in sorted(angles):
        t = math.radians(theta)
        rot = np.array([[math.cos(t), math.sin(t)], [-math.sin(t), math.cos(t)]])     # row vectors, by −θ
        coords = xy @ rot @ inv
        hit = ij[np.all(np.abs(coords - np.rint(coords)) < 1e-6, axis=1)]
        hit = hit[np.argsort(((hit @ basis) ** 2).sum(axis=1), kind="stable")][:12]
        dets = [abs(int(a[0] * b[1] - a[1] * b[0])) for a, b in itertools.combinations(hit, 2)]
        dets = [d for d in dets if d]
        if dets:
            n = reduce(math.gcd, dets)
            if n <= max_cells:
                out.append((theta, n))
    return sorted(out, key=lambda t: (t[1], t[0]))


# --- (1)-(5): the search ---------------------------------------------------------------------------------------

def test_formula_and_brute_force_agree():
    """Step 0's check, kept: the papers' formula (both branches) and the brute force list the same angles and cells
    for the hexagonal lattice up to 200 cells, and the module's closed form lists them too (and the square lattice's
    against the brute force)."""
    m = _m()
    def same(a, b):
        assert [n for _, n in a] == [n for _, n in b]
        assert [t for t, _ in a] == pytest.approx([t for t, _ in b], abs=1e-6)

    paper = _paper_hexagonal(200)
    same(paper, _brute("hexagonal", 200))
    same([(t, n) for t, n, _ in m.commensurate(m.HEXAGONAL, 200)], paper)
    square = _brute("square", 150)
    same([(t, n) for t, n, _ in m.commensurate(m.SQUARE, 150)], square)
    same(square[:2], [(math.degrees(2 * math.atan(1 / 3)), 5), (math.degrees(2 * math.atan(1 / 2)), 5)])


def test_graphene_first_six_choices():
    g = _hex_layer("graphene")
    assert _deck_a("graphene") == 2.4612 and len(g.numbers) == 2
    got = _pairs(_choices(g))
    expected = [(round(t, 3), 4 * n) for t, n in _paper_hexagonal(500)]
    assert got[:6] == GRAPHENE_FIRST_SIX == expected[:6]
    assert got == expected[:len(got)]
    assert got == [(round(t, 3), 4 * n) for t, n in _brute("hexagonal", 500)]       # every N ≤ 2000
    assert all(n <= 2000 for _, n in got) and len(got) == len([1 for _, n in expected if n <= 2000])
    # the values are the angles' text (a dynamic choice's values are text), the labels "θ°, N atoms"
    first = _choices(g)[0]
    assert (first.value, first.label) == ("21.787", "21.787°, 28 atoms")
    assert {t for t, _ in got if t > 30} == {round(60 - t, 3) for t, _ in got if t < 30}


def test_hbn_homobilayer_same_angles_and_counts():
    h = _hex_layer("hBN")
    assert _deck_a("hBN") == 2.49485643 and sorted(h.numbers) == [5, 7]
    assert _pairs(_choices(h)) == _pairs(_choices(_hex_layer("graphene")))
    got = _pairs(_choices(h, max_atoms=200))
    assert got[:6] == GRAPHENE_FIRST_SIX and got == [(round(t, 3), 4 * n) for t, n in _paper_hexagonal(50)]
    assert (9.430, 148) in got and (50.570, 148) in got           # (m, r) = (3, 1) and (1, 9): 37 cells


def test_graphene_on_hbn_strain(tmp_path):
    pytest.importorskip("ase")
    m = _m()
    g = _hex_layer("graphene")
    top = {"path": str(_out_file(tmp_path, "hBN"))}
    strain = abs(_deck_a("hBN") - _deck_a("graphene")) / _deck_a("graphene")
    assert round(100 * strain, 4) == 1.3675
    got = _choices(g, top=top, max_strain=0.02)
    assert got and all(c.label.endswith(", strain 1.37 %") for c in got)
    assert _pairs(got) == _pairs(_choices(g))                     # 2 + 2 atoms per cell: the same counts
    assert _grayed(_choices(g, top=top, max_strain=0.01)) == m.R_MOIRE_STRAIN.format(s="1.37", max="1")
    refusals = m.check_layers({"moire.top": top, "moire.max_strain": 0.01}, g, None)
    assert [r.reason for r in refusals] == [m.R_MOIRE_STRAIN.format(s="1.37", max="1")]
    # REVIEW-P2-A nit 29: the field's label ("Strain limit"), not its key
    assert refusals[0].reason == ("The layers' lattice constants differ by 1.37 %; raise the strain limit (now 1 %) "
                                  "or pick layers that match")
    # the other way round: |a_G − a_hBN| / a_hBN = 1.349 %
    h = _hex_layer("hBN")
    first = _choices(h, top={"path": str(_out_file(tmp_path, "graphene"))})[0]
    assert first.label == "21.787°, 28 atoms, strain 1.35 %"


def test_square_lattice_against_the_brute_force():
    s = _square_layer()
    got = _pairs(_choices(s, max_atoms=300))
    assert got == [(round(t, 3), 2 * n) for t, n in _brute("square", 150)]
    assert got[:2] == [(36.870, 10), (53.130, 10)]


def test_refusals_r_moire_1_and_2(tmp_path):
    m = _m()
    g = _hex_layer("graphene")
    assert _grayed(_choices(g, max_atoms=10)) == m.R_MOIRE_1.format(n=10)
    reasons = [r.reason for r in m.check_layers({"moire.max_atoms": 10}, g, None)]
    assert reasons == [m.R_MOIRE_1.format(n=10)] == ["No commensurate angle up to 10 atoms; raise moire.max_atoms"]
    rect = _rect_layer()
    assert _grayed(_choices(rect)) == m.R_MOIRE_2
    assert [r.reason for r in m.check_layers({}, rect, None)] == [m.R_MOIRE_2]
    assert m.R_MOIRE_2 == "The two layers are not both hexagonal or both square; this search covers those lattices"
    # a square top on a hexagonal layer, and a rectangular top layer (files: ASE reads them)
    pytest.importorskip("ase")
    for top in (_square_layer(2.4612), rect):
        path = _extxyz(tmp_path / f"top{len(top.numbers)}.extxyz", top)
        refusals = m.check_layers({"moire.top": {"path": str(path)}}, g, None)
        assert [(r.reason, r.axis) for r in refusals] == [(m.R_MOIRE_2, "moire.top")]
    # a top file that is not 2D
    bulk = tmp_path / "bulk.extxyz"
    bulk.write_text('1\nLattice="3.0 0.0 0.0 0.0 3.0 0.0 0.0 0.0 3.0" Properties=species:S:1:pos:R:3 pbc="T T T"\n'
                    "Cu 0 0 0\n")
    refusals = m.check_layers({"moire.top": {"path": str(bulk)}}, g, None)
    assert [r.reason for r in refusals] == [m.R_MOIRE_TOP.format(name="bulk.extxyz", dim="3D")]


def test_angle_values_are_unique():
    m = _m()
    for kind in (m.HEXAGONAL, m.SQUARE):
        values = [m._angle_value(t) for t, _, _ in m.commensurate(kind, m.MAX_CELLS)]
        assert len(values) == len(set(values)) > 1000


# --- (6)-(8): the build, replay, the estimate -------------------------------------------------------------------

def _build(source, **values):
    m = _m()
    return m.moire(source, {f"moire.{k}": v for k, v in values.items()})


def _nearest(positions, lattice, index):
    """Distances from atom ``index`` to every other atom of ``positions`` and their in-plane images."""
    import numpy as np
    p = np.asarray(positions, float)
    a, b = np.asarray(lattice[0]), np.asarray(lattice[1])
    shifts = [i * a + j * b for i in (-1, 0, 1) for j in (-1, 0, 1)]
    d = np.concatenate([np.linalg.norm(p + s - p[index], axis=1) for s in shifts])
    return np.sort(d[d > 1e-9])


@pytest.mark.parametrize("angle,n", [("21.787", 28), ("13.174", 76), ("46.826", 76), ("9.430", 148)])
def test_build_geometry(angle, n):
    import numpy as np
    g = _hex_layer("graphene")
    s = _build(g, angle=angle).structure
    a = _deck_a("graphene")
    assert len(s.numbers) == n and s.pbc == (True, True, False) and s.lattice[2] is None
    assert abs(s.lattice[0][1]) < 1e-12 and s.lattice[0][2] == 0.0 and s.lattice[1][2] == 0.0      # +z normal
    # the moiré cell: hexagonal, a √(N/4), the area of N/4 primitive cells
    la, lb = np.linalg.norm(s.lattice[0]), np.linalg.norm(s.lattice[1])
    assert la == pytest.approx(a * math.sqrt(n / 4), abs=1e-9) and lb == pytest.approx(la, abs=1e-9)
    z = np.array([p[2] for p in s.positions])
    bottom, top = np.arange(n // 2), np.arange(n // 2, n)
    assert np.all(z[bottom] == 0.0) and np.allclose(z[top], 3.35, atol=1e-12)          # moire.interlayer ± 1e-6
    assert min(z[top]) - max(z[bottom]) == pytest.approx(3.35, abs=1e-6)
    # each layer is a whole graphene sheet in the cell: every atom has 3 neighbors at a/√3, 6 at a, in its own layer
    for layer in (bottom, top):
        pos = [s.positions[i] for i in layer]
        for i in range(len(pos)):
            d = _nearest(pos, s.lattice, i)
            assert np.allclose(d[:3], a / math.sqrt(3), atol=1e-9) and d[3] > a / math.sqrt(3) + 0.1
            assert np.allclose(d[3:9], a, atol=1e-9)
    # the twist: the bonds of the two layers differ by the angle (mod 60°)
    def bond_angle(layer):
        p = np.array([s.positions[i] for i in layer])
        best = None
        for j in range(1, len(p)):
            for shift in (np.zeros(3), *[i * np.array(s.lattice[0]) + k * np.array(s.lattice[1])
                                         for i in (-1, 0, 1) for k in (-1, 0, 1)]):
                v = p[j] + shift - p[0]
                if abs(np.linalg.norm(v) - a / math.sqrt(3)) < 1e-6:
                    best = math.degrees(math.atan2(v[1], v[0])) % 60.0
                    return best
        return best
    twist = (bond_angle(top) - bond_angle(bottom)) % 60.0
    assert min(abs(twist - float(angle)), 60 - abs(twist - float(angle))) < 5e-4      # the value has 3 decimals
    # no vacuum recorded, the frame rotation recorded (the cell's first vector made +x, CORE I2)
    keys = [k for k, _ in s.provenance]
    assert "detection_vacuum_A" not in keys and keys == ["frame_rotation"]


def test_build_two_layers_and_square():
    import numpy as np
    g, h = _hex_layer("graphene"), _hex_layer("hBN")
    m = _m()
    plan = m._plan(g, {"moire.angle": "21.787"})
    # a direct call with a top Structure is what a file read gives: the plan's own reader is tested in (3)
    top = m._layer(h, "hBN")
    plan = plan._replace(top=top, strain=abs(top.lattice.a - plan.bottom.lattice.a) / plan.bottom.lattice.a)
    pick = m._pick(plan, "21.787")
    mb, mt = m.cell_matrices(plan.kind, pick.n_cells, pick.angle)
    assert round(np.linalg.det(mb)) == round(np.linalg.det(mt)) == 7
    assert len(m.translations(mb)) == len(m.translations(mt)) == 7
    s = _build(_square_layer(), angle="36.870", interlayer=2.5).structure
    assert len(s.numbers) == 10 and np.linalg.norm(s.lattice[0]) == pytest.approx(3.0 * math.sqrt(5), abs=1e-9)
    assert np.dot(s.lattice[0], s.lattice[1]) == pytest.approx(0.0, abs=1e-9)
    z = sorted(p[2] for p in s.positions)
    assert z[:5] == [0.0] * 5 and z[5:] == pytest.approx([2.5] * 5, abs=1e-12)


def test_build_through_the_registry_counts_and_records(tmp_path):
    pytest.importorskip("ase")
    from mace import builder as b
    g = _hex_layer("graphene")
    top = {"path": str(_out_file(tmp_path, "hBN"))}
    built = b.run(b.get(KIND), source=g, values={"moire.angle": "38.213", "moire.top": top})
    s = built.structure
    assert len(s.numbers) == 28 and sorted(set(s.numbers)) == [5, 6, 7]
    assert [s.numbers.count(z) for z in (5, 6, 7)] == [7, 14, 7]
    assert "strain 1.37 %" in built.summary and built.summary.startswith("38.213° twisted bilayer, ")
    rec = s.origin
    assert rec.recipe_dict()["params"]["moire.angle"] == "38.213"
    assert any("strain 1.37 %" in x for x in rec.modifications)
    with pytest.raises(RefusedError) as exc:
        b.run(b.get(KIND), source=g, values={"moire.angle": "38.213", "moire.top": top, "moire.max_strain": 0.01})
    assert _m().R_MOIRE_STRAIN.format(s="1.37", max="1") in [r.reason for r in exc.value.refusals]


def test_exact_replay_two_builds_byte_equal():
    from mace.core.identity import canonical_json
    g = _hex_layer("graphene")
    one = _build(g, angle="13.174").structure
    two = _build(g, angle="13.174").structure
    assert canonical_json([list(p) for p in one.positions]) == canonical_json([list(p) for p in two.positions])
    assert one.lattice == two.lattice and one.numbers == two.numbers


def test_exact_replay_through_rebuild(tmp_path):
    pytest.importorskip("ase")
    from mace import builder as b
    from mace.builder import record
    g = _hex_layer("graphene")
    built = b.run(b.get(KIND), source=g, values={"moire.angle": "27.796", "moire.max_atoms": 100})
    report = record.rebuild(built.structure.origin, source=g)
    assert report.verdict == "same", report


def test_estimate_equals_the_build_without_ase(tmp_path):
    """(8): in a fresh interpreter, the estimate and the direct build of graphene at 13.174° agree (count and cell)
    and ASE is never imported."""
    code = f"""
import json, math, sys
sys.path.insert(0, {str(REPO)!r})
from mace.core.structure import Structure
import mace.builder.moire as m
from mace.builder.base import GUI_BOX_VACUUM_A
a = {_deck_a("graphene")!r}
cell = [[a, 0.0, 0.0], [-a / 2.0, a * math.sqrt(3.0) / 2.0, 0.0], None]
fr = [(1/3, -1/3), (-1/3, 1/3)]
pos = [[x * cell[0][0] + y * cell[1][0], x * cell[0][1] + y * cell[1][1], 0.0] for x, y in fr]
g = Structure.from_cell([6, 6], pos, cell, pbc=(True, True, False))
values = {{"moire.angle": "13.174"}}
est = m.estimate(g, values)
s = m.moire(g, values).structure
z = [p[2] for p in s.positions]
print(json.dumps({{"est_n": est.n_atoms, "n": len(s.numbers), "est_cell": est.cell,
                  "cell": [s.lattice[0], s.lattice[1], [0.0, 0.0, max(z) - min(z) + GUI_BOX_VACUUM_A]],
                  "summary": est.summary, "ase": "ase" in sys.modules}}))
"""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["MACE_SITE_CONFIG"] = str(tmp_path / "site.toml")
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, env=env,
                          cwd=str(REPO))
    assert proc.returncode == 0, proc.stderr[-2000:]
    out = json.loads(proc.stdout)
    assert out["ase"] is False
    assert out["est_n"] == out["n"] == 76 and out["summary"] == "13.174°, 76 atoms"
    for got, want in zip(out["est_cell"], out["cell"]):
        assert got == pytest.approx(want, abs=1e-9)
    assert _m().estimate(_hex_layer("graphene"), {}).n_atoms is None


# --- (9)-(10): the registry and its routes -----------------------------------------------------------------------

def test_registry_declaration_and_wrong_inputs():
    from mace import builder as b
    from mace.builder import deps
    from mace.core.structure import Structure
    k = b.get(KIND)
    assert (k.title, k.group, k.accepts, k.produces, k.components, k.pool, k.seeded, k.replay) == (
        "Twisted bilayer (moiré)", "surfaces", (2,), (2,), ("ase",), False, False, "exact")
    assert (k.fn, k.estimate) == ("mace.builder.moire:moire", "mace.builder.moire:estimate")
    p = k.placement
    assert (p.category, p.order, p.when, p.menu_title) == ("Build: Surfaces", 30, "structure",
                                                           "Twisted Bilayer (Moiré)…")
    entry = next(e for e in b.manifest()["kinds"] if e["id"] == KIND)
    assert entry["placement"]["category"] == "Build: Surfaces" and entry["form"]["fields"]
    assert [s.key for s in k.params] == ["moire.top", "moire.interlayer", "moire.max_atoms", "moire.max_strain",
                                         "moire.angle"]
    spec = {s.key: s for s in k.params}
    assert (spec["moire.max_atoms"].default, spec["moire.max_atoms"].constraints.min,
            spec["moire.max_atoms"].constraints.max) == (2000, 2, 20000)
    assert (spec["moire.interlayer"].default, spec["moire.interlayer"].units) == (3.35, "Å")
    assert (spec["moire.max_strain"].default, spec["moire.max_strain"].constraints.max) == (0.02, 0.05)
    assert spec["moire.angle"].units == "°" and spec["moire.angle"].required
    sources = {3: Structure.from_cell([6], [[0.0, 0.0, 0.0]], [[3.0, 0, 0], [0, 3.0, 0], [0, 0, 3.0]],
                                      pbc=(True, True, True)),
               1: Structure.from_cell([6], [[0.0, 0.0, 0.0]], [[3.0, 0, 0], None, None], pbc=(True, False, False)),
               0: Structure.from_cell([6], [[0.0, 0.0, 0.0]], None, pbc=(False, False, False))}
    for dim, s in sources.items():
        refs = b.availability(k, _offer(s))
        want = deps.WRONG_INPUT.format(kind=k.title, accepted="2D", actual=f"{dim}D")
        assert want in [r.reason for r in refs], (dim, refs)
    assert not [r for r in b.availability(k, _offer(_hex_layer("graphene"))) if r.axis == "source"]


def test_angle_choices_through_the_form_validation_and_prompts():
    """The routes the GUI form, the CLI/MCP validation and the TUI prompts take: the same choices for the same
    moire.max_atoms, and a value outside them refused."""
    from mace import builder as b
    from mace.codes import schema
    from mace.core.selection import PartialSelection
    k = b.get(KIND)
    g = _hex_layer("graphene")
    specs = b.specs(k)
    sel = PartialSelection(extra={"kind": KIND})
    direct = [(c.value, c.label) for c in _choices(g, max_atoms=100)]
    form = schema.to_form_json(specs, sel, host="builder", values={"moire.max_atoms": 100}, ctx=_offer(g))
    field = next(f for f in form["fields"] if f["key"] == "moire.angle")
    assert [(c["value"], c["label"]) for c in field["choices"]] == direct
    assert field["dynamic"] and set(field["refresh_on"]) == {"moire.top", "moire.max_strain", "moire.max_atoms"}
    assert field["units"] == "°"
    resolved, refusals = schema.validate_with_origins(specs, {"moire.max_atoms": 100, "moire.angle": "38.213"}, sel,
                                                      ctx=_offer(g), source="cli")
    assert not refusals and resolved["moire.angle"].value == "38.213"
    _, refusals = schema.validate_with_origins(specs, {"moire.max_atoms": 100, "moire.angle": "1.050"}, sel,
                                               ctx=_offer(g), source="cli")
    reasons = [r.reason for r in refusals]
    assert any(r.startswith("'moire.angle' must be one of 21.787, 38.213, 27.796") for r in reasons), reasons
    _, refusals = schema.validate_with_origins(specs, {"moire.max_atoms": 10}, sel, ctx=_offer(g), source="cli")
    assert _m().R_MOIRE_1.format(n=10) in [r.reason for r in refusals]
    # the TUI's numbered list (mace build run --interactive): the angle question lists the same labels
    shown = []
    answers = iter(["", "", "100", "", "2", ""])
    got = schema.ask(specs, sel, label="Builder", ctx=_offer(g), read=lambda p: shown.append(p) or next(answers),
                     write=shown.append)
    text = "\n".join(str(x) for x in shown)
    assert all(label in text for _, label in direct[:4]), text
    assert got.get("moire.angle") == "38.213", got


def test_no_ase_at_module_level(tmp_path):
    code = ("import sys; import mace.builder.moire, mace.builder.kinds.moire; "
            "from mace import builder; builder.get('surface.moire'); print('ase' in sys.modules)")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = str(REPO)
    env["MACE_SITE_CONFIG"] = str(tmp_path / "site.toml")
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, env=env,
                          cwd=str(REPO))
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert proc.stdout.strip() == "False"


def test_cli_run_on_the_graphene_output(tmp_path):
    """The real invocation path: ``mace_cli build run surface.moire`` on the suite's graphene output."""
    pytest.importorskip("ase")
    src = _out_file(tmp_path, "graphene")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["MACE_SITE_CONFIG"] = str(tmp_path / "site.toml")
    proc = subprocess.run([sys.executable, str(REPO / "mace_cli"), "--no-banner", "build", "run", KIND, "--input",
                           str(src), "--moire-angle", "21.787", "--no-input", "--out", str(tmp_path / "tbg.extxyz")],
                          capture_output=True, text=True, timeout=300, env=env, cwd=str(tmp_path))
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    assert "21.787° twisted bilayer, C28, 28 atoms" in proc.stdout and "(28 atoms, 2D)" in proc.stdout
    assert (tmp_path / "tbg.extxyz").is_file() and (tmp_path / "tbg.build.json").is_file()


# --- (11)-(13): REVIEW-P2-A minors 17 and 18, nit 29 ---------------------------------------------------------------

def _hbn_rect():
    """h-BN in the orthohexagonal cell PB-N3's flow makes (cell.supercell [[3, 0, 0], [3, 6, 0], [0, 0, 1]] of the
    suite layer): 36 atoms in a 3a × 3√3a rectangle."""
    pytest.importorskip("ase")
    from mace import builder as b
    return b.run(b.get("cell.supercell"), source=_hex_layer("hBN"),
                 values={"supercell.matrix": [[3, 0, 0], [3, 6, 0], [0, 0, 1]]}).structure


def test_a_layer_in_an_orthohexagonal_cell_is_reduced_to_its_primitive_cell(monkeypatch):
    """REVIEW-P2-A minor 17: a layer given in a rectangular (non-primitive) cell lists and builds the angles of its
    primitive cell (spglib); without spglib the refusal says the cell is not primitive, never a silent pass."""
    import numpy as np
    pytest.importorskip("spglib")
    m = _m()
    rect = _hbn_rect()
    a = _deck_a("hBN")
    assert len(rect.numbers) == 36 and abs(float(np.dot(rect.lattice[0], rect.lattice[1]))) < 1e-9
    h = _hex_layer("hBN")
    assert _pairs(_choices(rect)) == _pairs(_choices(h)) and _pairs(_choices(h))[:6] == GRAPHENE_FIRST_SIX
    assert _pairs(_choices(rect, max_atoms=200)) == _pairs(_choices(h, max_atoms=200))
    s = _build(rect, angle="21.787").structure
    assert len(s.numbers) == 28 and sorted(s.numbers) == [5] * 14 + [7] * 14
    assert np.linalg.norm(s.lattice[0]) == pytest.approx(a * math.sqrt(7), abs=1e-9)
    for layer in (range(14), range(14, 28)):                       # B and N alternate at a/√3, as in h-BN
        pos = [s.positions[i] for i in layer]
        for i in range(len(pos)):
            d = _nearest(pos, s.lattice, i)
            assert np.allclose(d[:3], a / math.sqrt(3), atol=1e-6) and np.allclose(d[3:9], a, atol=1e-6)
    monkeypatch.setitem(sys.modules, "spglib", None)              # spglib missing: import spglib fails
    want = "The source is not given in a primitive hexagonal or square cell; install spglib to reduce it"
    assert m.R_MOIRE_PRIMITIVE.format(layer="The source") == want
    assert _grayed(_choices(rect)) == want
    assert [r.reason for r in m.check_layers({}, rect, None)] == [want]
    assert _pairs(_choices(h))[:6] == GRAPHENE_FIRST_SIX              # a primitive cell needs no spglib


def test_a_nearly_hexagonal_cell_is_made_exact_without_a_seam():
    """REVIEW-P2-A minor 18: a bottom cell within LATTICE_TOL (1e-3) but not exactly hexagonal (b longer by 5e-4) is
    made exact before the cut: every atom of each layer has its 3 nearest neighbors at one distance and the next 6 at
    √3 times it within 1e-6 Å, across the cell's edges (the seam put the top layer off by about 5e-4 × 15 Å), and the
    summary gives the largest move. An exact cell builds as before, with no note."""
    import re
    import numpy as np
    from mace.core.structure import Structure
    g = _hex_layer("graphene")
    a, b = np.asarray(g.lattice[0], float), np.asarray(g.lattice[1], float)
    b2 = b * (1 + 5e-4)
    frac = [(x, y) for _, x, y in _out_atoms("graphene")]
    pos = [(x * a + y * b2).tolist() for x, y in frac]
    perturbed = Structure.from_cell(list(g.numbers), pos, [a.tolist(), b2.tolist(), None], pbc=(True, True, False))
    built = _build(perturbed, angle="9.430")
    s = built.structure
    assert len(s.numbers) == 148
    for layer in (range(74), range(74, 148)):
        p = [s.positions[i] for i in layer]
        for i in range(len(p)):
            d = _nearest(p, s.lattice, i)
            assert np.ptp(d[:3]) < 1e-6 and np.allclose(d[3:9], d[0] * math.sqrt(3), atol=1e-6), (i, d[:9])
    note = re.search(r"the source's cell made exactly hexagonal \(atoms moved by up to ([0-9.e-]+) Å\)",
                     built.summary)
    assert note, built.summary
    assert "the top layer's cell" not in built.summary          # a homobilayer's one cell is noted once
    # each basis row moves by at most about 5e-4 × |b| (2.46 Å), and a fractional coordinate is below 1
    assert 0 < float(note.group(1)) <= 2 * 5e-4 * np.linalg.norm(b)
    exact = _build(g, angle="9.430")
    assert "made exactly" not in exact.summary


def test_strain_limit_field_says_fraction():
    """REVIEW-P2-A nit 29: the strain limit field reads as a fraction (its value 0.02 is 2 %)."""
    from mace import builder as b
    spec = {s.key: s for s in b.get(KIND).params}["moire.max_strain"]
    assert spec.label == "Strain limit (fraction)" and spec.default == 0.02
    assert "as a fraction (0.02 = 2 %)" in spec.help
