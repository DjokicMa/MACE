"""Build Crystal, the special positions and Reduce Symmetry (``crystal.build``, ``crystal.positions``,
``crystal.reduce``; ``mace/builder/crystal.py``).

Expected values cite their source beside them: a hand calculation from a group's operations, written out in the
comment, or a count made by this file's own loops (which apply each operation to the structure and look for its image,
independent of the engine). The special positions of ten groups are compared with ``ITA_ROWS``: International Tables
A's rows (multiplicity, Wyckoff letter, first coordinate triplet) as PyXtal 1.1.5 tabulates them, copied as literals
from its data file ``pyxtal/database/wyckoff_list.csv`` (sha256
``ca56602252b7896121253c910739ef2fccf0ba947f2940358feb941f30c5e13d``; in the wheel ``pyxtal-1.1.5-py3-none-any.whl``,
sha256 ``da846e8708659b1744c4140569ef76538113cda37d9415a1f211e7df8d1294cb``; MIT license, copyright 2018 Scott
Fredericks and Qiang Zhu). PyXtal is not imported: the rows are written out below. That file lists each group's
positions from the general position to ``a`` with every point of each orbit; the letter is a row's place in that list
and the multiplicity its number of points. It has one origin per group (Fd-3m in origin choice 2); Fd-3m's origin
choice 1 rows are its origin-2 rows moved by the shift PyXtal's ``pyxtal/database/HM_Full.csv`` gives for Hall setting
525, "227:1" (P⁻¹ "a+1/8,b+1/8,c+1/8"; sha256 ``b0941f26d6f44150498fffe8188f540913e8a47de11036b0fe48071f62b5cc19``),
that is x + 1/8 for every constant term. The file has no site-symmetry symbols, so the rows carry none; the symbols
are checked by hand for P-1 and Fm-3m below.
"""
import json
import subprocess
import sys
from fractions import Fraction

import numpy as np
import pytest

from helpers import MACE_CLI, REPO_ROOT, mace_env

pytest.importorskip("ase")
pytest.importorskip("spglib")

from mace import builder  # noqa: E402
from mace.builder import crystal as C  # noqa: E402
from mace.core.refusal import RefusedError  # noqa: E402

DIAMOND = REPO_ROOT / "examples" / "gui" / "structures" / "diamond.cif"
ROCK_SALT = {"crystal.group": 225, "crystal.a": 5.64, "crystal.sites": "Na 0 0 0\nCl 0.5 0.5 0.5"}


@pytest.fixture(scope="module")
def reg():
    return builder.default_registry()


def run(reg, kind_id, values, source=None):
    return reg.run(reg.get(kind_id), source=source, values=values)


def refusals(reg, kind_id, values, source=None):
    with pytest.raises(RefusedError) as exc:
        run(reg, kind_id, values, source)
    return [(r.reason, r.axis) for r in exc.value.refusals]


def frac_of(structure):
    lat = np.array(structure.lattice, float)
    return np.array(structure.positions, float) @ np.linalg.inv(lat)


def group_of(structure, symprec=1e-3):
    """The space group read back through MACE's one symmetry helper (the Inspector's)."""
    from mace.gui import structures
    lat = np.array(structure.lattice, float)
    sym = structures.symmetry(lat, frac_of(structure), list(structure.numbers), symprec=symprec)
    return sym["number"]


def images_found(frac, numbers, rotations, translations, tol=1e-4):
    """This file's own loop: every operation takes every atom onto an atom of its element."""
    frac = np.asarray(frac, float) % 1.0
    for r, t in zip(rotations, translations):
        for i, p in enumerate(frac):
            q = (np.asarray(r) @ p + np.asarray(t)) % 1.0
            d = (frac - q + 0.5) % 1.0 - 0.5
            if not any(np.all(np.abs(d[j]) < tol) and numbers[j] == numbers[i] for j in range(len(frac))):
                return False
    return True


def orbit_count(frac, numbers, rotations, translations, tol=1e-4):
    """This file's own loop: the number of orbits of the atoms under the operations."""
    frac = np.asarray(frac, float) % 1.0
    left = set(range(len(frac)))
    n = 0
    while left:
        i = min(left)
        n += 1
        for r, t in zip(rotations, translations):
            q = (np.asarray(r) @ frac[i] + np.asarray(t)) % 1.0
            for j in list(left):
                d = (frac[j] - q + 0.5) % 1.0 - 0.5
                if np.all(np.abs(d) < tol) and numbers[j] == numbers[i]:
                    left.discard(j)
    return n


# --- (1) the special positions ---------------------------------------------------------------------------------------

#: International Tables A's rows of P1 (1), P-1 (2), P2₁/c (14, unique axis b, cell choice 1), Pnma (62), P4/mmm (123),
#: R-3m (166, hexagonal axes), P6₃/mmc (194), Fm-3m (225), Fd-3m (227, both origin choices) and Ia-3d (230), as
#: (multiplicity, letter, first coordinate triplet), copied from PyXtal 1.1.5's ``wyckoff_list.csv`` (the module
#: docstring has the file, its sha256 and Fd-3m's origin-1 shift). The engine leaves a letter out where spglib's check
#: fails (six letters of the monoclinic groups 12, 14 and 15 in ASE's setting 2, none of them here): a letter is
#: compared where the engine gives one, and here every one is given
ITA_ROWS = {
    (1, 1): ((1, "a", "x, y, z"),),
    (2, 1): ((1, "a", "0, 0, 0"), (1, "b", "0, 0, 1/2"), (1, "c", "0, 1/2, 0"), (1, "d", "1/2, 0, 0"),
             (1, "e", "1/2, 1/2, 0"), (1, "f", "1/2, 0, 1/2"), (1, "g", "0, 1/2, 1/2"), (1, "h", "1/2, 1/2, 1/2"),
             (2, "i", "x, y, z"),),
    (14, 1): ((2, "a", "0, 0, 0"), (2, "b", "1/2, 0, 0"), (2, "c", "0, 0, 1/2"), (2, "d", "1/2, 0, 1/2"),
             (4, "e", "x, y, z"),),
    (62, 1): ((4, "a", "0, 0, 0"), (4, "b", "0, 0, 1/2"), (4, "c", "x, 1/4, z"), (8, "d", "x, y, z"),),
    (123, 1): ((1, "a", "0, 0, 0"), (1, "b", "0, 0, 1/2"), (1, "c", "1/2, 1/2, 0"), (1, "d", "1/2, 1/2, 1/2"),
             (2, "e", "0, 1/2, 1/2"), (2, "f", "0, 1/2, 0"), (2, "g", "0, 0, z"), (2, "h", "1/2, 1/2, z"),
             (4, "i", "0, 1/2, z"), (4, "j", "x, x, 0"), (4, "k", "x, x, 1/2"), (4, "l", "x, 0, 0"),
             (4, "m", "x, 0, 1/2"), (4, "n", "x, 1/2, 0"), (4, "o", "x, 1/2, 1/2"), (8, "p", "x, y, 0"),
             (8, "q", "x, y, 1/2"), (8, "r", "x, x, z"), (8, "s", "x, 0, z"), (8, "t", "x, 1/2, z"),
             (16, "u", "x, y, z"),),
    (166, 1): ((3, "a", "0, 0, 0"), (3, "b", "0, 0, 1/2"), (6, "c", "0, 0, z"), (9, "d", "1/2, 0, 1/2"),
             (9, "e", "1/2, 0, 0"), (18, "f", "x, 0, 0"), (18, "g", "x, 0, 1/2"), (18, "h", "x, -x, z"),
             (36, "i", "x, y, z"),),
    (194, 1): ((2, "a", "0, 0, 0"), (2, "b", "0, 0, 1/4"), (2, "c", "1/3, 2/3, 1/4"), (2, "d", "1/3, 2/3, 3/4"),
             (4, "e", "0, 0, z"), (4, "f", "1/3, 2/3, z"), (6, "g", "1/2, 0, 0"), (6, "h", "x, 2x, 1/4"),
             (12, "i", "x, 0, 0"), (12, "j", "x, y, 1/4"), (12, "k", "x, 2x, z"), (24, "l", "x, y, z"),),
    (225, 1): ((4, "a", "0, 0, 0"), (4, "b", "1/2, 1/2, 1/2"), (8, "c", "1/4, 1/4, 1/4"), (24, "d", "0, 1/4, 1/4"),
             (24, "e", "x, 0, 0"), (32, "f", "x, x, x"), (48, "g", "x, 1/4, 1/4"), (48, "h", "0, y, y"),
             (48, "i", "1/2, y, y"), (96, "j", "0, y, z"), (96, "k", "x, x, z"), (192, "l", "x, y, z"),),
    (227, 1): ((8, "a", "1/4, 1/4, 1/4"), (8, "b", "1/2, 1/2, 1/2"), (16, "c", "1/8, 1/8, 1/8"),
             (16, "d", "5/8, 5/8, 5/8"), (32, "e", "x, x, x"), (48, "f", "x, 1/4, 1/4"), (96, "g", "x, x, z"),
             (96, "h", "1/8, y, -y+1/4"), (192, "i", "x, y, z"),),
    (227, 2): ((8, "a", "1/8, 1/8, 1/8"), (8, "b", "3/8, 3/8, 3/8"), (16, "c", "0, 0, 0"),
             (16, "d", "1/2, 1/2, 1/2"), (32, "e", "x, x, x"), (48, "f", "x, 1/8, 1/8"), (96, "g", "x, x, z"),
             (96, "h", "0, y, -y"), (192, "i", "x, y, z"),),
    (230, 1): ((16, "a", "0, 0, 0"), (16, "b", "1/8, 1/8, 1/8"), (24, "c", "1/8, 0, 1/4"), (24, "d", "3/8, 0, 1/4"),
             (32, "e", "x, x, x"), (48, "f", "x, 0, 1/4"), (48, "g", "1/8, y, -y+1/4"), (96, "h", "x, y, z"),),
}
ITA_GROUPS = tuple(ITA_ROWS)


def _coordinate(text, values=(0.1371, 0.2653, 0.3917)):
    """One coordinate of a triplet ("2x", "-y+1/4", "1/2") at the given x, y, z."""
    import re
    expr = re.sub(r"(\d)([xyz])", r"\1*\2", text.strip())
    return float(eval(expr, {}, dict(zip("xyz", values))))


@pytest.mark.parametrize("number,setting", ITA_GROUPS)
def test_positions_equal_international_tables(number, setting):
    rows = ITA_ROWS[(number, setting)]
    pos = C.special_positions(number, setting)
    assert len(pos) == len(rows)
    seen = set()
    for mult, letter, triplet in rows:
        point = [_coordinate(c) for c in triplet.split(",")]
        i = C.position_of(number, setting, point, tol=1e-6)        # orbits compared, not strings
        assert i is not None and i not in seen, (mult, letter, triplet)
        seen.add(i)
        assert pos[i].multiplicity == mult, (triplet, pos[i])
        assert pos[i].letter == letter, (triplet, pos[i])


def test_p1_and_p_1_by_hand():
    # P1: one operation, so every point is the general position, multiplicity 1 (hand calculation)
    assert [(p.multiplicity, p.dimension) for p in C.special_positions(1)] == [(1, 3)]
    # P-1: x ↦ -x fixes x when 2x is a lattice vector: the 8 points with coordinates 0 or 1/2, each its own orbit
    # (multiplicity 2/2 = 1, site symmetry -1); every other point is the general position of multiplicity 2
    pos = C.special_positions(2)
    points = [p for p in pos if p.dimension == 0]
    assert len(points) == 8 and all(p.multiplicity == 1 and p.site_symmetry == "-1" for p in points)
    assert {tuple(p.representative) for p in points} == {(a, b, c) for a in (0, .5) for b in (0, .5) for c in (0, .5)}
    assert [(p.multiplicity, p.dimension, p.coordinates) for p in pos if p.dimension == 3] == [(2, 3, "x, y, z")]


def test_fm_3m_points_by_hand():
    # Fm-3m: 4 lattice points per conventional cell (0, ½, ½ and its permutations), so a point fixed by all 48
    # rotations (0, 0, 0 and ½, ½, ½: -x ≡ x for both) has 4 images; ¼, ¼, ¼ is fixed by the 24 operations of -43m
    # (192 / 24 = 8). The two m-3m points are two positions: no operation takes 0, 0, 0 to ½, ½, ½
    pos = C.special_positions(225)
    pts = {(p.multiplicity, p.site_symmetry) for p in pos if p.dimension == 0}
    assert {(4, "m-3m"), (8, "-43m")} <= pts
    origin = C.position_of(225, 1, (0, 0, 0))
    half = C.position_of(225, 1, (0.5, 0.5, 0.5))
    assert origin != half and pos[origin].multiplicity == pos[half].multiplicity == 4
    assert pos[C.position_of(225, 1, (0.25, 0.25, 0.25))].multiplicity == 8
    assert pos[-1].multiplicity == 192 and pos[-1].dimension == 3


def test_every_group_has_a_consistent_table():
    """All 230 groups in setting 1 on the 24³ grid: the general position last with the group's order, every position's
    orbit holds its multiplicity in points (this file's count of distinct images), the letters given are distinct."""
    import time
    t0 = time.time()
    for n in range(1, 231):
        g = C.group(n, 1)
        pos = C.special_positions(n, 1)
        assert pos[-1].dimension == 3 and pos[-1].multiplicity == len(g.rotations), n
        for p in pos:
            imgs = (np.einsum("kij,j->ki", g.rotations, p.representative) + g.translations) % 1.0
            distinct = {tuple(np.round(x % 1.0, 6) % 1.0) for x in imgs}
            assert len(distinct) == p.multiplicity, (n, p.coordinates)
        letters = [p.letter for p in pos if p.letter]
        assert len(letters) == len(set(letters)), n
    assert time.time() - t0 < 300                         # the sweep's bound on a dev node (measured at step 0)


def test_a_group_of_225_is_fast_and_cached():
    import time
    C._positions.cache_clear()
    t0 = time.time()
    C.special_positions(225)
    first = time.time() - t0
    t0 = time.time()
    C.special_positions(225)
    assert time.time() - t0 < 0.01 and first < 10


def test_the_positions_report(reg):
    b = run(reg, "crystal.positions", {"crystal.group": 225})
    rep = b.report
    assert (rep["group"], rep["symbol"], rep["operations"]) == (225, "Fm-3m", 192)
    first = rep["positions"][0]
    assert first["dimension"] == 0 and len(first["orbit"]) == first["multiplicity"]
    assert rep["positions"][-1]["coordinates"] == "x, y, z" and "subgroups" not in rep
    dims = [p["dimension"] for p in rep["positions"]]
    assert dims == sorted(dims)


# --- (2) builds ------------------------------------------------------------------------------------------------------

def test_rock_salt(reg):
    b = run(reg, "crystal.build", ROCK_SALT)
    s = b.structure
    # hand calculation: Na at 0, 0, 0 and Cl at ½, ½, ½, each on 4 lattice points of the F cell: 8 atoms
    assert len(s.numbers) == 8 and sorted(s.numbers).count(11) == 4
    assert group_of(s) == 225 and s.symmetry.space_group == 225 and s.symmetry.source == "crystal.build"
    assert np.allclose(np.linalg.norm(np.array(s.lattice), axis=1), 5.64)
    assert b.summary == "ClNa, 8 atoms, Fm-3m (No. 225)" or b.summary.endswith("8 atoms, Fm-3m (No. 225)")
    assert [x["multiplicity"] for x in b.info["sites"]] == [4, 4]


def test_diamond_in_both_origin_choices(reg):
    # hand calculation: Fd-3m puts C on 8 points (4 lattice points × the pair 0, 0, 0 and ¼, ¼, ¼)
    one = run(reg, "crystal.build", {"crystal.group": 227, "crystal.a": 3.567, "crystal.sites": "C 0 0 0"}).structure
    # origin choice 2: the same orbit, the position spglib letters a in that setting
    a2 = next(p for p in C.special_positions(227, 2) if p.letter == "a")
    sites = "C " + " ".join(C.coordinate_text(x) for x in a2.representative)
    two = run(reg, "crystal.build", {"crystal.group": 227, "crystal.setting": 2, "crystal.a": 3.567,
                                     "crystal.sites": sites}).structure
    assert len(one.numbers) == len(two.numbers) == 8
    assert group_of(one) == group_of(two) == 227
    # the same crystal: one translation takes every atom of one onto an atom of the other (this file's loop)
    f1, f2 = frac_of(one) % 1.0, frac_of(two) % 1.0
    def onto(shift):
        d = (f2[None, :, :] - (f1 + shift)[:, None, :] + 0.5) % 1.0 - 0.5
        return np.all(np.any(np.all(np.abs(d) < 1e-6, axis=2), axis=1))
    assert any(onto(q - f1[0]) for q in f2)


@pytest.mark.parametrize("values,count,number", [
    # rutile, P4₂/mnm: Ti at 0, 0, 0 and ½, ½, ½ (the 4₂ screw with the n glide); O at x, x, 0 has the images
    # x, x, 0; -x, -x, 0; ½+x, ½-x, ½; ½-x, ½+x, ½ (4): 6 atoms. x = 0.3 is this test's parameter, any 0 < x < ½ works
    ({"crystal.group": 136, "crystal.a": 4.59, "crystal.c": 2.96, "crystal.sites": "Ti 0 0 0; O 0.3 0.3 0"}, 6, 136),
    # wurtzite, P6₃mc: 1/3, 2/3, z and 2/3, 1/3, z+½ (the 6₃ screw) for each element: 4 atoms (u = 0.38 a parameter)
    ({"crystal.group": 186, "crystal.a": 3.25, "crystal.c": 5.21, "crystal.sites": "Zn 1/3 2/3 0; O 1/3 2/3 0.38"},
     4, 186),
    # monoclinic P2₁/c: four operations, one atom on the general position: 4 atoms
    ({"crystal.group": 14, "crystal.a": 5.0, "crystal.b": 6.0, "crystal.c": 7.0, "crystal.beta": 100.0,
      "crystal.sites": "Si 0.11 0.23 0.37"}, 4, 14),
    # triclinic P-1: x and -x: 2 atoms
    ({"crystal.group": 2, "crystal.a": 5.0, "crystal.b": 6.0, "crystal.c": 7.0, "crystal.alpha": 80.0,
      "crystal.beta": 85.0, "crystal.gamma": 95.0, "crystal.sites": "Si 0.11 0.23 0.37"}, 2, 2),
])
def test_builds_count_and_group(reg, values, count, number):
    s = run(reg, "crystal.build", values).structure
    assert len(s.numbers) == count and group_of(s) == number


def test_the_build_is_new_structures_cell(reg):
    """One code path: the same atoms as File › New Structure…'s function for the same input."""
    from mace.gui import editor
    s = run(reg, "crystal.build", ROCK_SALT).structure
    atoms = editor.new_cell((5.64, 5.64, 5.64, 90, 90, 90),
                            [{"element": "Na", "frac": [0, 0, 0]}, {"element": "Cl", "frac": [.5, .5, .5]}],
                            spacegroup=225, setting=1, symprec=0.001 / 5.64)
    assert list(s.numbers) == list(atoms.numbers)
    assert np.allclose(frac_of(s), atoms.get_scaled_positions())


# --- (3) the lattice -------------------------------------------------------------------------------------------------

def test_lattice_checks(reg):
    sites = {"crystal.sites": "Na 0 0 0"}
    assert refusals(reg, "crystal.build", {"crystal.group": 225, "crystal.a": 5.0, "crystal.b": 4.0, **sites}) == [
        ("Cubic cells fix b = a; leave it empty", "crystal.b")]
    run(reg, "crystal.build", {"crystal.group": 225, "crystal.a": 5.0, "crystal.b": 5.0, **sites})   # equal: taken
    assert refusals(reg, "crystal.build", {"crystal.group": 194, "crystal.a": 3.0, **sites}) == [
        ("Hexagonal cells need a and c", "crystal.c")]
    assert refusals(reg, "crystal.build", {"crystal.group": 2, "crystal.a": 3.0, **sites})[0][0] == \
        "Triclinic cells need a, b, c, α, β and γ"
    assert refusals(reg, "crystal.build", {"crystal.group": 166, "crystal.setting": 2, "crystal.a": 3.0, **sites}) \
        == [("Rhombohedral cells need a and α", "crystal.alpha")]
    box = run(reg, "crystal.build", {"crystal.group": 1, "crystal.a": 4.0, "crystal.b": 4.0, "crystal.c": 4.0,
                                     "crystal.alpha": 90, "crystal.beta": 90, "crystal.gamma": 90, **sites})
    assert len(box.structure.numbers) == 1 and box.structure.symmetry.space_group == 1
    bad = refusals(reg, "crystal.build", {"crystal.group": 1, "crystal.a": 4.0, "crystal.b": 4.0, "crystal.c": 4.0,
                                          "crystal.alpha": 30, "crystal.beta": 30, "crystal.gamma": 120, **sites})
    assert bad == [(C.R_CRY_ANGLES, "crystal.alpha")]


def test_the_monoclinic_free_angle_follows_the_unique_axis():
    # P2 setting 1: the two-fold along b, so β is free; setting 2: along c, so γ is free (ASE's two settings)
    assert C.lattice_rules(3, 1)[1]["crystal.beta"][0] == "free"
    assert C.lattice_rules(3, 2)[1]["crystal.gamma"][0] == "free"
    assert C.lattice_rules(3, 2)[1]["crystal.beta"] == ("value", 90, "90° (monoclinic)")


def test_settings(reg):
    assert refusals(reg, "crystal.build", {**ROCK_SALT, "crystal.setting": 2}) == [
        ("Space group 225 has one setting", "crystal.setting")]
    assert C.settings_of(227) == (1, 2) and C.settings_of(225) == (1,)


# --- (4) sites -------------------------------------------------------------------------------------------------------

def test_site_refusals(reg):
    v = {"crystal.group": 225, "crystal.a": 5.64}
    assert refusals(reg, "crystal.build", {**v, "crystal.sites": "Na 0 0 0\nCl 0.5 0.5"}) == [
        ("Site line 2: write an element and three fractional coordinates, El x y z", "crystal.sites")]
    assert refusals(reg, "crystal.build", {**v, "crystal.sites": "Na 0 0 0; Qq 0 0 0.5"}) == [
        ("Qq is not an element (site line 2)", "crystal.sites")]
    # 0, ½, ½ is a lattice translation of the F cell, so it generates the origin's position again
    assert refusals(reg, "crystal.build", {**v, "crystal.sites": "Na 0 0 0; Cl 0 0.5 0.5"}) == [
        ("Sites 1 and 2 generate the same position; remove one of them or move it", "crystal.sites")]


def test_fractions_and_comments_read():
    sites = C.parse_sites("# zinc blende\nZn 0 0 0\nS 1/4 1/4 1/4  # the other one")
    assert [(s.line, s.element, s.frac) for s in sites] == [(1, "Zn", (0.0, 0.0, 0.0)), (2, "S", (0.25, 0.25, 0.25))]


def test_the_size_refusal(reg):
    # 1,310 sites on Fm-3m's general position make 251,520 atoms (192 images each, the group's order), above the
    # limit: 0.101 <= x < y <= 0.249, neither 0.2, and z = 0.7, so no two coordinates are equal or related by a half
    # or a sign (y = z - 1/2 = 0.2 is a mirror plane of the F cell)
    pairs = [(a, b) for a in range(101, 250) for b in range(a + 1, 250) if 200 not in (a, b)][:1310]
    lines = ";".join(f"C .{a} .{b} .7" for a, b in pairs)
    reasons = refusals(reg, "crystal.build", {"crystal.group": 225, "crystal.a": 900.0 / 2, "crystal.sites": lines})
    from mace.builder.nano import SIZE_TEXT
    assert reasons == [(SIZE_TEXT.format(n=1310 * 192, max=250000), "")]


# --- (6) subgroups ---------------------------------------------------------------------------------------------------

def test_fm_3m_subgroups_in_its_cell(reg):
    rep = run(reg, "crystal.positions", {"crystal.group": 225, "crystal.subgroups": True}).report
    rows = {(r["group"], r["index"]) for r in rep["subgroups"]}
    # hand calculation: Pm-3m keeps the 48 operations with no centering translation, 192 / 48 = 4; P4/mmm keeps the
    # 16 of 4/mmm, 192 / 16 = 12. I4/mmm needs the translation ½, ½, ½, which the F cell does not have
    assert (221, 4) in rows and (123, 12) in rows and (225, 1) in rows and (1, 192) in rows
    # the rows in this cell (``cell`` "same") have no I4/mmm; the report now also lists it, as a row that names
    # the change of cell that reaches it (the twin of the line above)
    same = [r for r in rep["subgroups"] if r["cell"] == "same"]
    assert not any(r["group"] == 139 for r in same)
    assert [r["cell"]["kind"] for r in rep["subgroups"] if r["group"] == 139] == ["cell"]
    assert rep["subgroups"][0]["group"] == 225 and rep["subgroups"][-1]["group"] == 1
    assert rep["subgroup_note"] == C.SUBGROUP_NOTE_BUILD
    salt = run(reg, "crystal.build", ROCK_SALT).structure
    for r in same:
        g = C.group(r["group"], r["setting"])
        assert images_found(frac_of(salt), list(salt.numbers), g.rotations, g.translations), r


def test_build_in_a_subgroup(reg):
    b = run(reg, "crystal.build", {**ROCK_SALT, "crystal.as_group": 123})
    s = b.structure
    g = C.group(123)
    assert len(s.numbers) == 8 and s.symmetry.space_group == 123
    # the sites under P4/mmm, counted by this file's loop
    assert len(b.info["sites_as"]) == orbit_count(frac_of(s), list(s.numbers), g.rotations, g.translations) == 6
    again = run(reg, "crystal.build", {"crystal.group": 123, "crystal.a": 5.64, "crystal.c": 5.64,
                                       "crystal.sites": "\n".join(b.info["sites_as"])}).structure
    assert sorted(map(tuple, np.round(frac_of(again) % 1, 6))) == sorted(map(tuple, np.round(frac_of(s) % 1, 6)))
    # a group that is no subgroup of Fm-3m is refused (hexagonal P6₃/mmc: its sixfold axis is no cubic operation)
    assert refusals(reg, "crystal.build", {**ROCK_SALT, "crystal.as_group": 194}) == [
        ("P6₃/mmc (No. 194, setting 1) is not a subgroup here in this cell; choose one from the list",
         "crystal.as_group")]
    # I4/mmm, a subgroup that needs another cell, is taken: half the cell, 8 / 2 = 4 atoms
    sub = run(reg, "crystal.build", {**ROCK_SALT, "crystal.as_group": 139})
    assert len(sub.structure.numbers) == 4 and sub.structure.symmetry.space_group == 139
    p1 = run(reg, "crystal.build", {**ROCK_SALT, "crystal.as_group": 1})
    assert len(p1.info["sites_as"]) == 8 and p1.structure.symmetry.space_group == 1


# --- (7) Reduce Symmetry ---------------------------------------------------------------------------------------------

def read(path):
    from mace.builder.cli import read_structure
    return read_structure(path)


def test_reduce_to_p1_and_a_subgroup(reg):
    salt = run(reg, "crystal.build", ROCK_SALT).structure
    b = run(reg, "crystal.reduce", {}, source=salt)
    assert b.structure.symmetry.space_group == 1 and len(b.structure.numbers) == 8
    assert b.modifications == ("symmetry reduced to P1 (No. 1) from Fm-3m (No. 225), at 0.001 Å",)
    assert np.allclose(b.structure.positions, salt.positions)
    sub = run(reg, "crystal.reduce", {"reduce.group": "123"}, source=salt)
    assert sub.structure.symmetry.space_group == 123 and len(sub.info["sites"]) == 6
    assert sub.summary == "8 atoms, P4/mmm (No. 123), 6 sites (was Fm-3m, 2 sites)"


def test_reduce_in_the_primitive_cell(reg):
    salt = run(reg, "crystal.build", ROCK_SALT).structure
    b = run(reg, "crystal.reduce", {"reduce.cell": "primitive"}, source=salt)
    assert len(b.structure.numbers) == 2                       # one Na and one Cl per lattice point
    from mace.core.selection import OfferContext
    cell = {"reduce.cell": "primitive", "reduce.subgroups": "cell"}
    labels = [c.label for c in C.reduce_choices(cell, OfferContext(structure=salt))]
    numbers = [int(x.split(" ")[0]) for x in labels]
    assert set(numbers) == {1, 2, 146, 148, 155, 160, 166}
    assert all("(setting 2)" in x for x in labels if int(x.split(" ")[0]) > 2)
    # the twin under the default list: the same rows, and more, each of those marked as changing the cell
    every = [c.label for c in C.reduce_choices({"reduce.cell": "primitive"}, OfferContext(structure=salt))]
    assert [x for x in every if ", new " not in x] == labels and len(every) > len(labels)
    assert "225 · Fm-3m (index 1), new cell, 8 atoms" in every
    assert refusals(reg, "crystal.reduce", {"reduce.cell": "primitive", "reduce.group": "166"}, source=salt) == [
        ("R-3m (No. 166, setting 1) is not a subgroup here in this cell; choose one from the list", "reduce.group")]
    r = run(reg, "crystal.reduce", {"reduce.cell": "primitive", "reduce.group": "166", "reduce.setting": 2},
            source=salt)
    assert r.structure.symmetry.space_group == 166


def test_a_supercell_lists_more_groups(reg):
    from mace.core.selection import OfferContext
    salt = run(reg, "crystal.build", ROCK_SALT).structure
    big = run(reg, "cell.supercell", {"supercell.matrix": ((2, 0, 0), (0, 2, 0), (0, 0, 2))}, source=salt).structure
    cell = {"reduce.subgroups": "cell"}
    one = C.reduce_choices(cell, OfferContext(structure=salt))
    two = C.reduce_choices(cell, OfferContext(structure=big))
    assert len(two) > len(one)
    # the twin under the default list: the supercell has more operations than the list of all subgroups takes
    # (tests/test_bld_crystal_subgroups.py::test_the_limit_on_operations), so its list is the one in its cell
    assert [c.value for c in C.reduce_choices({}, OfferContext(structure=big))] == [c.value for c in two]
    for ch in two[:40]:
        g = C.group(int(ch.value), 2 if "(setting 2)" in ch.label else 1)
        assert images_found(frac_of(big), list(big.numbers), g.rotations, g.translations), ch.label


def test_reduce_refusals(reg):
    salt = run(reg, "crystal.build", ROCK_SALT).structure
    reasons = refusals(reg, "crystal.reduce", {"reduce.group": "139", "reduce.subgroups": "cell"}, source=salt)
    assert reasons[0][1] == "reduce.group" and "139" not in reasons[0][0].split("must be one of")[-1].split(", ")
    # the twin under the default list: I4/mmm is a row there, reached by a change of cell
    assert run(reg, "crystal.reduce", {"reduce.group": "139"}, source=salt).structure.symmetry.space_group == 139
    from mace.builder import deps
    slab = run(reg, "cell.slab", {"slab.hkl": (0, 0, 1), "slab.layers": 2}, source=salt).structure
    reasons = refusals(reg, "crystal.reduce", {}, source=slab)
    assert reasons[0][0] == deps.WRONG_INPUT.format(kind="Reduce symmetry", accepted="3D", actual="2D")


def test_reduce_the_suites_diamond(reg):
    d = read(DIAMOND)
    b = run(reg, "crystal.reduce", {}, source=d)
    assert b.structure.symmetry.space_group == 1 and len(b.structure.numbers) == len(d.numbers)
    assert "from Fd-3m (No. 227)" in b.modifications[0]


def test_a_p1_structure_is_accepted_and_says_so(reg):
    s = run(reg, "crystal.build", {"crystal.group": 1, "crystal.a": 4.0, "crystal.b": 4.3, "crystal.c": 4.7,
                                   "crystal.alpha": 81, "crystal.beta": 87, "crystal.gamma": 93,
                                   "crystal.sites": "Si 0.1 0.2 0.3; O 0.31 0.12 0.77"}).structure
    b = run(reg, "crystal.reduce", {}, source=s)
    assert b.summary.endswith("; spglib finds P1 already")


# --- (8) the CLI (the real invocation path) --------------------------------------------------------------------------

def cli(tmp_path, *args, ok=True):
    r = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *map(str, args)], cwd=str(tmp_path),
                       env=mace_env(tmp_path), capture_output=True, text=True, timeout=600, stdin=subprocess.DEVNULL)
    if ok:
        assert r.returncode == 0, (r.stdout[-2000:], r.stderr[-2000:])
    return r


def cif_group(path):
    for line in path.read_text().splitlines():
        if line.startswith(("_symmetry_Int_Tables_number", "_space_group_IT_number")):
            return int(line.split()[-1])
    return None


def test_cli_build_positions_reduce(tmp_path):
    r = cli(tmp_path, "build", "run", "crystal.build", "--crystal-group", 225, "--crystal-a", 5.64,
            "--crystal-sites", "Na 0 0 0; Cl 0.5 0.5 0.5", "--out", "nacl.cif")
    assert "Cl4Na4, 8 atoms, Fm-3m (No. 225)" in r.stdout and (tmp_path / "nacl.build.json").exists()
    r = cli(tmp_path, "build", "run", "crystal.positions", "--crystal-group", 225)
    rep = json.loads(r.stdout[r.stdout.index("{"):])["report"]
    assert rep["group"] == 225 and rep["positions"][-1]["multiplicity"] == 192
    cli(tmp_path, "build", "run", "crystal.reduce", "--input", "nacl.cif", "--out", "p1.cif")
    assert len(read(tmp_path / "p1.cif").numbers) == 8
    r = cli(tmp_path, "build", "run", "crystal.reduce", "--input", "nacl.cif", "--reduce-group", 123,
            "--out", "sub.cif")
    assert "P4/mmm (No. 123), 6 sites" in r.stdout
    (tmp_path / "sites.txt").write_text("C 0 0 0\n")
    cli(tmp_path, "build", "run", "crystal.build", "--crystal-group", 227, "--crystal-a", 3.567,
        "--crystal-sites-file", "sites.txt", "--out", "c.cif")
    assert len(read(tmp_path / "c.cif").numbers) == 8
    r = cli(tmp_path, "build", "rebuild", "nacl.cif")
    assert r.returncode == 0


def atom_rows(path):
    """The rows of a CIF's atom loop (cifout writes one per site, ending in the occupancy 1.0)."""
    text = path.read_text()
    return [ln for ln in text[text.index("_atom_site_occupancy"):].splitlines()[1:] if ln.strip()]


def test_cli_files_carry_the_group(tmp_path):
    """Decision 6: the file of a built or reduced crystal is in its space group (the asymmetric unit, cifout's
    read-back), so cif2d12 makes a deck in that group; P1 with the reason when the atoms have the group only at a
    looser tolerance."""
    cli(tmp_path, "build", "run", "crystal.build", "--crystal-group", 225, "--crystal-a", 5.64,
        "--crystal-sites", "Na 0 0 0; Cl 0.5 0.5 0.5", "--out", "nacl.cif")
    cli(tmp_path, "build", "run", "crystal.reduce", "--input", "nacl.cif", "--reduce-group", 123, "--out", "sub.cif")
    assert cif_group(tmp_path / "nacl.cif") == 225 and cif_group(tmp_path / "sub.cif") == 123
    assert len(atom_rows(tmp_path / "nacl.cif")) == 2 and len(atom_rows(tmp_path / "sub.cif")) == 6
    assert len(read(tmp_path / "nacl.cif").numbers) == len(read(tmp_path / "sub.cif").numbers) == 8
    # diamond in origin choice 2 (C on 8a at 1/8, 1/8, 1/8): written in Fd-3m, not P1
    cli(tmp_path, "build", "run", "crystal.build", "--crystal-group", 227, "--crystal-setting", 2, "--crystal-a",
        3.567, "--crystal-sites", "C 0.125 0.125 0.125", "--out", "c2.cif")
    assert cif_group(tmp_path / "c2.cif") == 227 and len(atom_rows(tmp_path / "c2.cif")) == 1
    assert len(read(tmp_path / "c2.cif").numbers) == 8
    # one atom moved by 0.01 Å: P4/mmm at 0.05 Å, not at the file's 1e-4 Å, so the file is P1 and the CLI says why
    import ase.io
    moved = ase.io.read(str(tmp_path / "nacl.cif"))
    moved.positions[0] += (0.01, 0.0, 0.0)
    ase.io.write(str(tmp_path / "moved.cif"), moved, format="cif")
    r = cli(tmp_path, "build", "run", "crystal.reduce", "--input", "moved.cif", "--reduce-symprec", 0.05,
            "--reduce-group", 123, "--out", "moved_sub.cif")
    assert ("P4/mmm (No. 123), 6 sites (was Fm-3m, 2 sites); written in P1: its atoms have P4/mmm (No. 123) only "
            "at a looser tolerance than 0.0001 Å; symmetrize the structure first") in r.stdout
    assert cif_group(tmp_path / "moved_sub.cif") == 1 and len(atom_rows(tmp_path / "moved_sub.cif")) == 8


def test_mcp_tools(tmp_path):
    from mace.builder import mcp
    from mace.mcp_server.context import ServerConfig
    from mace.mcp_server.registry import Registry, load_plugins
    from mace.mcp_server.server import Dispatcher
    names = {"builder_describe", "builder_run", "builder_report"}
    specs = [s for s in mcp.plugin_specs() if s.name in names]
    assert {s.name for s in specs} == names
    assert [mcp.builder_describe(k)["run_with"] for k in ("crystal.build", "crystal.positions", "crystal.reduce")] == [
        "builder_run", "builder_report", "builder_run"]
    d = Dispatcher(ServerConfig(root=tmp_path))
    d.registry = Registry()
    load_plugins(d.registry, specs)
    out = d.call_tool("builder_run", {"kind": "crystal.build", "output": "nacl.cif", "settings": {
        "crystal_group": 225, "crystal_a": 5.64, "crystal_sites": "Na 0 0 0\nCl 0.5 0.5 0.5"}})
    assert not out["isError"], out
    out = d.call_tool("builder_run", {"kind": "crystal.reduce", "path": "nacl.cif", "settings": {"reduce_group": "123"},
                                      "output": "sub.cif"})
    assert not out["isError"] and "6 sites" in out["structuredContent"]["summary"], out
    out = d.call_tool("builder_report", {"kind": "crystal.positions", "settings": {"crystal_group": 194}})
    assert not out["isError"] and out["structuredContent"]["report"]["symbol"] == "P6₃/mmc"


# --- (9) the registry ------------------------------------------------------------------------------------------------

def test_the_three_kinds(reg):
    kinds = {k.id: k for k in reg.kinds() if k.id.startswith("crystal.")}
    assert set(kinds) == {"crystal.build", "crystal.positions", "crystal.reduce"}
    for k in kinds.values():
        assert not k.pool and set(k.components) <= {"ase", "spglib"}
    assert [kinds[i].placement.order for i in ("crystal.build", "crystal.positions", "crystal.reduce")] == [10, 20, 30]
    assert kinds["crystal.build"].panel == "builder_crystal" and kinds["crystal.reduce"].panel == "builder_reduce"


def test_the_group_labels_are_ases_symbols():
    from mace.builder.kinds.crystal import GROUP_LABELS, SYSTEMS
    assert GROUP_LABELS[224] == "225 · Fm-3m" and len(GROUP_LABELS) == 230
    assert [C.group_label(n) for n in range(1, 231)] == list(GROUP_LABELS)
    assert SYSTEMS == C.SYSTEMS


def test_no_module_level_ase_or_spglib():
    code = ("import sys, mace.builder.crystal, mace.builder.kinds.crystal; "
            "print([m for m in ('ase', 'spglib') if m in sys.modules])")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120,
                       env={**mace_env(REPO_ROOT), "PYTHONPATH": str(REPO_ROOT)}, cwd=str(REPO_ROOT))
    assert r.returncode == 0 and r.stdout.strip() == "[]", (r.stdout, r.stderr[-1500:])


def test_coordinates_round_trip():
    for x in (0, 0.5, 1 / 3, 2 / 3, 0.25, 0.125, 0.3048):
        assert abs(float(Fraction(C.coordinate_text(x))) - x) < 1e-9 if "/" in C.coordinate_text(x) else \
            abs(float(C.coordinate_text(x)) - x) < 1e-9
