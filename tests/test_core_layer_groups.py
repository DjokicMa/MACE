"""Layer-group numbers in CRYSTAL's numbering (mace.core.layer_groups; REV-W15 finding 2).

The database key layer_group_number and core.kmesh.scf_density's layer sets use the number CRYSTAL prints
(manual Appendix A.2 = Crystal_d12/d12_constants.LAYER_GROUP_ROWS; CRYSTAL23 names group 16 "C 2/M 1 1"
and 18 "P 21/B 1 1", measured on HPCC, d12_constants:3323-3327). spglib numbers layer groups in the
International Tables order. For every one of the 80 rows, a structure is built in the CRYSTAL group's own
setting (the operations of the isomorphic space group's Hall setting whose Hermann-Mauguin symbol is the
row's, column 4 of the row) and read back with spglib: crystal_number of spglib's symbol must give the row's
number, and so must the QE reader's layer_group_number (qe/read.py _spglib_groups)."""
import math

import pytest

from mace.core import layer_groups as LG
from mace.codes.crystal.d12.d12_constants import LAYER_GROUP_ROWS

#: generic seeds (fractional x, y; z in units of the 20 Å c) with three species, so no orbit adds symmetry
SEEDS = (((0.123, 0.271, 0.04), 6), ((0.377, 0.089, -0.06), 7), ((0.61, 0.83, 0.1), 8))
LABEL = {6: "C", 7: "N", 8: "O"}


def _norm(s):
    return s.replace(" ", "").replace("_", "").upper()


def _wanted(n, symbol):
    """The row's symbol; row 18 prints P2/b11 like row 17, but CRYSTAL's output names it "P 21/B 1 1"
    (d12_constants:3323-3327); International Tables writes the e glide of 36 and 48 (C2mb, Cmma) as e."""
    out = {_norm(symbol)}
    if n == 18:
        out.add(_norm("P2_1/b11"))
    if symbol.startswith("C"):
        out |= {_norm(symbol[:-1] + "e")}
    return out


def _lattice(n):
    a, b, g = (3.1, 3.7, 75.0) if n <= 7 else (3.1, 4.3, 90.0) if n <= 48 else (3.4, 3.4, 90.0) if n <= 64 \
        else (3.4, 3.4, 120.0)
    gr = math.radians(g)
    return [[a, 0.0, 0.0], [b * math.cos(gr), b * math.sin(gr), 0.0], [0.0, 0.0, 20.0]]


def _structure(n, symbol, sg):
    """(cell, fractional positions, numbers) with exactly CRYSTAL layer group ``n``'s operations."""
    spglib = pytest.importorskip("spglib")
    import numpy as np
    sgn = int(sg.strip("()"))
    want = _wanted(n, symbol)
    for hall in range(1, 531):
        t = spglib.get_spacegroup_type(hall)
        if t.number != sgn or not ({_norm(t.international_full), _norm(t.international_short)} & want):
            continue
        ops = spglib.get_symmetry_from_database(hall)
        rot, tra = ops["rotations"], ops["translations"]
        # a layer group: z maps to +-z alone and no operation translates along z
        if any(r[2][0] or r[2][1] or r[0][2] or r[1][2] for r in rot) or \
                any(abs(((t3[2] + 0.5) % 1) - 0.5) > 1e-9 for t3 in tra):
            continue
        pos, num = [], []
        for p, z in SEEDS:
            orbit = []
            for r, t3 in zip(rot, tra):
                q = r @ np.array(p) + t3
                q[:2] %= 1.0
                if not any(np.allclose(q, o, atol=1e-6) for o in orbit):
                    orbit.append(q)
            pos += [list(map(float, q)) for q in orbit]
            num += [z] * len(orbit)
        return _lattice(n), pos, num, hall
    raise AssertionError(f"no Hall setting of space group {sgn} is CRYSTAL's {symbol}")


def _layer_fn():
    spglib = pytest.importorskip("spglib")
    fn = getattr(spglib, "get_symmetry_layerdataset", None) or getattr(spglib, "get_layergroup", None)
    if fn is None:
        pytest.skip("this spglib has no layer groups")
    return fn


def test_the_table_is_a_permutation_that_keeps_crystals_sets():
    assert len(LG.ITE_SYMBOLS) == 80 and len(set(LG.ITE_SYMBOLS)) == 80
    assert sorted(LG.ITE_TO_CRYSTAL.values()) == list(range(1, 81))
    # oblique, square and hexagonal numbers are the same in both orders
    assert all(LG.ITE_TO_CRYSTAL[n] == n for n in list(range(1, 8)) + list(range(49, 81)))
    # CRYSTAL's centered-rectangular rows (its "C" symbols) are the International Tables "c" groups
    centered = {LG.ITE_TO_CRYSTAL[i + 1] for i, s in enumerate(LG.ITE_SYMBOLS) if s.startswith("c")}
    assert centered == {r[0] for r in LAYER_GROUP_ROWS if r[1].startswith("C")}
    from mace.core import kmesh
    assert centered == set(kmesh._CENTERED_RECTANGULAR_LAYER_GROUPS)
    # d12_constants:3323-3327: CRYSTAL's 16 is c2/m11, International Tables 18
    assert LG.crystal_number("c2/m11") == 16 and LG.CRYSTAL_TO_ITE[16] == 18


def test_symbol_and_number_rules():
    assert LG.crystal_number("p 2_1/b 1 1") == 18 and LG.crystal_number("P2_1/B11") == 18
    assert LG.crystal_number(None, 18) == 16                 # no symbol: by the International Tables number
    assert LG.crystal_number("cmma") == 48 and LG.crystal_number("cm2a") == 36      # the old e-glide names
    assert LG.crystal_number("c2/m11", 16) is None           # symbol and number disagree: nothing stored
    assert LG.crystal_number("p6/mmm", 80) == 80
    assert LG.crystal_number("x9", None) is None and LG.crystal_number(None, 81) is None
    assert LG.crystal_number(None, None) is None and LG.crystal_number(None, True) is None


@pytest.mark.parametrize("row", LAYER_GROUP_ROWS, ids=lambda r: f"{r[0]}-{r[1]}")
def test_every_crystal_layer_group_read_back_by_spglib(row):
    fn = _layer_fn()
    n, symbol, _schoenflies, sg = row
    cell, frac, numbers, _hall = _structure(n, symbol, sg)
    ds = fn((cell, frac, numbers), aperiodic_dir=2, symprec=1e-3)
    assert LG.crystal_number(ds.international, ds.number) == n, (ds.number, ds.international)
    # the QE reader stores the same number (Cartesian positions, element labels)
    from mace.codes.qe import read
    cart = [[sum(f[k] * cell[k][j] for k in range(3)) for j in range(3)] for f in frac]
    assert read._spglib_groups([LABEL[z] for z in numbers], cart, cell, (True, True, False)) == (None, n)


# ---- CRYSTAL's own axes for every layer group (recorded TESTGEOM runs) ----------------------------------------
RECORDED = __import__("pathlib").Path(__file__).parent / "data" / "sym_settings" / "crystal_layer"


def _recorded(n):
    """(seeds, atoms) of run re3_<n>: the deck's three records and every atom CRYSTAL built from them, as
    (Z, x, y, height in Angstrom); a centered group's table holds the primitive cell, so its copies are added."""
    import re
    deck = (RECORDED / f"re3_{n:02d}.deck").read_text().splitlines()
    seeds = [(int(w[0]), float(w[1]), float(w[2]), float(w[3])) for w in (line.split() for line in deck[5:8])]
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
    return seeds, atoms


def _same_slab(a, b, tol=1e-4):
    left = list(b)
    for z, x, y, h in a:
        hit = [i for i, (z2, x2, y2, h2) in enumerate(left) if z == z2 and abs((x - x2 + .5) % 1 - .5) < tol
               and abs((y - y2 + .5) % 1 - .5) < tol and abs(h - h2) < tol]
        if not hit:
            return False
        left.pop(hit[0])
    return not left


def _run_lattice(n):
    a, b, g = (3.0, 4.0, 80.0) if n <= 7 else (3.0, 4.0, 90.0) if n <= 48 else (3.0, 3.0, 90.0) if n <= 64 \
        else (3.0, 3.0, 120.0)
    gr = math.radians(g)
    return [[a, 0.0, 0.0], [b * math.cos(gr), b * math.sin(gr), 0.0], [0.0, 0.0, 20.0]]


@pytest.mark.parametrize("n", range(1, 81))
def test_crystal_built_the_orbit_of_the_proved_hall_entry(n):
    """The source is CRYSTAL's printed atoms (run re3_<n>, three species on general positions): they are the
    orbit of the deck's records under the operators of the Hall entry LAYER_SETTING_PROVED names, and of no
    other setting's; ``layer_setting_of`` says so for CRYSTAL's atoms and not for the same slab turned by a
    quarter about z, where that changes the group's operators."""
    pytest.importorskip("spglib")
    import numpy as np
    from mace.utils import setting
    seeds, built = _recorded(n)
    ops = setting.operators(setting.LAYER_SETTING_PROVED[n])
    orbit = []
    for z, x, y, h in seeds:
        for r, t in ops:
            q = np.array(r) @ np.array([x, y, h / 20.0]) + np.array(t)
            atom = (z, q[0] % 1, q[1] % 1, q[2] * 20.0)
            if not any(_same_slab([atom], [o]) for o in orbit):
                orbit.append(atom)
    assert _same_slab(built, orbit) and len(built) == len(orbit)
    _layer_fn()
    lattice = _run_lattice(n)
    frac = [(x, y, h / 20.0) for _z, x, y, h in built]
    numbers = [z for z, *_ in built]
    found = setting.layer_setting_of(lattice, frac, numbers, 1e-5, group=n)
    assert (found.number_crystal, found.in_plane_standard, found.z_ok, found.proved) == (n, True, True, True)
    if 8 <= n <= 64:          # rectangular and square cells: a quarter turn keeps the lattice class
        turn = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
        key = lambda r, t: (tuple(np.rint(r).astype(int).ravel()), tuple(np.round(np.mod(np.round(t[:2], 6), 1.0), 4) % 1.0))  # noqa: E731
        own = {key(np.array(r), np.array(t, dtype=float)) for r, t in ops}
        turned = {key(turn @ np.array(r) @ turn.T, turn @ np.array(t, dtype=float)) for r, t in ops}
        lat2, frac2 = setting.carry(np.array(lattice), np.array(frac), turn, np.zeros(3))
        again = setting.layer_setting_of(lat2, frac2, numbers, 1e-5, group=n)
        assert again.number_crystal == n
        assert again.in_plane_standard == (own == turned)
