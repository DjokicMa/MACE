"""Subgroups that need another cell, origin or axes (``mace/builder/crystal.py``: the enumeration, the classes of
conjugates, the change of cell; ``crystal.reduce`` and the report of ``crystal.positions``).

Sources of the expected values (none of them is MACE, spglib or ASE):

**S1, PyXtal 1.1.5** (MIT license, copyright 2018 Scott Fredericks and Qiang Zhu; the wheel
``pyxtal-1.1.5-py3-none-any.whl``, sha256 ``da846e8708659b1744c4140569ef76538113cda37d9415a1f211e7df8d1294cb``; never
imported, never shipped): ``pyxtal/database/t_subgroup.json`` (sha256
``63009c9e6adc1b450f8aa8e24d64ba62d61aefbb6793ab9e65a2d342a0c83d15``), per group the maximal translationengleiche
subgroups as the lists ``subgroup``, ``index`` and a 3 × 4 ``transformation`` per entry. ``S1_T`` copies, per group,
how often each (subgroup, index) occurs; ``S1_MATRIX`` copies the first entry's transformation of the pairs the tests
use. ``pyxtal/database/k_subgroup.json`` of the same wheel (sha256
``366be7f3e246c0fffb5200f762834ccd7d984ff313cb531b1396feba8cfa7b1a``) lists the maximal klassengleiche subgroups the
same way (``S1_K``: under 221 every entry has the doubled cell 2a, 2b, 2c; under 123 the entries of index 2 have the
cells a, b, 2c; a − b, a + b, c; and a − b, a + b, 2c; under 2 the entries of index 2 are two per sublattice of index
2, with the origins 0 and ½ along the doubled vector: 14 entries = 7 sublattices × 2, of which the two with the
matrix diag(2, 1, 1) are copied). The matrix's first three columns are the subgroup's cell vectors in the group's (a′, b′, c′ = (a, b, c)·M), the
fourth the origin shift: read from 225 → 166, whose columns (-½, ½, 0), (0, -½, ½), (1, 1, 1) are a hexagonal cell
(two vectors of length a/√2, one of a√3), while its rows are not; so the subgroup's cell holds |det M| times the
atoms. A repeated entry is one conjugate each for 139 × 3 under 225, and two separate classes for 14 × 2 under 62:
the tests compare sums of class sizes, never the number of classes. S1's row of group 97 (I422) lacks F222 (22, index
2), which S2 has, so 97 is not in ``S1_T`` and is tested against S2. The wheel's sources and metadata do not say
where these tables were taken from.

**S2, pymatgen** (MIT license; ``pymatgen/symmetry/symm_data.json``, sha256
``553289523088aede923ddeab252a7bb4d89d20347e244b05e8577a11def27f5b``, read from the 2026.10.24 wheel; the file of
2025.4.24 has the same sha256; never imported): the key ``maximal_subgroups``, the type numbers of a group's maximal
subgroups without index (``S2_MAX``).

**S3, not used.** The table of tilt systems of C. J. Howard and H. T. Stokes, Acta Cryst. B54 (1998) 782-789, could
not be read (the journal's page answers automated requests with a challenge, which is not bypassed), so the repeat
√2 × √2 × 2 of a cubic perovskite's cell is checked against S1 instead: its translations make the cell of 123's rows
above, and I4/mcm (140) is among them.

**S4, this file's own loops and arithmetic**: closure under multiplication, the cell's translations contained,
maximality by set inclusion, atom counts from S1's determinant, cell edges from S1's columns, the inverse map of a
round trip.

Labeled otherwise where they occur: a *regression pin* is a value copied from the code at the base commit (the
rows "in this cell" as they were before this change); a *consistency check* asks spglib about a result spglib
defined.
"""
import collections
import dataclasses
import json
import re
import subprocess
import sys

import numpy as np
import pytest

from helpers import MACE_CLI, REPO_ROOT, mace_env

pytest.importorskip("ase")
pytest.importorskip("spglib")

from mace import builder  # noqa: E402
from mace.builder import crystal as C  # noqa: E402
from mace.core.refusal import RefusedError  # noqa: E402
from mace.core.selection import OfferContext  # noqa: E402
from mace.core.structure import Structure  # noqa: E402

DIAMOND = REPO_ROOT / "examples" / "gui" / "structures" / "diamond.cif"
MGO = REPO_ROOT / "tests" / "data" / "builder_fetch" / "cod" / "1000053.cif"
ROCK_SALT = {"crystal.group": 225, "crystal.a": 5.64, "crystal.sites": "Na 0 0 0\nCl 0.5 0.5 0.5"}
GENERAL = "Si 0.137 0.291 0.419"          # a general position: the crystal then has exactly its group

#: S1: (subgroup, index) -> how often t_subgroup.json lists it under the group
S1_T = {
    225: {(139, 3): 3, (166, 4): 4, (202, 2): 1, (209, 2): 1, (216, 2): 1},
    227: {(141, 3): 3, (166, 4): 4, (203, 2): 1, (210, 2): 1, (216, 2): 1},
    136: {(58, 2): 1, (65, 2): 1, (84, 2): 1, (94, 2): 1, (102, 2): 1, (113, 2): 1, (118, 2): 1},
    186: {(36, 3): 3, (156, 2): 1, (159, 2): 1, (173, 2): 1},
    62: {(11, 2): 1, (14, 2): 2, (19, 2): 1, (26, 2): 1, (31, 2): 1, (33, 2): 1},
    12: {(2, 2): 1, (5, 2): 1, (8, 2): 1},
    167: {(15, 3): 3, (148, 2): 1, (155, 2): 1, (161, 2): 1},
}
#: S1: t_subgroup.json's row of 123 (P4/mmm), the group a Pm-3m crystal has in a cell a − b, a + b, 2c (S1_T[221]
#: would list 123 three times at index 3: one per cubic axis)
S1_T_123 = {(47, 2): 1, (65, 2): 1, (83, 2): 1, (89, 2): 1, (99, 2): 1, (111, 2): 1, (115, 2): 1}
#: S1: (subgroup, index) -> how often k_subgroup.json lists it under the group (for 123 and 2: the entries of index 2
#: named in the docstring)
S1_K = {
    221: {(225, 2): 2, (226, 2): 2, (229, 4): 8},
    123: {(123, 2): 4, (124, 2): 2, (125, 2): 2, (127, 2): 2, (129, 2): 2, (131, 2): 2, (132, 2): 2, (139, 2): 4,
          (140, 2): 4},
    2: {(2, 2): 2},
}
#: S1: the first transformation t_subgroup.json lists for (group, subgroup), rows of 3 × 4
S1_MATRIX = {
    (225, 139): ((0.5, 0.5, 0.0, 0.0), (-0.5, 0.5, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0)),
    (225, 166): ((-0.5, 0.0, 1.0, 0.0), (0.5, -0.5, 1.0, 0.0), (0.0, 0.5, 1.0, 0.0)),
    (227, 141): ((0.5, 0.5, 0.0, 0.25), (-0.5, 0.5, 0.0, 0.25), (0.0, 0.0, 1.0, 0.0)),
    (186, 36): ((-1.0, 1.0, 0.0, 0.0), (-1.0, -1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0)),
    (136, 65): ((1.0, 1.0, 0.0, 0.0), (-1.0, 1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0)),
    (62, 14): ((0.0, 1.0, 0.0, 0.0), (-1.0, 0.0, 1.0, 0.0), (0.0, 0.0, 1.0, 0.0)),
    (12, 2): ((0.5, 0.5, 0.0, 0.0), (-0.5, 0.5, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0)),
    (167, 15): ((-1 / 3, -1.0, 0.0, 0.0), (1 / 3, -1.0, 0.0, 0.0), (-2 / 3, 0.0, 1.0, 0.0)),
}
#: S2: maximal_subgroups
S2_MAX = {
    225: (139, 166, 202, 209, 216, 221, 224), 227: (141, 166, 203, 210, 216),
    136: (58, 65, 84, 94, 102, 113, 118, 136), 186: (36, 156, 159, 173, 185, 186),
    62: (11, 14, 19, 26, 31, 33, 62), 12: (2, 5, 8, 10, 11, 12, 13, 14, 15),
    167: (15, 148, 155, 161, 165, 167), 97: (22, 23, 79, 89, 90, 93, 94, 97),
}
#: the crystals of the six groups (and of 97 and 167), each with a general position occupied. In 225, 227, 136,
#: 186 and 62 the general position's copies come 0.06-0.55 Å apart in these cells (symmetry fixtures, not
#: chemistry), so they are built with the overlap check off (FIX-P456j, R456-D-4: ``crystal.overlap``)
_NO_CHECK = {"crystal.overlap": 0}
CRYSTALS = {
    225: {"crystal.group": 225, "crystal.a": 7.0, "crystal.sites": GENERAL, **_NO_CHECK},
    227: {"crystal.group": 227, "crystal.a": 7.0, "crystal.sites": GENERAL, **_NO_CHECK},
    136: {"crystal.group": 136, "crystal.a": 4.59, "crystal.c": 2.96, "crystal.sites": "Ti 0 0 0; O 0.3 0.3 0; " + GENERAL,
          **_NO_CHECK},
    186: {"crystal.group": 186, "crystal.a": 3.25, "crystal.c": 5.21,
          "crystal.sites": "Zn 1/3 2/3 0; O 1/3 2/3 0.38; " + GENERAL, **_NO_CHECK},
    62: {"crystal.group": 62, "crystal.a": 5.0, "crystal.b": 6.0, "crystal.c": 7.0, "crystal.sites": GENERAL,
         **_NO_CHECK},
    12: {"crystal.group": 12, "crystal.a": 5.0, "crystal.b": 6.0, "crystal.c": 7.0, "crystal.beta": 100.0,
         "crystal.sites": GENERAL},
    97: {"crystal.group": 97, "crystal.a": 6.0, "crystal.c": 8.0, "crystal.sites": GENERAL},
    167: {"crystal.group": 167, "crystal.a": 5.0, "crystal.c": 13.0, "crystal.sites": "Al 0 0 0.352; " + GENERAL},
    2: {"crystal.group": 2, "crystal.a": 5.0, "crystal.b": 6.0, "crystal.c": 7.0, "crystal.alpha": 80.0,
        "crystal.beta": 85.0, "crystal.gamma": 95.0, "crystal.sites": GENERAL + "; O 0.31 0.12 0.77"},
}

#: regression pins: the rows "in this cell" of three structures as the base commit lists them, as
#: "number:index" or "number:index:settings" where the settings are not (1,), in list order
BASE_ROWS = {
    "rock salt": (
        "225:1 216:2 209:2 202:2 224:4:2 221:4 196:4 69:6 215:8 207:8 205:8 201:8:2 200:8 138:12:2 134:12:2 129:12 "
        "127:12 125:12 123:12 68:12 65:12 64:12 42:12 22:12 198:16 195:16 166:16:2 117:24 115:24 113:24 111:24 100:24 "
        "99:24 90:24 89:24 86:24:2 85:24 83:24 61:24 59:24 56:24 55:24 53:24 50:24 48:24:2 47:24 41:24 38:24 35:24 "
        "21:24 15:24:2 12:24:12 160:32:2 155:32:2 148:32:2 81:48 75:48 32:48 31:48 30:48 25:48 19:48 18:48 16:48 14:48 "
        "13:48:2 10:48:12 9:48:2 8:48:12 5:48:12 146:64:2 7:96:2 6:96:12 3:96:12 2:96 1:192"),
    "diamond": (
        "227:1 216:2 210:2 203:2 196:4 70:6 215:8 212:8 43:12 22:12 198:16 195:16 113:24 111:24 21:24 160:32:2 81:48 "
        "19:48 18:48 16:48 5:48:12 146:64:2 3:96:12 1:192"),
    "rutile": "136:1 102:2 94:2 58:2 34:4 14:4:2 10:4:2 6:8:2 3:8:2 2:8 1:16",
}


@pytest.fixture(scope="module")
def reg():
    return builder.default_registry()


def run(reg, kind_id, values, source=None):
    return reg.run(reg.get(kind_id), source=source, values=values)


def refusals(reg, kind_id, values, source=None):
    with pytest.raises(RefusedError) as exc:
        run(reg, kind_id, values, source)
    return [(r.reason, r.axis) for r in exc.value.refusals]


def read(path):
    from mace.builder.cli import read_structure
    return read_structure(path)


def frac_of(structure):
    lat = np.array(structure.lattice, float)
    return np.array(structure.positions, float) @ np.linalg.inv(lat)


def group_of(lattice, frac, numbers, symprec=1e-3):
    from mace.gui import structures
    return structures.symmetry(np.asarray(lattice, float), np.asarray(frac, float), list(numbers),
                               symprec=symprec)["number"]


def pin_text(rows):
    return " ".join(f"{r.number}:{r.index}" + ("" if r.settings == (1,) else ":" + "".join(map(str, r.settings)))
                    for r in rows)


def edges(lattice):
    return sorted(float(np.linalg.norm(v)) for v in np.asarray(lattice, float))


def s1_cell(lattice, pair):
    """S4: the subgroup's cell vectors (rows) from S1's matrix: the columns of its 3 × 3 part, in the group's cell."""
    m = np.array(S1_MATRIX[pair], float)[:, :3]
    return m.T @ np.asarray(lattice, float)


def s1_atoms(n, pair):
    """S4: the atoms of the subgroup's cell: |det M| times the group's."""
    return int(round(n * abs(np.linalg.det(np.array(S1_MATRIX[pair], float)[:, :3]))))


# --- this file's own loops over operations (S4) ----------------------------------------------------------------------

def op_keys(rot, tr, idx):
    return {(rot[i].tobytes(), tuple(int(x) for x in np.rint((tr[i] % 1.0) * 1e4).astype(int) % 10000)) for i in idx}


def closed(rot, tr, idx):
    """Every product of two of the operations is one of them (translations modulo the cell)."""
    idx = sorted(idx)
    keys = op_keys(rot, tr, idx)
    r, t = rot[idx], tr[idx]
    rr = np.einsum("aij,bjk->abik", r, r)
    tt = (np.einsum("aij,bj->abi", r, t) + t[:, None, :]) % 1.0
    tt = np.rint(tt * 1e4).astype(int) % 10000
    return all((rr[a, b].tobytes(), tuple(int(x) for x in tt[a, b])) in keys
               for a in range(len(idx)) for b in range(len(idx)))


def matched(rot, tr, g):
    """The indices of the cell's operations that are a group's (as ASE writes them), by this file's own search."""
    out = set()
    for r, t in zip(g.rotations, g.translations):
        hit = [i for i in range(len(rot)) if np.array_equal(rot[i], r)
               and np.all(np.abs((tr[i] - t + 0.5) % 1.0 - 0.5) < 1e-4)]
        assert len(hit) == 1, (g.number, g.setting)
        out.add(hit[0])
    return frozenset(out)


class Listing:
    """A structure's subgroup list with, per row, the operation indices of every member of every class the row
    stands for (the engine names the members; the loops that judge them are this file's)."""

    def __init__(self, structure, values=None):
        self.plan = C._reduce_plan(structure, values or {})
        self.rot, self.tr = self.plan.rotations, self.plan.translations
        tol = C.translation_tol(self.plan.symprec, self.plan.cell)
        self.found = C.listed(self.rot, self.tr, tol, self.plan.cell)
        cls = C.classes_of(self.rot, self.tr, tol)
        self.rows = self.plan.rows
        self.classes = {}                                  # row key -> [the members of each class behind the row]
        for r in self.rows:
            key = C._row_key(r)
            if r.change is None:
                firsts = [matched(self.rot, self.tr, C.group(r.number, s)) for s in r.settings]
                ids = sorted({cls.where[m] for m in firsts})
                self.classes[key] = [[frozenset(m) for m in cls.members[c]] for c in ids]
            else:
                self.classes[key] = [[frozenset(m) for m in self.found.members[key]]]
        self.pure = frozenset(i for i in range(len(self.rot)) if np.array_equal(self.rot[i], np.eye(3, dtype=int)))

    def maximal(self, only_t=False):
        """(number, index, class size) of the classes that are maximal among the listed ones: no other listed
        subgroup lies strictly between a member and the whole group. ``only_t``: among the translationengleiche
        ones (those that keep every translation of the cell)."""
        n = len(self.rot)
        every = [(r, members) for r in self.rows for members in self.classes[C._row_key(r)]]
        pool = [m for r, members in every for m in members
                if len(m) < n and (not only_t or self.pure <= m)]
        out = []
        for r, members in every:
            first = members[0]
            if len(first) == n or (only_t and not self.pure <= first):
                continue
            if not any(first < other for other in pool):
                out.append((r.number, n // len(first), len(members)))
        return out


@pytest.fixture(scope="module")
def listings(reg):
    cache = {}

    def get(number):
        if number not in cache:
            cache[number] = Listing(run(reg, "crystal.build", CRYSTALS[number]).structure)
        return cache[number]
    return get


# --- (1) the engine against S1 and S2 --------------------------------------------------------------------------------

@pytest.mark.parametrize("number", [225, 227, 136, 186, 62, 12])
def test_maximal_subgroups_equal_the_tables(listings, number):
    li = listings(number)
    # (i) S1: per (type, index), the class sizes of the maximal translationengleiche classes sum to S1's count
    mine = collections.Counter()
    for n, index, size in li.maximal(only_t=True):
        mine[(n, index)] += size
    assert dict(mine) == S1_T[number]
    # (ii) S2: a class that is maximal among those containing the cell's translations is a maximal subgroup
    assert {n for n, _, _ in li.maximal()} <= set(S2_MAX[number])


def test_s1_and_s2_agree_on_the_types_used():
    for number, row in S1_T.items():
        assert {n for n, _ in row} <= set(S2_MAX[number]), number


def test_group_97_against_s2(listings):
    """S1's row of 97 has (23, 2) and (79, 2) and lacks F222 (22), which S2 lists: 97 is compared with S2 only. The
    maximal subgroups that keep every translation of the I cell are 22, 23 and 79; S2's other types are found with
    all the rotations and fewer translations (klassengleiche) or are 97 itself, which needs a larger cell."""
    li = listings(97)
    t = {n for n, _, _ in li.maximal(only_t=True)}
    every = {n for n, _, _ in li.maximal()}
    assert t == {22, 23, 79} and {i for n, i, _ in li.maximal(only_t=True)} == {2}
    assert every <= set(S2_MAX[97]) and set(S2_MAX[97]) - every <= {97}


@pytest.mark.parametrize("number", [225, 227, 136, 186, 62, 12])
def test_every_listed_row_is_a_subgroup(listings, number):
    """S4: each member of each row's class is closed under multiplication and holds the identity (so the cell's
    translations); its index is the operations' ratio."""
    li = listings(number)
    n = len(li.rot)
    ident = next(i for i in li.pure if np.allclose(li.tr[i], 0.0, atol=1e-9) or np.allclose(li.tr[i], 1.0, atol=1e-9))
    for r in li.rows:
        for members in li.classes[C._row_key(r)]:
            assert r.variants == len(li.classes[C._row_key(r)][0])
            first = members[0]
            assert ident in first and n % len(first) == 0 and r.index == n // len(first), C._row_key(r)
            assert closed(li.rot, li.tr, first), C._row_key(r)
            assert all(len(m) == len(first) for m in members)


def test_the_cell_rule_is_the_base_list(reg):
    """Regression pin: the rule "cell", any call without a lattice, and the rows without a change under the rule
    "all" are the base's list, row for row."""
    salt = run(reg, "crystal.build", ROCK_SALT).structure
    rutile = run(reg, "crystal.build", {"crystal.group": 136, "crystal.a": 4.59, "crystal.c": 2.96,
                                        "crystal.sites": "Ti 0 0 0; O 0.3 0.3 0"}).structure
    for name, s in (("rock salt", salt), ("diamond", read(DIAMOND)), ("rutile", rutile)):
        cell = C._reduce_plan(s, {"reduce.subgroups": "cell"})
        assert pin_text(cell.rows) == BASE_ROWS[name], name
        assert all(r.change is None and r.key == "" for r in cell.rows)
        tol = C.translation_tol(cell.symprec, cell.cell)
        bare = C._subgroup_rows(cell.rotations, cell.translations, tol)
        assert bare == cell.rows == C._subgroup_rows(cell.rotations, cell.translations, tol, lattice=cell.cell,
                                                     rule="cell")
        every = C._reduce_plan(s, {}).rows
        assert pin_text([r for r in every if r.change is None]) == BASE_ROWS[name], name
        assert [tuple(r[:5]) for r in every if r.change is None] == [tuple(r[:5]) for r in cell.rows]
        assert C.SUBGROUP_RULE == "all"


# --- (2) every class of a spread of groups passes its change ---------------------------------------------------------

SWEEP = (2, 12, 15, 62, 65, 69, 74, 136, 139, 167, 186, 194, 221, 225, 229)


def _generic_structure(number, setting):
    g = C.group(number, setting)
    frac, nums = [], []
    for z, p in enumerate(((0.137, 0.291, 0.419), (0.062, 0.383, 0.211), (0.318, 0.107, 0.459))):
        o = C.orbit(g, p)
        assert len(o) == len(g.rotations)
        frac.append(o)
        nums += [z + 5] * len(o)
    return C._report_lattice(g), np.vstack(frac), nums


@pytest.mark.parametrize("number", SWEEP)
def test_every_class_passes_its_change(number, capsys):
    """S4: for every class with no member in this cell, the structure moved by the row's matrix and shift shows the
    group as a row "in this cell" of the new structure, in each of ASE's settings of the type. The number of
    failures expected is 0; the number of classes is printed, not asserted."""
    import spglib
    total = bad = 0
    for setting in C.settings_of(number):
        lat, frac, nums = _generic_structure(number, setting)
        sym = spglib.get_symmetry((lat, frac, nums), symprec=1e-3)
        rot, tr = np.asarray(sym["rotations"], np.int64), np.asarray(sym["translations"], float) % 1.0
        assert len(rot) == len(C.group(number, setting).rotations)
        tol = C.translation_tol(1e-3, lat)
        total += len(C.classes_of(rot, tr, tol).members)
        for want in (1, 2):
            found = C.listed(rot, tr, tol, lat, want)
            assert found.left_out == 0 and not found.limited
            for r in found.rows:
                if r.change is None or (want == 2 and r.setting != 2):
                    continue
                nl, nf, nz = C.change_cell(lat, frac, nums, r.change.matrix, r.change.shift)
                assert len(nz) == round(len(nums) * r.change.ratio)
                y = spglib.get_symmetry((nl, nf, nz), symprec=1e-3)
                rows = C.subgroups_of(np.asarray(y["rotations"]), np.asarray(y["translations"]) % 1.0,
                                      C.translation_tol(1e-3, nl))
                bad += not C.fits(rows, r.number, r.setting)
    with capsys.disabled():
        print(f"\ngroup {number}: {total} classes, {bad} failed")
    assert bad == 0


# --- (3) the change of cell ------------------------------------------------------------------------------------------

def key_of(structure, number, index, values=None, changing=None):
    """The key of the row of a type at an index, read from the choice labels (the first such row)."""
    for c in C.reduce_choices(values or {}, OfferContext(structure=structure)):
        if c.label.startswith(f"{number} · ") and f"(index {index})" in c.label \
                and (changing is None or (", new " in c.label) == changing):
            return c.value
    raise AssertionError(f"no row of {number} at index {index}")


def test_rock_salt_to_i4_mmm(reg):
    salt = run(reg, "crystal.build", ROCK_SALT).structure
    assert key_of(salt, 139, 3) == "139"                   # S1: 139 at index 3 under 225
    b = run(reg, "crystal.reduce", {"reduce.group": "139"}, source=salt)
    s = b.structure
    assert len(s.numbers) == s1_atoms(8, (225, 139)) == 4 and s.symmetry.space_group == 139
    assert s.symmetry.source == "crystal.reduce"
    # S1's cell: a/√2, a/√2, a
    assert np.allclose(edges(s.lattice), edges(s1_cell(salt.lattice, (225, 139))), atol=1e-9)
    assert np.allclose(edges(s.lattice), sorted([5.64 / 2 ** 0.5, 5.64 / 2 ** 0.5, 5.64]), atol=1e-9)
    assert sorted(s.numbers) == [11, 11, 17, 17]
    assert b.summary == "4 atoms, I4/mmm (No. 139), 2 sites (was Fm-3m, 2 sites, 8 atoms)"
    assert b.modifications[0] == "symmetry reduced to I4/mmm (No. 139) from Fm-3m (No. 225), at 0.001 Å"
    assert b.modifications[1].startswith("cell changed: a′ = ") and b.modifications[1].endswith(", 8 -> 4 atoms")
    ch = b.info["cell_change"]
    assert b.info["key"] == "139" and b.info["setting"] == 1 and ch["kind"] == "cell" and ch["atoms"] == [8, 4]
    assert b.info["variants"] == 3                         # S1: 139 × 3 under 225, one class of three
    assert abs(np.linalg.det(np.array(ch["matrix"])) - 2.0) < 1e-9          # S4: 8 / 4
    e = C.reduce_estimate(salt, {"reduce.group": "139"})
    assert e.n_atoms == 4 and np.allclose(edges(e.cell), edges(s.lattice))


def test_rock_salt_to_r_3m_in_both_settings(reg):
    """S1: 166 × 4 at index 4 under 225. The cell lists R-3m twice: the base's row at index 16 in the cell's own
    axes (key 166) and this class of four, which needs a new cell (key 166.2)."""
    salt = run(reg, "crystal.build", ROCK_SALT).structure
    key = key_of(salt, 166, 4)
    assert key == "166.2"
    b = run(reg, "crystal.reduce", {"reduce.group": key}, source=salt)
    s = b.structure
    assert len(s.numbers) == s1_atoms(8, (225, 166)) == 6 and s.symmetry.space_group == 166
    assert np.allclose(edges(s.lattice), edges(s1_cell(salt.lattice, (225, 166))), atol=1e-9)   # a/√2, a/√2, a√3
    assert b.info["variants"] == 4 and b.info["setting"] == 1
    # setting 2, rhombohedral axes: a third of the hexagonal cell (S4: 6 / 3), three edges a/√2 at 60°
    r = run(reg, "crystal.reduce", {"reduce.group": key, "reduce.setting": 2}, source=salt)
    lat = np.array(r.structure.lattice)
    assert len(r.structure.numbers) == 2 and r.info["setting"] == 2
    assert np.allclose(edges(lat), [5.64 / 2 ** 0.5] * 3, atol=1e-9)
    cos = [lat[i] @ lat[j] / np.linalg.norm(lat[i]) / np.linalg.norm(lat[j]) for i, j in ((0, 1), (0, 2), (1, 2))]
    assert np.allclose(cos, 0.5, atol=1e-9)


def test_diamond_to_i41_amd(reg):
    d = read(DIAMOND)
    key = key_of(d, 141, 3)                                # S1: 141 × 3 at index 3 under 227
    b = run(reg, "crystal.reduce", {"reduce.group": key}, source=d)
    assert len(b.structure.numbers) == s1_atoms(len(d.numbers), (227, 141)) == 4
    assert b.structure.symmetry.space_group == 141 and b.info["variants"] == 3
    assert np.allclose(edges(b.structure.lattice), edges(s1_cell(d.lattice, (227, 141))), atol=1e-6)


def test_keys_that_name_no_row(reg):
    salt = run(reg, "crystal.build", ROCK_SALT).structure
    r6 = "I4/mmm (No. 139, setting 1) is not a subgroup here in this cell; choose one from the list"
    got = C.check_reduce({"reduce.group": "139", "reduce.subgroups": "cell"}, salt, None)
    assert [(r.reason, r.axis) for r in got] == [(r6, "reduce.group")]
    # through the registry the choice list refuses first, on the same field, and names the list
    reasons = refusals(reg, "crystal.reduce", {"reduce.group": "139", "reduce.subgroups": "cell"}, source=salt)
    assert len(reasons) == 1 and reasons[0][1] == "reduce.group"
    assert "139" not in reasons[0][0].split("must be one of")[-1].split(", ")
    got = C.check_reduce({"reduce.group": "166.9"}, salt, None)
    assert [(r.reason, r.axis) for r in got] == [
        ("R-3m (No. 166, setting 1) is not a subgroup here in this cell; choose one from the list", "reduce.group")]
    reasons = refusals(reg, "crystal.reduce", {"reduce.group": "166.9"}, source=salt)
    assert len(reasons) == 1 and reasons[0][1] == "reduce.group"
    # a setting the type does not have (R-cry-5), for a row that changes the cell as for any other
    got = C.check_reduce({"reduce.group": "139", "reduce.setting": 2}, salt, None)
    assert [(r.reason, r.axis) for r in got] == [("Space group 139 has one setting", "reduce.setting")]


def test_a_structure_symmetric_within_the_tolerance(reg):
    """Rock salt with every atom moved by 0.01 Å in a random direction, read at 0.05 Å: the rows in this cell are
    the base's (regression pin), no row is left out (the note has no count), and I4/mmm is reached with S1's atom
    count."""
    salt = run(reg, "crystal.build", ROCK_SALT).structure
    rng = np.random.default_rng(11)
    d = rng.normal(size=(8, 3))
    d = 0.01 * d / np.linalg.norm(d, axis=1)[:, None]
    noisy = Structure.from_cell(list(salt.numbers), (np.array(salt.positions) + d).tolist(),
                                [list(r) for r in salt.lattice], pbc=(True, True, True))
    plan = C._reduce_plan(noisy, {"reduce.symprec": 0.05})
    assert pin_text([r for r in plan.rows if r.change is None]) == BASE_ROWS["rock salt"]
    assert plan.note == C.SUBGROUP_NOTE and not plan.problem
    exact = C._reduce_plan(salt, {})
    assert [(C._row_key(r), r.number, r.index, r.variants) for r in plan.rows] == \
        [(C._row_key(r), r.number, r.index, r.variants) for r in exact.rows]
    b = run(reg, "crystal.reduce", {"reduce.group": "139", "reduce.symprec": 0.05}, source=noisy)
    assert len(b.structure.numbers) == s1_atoms(8, (225, 139))


def test_the_limit_on_operations(reg):
    """A cell with more operations than ``ALL_OPS_MAX``: rock salt's cell repeated 2 × 2 × 2 has 192 · 8 = 1536
    (S4). The list is the cell's own rows, and the note says so with the way out."""
    salt = run(reg, "crystal.build", ROCK_SALT).structure
    big = run(reg, "cell.supercell", {"supercell.matrix": ((2, 0, 0), (0, 2, 0), (0, 0, 2))}, source=salt).structure
    plan = C._reduce_plan(big, {})
    assert C.ALL_OPS_MAX == 384 and len(plan.rotations) == 1536
    assert plan.rows == C._reduce_plan(big, {"reduce.subgroups": "cell"}).rows
    assert all(r.change is None for r in plan.rows)
    assert plan.note == ("This cell has 1536 symmetry operations: only subgroups in this cell are listed. Choose "
                         "Primitive or a smaller cell for the others.")
    b = run(reg, "crystal.reduce", {}, source=big)
    assert b.info["subgroup_note"] == plan.note


def test_a_result_larger_than_its_source(reg, monkeypatch):
    """Fm-3m from rock salt's primitive cell: four lattice points per conventional cell, so 2 atoms become 8 (S4);
    the result passes the size guard a build has."""
    salt = run(reg, "crystal.build", ROCK_SALT).structure
    values = {"reduce.cell": "primitive", "reduce.group": "225"}
    b = run(reg, "crystal.reduce", values, source=salt)
    assert len(b.structure.numbers) == 8 and b.structure.symmetry.space_group == 225
    assert np.allclose(edges(b.structure.lattice), [5.64] * 3, atol=1e-9)
    assert b.summary == "8 atoms, Fm-3m (No. 225), 2 sites (was Fm-3m, 2 sites, 2 atoms)"
    from mace.builder import cell, nano
    monkeypatch.setattr(cell, "MAX_BUILD_ATOMS", 7)
    assert refusals(reg, "crystal.reduce", values, source=salt)[0][0] == nano.SIZE_TEXT.format(n=8, max=7)


def test_operations_that_do_not_close():
    """R-cry-9's condition: a set of operations with a product that is none of them is no group."""
    eye = np.eye(3, dtype=np.int64)
    rot = np.array([eye, eye])
    tr = np.array([[0.0, 0.0, 0.0], [0.3, 0.0, 0.0]])       # 0.3 + 0.3 = 0.6 is neither translation
    with pytest.raises(C.NotAGroup):
        C.classes_of(rot, tr, 1e-4)
    assert C.R_CRY_9.format(tol=0.05) == ("The symmetry operations found at 0.05 Å do not form a group; lower the "
                                          "tolerance or symmetrize the structure first")
    assert C.R_CRY_7.format(symbol="I4/mmm", n=139, tol=0.05) == (
        "The cell of I4/mmm (No. 139) does not hold a whole number of this structure's atoms at 0.05 Å; symmetrize "
        "the structure first")


def test_a_cell_that_holds_no_whole_number_of_atoms():
    """R-cry-7's condition (S4): one atom in a cell asked to become a cell of half the volume would be half an
    atom; two different atoms cannot be merged into one."""
    lat = np.eye(3) * 4.0
    with pytest.raises(ValueError):
        C.change_cell(lat, [[0.1, 0.2, 0.3]], [14], [[2, 0, 0], [0, 1, 0], [0, 0, 1]], [0, 0, 0])
    with pytest.raises(ValueError):
        C.change_cell(lat, [[0.1, 0.2, 0.3], [0.6, 0.2, 0.3]], [14, 8], [[2, 0, 0], [0, 1, 0], [0, 0, 1]], [0, 0, 0])
    # the same two positions with one element are one atom of the halved cell, at 2 · 0.1 = 0.2
    nl, nf, nz = C.change_cell(lat, [[0.1, 0.2, 0.3], [0.6, 0.2, 0.3]], [14, 14], [[2, 0, 0], [0, 1, 0], [0, 0, 1]],
                               [0, 0, 0])
    assert nz == [14] and np.allclose(nf, [[0.2, 0.2, 0.3]]) and np.allclose(edges(nl), [2.0, 4.0, 4.0])


# --- (4) keys do not depend on the order spglib returned ---------------------------------------------------------------

def test_keys_and_order_are_stable(reg):
    salt = run(reg, "crystal.build", ROCK_SALT).structure
    plan = C._reduce_plan(salt, {})
    rot, tr, lat = plan.rotations, plan.translations, plan.cell
    tol = C.translation_tol(plan.symprec, lat)

    def view(r, t):
        found = C.listed(r, t, tol, lat)
        out = []
        for row in found.rows:
            member = found.members.get(C._row_key(row))
            ops = sorted(op_keys(r, t, member[0])) if member else None
            out.append((C._row_key(row), row.number, row.index, row.variants, row.change is None, ops))
        return out

    base = view(rot, tr)
    assert len({k for k, *_ in base}) == len(base)         # the keys are unique
    n = len(rot)
    rng = np.random.default_rng(5)
    order = rng.permutation(n)
    shifts = rng.integers(-2, 3, size=(n, 3)).astype(float)
    assert view(rot[::-1], tr[::-1]) == base
    assert view(rot[order], tr[order]) == base
    assert view(rot, tr + shifts) == base
    keys = [k for k, *_ in base]
    assert keys[0] == "225" and keys[-1] == "1"
    by_number = collections.defaultdict(list)
    for k, number, *_ in base:
        by_number[number].append(k)
    for number, ks in by_number.items():                   # "n", then "n.2", "n.3" … with no gap
        assert sorted(ks, key=lambda k: float(k.partition(".")[2] or 1)) == \
            [str(number)] + [f"{number}.{i}" for i in range(2, len(ks) + 1)]
    index = [i for _, _, i, *_ in base]
    assert index == sorted(index)


# --- (5) a spglib that answers with dictionaries -------------------------------------------------------------------------

def _clear_caches():
    for name in ("_hall_table", "hall_number", "_positions", "_reduce_cached", "_typed_cached", "_listed_cached",
                 "_changed_cached", "_classes_cached"):
        fn = getattr(C, name, None)
        if fn is not None:
            fn.cache_clear()


def test_spglib_answers_as_dictionaries(reg, monkeypatch):
    """spglib before 2.5 returns plain dictionaries from ``get_symmetry_dataset`` and ``get_spacegroup_type`` (its
    changelog, v2.5.0: "``get_symmetry_dataset`` now returns the equivalent ``SpglibDataset`` object"). With both
    patched to return dictionaries of the same values, the answers are the same."""
    import spglib

    def answers():
        _clear_caches()
        salt = run(reg, "crystal.build", ROCK_SALT).structure
        rep = C.positions_report(225)
        b = run(reg, "crystal.reduce", {"reduce.group": "139"}, source=salt)
        return (C.hall_number(225, 1), [(p["multiplicity"], p["letter"], p["site_symmetry"]) for p in rep["positions"]],
                b.summary, np.round(np.array(b.structure.lattice), 9).tolist(),
                np.round(np.array(b.structure.positions), 9).tolist())

    def as_dict(x):
        return dataclasses.asdict(x) if dataclasses.is_dataclass(x) else x

    plain = answers()
    dataset, sgtype = spglib.get_symmetry_dataset, spglib.get_spacegroup_type
    monkeypatch.setattr(spglib, "get_symmetry_dataset", lambda *a, **k: as_dict(dataset(*a, **k)))
    monkeypatch.setattr(spglib, "get_spacegroup_type", lambda *a, **k: as_dict(sgtype(*a, **k)))
    try:
        assert isinstance(spglib.get_spacegroup_type(523), dict)
        assert answers() == plain
    finally:
        monkeypatch.undo()
        _clear_caches()


# --- (6) round trips through a file, one crystal system each -----------------------------------------------------------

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


def _built(reg, number):
    return run(reg, "crystal.build", CRYSTALS[number]).structure


def _pnma_cab(reg):
    """Pnma with its axes relabeled by this test (a′ = c, b′ = a, c′ = b): a non-standard setting."""
    s = _built(reg, 62)
    lat = np.array(s.lattice)
    m = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], float)
    return Structure.from_cell(list(s.numbers), ((frac_of(s) @ np.linalg.inv(m)) @ (m @ lat)).tolist(),
                               (m @ lat).tolist(), pbc=(True, True, True))


def _p_1_shifted(reg):
    """P-1 with every atom moved by (0.1234, 0.0567, 0.3391): the inversion center is off the origin."""
    s = _built(reg, 2)
    lat = np.array(s.lattice)
    f = (frac_of(s) + (0.1234, 0.0567, 0.3391)) % 1.0
    return Structure.from_cell(list(s.numbers), (f @ lat).tolist(), lat.tolist(), pbc=(True, True, True))


#: (name, the source, the parent's number, the subgroup, its index, S1's pair for the atom count or a ratio)
ROUND_TRIPS = [
    ("cubic MgO", lambda reg: read(MGO), 225, 139, 3, (225, 139)),
    ("cubic diamond", lambda reg: read(DIAMOND), 227, 141, 3, (227, 141)),
    ("hexagonal", lambda reg: _built(reg, 186), 186, 36, 3, (186, 36)),
    ("trigonal", lambda reg: _built(reg, 167), 167, 15, 3, (167, 15)),
    ("tetragonal", lambda reg: _built(reg, 136), 136, 65, 2, (136, 65)),
    ("orthorhombic cab", _pnma_cab, 62, 14, 2, (62, 14)),
    ("monoclinic", lambda reg: _built(reg, 12), 12, 2, 2, (12, 2)),
    ("triclinic shifted", _p_1_shifted, 2, 2, 1, 1.0),
]


@pytest.mark.parametrize("name,make,parent,number,index,pair", ROUND_TRIPS, ids=[r[0] for r in ROUND_TRIPS])
def test_round_trip(reg, tmp_path, name, make, parent, number, index, pair):
    import ase.io
    from ase import Atoms
    src = make(reg)
    n0 = len(src.numbers)
    assert group_of(src.lattice, frac_of(src), src.numbers) == parent
    key = key_of(src, number, index, changing=True)
    ase.io.write(str(tmp_path / "src.cif"), Atoms(numbers=list(src.numbers), positions=np.array(src.positions),
                                                  cell=np.array(src.lattice), pbc=True), format="cif")
    cli(tmp_path, "build", "run", "crystal.reduce", "--input", "src.cif", "--reduce-group", key, "--out", "sub.cif")
    back = read(tmp_path / "sub.cif")
    # (a) the file's group
    assert cif_group(tmp_path / "sub.cif") == number
    # (b) the atom count S1's matrix gives (the triclinic case: the same cell, the same atoms)
    want = s1_atoms(n0, pair) if isinstance(pair, tuple) else int(round(n0 * pair))
    assert len(back.numbers) == want
    # (c) mapped back by this test's own inverse, x = P⁻¹(x′ − p), the read-back atoms are the source's within
    # 1e-4 Å, and every atom of the source is reached
    built = run(reg, "crystal.reduce", {"reduce.group": key}, source=read(tmp_path / "src.cif"))
    ch = built.info["cell_change"]
    p, shift = np.array(ch["matrix"], float), np.array(ch["shift"], float)
    old = (frac_of(back) - shift) @ np.linalg.inv(p).T
    lat0 = np.array(read(tmp_path / "src.cif").lattice)
    f0 = frac_of(read(tmp_path / "src.cif"))
    z0 = list(read(tmp_path / "src.cif").numbers)
    reached = set()
    for x, z in zip(old, back.numbers):
        d = (f0 - x + 0.5) % 1.0 - 0.5
        dist = np.linalg.norm(d @ lat0, axis=1)
        hits = [i for i in range(n0) if dist[i] < 1e-4 and z0[i] == z]
        assert hits, (name, x)
        reached.update(hits)
    if want >= n0:
        assert reached == set(range(n0))
    # (d) consistency check: nothing moved, so the read-back structure still has the parent's group
    fb = frac_of(back)
    assert group_of(back.lattice, fb, back.numbers) == parent
    # (e) consistency check: with one generic orbit of the subgroup added, it has the subgroup
    g = C.group(number, built.info["setting"])
    extra = C.orbit(g, (0.0719, 0.1837, 0.2953))
    assert group_of(back.lattice, np.vstack([fb, extra]), list(back.numbers) + [2] * len(extra)) == number
    if name == "triclinic shifted":
        # the base's rule lists P1 only; the new list holds P-1 at index 1 as a row that changes the cell, and in
        # the result every atom at x has its partner at −x (S4)
        assert pin_text(C._reduce_plan(src, {"reduce.subgroups": "cell"}).rows) == "1:2"
        for x, z in zip(fb, back.numbers):
            d = (fb + x + 0.5) % 1.0 - 0.5
            assert any(np.linalg.norm(d[i] @ np.array(back.lattice)) < 1e-4 and back.numbers[i] == z
                       for i in range(len(fb)))


# --- (7) the registry and the other surfaces ----------------------------------------------------------------------------

def test_the_reduce_params(reg):
    kind = reg.get("crystal.reduce")
    specs = {p.key: p for p in kind.params}
    assert list(specs) == ["reduce.cell", "reduce.repeat", "reduce.symprec", "reduce.subgroups", "reduce.group",
                           "reduce.setting", "reduce.variant"]
    show = specs["reduce.subgroups"]
    assert show.default == "all" and tuple(show.choices) == ("all", "cell")
    assert tuple(show.choice_labels) == ("All", "In this cell")
    assert tuple(specs["reduce.group"].depends_on) == ("reduce.cell", "reduce.repeat", "reduce.symprec",
                                                       "reduce.subgroups")
    rep, var = specs["reduce.repeat"], specs["reduce.variant"]
    assert rep.type == "matrix3i" and rep.default is None and not rep.advanced
    assert rep.type == reg.get("cell.supercell").params[0].type
    assert var.type == "int" and var.default == 1 and var.advanced
    from mace.codes import labels
    assert labels.BUILDER_NOT_SET["reduce.repeat"] == "no repeat"
    build = {p.key: p for p in reg.get("crystal.build").params}
    assert list(build)[-4:] == ["crystal.as_group", "crystal.as_pick", "crystal.as_variant", "crystal.as_setting"]
    for key in ("crystal.as_pick", "crystal.as_variant"):
        assert build[key].type == "int" and build[key].default == 1 and build[key].advanced
    assert build["crystal.as_group"].type == "int" and build["crystal.as_group"].default is None


def test_the_choice_labels(reg):
    salt = run(reg, "crystal.build", ROCK_SALT).structure
    every = {c.value: c.label for c in C.reduce_choices({}, OfferContext(structure=salt))}
    cell = {c.value: c.label for c in C.reduce_choices({"reduce.subgroups": "cell"}, OfferContext(structure=salt))}
    assert every["139"] == "139 · I4/mmm (index 3), new cell, 4 atoms"           # S1: index 3, det ½
    assert every["166.2"] == "166 · R-3m (index 4), new cell, 6 atoms"           # S1: index 4, det ¾
    assert every["166"] == cell["166"] == "166 · R-3m (index 16) (setting 2)"    # regression pin: the base's label
    assert every["123"] == cell["123"] == "123 · P4/mmm (index 12)"
    assert "139" not in cell and set(cell) < set(every)
    assert all(every[k] == v for k, v in cell.items())
    tags = {lab.split(", ")[1] for lab in every.values() if ", new " in lab}
    assert tags == {"new cell", "new origin", "new axes"}


def test_the_report_lists_both_kinds_of_row(reg):
    rep = run(reg, "crystal.positions", {"crystal.group": 225, "crystal.subgroups": True}).report
    rows = {r["key"]: r for r in rep["subgroups"]}
    r = rows["139"]
    assert r["group"] == 139 and r["index"] == 3 and r["variants"] == 3          # S1: 139 × 3 at index 3
    assert r["cell"] != "same" and r["cell"]["kind"] == "cell" and abs(r["cell"]["atoms_ratio"] - 0.5) < 1e-9
    assert r["cell"]["text"].startswith("a′ = ") and "origin" in r["cell"]["text"]
    assert set(r["cell"]) == {"matrix", "shift", "kind", "text", "atoms_ratio"}
    same = [x for x in rep["subgroups"] if x["cell"] == "same"]
    # regression pin: the rows in this cell are the base's
    assert " ".join(f"{x['group']}:{x['index']}" + ("" if x["settings"] == [1] else ":" + "".join(map(str, x["settings"])))
                    for x in same) == BASE_ROWS["rock salt"]
    assert all(x["key"] == str(x["group"]) for x in same)
    assert rep["subgroup_note"] == C.SUBGROUP_NOTE_BUILD == (
        "Rows marked new cell, new origin or new axes move the structure into the subgroup's standard cell.")
    assert C.SUBGROUP_NOTE == ("Rows marked new cell, new origin or new axes move the structure into the subgroup's "
                               "standard cell. Subgroups with a larger cell appear after a repeat.")


def test_build_crystal_refuses_a_group_that_is_no_subgroup(reg):
    """``crystal.as_group`` takes every row of the list, so the refusal is for a group that is no subgroup at all:
    194 is not in S2's row of 225. Under the rule "cell" (the rows in this cell, the list ``crystal.as_group`` had
    before) 139 is still no row, and ``fits`` still answers for those rows only."""
    assert 194 not in S2_MAX[225]
    assert refusals(reg, "crystal.build", {**ROCK_SALT, "crystal.as_group": 194}) == [
        ("P6₃/mmc (No. 194, setting 1) is not a subgroup here in this cell; choose one from the list",
         "crystal.as_group")]
    g = C.group(225)
    cell = C._subgroup_rows(g.rotations, g.translations, rule="cell")
    assert not C.fits(cell, 139, 1) and C.fits(cell, 123, 1)
    every = C._subgroup_rows(g.rotations, g.translations, lattice=np.eye(3) * 5.64)
    assert not C.fits(every, 139, 1) and C._row_of(every, "139").change is not None
    assert run(reg, "crystal.build", {**ROCK_SALT, "crystal.as_group": 139}).structure.symmetry.space_group == 139


def test_mcp_reduce_changes_the_cell(reg, tmp_path):
    from mace.builder import mcp
    from mace.mcp_server.context import ServerConfig
    from mace.mcp_server.registry import Registry, load_plugins
    from mace.mcp_server.server import Dispatcher
    names = {"builder_run"}
    d = Dispatcher(ServerConfig(root=tmp_path))
    d.registry = Registry()
    load_plugins(d.registry, [s for s in mcp.plugin_specs() if s.name in names])
    out = d.call_tool("builder_run", {"kind": "crystal.build", "output": "nacl.cif", "settings": {
        "crystal_group": 225, "crystal_a": 5.64, "crystal_sites": "Na 0 0 0\nCl 0.5 0.5 0.5"}})
    assert not out["isError"], out
    out = d.call_tool("builder_run", {"kind": "crystal.reduce", "path": "nacl.cif", "settings": {"reduce_group": "139"},
                                      "output": "sub.cif"})
    assert not out["isError"], out
    assert "4 atoms, I4/mmm (No. 139)" in out["structuredContent"]["summary"]
    mine = run(reg, "crystal.reduce", {"reduce.group": "139"}, source=read(tmp_path / "nacl.cif")).structure
    theirs = read(tmp_path / "sub.cif")
    assert len(theirs.numbers) == len(mine.numbers) == 4 and sorted(theirs.numbers) == sorted(mine.numbers)
    assert np.allclose(edges(theirs.lattice), edges(mine.lattice), atol=1e-5)
    out = d.call_tool("builder_run", {"kind": "crystal.reduce", "path": "nacl.cif", "output": "no.cif",
                                      "settings": {"reduce_group": "139", "reduce_subgroups": "cell"}})
    assert out["isError"] and not (tmp_path / "no.cif").exists()


# --- (8) the CLI (the real invocation path) ------------------------------------------------------------------------------

def test_cli(tmp_path):
    import shutil
    shutil.copy(MGO, tmp_path / "mgo.cif")
    r = cli(tmp_path, "build", "run", "crystal.reduce", "--input", "mgo.cif", "--reduce-group", 139, "--out",
            "sub.cif")
    assert "4 atoms, I4/mmm (No. 139), 2 sites (was Fm-3m, 2 sites, 8 atoms)" in r.stdout
    assert cif_group(tmp_path / "sub.cif") == 139 and len(read(tmp_path / "sub.cif").numbers) == 4
    r = cli(tmp_path, "build", "run", "crystal.reduce", "--input", "mgo.cif", "--reduce-group", 139,
            "--reduce-subgroups", "cell", "--out", "no.cif", ok=False)
    assert r.returncode != 0 and not (tmp_path / "no.cif").exists()
    assert "reduce.group" in (r.stdout + r.stderr) and "must be one of" in (r.stdout + r.stderr)
    cli(tmp_path, "build", "run", "crystal.reduce", "--input", "mgo.cif", "--reduce-group", "166.2",
        "--reduce-setting", 2, "--out", "rh.cif")
    assert cif_group(tmp_path / "rh.cif") == 166 and len(read(tmp_path / "rh.cif").numbers) == 2
    r = cli(tmp_path, "build", "run", "crystal.positions", "--crystal-group", 225, "--crystal-subgroups")
    rep = json.loads(r.stdout[r.stdout.index("{"):])["report"]
    row = next(x for x in rep["subgroups"] if x["key"] == "139")
    assert row["cell"]["text"].startswith("a′ = ") and row["cell"]["kind"] == "cell"
    r = cli(tmp_path, "build", "run", "crystal.build", "--crystal-group", 225, "--crystal-a", 5.64,
            "--crystal-sites", "Na 0 0 0; Cl 0.5 0.5 0.5", "--crystal-as-group", 194, "--out", "as.cif", ok=False)
    assert r.returncode != 0 and "P6₃/mmc (No. 194, setting 1) is not a subgroup here in this cell" in (r.stdout + r.stderr)
    assert not (tmp_path / "as.cif").exists()
    r = cli(tmp_path, "build", "rebuild", "sub.cif")
    assert r.returncode == 0 and "same" in r.stdout
    r = cli(tmp_path, "build", "run", "crystal.reduce", "--help")
    assert "--reduce-subgroups" in r.stdout
    # one dry check: the deck generator's CIF reader takes the group from the file
    from mace.codes.crystal.d12 import NewCifToD12
    assert NewCifToD12.parse_cif(str(tmp_path / "sub.cif"))["spacegroup"] == 139


# --- (9) the repeat: subgroups with a larger cell ----------------------------------------------------------------------

CSCL = {"crystal.group": 221, "crystal.a": 4.12, "crystal.sites": "Cs 0 0 0\nCl 0.5 0.5 0.5"}
TWICE = ((2, 0, 0), (0, 2, 0), (0, 0, 2))
ROOT2 = ((1, -1, 0), (1, 1, 0), (0, 0, 2))                # a − b, a + b, 2c: √2 × √2 × 2 of a cubic cell


def class_sizes(li, index=None):
    """(type, index) -> the sum of the sizes of the classes behind the list's rows (S1 lists every conjugate)."""
    out = collections.Counter()
    for r in li.rows:
        if index is None or r.index == index:
            for members in li.classes[C._row_key(r)]:
                out[(r.number, r.index)] += len(members)
    return dict(out)


def test_a_repeat_lists_the_subgroups_with_a_larger_cell(reg):
    """A primitive Pm-3m cell (CsCl's) repeated 2 × 2 × 2: S1's k row of 221 (225 and 226 twice at index 2, 229 eight
    times at index 4, which is two classes of four). Without the repeat the cell lists none of the three."""
    cscl = run(reg, "crystal.build", CSCL).structure
    plain = Listing(cscl)
    assert len(plain.rot) == 48 and not {225, 226, 229} & {r.number for r in plain.rows}
    li = Listing(cscl, {"reduce.repeat": TWICE})
    assert len(li.rot) == 48 * 8 == C.ALL_OPS_MAX            # S4: 48 operations of m-3m times 8 lattice points
    assert len(li.plan.numbers) == 2 * 8 and li.plan.atoms_before == 2 and li.plan.repeat == TWICE
    sizes = class_sizes(li)
    assert {k: sizes.get(k) for k in S1_K[221]} == S1_K[221]
    assert sorted(len(m) for r in li.rows if (r.number, r.index) == (229, 4)
                  for m in li.classes[C._row_key(r)]) == [4, 4]
    assert li.plan.note == C.SUBGROUP_NOTE
    # the same list as for the supercell made beforehand
    big = run(reg, "cell.supercell", {"supercell.matrix": TWICE}, source=cscl).structure
    assert [(C._row_key(r), r.number, r.index, r.variants) for r in C._reduce_plan(big, {}).rows] == \
        [(C._row_key(r), r.number, r.index, r.variants) for r in li.rows]
    b = run(reg, "crystal.reduce", {"reduce.repeat": TWICE, "reduce.group": "225"}, source=cscl)
    assert len(b.structure.numbers) == 16 and b.structure.symmetry.space_group == 225
    assert b.info["repeat"] == [list(r) for r in TWICE] and "cell_change" not in b.info
    assert b.modifications[1] == "cell repeated: 2 × 2 × 2, 2 -> 16 atoms"
    assert b.summary.startswith("16 atoms, Fm-3m (No. 225), ") and b.summary.endswith("(was Pm-3m, 2 sites, 2 atoms)")
    assert np.allclose(edges(b.structure.lattice), [8.24] * 3)
    e = C.reduce_estimate(cscl, {"reduce.repeat": TWICE, "reduce.group": "225"})
    assert e.n_atoms == 16 and np.allclose(edges(e.cell), [8.24] * 3)
    assert run(reg, "crystal.reduce", {"reduce.group": "221"}, source=cscl).info["repeat"] is None


def test_the_root_two_repeat(reg):
    """The repeat a − b, a + b, 2c of the same cell. Its lattice is tetragonal, so the cell shows the crystal's
    P4/mmm (S1: 123 at index 3 under 221, so 48 · 4 / 3 = 64 operations), and its subgroups of index 2 are S1's
    rows of 123: the translationengleiche ones and the klassengleiche ones of the three cells that hold this
    cell's translations. I4/mcm (140) is among them, in this cell: 2 · 4 = 8 atoms (S4: the determinant)."""
    cscl = run(reg, "crystal.build", CSCL).structure
    li = Listing(cscl, {"reduce.repeat": ROOT2})
    assert len(li.rot) == 48 * 4 // 3
    assert class_sizes(li, index=2) == {**S1_T_123, **S1_K[123]}
    for key in ("140", "139"):
        b = run(reg, "crystal.reduce", {"reduce.repeat": ROOT2, "reduce.group": key}, source=cscl)
        assert len(b.structure.numbers) == 8 and b.structure.symmetry.space_group == int(key)
        assert np.allclose(edges(b.structure.lattice), [4.12 * 2 ** 0.5] * 2 + [8.24])
        assert b.modifications[1] == "cell repeated: 1 −1 0; 1 1 0; 0 0 2, 2 -> 8 atoms"


def test_repeats_that_are_refused_and_the_limit(reg):
    cscl = run(reg, "crystal.build", CSCL).structure
    for bad, reason in ((((2, 0, 0), (0, 2, 0), (0, 0, 0)), "The matrix must have a positive determinant"),
                        (((31, 0, 0), (0, 1, 0), (0, 0, 1)), "Matrix entries are limited to ±30")):
        got = C.check_reduce({"reduce.repeat": bad}, cscl, None)
        assert [(r.reason, r.axis) for r in got] == [(reason, "reduce.repeat")]
        assert C.reduce_choices({"reduce.repeat": bad}, OfferContext(structure=cscl))[0].label == reason
    # the identity repeats nothing: the plan is the one without a repeat
    assert C._reduce_plan(cscl, {"reduce.repeat": ((1, 0, 0), (0, 1, 0), (0, 0, 1))}) is C._reduce_plan(cscl, {})
    # above the limit (rock salt's cell twice along each edge: 192 · 8 = 1536 operations) the note names the repeat
    salt = run(reg, "crystal.build", ROCK_SALT).structure
    plan = C._reduce_plan(salt, {"reduce.repeat": TWICE})
    assert len(plan.rotations) == 1536 and all(r.change is None for r in plan.rows)
    assert plan.note == ("This cell has 1536 symmetry operations: only subgroups in this cell are listed. Choose "
                         "Primitive or a smaller repeat for the others.")


# --- (10) orientations ---------------------------------------------------------------------------------------------------

def test_the_orientations_of_i4_mmm(reg):
    """S1: 139 three times at index 3 under 225, one class of three: the tetragonal axis along each cubic axis. The
    three results have c of length a, mutually perpendicular (S4)."""
    salt = run(reg, "crystal.build", ROCK_SALT).structure
    axes = []
    for k in (1, 2, 3):
        b = run(reg, "crystal.reduce", {"reduce.group": "139", "reduce.variant": k}, source=salt)
        lat = np.array(b.structure.lattice)
        assert len(b.structure.numbers) == s1_atoms(8, (225, 139)) and b.structure.symmetry.space_group == 139
        assert b.info["variant"] == k and b.info["variants"] == S1_T[225][(139, 3)]
        length = np.linalg.norm(lat, axis=1)
        assert np.allclose(sorted(length), [5.64 / 2 ** 0.5] * 2 + [5.64])
        axes.append(lat[int(np.argmax(length))])
    for i, j in ((0, 1), (0, 2), (1, 2)):
        assert abs(axes[i] @ axes[j]) < 1e-9
    assert refusals(reg, "crystal.reduce", {"reduce.group": "139", "reduce.variant": 4}, source=salt) == [
        ("I4/mmm (No. 139) has 3 orientations here; choose 1 to 3", "reduce.variant")]
    assert C.R_CRY_8 == "{symbol} (No. {n}) has {k} orientations here; choose 1 to {k}"
    # the rule "cell" has no classes: its rows have one orientation
    got = C.check_reduce({"reduce.group": "123", "reduce.variant": 2, "reduce.subgroups": "cell"}, salt, None)
    assert [(r.reason, r.axis) for r in got] == [("P4/mmm (No. 123) has 1 orientations here; choose 1 to 1",
                                                  "reduce.variant")]


def test_the_first_orientation_is_the_rows_own(reg):
    """Regression pin (part 1's results): the first orientation of every row is the member part 1 gave: for a row
    that changes the cell the first member of its class, for a row in this cell the operations ASE builds (found
    by this file's own search); and ``reduce.variant`` 1 returns what no variant returns."""
    salt = run(reg, "crystal.build", ROCK_SALT).structure
    li = Listing(salt)
    tol = C.translation_tol(li.plan.symprec, li.plan.cell)
    for r in li.rows:
        key = C._row_key(r)
        s = r.setting if r.change is not None else r.settings[0]
        members = C.row_members(li.rot, li.tr, tol, li.plan.cell, r, s)
        assert len(set(members)) == len(members) == len(li.classes[key][0] if r.change is not None else
                                                     next(c for c in li.classes[key] if frozenset(members[0]) in c))
        if r.change is not None:
            assert members[0] == li.found.members[key][0]
            assert C.variant_change(li.rot, li.tr, tol, li.plan.cell, r, s, 1) == r.change
        else:
            assert frozenset(members[0]) == matched(li.rot, li.tr, C.group(r.number, s))
            assert C.variant_change(li.rot, li.tr, tol, li.plan.cell, r, s, 1) is None
    for key in ("139", "166.2", "123", "216", "1"):
        a = run(reg, "crystal.reduce", {"reduce.group": key}, source=salt)
        b = run(reg, "crystal.reduce", {"reduce.group": key, "reduce.variant": 1}, source=salt)
        assert a.summary == b.summary and a.modifications == b.modifications
        assert a.structure.lattice == b.structure.lattice and a.structure.positions == b.structure.positions
        strip = lambda info: {k: v for k, v in info.items() if k != "record"}       # noqa: E731
        assert strip(a.info) == strip(b.info) and a.info["variant"] == 1


def round_trip_abc(reg, tmp_path, src_name, out, args, values, number, want, repeat=None):
    """Checks (a) to (c) of ``test_round_trip`` on a file the CLI writes: the file's group, the atom count, and the
    read-back atoms mapped back by this file's own inverse (x = P⁻¹(x′ − p); through a repeat M first: the repeated
    cell's coordinates times M are the source's) onto the source's atoms within 1e-4 Å."""
    cli(tmp_path, "build", "run", "crystal.reduce", "--input", src_name, *args, "--out", out)
    back = read(tmp_path / out)
    assert cif_group(tmp_path / out) == number
    assert len(back.numbers) == want
    src = read(tmp_path / src_name)
    built = run(reg, "crystal.reduce", values, source=src)
    ch = built.info.get("cell_change")
    old = frac_of(back)
    if ch is not None:
        old = (old - np.array(ch["shift"], float)) @ np.linalg.inv(np.array(ch["matrix"], float)).T
    if repeat is not None:
        old = old @ np.array(repeat, float)
    lat0, f0, z0 = np.array(src.lattice), frac_of(src), list(src.numbers)
    reached = set()
    for x, z in zip(old, back.numbers):
        d = (f0 - x + 0.5) % 1.0 - 0.5
        dist = np.linalg.norm(d @ lat0, axis=1)
        hits = [i for i in range(len(z0)) if dist[i] < 1e-4 and z0[i] == z]
        assert hits, x
        reached.update(hits)
    assert reached == set(range(len(z0)))
    return back, built


def test_other_orientations_of_a_row_in_this_cell(reg, tmp_path):
    """Rock salt's P4/mmm is a row in this cell; its class has six members (S4: three axes, and for each the origin
    on either of the two kinds of fourfold axis the F cell has). The second and third keep the 8 atoms and are
    reached as a row that changes the cell is."""
    import ase.io
    from ase import Atoms
    salt = run(reg, "crystal.build", ROCK_SALT).structure
    ase.io.write(str(tmp_path / "salt.cif"), Atoms(numbers=list(salt.numbers), positions=np.array(salt.positions),
                                                   cell=np.array(salt.lattice), pbc=True), format="cif")
    li = Listing(salt)
    assert [len(c) for c in li.classes["123"]] == [3 * 2]
    kinds = set()
    for k in (2, 3):
        back, built = round_trip_abc(reg, tmp_path, "salt.cif", f"v{k}.cif",
                                     ("--reduce-group", 123, "--reduce-variant", k),
                                     {"reduce.group": "123", "reduce.variant": k}, 123, 8)
        ch = built.info["cell_change"]
        assert ch["atoms"] == [8, 8] and ch["kind"] in ("axes", "origin") and built.info["variants"] == 6
        kinds.add(ch["kind"])
        # consistency check: nothing moved
        assert group_of(back.lattice, frac_of(back), back.numbers) == 225
    first = run(reg, "crystal.reduce", {"reduce.group": "123"}, source=salt)
    assert "cell_change" not in first.info and first.info["variants"] == 6 and first.info["variant"] == 1
    rows = {r["key"]: r for r in first.info["rows"]}
    assert rows["123"] == {"key": "123", "variants": 6} and rows["1"] == {"key": "1"}


# --- (11) Build Crystal: a subgroup that changes the cell ---------------------------------------------------------------

def test_build_crystal_in_a_subgroups_cell(reg):
    b = run(reg, "crystal.build", {**ROCK_SALT, "crystal.as_group": 139})
    s = b.structure
    assert len(s.numbers) == s1_atoms(8, (225, 139)) == 4 and s.symmetry.space_group == 139
    assert s.symmetry.source == "crystal.build"
    root = 5.64 / 2 ** 0.5                                 # S1's cell: a/√2, a/√2, a
    assert np.allclose(b.info["lattice_as"], [root, root, 5.64, 90, 90, 90], atol=1e-9)
    assert b.info["lattice_as"][1] == b.info["lattice_as"][0] and b.info["lattice_as"][3:] == [90.0, 90.0, 90.0]
    assert len(b.info["sites_as"]) == 2 and b.info["as_key"] == "139" and b.info["index"] == 3
    assert b.info["cell_change"]["atoms"] == [8, 4] and b.info["cell_change"]["kind"] == "cell"
    assert b.summary.startswith("Cl2Na2, 4 atoms, I4/mmm (No. 139), described in this subgroup of Fm-3m (No. 225) "
                                "with 2 sites, new cell: a′ = ")
    assert b.summary.endswith(" (8 -> 4 atoms)")
    # building from the answer in group 139 gives the same crystal
    again = run(reg, "crystal.build", {"crystal.group": 139, "crystal.a": b.info["lattice_as"][0],
                                       "crystal.c": b.info["lattice_as"][2],
                                       "crystal.sites": "\n".join(b.info["sites_as"])}).structure
    same = lambda x: sorted(zip(x.numbers, map(tuple, np.round(frac_of(x) % 1 % 1, 6))))    # noqa: E731
    assert same(again) == same(s)
    assert np.allclose(edges(again.lattice), edges(s.lattice))
    # the second row of 166 (S1: index 4, 6 atoms on hexagonal axes; 2 on rhombohedral axes, 6 / 3)
    h = run(reg, "crystal.build", {**ROCK_SALT, "crystal.as_group": 166, "crystal.as_pick": 2})
    assert len(h.structure.numbers) == s1_atoms(8, (225, 166)) == 6 and h.info["as_key"] == "166.2"
    assert np.allclose(h.info["lattice_as"], [root, root, 5.64 * 3 ** 0.5, 90, 90, 120], atol=1e-9)
    r = run(reg, "crystal.build", {**ROCK_SALT, "crystal.as_group": 166, "crystal.as_pick": 2, "crystal.as_setting": 2})
    assert len(r.structure.numbers) == 2 and np.allclose(r.info["lattice_as"], [root] * 3 + [60] * 3, atol=1e-9)
    again = run(reg, "crystal.build", {"crystal.group": 166, "crystal.setting": 2, "crystal.a": r.info["lattice_as"][0],
                                       "crystal.alpha": r.info["lattice_as"][3],
                                       "crystal.sites": "\n".join(r.info["sites_as"])}).structure
    assert same(again) == same(r.structure)
    # the first row of 166 is the one in this cell (setting 2 only), as before
    assert refusals(reg, "crystal.build", {**ROCK_SALT, "crystal.as_group": 166}) == [
        ("R-3m (No. 166, setting 1) is not a subgroup here in this cell; choose one from the list", "crystal.as_group")]
    assert "lattice_as" not in run(reg, "crystal.build", {**ROCK_SALT, "crystal.as_group": 166,
                                                          "crystal.as_setting": 2}).info
    # orientations (S1: 139 × 3) and the refusals
    axes = []
    for k in (1, 2, 3):
        v = run(reg, "crystal.build", {**ROCK_SALT, "crystal.as_group": 139, "crystal.as_variant": k})
        lat = np.array(v.structure.lattice)
        axes.append(lat[int(np.argmax(np.linalg.norm(lat, axis=1)))])
        assert np.allclose(v.info["lattice_as"], b.info["lattice_as"]) and v.info["as_variant"] == k
    assert all(abs(axes[i] @ axes[j]) < 1e-9 for i, j in ((0, 1), (0, 2), (1, 2)))
    assert refusals(reg, "crystal.build", {**ROCK_SALT, "crystal.as_group": 139, "crystal.as_variant": 4}) == [
        ("I4/mmm (No. 139) has 3 orientations here; choose 1 to 3", "crystal.as_variant")]
    assert refusals(reg, "crystal.build", {**ROCK_SALT, "crystal.as_group": 139, "crystal.as_pick": 2}) == [
        ("I4/mmm (No. 139, setting 1) is not a subgroup here in this cell; choose one from the list",
         "crystal.as_group")]
    # a subgroup in this cell is described as before: no change, no new keys
    p = run(reg, "crystal.build", {**ROCK_SALT, "crystal.as_group": 123})
    assert len(p.structure.numbers) == 8 and not {"lattice_as", "cell_change", "as_key"} & set(p.info)


def test_build_crystal_rows_are_the_reports(reg):
    """The keys ``crystal.as_group`` and ``crystal.as_pick`` name are the report's: every row of the report of 225
    that changes the cell is reached, with the report's atom ratio (S4: the sum over the report's rows)."""
    rep = run(reg, "crystal.positions", {"crystal.group": 225, "crystal.subgroups": True}).report
    seen = 0
    for row in rep["subgroups"]:
        if row["cell"] == "same" or row["index"] > 8:
            continue
        number, _, pick = row["key"].partition(".")
        b = run(reg, "crystal.build", {**ROCK_SALT, "crystal.as_group": int(number), "crystal.as_pick": int(pick or 1)})
        assert b.info["as_key"] == row["key"] and b.info["index"] == row["index"]
        assert len(b.structure.numbers) == round(8 * row["cell"]["atoms_ratio"])
        assert b.structure.symmetry.space_group == row["group"]
        seen += 1
    assert seen >= 10


# --- (12) a triclinic round trip with a repeat ---------------------------------------------------------------------------

def test_triclinic_round_trip_with_a_repeat(reg, tmp_path):
    """A P-1 crystal with its cell doubled along a. S1's k row of 2 lists, for the sublattice 2a, b, c, P-1 twice at
    index 2 (the origins 0 and ½ of the doubled vector): two rows, one in this cell and one that moves the structure.
    Beside them: P-1 itself at index 1 (the crystal's own cell, half of this one), P1 with the small cell at index 2
    and P1 in this cell at index 4 = 2 · 2 (S4: two operations of -1 times two lattice points)."""
    import ase.io
    from ase import Atoms
    src = _built(reg, 2)
    n0 = len(src.numbers)
    ase.io.write(str(tmp_path / "src.cif"), Atoms(numbers=list(src.numbers), positions=np.array(src.positions),
                                                  cell=np.array(src.lattice), pbc=True), format="cif")
    m = ((2, 0, 0), (0, 1, 0), (0, 0, 1))
    li = Listing(src, {"reduce.repeat": m})
    assert len(li.rot) == 4
    assert class_sizes(li) == {(2, 1): 1, (2, 2): S1_K[2][(2, 2)], (1, 2): 1, (1, 4): 1}
    keys = [C._row_key(r) for r in li.rows if (r.number, r.index) == (2, 2)]
    assert len(keys) == 2 and keys[0] == "2"
    for key in keys:
        back, built = round_trip_abc(reg, tmp_path, "src.cif", f"p{key.replace('.', '_')}.cif",
                                     ("--reduce-repeat", "2,0,0,0,1,0,0,0,1", "--reduce-group", key),
                                     {"reduce.repeat": m, "reduce.group": key}, 2, 2 * n0, repeat=m)
        # the row in this cell stays as it is; the other one moves the structure (its tag is spglib's choice of
        # an equivalent cell, so it is not asserted) and keeps the atoms
        assert (built.info.get("cell_change") is None) == (key == "2")
        assert key == "2" or built.info["cell_change"]["atoms"] == [2 * n0, 2 * n0]
        fb = frac_of(back)
        # (d) consistency check: nothing moved, the structure still has its group
        assert group_of(back.lattice, fb, back.numbers) == 2
        # (e) consistency check: with a generic pair of the subgroup added, P-1 is left with this cell as its
        # primitive cell (the translation a of the source is gone)
        import spglib
        extra = C.orbit(C.group(2), (0.0719, 0.1837, 0.2953))
        cell = (np.array(back.lattice), np.vstack([fb, extra]), list(back.numbers) + [2] * len(extra))
        assert group_of(*cell) == 2
        prim = spglib.find_primitive(cell, symprec=1e-3)
        assert len(prim[2]) == 2 * n0 + 2
        # S4: every atom at x has its partner at −x in the result
        for x, z in zip(fb, back.numbers):
            d = (fb + x + 0.5) % 1.0 - 0.5
            assert any(np.linalg.norm(d[i] @ np.array(back.lattice)) < 1e-4 and back.numbers[i] == z
                       for i in range(len(fb)))
    p1 = run(reg, "crystal.reduce", {"reduce.repeat": m, "reduce.group": "1"}, source=src)
    assert len(p1.structure.numbers) == 2 * n0 and p1.structure.symmetry.space_group == 1


# --- (13) the other surfaces ---------------------------------------------------------------------------------------------

@pytest.fixture
def served(tmp_path):
    """File History's served folder is one value per process, which an MCP context sets only when it is unset
    (``tests/conftest.py`` gives each module back its own): this module's second MCP test starts with none."""
    from mace.gui import history
    before = history.root()
    history.configure(None)
    yield tmp_path
    history.configure(before)


def test_mcp_build_in_a_subgroups_cell(reg, served):
    tmp_path = served
    from mace.builder import mcp
    from mace.mcp_server.context import ServerConfig
    from mace.mcp_server.registry import Registry, load_plugins
    from mace.mcp_server.server import Dispatcher
    names = {"builder_run"}
    d = Dispatcher(ServerConfig(root=tmp_path))
    d.registry = Registry()
    load_plugins(d.registry, [s for s in mcp.plugin_specs() if s.name in names])
    out = d.call_tool("builder_run", {"kind": "crystal.build", "output": "sub.cif", "settings": {
        "crystal_group": 225, "crystal_a": 5.64, "crystal_sites": "Na 0 0 0\nCl 0.5 0.5 0.5", "crystal_as_group": 139}})
    assert not out["isError"], out
    assert "4 atoms, I4/mmm (No. 139)" in out["structuredContent"]["summary"]
    mine = run(reg, "crystal.build", {**ROCK_SALT, "crystal.as_group": 139}).structure
    theirs = read(tmp_path / "sub.cif")
    assert len(theirs.numbers) == len(mine.numbers) == 4 and sorted(theirs.numbers) == sorted(mine.numbers)
    assert np.allclose(edges(theirs.lattice), edges(mine.lattice), atol=1e-5)
    out = d.call_tool("builder_run", {"kind": "crystal.build", "output": "no.cif", "settings": {
        "crystal_group": 225, "crystal_a": 5.64, "crystal_sites": "Na 0 0 0\nCl 0.5 0.5 0.5", "crystal_as_group": 194}})
    assert out["isError"] and not (tmp_path / "no.cif").exists()
    # the repeat as a matrix, the orientation as a number
    out = d.call_tool("builder_run", {"kind": "crystal.build", "output": "cscl.cif", "settings": {
        "crystal_group": 221, "crystal_a": 4.12, "crystal_sites": "Cs 0 0 0\nCl 0.5 0.5 0.5"}})
    assert not out["isError"], out
    out = d.call_tool("builder_run", {"kind": "crystal.reduce", "path": "cscl.cif", "output": "f.cif", "settings": {
        "reduce_repeat": [list(r) for r in TWICE], "reduce_group": "225"}})
    assert not out["isError"], out
    assert len(read(tmp_path / "f.cif").numbers) == 16


def test_cli_repeat_orientation_and_build(tmp_path):
    import shutil
    shutil.copy(MGO, tmp_path / "mgo.cif")
    cli(tmp_path, "build", "run", "crystal.build", "--crystal-group", 221, "--crystal-a", 4.12, "--crystal-sites",
        "Cs 0 0 0; Cl 0.5 0.5 0.5", "--out", "cscl.cif")
    r = cli(tmp_path, "build", "run", "crystal.reduce", "--input", "cscl.cif", "--reduce-repeat", "2,0,0,0,2,0,0,0,2",
            "--reduce-group", 225, "--out", "f.cif")
    assert "16 atoms, Fm-3m (No. 225)" in r.stdout
    assert cif_group(tmp_path / "f.cif") == 225 and len(read(tmp_path / "f.cif").numbers) == 16
    # without the repeat the list has no 225
    r = cli(tmp_path, "build", "run", "crystal.reduce", "--input", "cscl.cif", "--reduce-group", 225, "--out",
            "no.cif", ok=False)
    assert r.returncode != 0 and not (tmp_path / "no.cif").exists()
    axis = []
    for k in (1, 2):
        cli(tmp_path, "build", "run", "crystal.reduce", "--input", "mgo.cif", "--reduce-group", 139,
            "--reduce-variant", k, "--out", f"v{k}.cif")
        assert cif_group(tmp_path / f"v{k}.cif") == 139 and len(read(tmp_path / f"v{k}.cif").numbers) == 4
        mods = json.loads((tmp_path / f"v{k}.build.json").read_text())["record"]["modifications"]
        change = next(m for m in mods if m.startswith("cell changed: "))
        axis.append(re.search(r"c′ = −?([abc]);", change).group(1))
    assert axis[0] != axis[1]                               # another c axis: another of the cubic axes
    r = cli(tmp_path, "build", "run", "crystal.reduce", "--input", "mgo.cif", "--reduce-group", 139,
            "--reduce-variant", 4, "--out", "no.cif", ok=False)
    assert r.returncode != 0 and "has 3 orientations here; choose 1 to 3" in (r.stdout + r.stderr)
    r = cli(tmp_path, "build", "run", "crystal.build", "--crystal-group", 225, "--crystal-a", 5.64,
            "--crystal-sites", "Na 0 0 0; Cl 0.5 0.5 0.5", "--crystal-as-group", 139, "--out", "as.cif")
    assert "4 atoms, I4/mmm (No. 139)" in r.stdout
    assert cif_group(tmp_path / "as.cif") == 139 and len(read(tmp_path / "as.cif").numbers) == 4
    for name in ("f.cif", "as.cif"):
        r = cli(tmp_path, "build", "rebuild", name)
        assert r.returncode == 0 and "same" in r.stdout, name
    r = cli(tmp_path, "build", "run", "crystal.reduce", "--help")
    assert "--reduce-repeat" in r.stdout and "--reduce-variant" in r.stdout
    r = cli(tmp_path, "build", "run", "crystal.build", "--help")
    assert "--crystal-as-pick" in r.stdout and "--crystal-as-variant" in r.stdout
