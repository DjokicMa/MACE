"""The parent, and the cells that are searched (MAG-SPEC §3.2).

**The parent** is the marked structure reduced to its primitive cell: every atom carries its mark ``(Z, μ)``
(``mace.magnetic.sites``), and two atoms are alike only when their marks are equal. The primitive lattice is the
lattice of the cell's own translations at the tolerance: spglib's dataset on the marks gives the pure translations
of the cell as opened, and their lattice (a Hermite normal form) is the primitive lattice in the opened cell's
orientation and origin, so that ``M``, the opened cell in the primitive basis, is an integer matrix and every atom
of the opened cell is a parent atom plus a lattice vector. ``spglib.find_primitive`` on the same marks must find a
primitive cell of the same size. A slab or chain is boxed (``mace.builder.base.GUI_BOX_VACUUM_A`` of vacuum on each
non-periodic axis), and its primitive lattice keeps the box's axes. A molecule is its own parent.

**Cells.** A cell is a sublattice of the primitive lattice in Hermite normal form ``H`` (lower triangular, rows =
the cell's vectors in primitive vectors, ``0 <= H[i][j] < H[j][j]`` for ``j < i``). Its lattice vectors inside the
Hermite box are ``(t0, t1, t2)`` with ``0 <= t_k < H[k][k]``, in that lexicographic order; the sites of a cell are
ordered by parent atom, then by that vector. Under an operation ``x -> R x + τ`` (fractions as columns) a lattice
with rows ``h`` goes to the lattice with rows ``R h``.

Imports: the standard library at module level; numpy, spglib and ``mace.builder.base`` inside the functions.
"""
from __future__ import annotations

import dataclasses
import itertools
from fractions import Fraction
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

__all__ = ["NOT_WHOLE", "Parent", "parent", "hnf", "hermite_forms", "shapes", "supercell", "parse_cell",
           "CellChoice", "in_frame", "box", "reduce", "rotate", "flat", "reduced_basis", "wyckoffs"]

#: the refusal of a structure whose cell is not a whole multiple of its primitive cell (MAG-SPEC §3.2)
NOT_WHOLE = "the cell is not a whole multiple of its primitive cell at this tolerance"
NO_CELL_0D = "a molecule has no cell to repeat"

Int3 = Tuple[int, int, int]
Mat3 = Tuple[Int3, Int3, Int3]
IDENTITY: Mat3 = ((1, 0, 0), (0, 1, 0), (0, 0, 1))


# --- integer lattices -----------------------------------------------------------------------------------------

def _int(x: Any) -> int:
    r = round(float(x))
    if abs(float(x) - r) > 1e-6:
        raise ValueError("not an integer matrix: %r" % (x,))
    return int(r)


def hnf(matrix: Sequence[Sequence[Any]]) -> Mat3:
    """The Hermite normal form (lower triangular, rows = cell vectors in the primitive basis, ``0 <= H[i][j] <
    H[j][j]`` for ``j < i``) of the lattice the integer rows of ``matrix`` generate (three or more rows, rank 3)."""
    work = [[_int(x) for x in row] for row in matrix]
    basis: Dict[int, List[int]] = {}
    for col in (2, 1, 0):
        while True:
            live = [r for r in work if r[col] != 0]
            if len(live) <= 1:
                break
            live.sort(key=lambda r: abs(r[col]))
            p = live[0]
            for r in live[1:]:
                q = r[col] // p[col]
                for k in range(3):
                    r[k] -= q * p[k]
        live = [r for r in work if r[col] != 0]
        if not live:
            raise ValueError("the rows do not span a lattice of rank 3")
        p = live[0]
        work.remove(p)
        if p[col] < 0:
            p = [-x for x in p]
        basis[col] = p
    h1, h2, h3 = basis[0], basis[1], basis[2]
    q = h2[0] // h1[0]
    h2 = [h2[k] - q * h1[k] for k in range(3)]
    q = h3[1] // h2[1]
    h3 = [h3[k] - q * h2[k] for k in range(3)]
    q = h3[0] // h1[0]
    h3 = [h3[k] - q * h1[k] for k in range(3)]
    return (tuple(h1), tuple(h2), tuple(h3))


def flat(h: Mat3) -> Tuple[int, ...]:
    return tuple(x for row in h for x in row)


def det(h: Mat3) -> int:
    return h[0][0] * h[1][1] * h[2][2]


def rotate(rot: Sequence[Sequence[int]], h: Mat3) -> Mat3:
    """The Hermite normal form of the lattice ``R L`` (rows ``R h``)."""
    rows = [[sum(rot[a][b] * row[b] for b in range(3)) for a in range(3)] for row in h]
    return hnf(rows)


def box(h: Mat3) -> List[Int3]:
    """The lattice vectors inside the Hermite box of ``h``, in lexicographic order."""
    return [tuple(t) for t in itertools.product(range(h[0][0]), range(h[1][1]), range(h[2][2]))]


def reduce(h: Mat3, v: Sequence[int]) -> Int3:
    """The vector of the Hermite box of ``h`` equal to ``v`` modulo the lattice of ``h``."""
    v = [int(v[0]), int(v[1]), int(v[2])]
    for k in (2, 1, 0):
        q = v[k] // h[k][k]
        if q:
            for j in range(3):
                v[j] -= q * h[k][j]
    return (v[0], v[1], v[2])


def box_index(h: Mat3, t: Sequence[int]) -> int:
    return (t[0] * h[1][1] + t[1]) * h[2][2] + t[2]


def hermite_forms(k: int, periodicity: int = 3) -> List[Mat3]:
    """Every Hermite normal form of index ``k``, in the order of the flattened matrix; 2D: third row (0, 0, 1);
    1D: diag(k, 1, 1); 0D: the identity for k = 1 only."""
    out = []
    if periodicity == 0:
        return [IDENTITY] if k == 1 else []
    if periodicity == 1:
        return [((k, 0, 0), (0, 1, 0), (0, 0, 1))]
    for a in range(1, k + 1):
        if k % a:
            continue
        for c in range(1, k // a + 1):
            if (k // a) % c:
                continue
            f = k // a // c
            if periodicity == 2 and f != 1:
                continue
            for b in range(a):
                for d in range(a if periodicity == 3 else 1):
                    for e in range(c if periodicity == 3 else 1):
                        out.append(((a, 0, 0), (b, c, 0), (d, e, f)))
    return sorted(out, key=flat)


def reduced_basis(rows, d):
    """(U, the reduced rows): a pairwise-reduced basis ``U @ rows`` of the first ``d`` rows (U integer,
    unimodular), the other rows kept; it bounds the neighbor search however skewed the parent's basis is."""
    import numpy as np
    b = np.asarray(rows, float).copy()
    u = np.eye(3, dtype=np.int64)
    for _ in range(200):
        changed = False
        for i in range(d):
            for j in range(d):
                if i == j:
                    continue
                q = int(round(float(b[i] @ b[j]) / float(b[j] @ b[j])))
                if q:
                    b[i] -= q * b[j]
                    u[i] -= q * u[j]
                    changed = True
        if not changed:
            break
    return u, b


# --- the parent -----------------------------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class Parent:
    """The marked primitive cell (MAG-SPEC §3.2). ``lattice``: rows (Å; a non-periodic axis is the box vector, a
    molecule's lattice the identity with Cartesian "fractions"); ``fractions`` in that basis; ``marks`` ``(Z, μ)``;
    ``magnetic``: indices of the marked-magnetic atoms; ``operations``: ``mace.magnetic.symmetry.Operation`` list;
    ``M``: the opened cell in the primitive basis; ``opened``: per atom of the opened structure its (parent atom,
    lattice vector); ``shift``: the Cartesian shift the box added (subtracted again by ``supercell``);
    ``spglib_wyckoffs``: spglib's letters as it found them (``wyckoffs`` applies the origin rule)."""
    lattice: Tuple[Tuple[float, float, float], ...]
    fractions: Tuple[Tuple[float, float, float], ...]
    numbers: Tuple[int, ...]
    marks: Tuple[Tuple[int, float], ...]
    magnetic: Tuple[int, ...]
    operations: Tuple[Any, ...]
    periodicity: int
    M: Mat3
    opened: Tuple[Tuple[int, Int3], ...] = ()
    labels: Tuple[str, ...] = ()
    shift: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    tol: float = 1e-5
    spglib_wyckoffs: Tuple[str, ...] = ()
    group: Optional[Tuple[int, str]] = None
    to_conventional: Optional[Tuple[Tuple[float, float, float], ...]] = None

    @property
    def pbc(self) -> Tuple[bool, bool, bool]:
        return tuple(k < self.periodicity for k in range(3))

    @property
    def rotations(self) -> List[Mat3]:
        out: List[Mat3] = []
        for op in self.operations:
            if op.rotation not in out:
                out.append(op.rotation)
        return out

    def moment(self, atom: int) -> float:
        return self.marks[atom][1]

    @property
    def wyckoffs(self) -> Tuple[str, ...]:
        """The Wyckoff letter of every parent atom by the origin rule of ``wyckoffs``."""
        return wyckoffs(self)


def boxed(structure) -> Tuple[List[List[float]], List[List[float]], List[float]]:
    """(cell rows, fractions, shift): the periodic vectors as given and, on each non-periodic axis, the axis vector
    of length extent + ``GUI_BOX_VACUUM_A`` with the atoms centered on it (as ``Structure.to_ase(vacuum=...)``);
    ``shift`` is the Cartesian shift added to the positions."""
    import numpy as np
    from mace.builder.base import GUI_BOX_VACUUM_A
    pbc = structure.pbc
    pos = np.asarray(structure.positions, float).reshape(-1, 3)
    rows = []
    shift = [0.0, 0.0, 0.0]
    for axis in range(3):
        if pbc[axis]:
            rows.append([float(x) for x in structure.lattice[axis]])
            continue
        coords = pos[:, axis] if len(pos) else np.zeros(1)
        lo, hi = float(coords.min()), float(coords.max())
        length = (hi - lo) + GUI_BOX_VACUUM_A
        vec = [0.0, 0.0, 0.0]
        vec[axis] = length
        rows.append(vec)
        shift[axis] = (length - (hi - lo)) / 2.0 - lo
    cart = pos + np.asarray(shift)
    frac = np.linalg.solve(np.asarray(rows, float).T, cart.T).T if len(cart) else np.zeros((0, 3))
    return rows, frac.tolist(), shift


def _types(marks: Sequence[Tuple[int, float]]) -> List[int]:
    keys: List[Tuple[int, float]] = []
    out = []
    for m in marks:
        if m not in keys:
            keys.append(m)
        out.append(keys.index(m) + 1)
    return out


def _inv3(m: Sequence[Sequence[Fraction]]) -> List[List[Fraction]]:
    a = [[Fraction(x) for x in row] for row in m]
    d = (a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
         + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]))
    if d == 0:
        raise ValueError(NOT_WHOLE)
    out = [[Fraction(0)] * 3 for _ in range(3)]
    for i in range(3):
        for j in range(3):
            minor = [[a[r][c] for c in range(3) if c != i] for r in range(3) if r != j]
            out[i][j] = ((-1) ** (i + j)) * (minor[0][0] * minor[1][1] - minor[0][1] * minor[1][0]) / d
    return out


def marks_key(t, types, marks):
    i = types.index(t)
    return marks[i]


def _assign(fp, base, types, prim, tol, periodic):
    """Per opened atom (fractions ``fp`` in the primitive basis, origin already shifted) its (parent atom, lattice
    vector), or None when an atom sits on no parent atom of its type."""
    import numpy as np
    out = []
    for i in range(len(fp)):
        found = None
        for r, (t, f) in enumerate(base):
            if t != types[i]:
                continue
            dlt = fp[i] - np.asarray(f, float)
            whole = np.zeros(3)
            whole[periodic] = np.round(dlt[periodic])
            if np.linalg.norm((dlt - whole) @ prim) <= 2 * tol:
                found = (r, tuple(int(x) for x in whole))
                break
        if found is None:
            return None
        out.append(found)
    return out


def _primitive_standard(rows, frac, types, tol):
    """(M, parent atoms as (type, fractions)) from spglib's standardized primitive cell (no idealization, so the
    lattice keeps the opened cell's orientation): a primitive basis and origin that depend on the crystal only."""
    import numpy as np
    import spglib
    out = spglib.standardize_cell((rows, frac, types), to_primitive=True, no_idealize=True, symprec=tol)
    if out is None:
        raise ValueError(NOT_WHOLE)
    lat_p, pos_p, typ_p = (np.asarray(x) for x in out)
    m = np.asarray(rows, float) @ np.linalg.inv(np.asarray(lat_p, float))
    whole = np.round(m)
    if np.abs(m - whole).max() > 1e-4 or abs(np.linalg.det(whole)) < 0.5:
        raise ValueError(NOT_WHOLE)
    M = tuple(tuple(int(x) for x in row) for row in whole)
    pos = np.asarray(pos_p, float) % 1.0
    pos[np.abs(pos - 1.0) < 1e-9] = 0.0
    sizes = _orbit_sizes(lat_p, pos, typ_p, tol)
    return M, [(int(t), tuple(float(x) for x in p), k) for t, p, k in zip(typ_p, pos, sizes)]


def _orbit_sizes(lattice, fractions, types, tol) -> List[int]:
    """Per atom the size of its symmetry orbit in the cell (spglib's ``equivalent_atoms``)."""
    import numpy as np
    import spglib
    from mace.codes.crystal.d12.spglib_compat import attribute_dataset
    ds = attribute_dataset(spglib.get_symmetry_dataset(
        (np.asarray(lattice, float).tolist(), np.asarray(fractions, float).tolist(), [int(t) for t in types]),
        symprec=tol))
    if ds is None:
        return [1] * len(types)
    eq = [int(x) for x in ds.equivalent_atoms]
    return [eq.count(e) for e in eq]


def _primitive_translations(rows, frac, types, tol, d):
    """(M, parent atoms) of a slab or chain: the lattice of the boxed cell's own pure translations (the box's
    non-periodic axes kept), the first atom of each class as its parent atom."""
    import numpy as np
    import spglib
    from mace.codes.crystal.d12.spglib_compat import attribute_dataset
    cell = np.asarray(rows, float)
    fr = np.asarray(frac, float)
    ds = attribute_dataset(spglib.get_symmetry_dataset((rows, frac, types), symprec=tol))
    taus = []
    if ds is not None:
        for rot, tau in zip(np.asarray(ds.rotations), np.asarray(ds.translations, float)):
            if np.array_equal(rot, np.eye(3, dtype=int)):
                taus.append(tau)
    if not taus:
        taus = [np.zeros(3)]
    n = len(taus)
    gens = [[n if j == k else 0 for j in range(3)] for k in range(3)]
    for tau in taus:
        scaled = n * tau
        whole = np.round(scaled)
        if np.linalg.norm(((scaled - whole) / n) @ cell) > 2 * tol or any(whole[k] % n for k in range(d, 3)):
            raise ValueError(NOT_WHOLE)
        gens.append([int(x) for x in whole])
    lnn = hnf(gens)
    m_frac = _inv3([[Fraction(x, n) for x in row] for row in lnn])
    if any(x.denominator != 1 for row in m_frac for x in row):
        raise ValueError(NOT_WHOLE)
    M = tuple(tuple(int(x) for x in row) for row in m_frac)
    prim = np.asarray([[float(Fraction(x, n)) for x in row] for row in lnn]) @ cell
    fp = fr @ np.asarray(M, float)
    periodic = list(range(d))
    base: List[Tuple[int, Tuple[float, ...]]] = []
    for i in range(len(types)):
        hit = False
        for t, f in base:
            if t != types[i]:
                continue
            dlt = fp[i] - np.asarray(f)
            whole = np.zeros(3)
            whole[periodic] = np.round(dlt[periodic])
            if np.linalg.norm((dlt - whole) @ prim) <= 2 * tol:
                hit = True
                break
        if not hit:
            f = fp[i].copy()
            f[periodic] = f[periodic] - np.floor(f[periodic] + 1e-12)
            base.append((int(types[i]), tuple(float(x) for x in f)))
    sizes = _orbit_sizes(prim, [f for _, f in base],
                         [t for t, _ in base], tol)
    return M, [(t, f, k) for (t, f), k in zip(base, sizes)]


def parent(structure, marks: Sequence[Tuple[int, float]], tol: float) -> Parent:
    """The parent of ``structure`` with ``marks`` (one ``(Z, μ)`` per atom) at the tolerance ``tol`` (Å)."""
    import numpy as np
    from mace.magnetic import symmetry
    marks = tuple((int(z), float(m)) for z, m in marks)
    labels = tuple(structure.labels) if structure.labels else ()
    d = structure.periodicity
    magnetic = tuple(i for i, (_, m) in enumerate(marks) if m > 0)
    if d == 0:
        fractions = tuple(tuple(float(x) for x in p) for p in structure.positions)
        ops = symmetry.molecule_operations(structure, marks, tol)
        return Parent(IDENTITY_F, fractions, tuple(int(z) for z in structure.numbers), marks, magnetic,
                      tuple(ops), 0, IDENTITY, tuple((i, (0, 0, 0)) for i in range(structure.n_sites)), labels,
                      (0.0, 0.0, 0.0), tol)
    import spglib
    from mace.codes.crystal.d12.spglib_compat import attribute_dataset
    rows, frac, shift = boxed(structure)
    types = _types(marks)
    cell = np.asarray(rows, float)
    fr = np.asarray(frac, float)
    periodic = [k for k in range(d)]
    if d == 3:
        M, base = _primitive_standard(rows, frac, types, tol)
    else:
        M, base = _primitive_translations(rows, frac, types, tol, d)
    n = abs(round(float(np.linalg.det(np.asarray(M, float)))))
    prim = np.asarray([[float(x) for x in row] for row in _inv3(M)]) @ cell
    fp = fr @ np.asarray(M, float)                                      # fractions in the primitive basis
    # the parent atoms in their canonical order: by mark, larger orbits first, then by fraction
    order = sorted(range(len(base)), key=lambda k: (marks_key(base[k][0], types, marks), -base[k][2],
                                                    tuple(round(x, 6) % 1.0 for x in base[k][1])))
    base = [base[k][:2] for k in order]
    # the origin shift delta (primitive fractions): opened atom 0 sits on a parent atom of its type
    opened = None
    delta = np.zeros(3)
    for t0, f0 in base:
        if t0 != types[0]:
            continue
        delta = fp[0] - np.asarray(f0)
        delta[periodic] = delta[periodic] - np.round(delta[periodic])
        delta[d:] = 0.0
        opened = _assign(fp - delta, base, types, prim, tol, periodic)
        if opened is not None:
            break
    if opened is None:
        raise ValueError(NOT_WHOLE)
    sizes = [sum(1 for r, _ in opened if r == k) for k in range(len(base))]
    if any(s != n for s in sizes):
        raise ValueError(NOT_WHOLE)
    found_prim = spglib.find_primitive((rows, frac, types), symprec=tol)
    if found_prim is not None and len(found_prim[2]) != len(base):
        raise ValueError(NOT_WHOLE)
    parents = [next(i for i, (r, _) in enumerate(opened) if r == k) for k in range(len(base))]
    pfrac = [np.asarray(f, float) for _, f in base]
    shift = (np.asarray(shift, float) - delta @ prim).tolist()
    p_marks = tuple(marks[i] for i in parents)
    p_types = [types[i] for i in parents]
    p_frac_t = tuple(tuple(float(x) for x in f) for f in pfrac)
    prim_rows = tuple(tuple(float(x) for x in row) for row in prim)
    pbc = tuple(k < d for k in range(3))
    ops = symmetry.operations(prim_rows, p_frac_t, p_types, pbc, tol)
    pds = attribute_dataset(spglib.get_symmetry_dataset((prim_rows, p_frac_t, p_types), symprec=tol))
    wyckoffs: Tuple[str, ...] = ()
    group = conv = None
    if pds is not None:
        wyckoffs = tuple(str(w) for w in pds.wyckoffs)
        group = (int(pds.number), str(pds.international))
        conv = tuple(tuple(float(x) for x in row) for row in np.asarray(pds.transformation_matrix, float))
    return Parent(prim_rows, p_frac_t, tuple(int(marks[i][0]) for i in parents), p_marks,
                  tuple(r for r, i in enumerate(parents) if marks[i][1] > 0), tuple(ops), d, M, tuple(opened),
                  tuple(labels[i] for i in parents) if labels else (), tuple(shift), tol, wyckoffs, group, conv)


IDENTITY_F = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


#: id of the parent -> (the parent, its Wyckoff letters)
_WYCKOFFS: Dict[Any, Any] = {}


def wyckoffs(par: Parent) -> Tuple[str, ...]:
    """The Wyckoff letter of every parent atom, by one deterministic origin rule (the one function that names a
    site's Wyckoff position). spglib's letters depend on the origin it settles on, and a group with a larger
    normalizer has several equally valid letterings (magnetite: 8a and 16d, or 8b and 16c). So spglib is asked
    for the parent cell moved by every shift of {0, 1/4, 1/2, 3/4} along each axis of its conventional cell,
    with and without the inversion; of the letterings whose space group is the parent's, the one taken is the
    smallest by (all letters sorted, the magnetic atoms' letters in parent order, all letters in parent order).
    Magnetite then reads 8a and 16d and rocksalt's metal 4a, whichever origin the file uses. Below 3D, and for a
    group without such a choice, spglib's own letters."""
    hit = _WYCKOFFS.get(id(par))
    if hit is not None and hit[0] is par:
        return hit[1]
    value = tuple(par.spglib_wyckoffs)
    if par.periodicity == 3 and par.group is not None and par.group[0] > 1 and par.to_conventional is not None:
        import numpy as np
        from mace.magnetic import symmetry
        types = _types(par.marks)
        frac = np.asarray(par.fractions, float)
        p_inv = np.linalg.inv(np.asarray(par.to_conventional, float))
        best = None
        shifts = []
        for t in itertools.product((0.0, 0.25, 0.5, 0.75), repeat=3):
            shift = (p_inv @ np.asarray(t)) % 1.0
            key = tuple(np.round(shift, 6) % 1.0)
            if key not in [k for k, _ in shifts]:          # equal shifts modulo the primitive lattice: one call
                shifts.append((key, shift))
        for _, shift in shifts:
            for sign in (1.0, -1.0):
                f = (sign * frac + shift) % 1.0
                ds = symmetry._dataset(par.lattice, f.tolist(), types, par.tol)
                if ds is None or int(ds.number) != par.group[0]:
                    continue
                letters = tuple(str(w) for w in ds.wyckoffs)
                key = (tuple(sorted(letters)), tuple(letters[i] for i in par.magnetic), letters)
                if best is None or key < best[0]:
                    best = (key, letters)
        if best is not None:
            value = best[1]
    if len(_WYCKOFFS) > 512:
        _WYCKOFFS.clear()
    _WYCKOFFS[id(par)] = (par, value)
    return value


# --- shapes and supercells ------------------------------------------------------------------------------------

def shapes(par: Parent, k: int) -> List[Mat3]:
    """The cell shapes of index ``k``: one Hermite form per class under the parent's rotations (two forms are one
    shape when a rotation maps one lattice onto the other), each the class's first form in flattened order."""
    rots = par.rotations
    seen = set()
    out = []
    for h in hermite_forms(k, par.periodicity):
        if h in seen:
            continue
        out.append(h)
        for rot in rots:
            seen.add(rotate(rot, h))
    return out


def supercell(par: Parent, h: Sequence[Sequence[int]]):
    """(Structure, site_map) of the cell ``h`` of the parent: every atom, ordered by parent atom, then by the lattice
    vector inside the Hermite box; ``site_map[i] = (parent atom, lattice vector)``. Magnetic moments are the marks'
    sizes (unsigned)."""
    import numpy as np
    from mace.core.structure import Structure
    h = hnf(h)
    lat = np.asarray(par.lattice, float)
    vecs = box(h)
    site_map = [(i, t) for i in range(len(par.numbers)) for t in vecs]
    frac = np.asarray([[par.fractions[i][k] + t[k] for k in range(3)] for i, t in site_map], float)
    cart = frac @ lat - np.asarray(par.shift)
    rows = np.asarray(h, float) @ lat
    pbc = par.pbc
    cell = [list(rows[k]) if pbc[k] else None for k in range(3)] if par.periodicity else None
    fields: Dict[str, Any] = {"magmoms": [par.marks[i][1] for i, _ in site_map]}
    if par.labels:
        fields["labels"] = [par.labels[i] for i, _ in site_map]
    st = Structure.from_cell([par.numbers[i] for i, _ in site_map], cart.tolist(), cell, pbc=pbc, **fields)
    return st, site_map


class CellChoice(NamedTuple):
    """A searched-cell choice: ``kind`` "this", "sweep" (``multiple`` = n) or "supercell" (``matrix`` in the basis
    of the cell as opened)."""
    kind: str
    multiple: Optional[int] = None
    matrix: Optional[Mat3] = None
    text: str = "this"


def parse_cell(cell: str, supercell: Any = None) -> CellChoice:
    """``"this"``, ``"2x"``, ``"4x"`` (and ``"1x"``, used by ``orderings.find``), or ``"supercell"`` with three
    multipliers or nine integers (a 3x3 matrix, rows = the new vectors in the opened cell's vectors)."""
    cell = str(cell or "this").strip().lower()
    if cell == "this":
        return CellChoice("this")
    if cell in ("1x", "2x", "4x"):
        return CellChoice("sweep", int(cell[0]), None, cell)
    if cell != "supercell":
        raise ValueError("the searched cell is this, 2x, 4x or supercell, not %r" % (cell,))
    if supercell is None:
        raise ValueError("a supercell needs three multipliers or a 3x3 integer matrix")
    if isinstance(supercell, str):
        values = [x for x in supercell.replace(",", " ").replace("x", " ").split() if x]
    else:
        values = []
        for item in supercell:
            if isinstance(item, (list, tuple)):
                values.extend(item)
            else:
                values.append(item)
    try:
        ints = [_int(v) for v in values]
    except (TypeError, ValueError):
        raise ValueError("a supercell needs three multipliers or a 3x3 integer matrix") from None
    if len(ints) == 3:
        mat = ((ints[0], 0, 0), (0, ints[1], 0), (0, 0, ints[2]))
    elif len(ints) == 9:
        mat = (tuple(ints[0:3]), tuple(ints[3:6]), tuple(ints[6:9]))
    else:
        raise ValueError("a supercell needs three multipliers or a 3x3 integer matrix")
    dm = (mat[0][0] * (mat[1][1] * mat[2][2] - mat[1][2] * mat[2][1])
          - mat[0][1] * (mat[1][0] * mat[2][2] - mat[1][2] * mat[2][0])
          + mat[0][2] * (mat[1][0] * mat[2][1] - mat[1][1] * mat[2][0]))
    if dm <= 0:
        raise ValueError("a supercell matrix needs a positive determinant")
    return CellChoice("supercell", None, mat, "supercell")


def in_frame(choice: CellChoice, structure) -> CellChoice:
    """``choice`` with its matrix, given in the vectors of the file's cell, in those of ``structure``, whose periodic
    vectors come first (its ``frame_permutation``: a slab with its vacuum along a has the file's b, c, a)."""
    order = dict(structure.provenance).get("frame_permutation")
    if choice.matrix is None or order is None:
        return choice
    at = [int(i) for i in order.split(",")]
    return choice._replace(matrix=tuple(tuple(choice.matrix[i][j] for j in at) for i in at))


def opened_cell(par: Parent, choice: CellChoice) -> Mat3:
    """The Hermite form of the fixed cell of a "this" or "supercell" choice."""
    if choice.kind == "this":
        return hnf(par.M)
    if par.periodicity == 0:
        raise ValueError(NO_CELL_0D)
    s = choice.matrix
    rows = [[sum(s[i][k] * par.M[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    for k in range(par.periodicity, 3):
        if any(rows[k][j] != (1 if j == k else 0) for j in range(3)) or any(rows[i][k] for i in range(3) if i != k):
            raise ValueError("a supercell repeats a %dD structure along its periodic axes only" % par.periodicity)
    return hnf(rows)
