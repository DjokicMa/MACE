"""Operations of a cell, and the symmetry an ordering leaves (MAG-SPEC §3.3, §3.6 "Operations").

``operations`` is spglib's dataset on given types, each operation ``x -> R x + τ`` (fractions as columns) with the
atom it sends every atom to and that image's lattice shift: atom ``i`` goes to the atom ``j`` of its own type within
twice the tolerance of ``R f_i + τ`` (minimum image), and ``R f_i + τ = f_j + shift_i``. An operation that does not
map every atom onto an atom of its type is dropped. A slab or chain is boxed as the Builder boxes it and an
operation must move every atom by one common shift across the box (``mace.builder.enumerate_groups``'s rule). A
molecule's operations are ``enumerate_groups.permutations`` kept where a permutation keeps every mark, each wrapped
as an operation without rotation.

``of`` is the symmetry of one ordering on its own magnetic cell, with the typing the selected code uses (its
backend's ``magnetic_types``; CRYSTAL: ``handoff_in._types`` on (Z, sign); Quantum ESPRESSO: ``qe.write._types``
on (Z, moment rounded to 0.01); none: (Z, signed moment rounded to 0.01), the code-neutral typing of the sort
key). Its ``operations`` is the order of the point group (from spglib's database for the group found: a cell
larger than the pattern's own lists only the rotations that keep its lattice), the one value used for the list's
order, the JSON and the fingerprint. Below 3D it is the number of distinct rotations ``operations`` keeps on the
pattern's own cell (the cell of its own translations).

Imports: the standard library at module level; numpy, spglib and the code packages inside the functions.
"""
from __future__ import annotations

import dataclasses
from typing import Any, Dict, List, Optional, Sequence, Tuple

__all__ = ["Operation", "operations", "molecule_operations", "of", "same_typing", "parent_group", "without_moments",
           "SYMPREC"]

#: Å: the default tolerance (``handoff_in.SYMPREC`` and ``qe.write.SYMPREC``, both 1e-5)
SYMPREC = 1e-5


@dataclasses.dataclass(frozen=True)
class Operation:
    """One operation: ``rotation`` (integer, acting on fractions as columns), ``translation``, and per atom its
    image atom and the lattice shift of the image (``R f_i + τ = f_j + shift_i``)."""
    rotation: Tuple[Tuple[int, int, int], ...]
    translation: Tuple[float, float, float]
    images: Tuple[int, ...]
    shifts: Tuple[Tuple[int, int, int], ...]


def _dataset(lattice, fractions, types, tol):
    import spglib
    from mace.codes.crystal.d12.spglib_compat import attribute_dataset
    try:
        return attribute_dataset(spglib.get_symmetry_dataset(
            ([list(map(float, r)) for r in lattice], [list(map(float, f)) for f in fractions], list(types)),
            symprec=tol))
    except (TypeError, ValueError):
        return None


def operations(lattice, fractions, types, pbc, tol) -> List[Operation]:
    """spglib's operations of the (boxed) cell on ``types``, as the module docstring says; at least the
    identity."""
    import numpy as np
    cell = np.asarray(lattice, float)
    frac = np.asarray(fractions, float).reshape(-1, 3)
    types = np.asarray(list(types), dtype=np.int64)
    n = len(types)
    ident = Operation(((1, 0, 0), (0, 1, 0), (0, 0, 1)), (0.0, 0.0, 0.0), tuple(range(n)), ((0, 0, 0),) * n)
    ds = _dataset(lattice, fractions, types.tolist(), tol)
    if ds is None or n == 0:
        return [ident]
    fixed = [k for k in range(3) if not pbc[k]]
    species = [np.flatnonzero(types == t) for t in sorted(set(types.tolist()))]
    out: List[Operation] = []
    seen = set()
    for rot, trans in zip(np.asarray(ds.rotations, dtype=np.int64), np.asarray(ds.translations, float)):
        image = frac @ rot.T.astype(float) + trans
        perm = np.full(n, -1, dtype=np.int64)
        shift = np.zeros((n, 3), dtype=np.int64)
        ok = True
        for idx in species:
            d = image[idx][:, None, :] - frac[idx][None, :, :]
            whole = np.round(d)
            dist = np.linalg.norm((d - whole) @ cell, axis=2)
            best = np.argmin(dist, axis=1)
            if dist[np.arange(len(idx)), best].max() > 2 * tol:
                ok = False
                break
            perm[idx] = idx[best]
            shift[idx] = whole[np.arange(len(idx)), best].astype(np.int64)
        if not ok or len(set(perm.tolist())) != n:
            continue
        if fixed and np.ptp(shift[:, fixed], axis=0).max() > 0:      # one rigid image of a slab or chain
            continue
        key = (tuple(map(tuple, rot.tolist())), tuple(perm.tolist()), tuple(map(tuple, shift.tolist())))
        if key in seen:
            continue
        seen.add(key)
        out.append(Operation(key[0], tuple(float(x) for x in trans), key[1], key[2]))
    return out or [ident]


def molecule_operations(structure, marks: Sequence[Any], tol: float) -> List[Operation]:
    """A molecule's point group as operations without rotation: ``enumerate_groups.permutations`` kept where a
    permutation keeps every mark."""
    from mace.builder.enumerate_groups import permutations
    n = structure.n_sites
    zero = ((0, 0, 0),) * n
    out = []
    for perm in permutations(structure, symprec=tol):
        if all(marks[perm[i]] == marks[i] for i in range(n)):
            out.append(Operation(((1, 0, 0), (0, 1, 0), (0, 0, 1)), (0.0, 0.0, 0.0), tuple(perm), zero))
    return out


def _cell(structure):
    """(rows, fractions) of a structure: its own lattice in 3D, boxed below 3D."""
    from mace.magnetic.cells import boxed
    rows, frac, _ = boxed(structure)
    return rows, frac


def _point_order(ds) -> int:
    """The order of the point group of a dataset's space group (from spglib's database for its Hall number): the
    rotations the dataset itself lists are only those that keep the given cell's lattice."""
    import numpy as np
    import spglib
    db = spglib.get_symmetry_from_database(int(ds.hall_number))
    rots = db["rotations"] if isinstance(db, dict) else db.rotations
    return len(set(tuple(map(tuple, r)) for r in np.asarray(rots).tolist()))


def _own_cell_operations(rows, frac, types, pbc, tol) -> List[Operation]:
    """The operations of a slab or chain on the cell of its own translations (the typed pattern's primitive cell):
    a supercell given larger than that keeps only the rotations that keep its own lattice."""
    import numpy as np
    from mace.magnetic import cells
    d = sum(1 for p in pbc if p)
    M, base = cells._primitive_translations(rows, frac, types, tol, d)
    prim = np.asarray([[float(x) for x in row] for row in cells._inv3(M)]) @ np.asarray(rows, float)
    return operations(prim.tolist(), [f for _, f, _ in base], [t for t, _, _ in base], pbc, tol)


def _rotation_count(ops: Sequence[Operation]) -> int:
    return len(set(op.rotation for op in ops))


def _typed(numbers, signs, moments, code):
    """spglib types by the code's own function (its backend's ``magnetic_types``: called, not restated)."""
    if code is not None:
        from mace.magnetic import code_backend
        typing = getattr(code_backend(code), "magnetic_types", None)
        if typing is None:
            raise ValueError("the code is crystal, qe or None, not %r" % (code,))
        return typing(numbers, signs, moments)
    signed = [float(s) * float(m) for s, m in zip(signs, moments)]
    keys: List[Tuple[int, float]] = []
    out = []
    for z, m in zip(numbers, signed):
        key = (int(z), round(m, 2) + 0.0)
        if key not in keys:
            keys.append(key)
        out.append(keys.index(key) + 1)
    return out


def _partition(types) -> List[int]:
    seen: Dict[Any, int] = {}
    return [seen.setdefault(t, len(seen)) for t in types]


def same_typing(numbers, signs, moments, code) -> bool:
    """Whether the code's typing splits the atoms exactly as the code-neutral typing does (then both give the
    same group and one spglib call serves both)."""
    return _partition(_typed(numbers, signs, moments, code)) == _partition(_typed(numbers, signs, moments, None))


def of(cell_structure, signs: Sequence[int], moments: Sequence[float], code: Optional[str] = None, *,
       symprec: float = SYMPREC, parent: Optional[int] = None) -> Dict[str, Any]:
    """The symmetry of an ordering on its own magnetic cell: ``signs`` (+1, -1, 0) and ``moments`` (μB, >= 0) per
    atom. 3D: spglib's number and symbol and the number of distinct rotations; below 3D: ``number`` and ``symbol``
    None and the count of kept operations. ``lower``: fewer operations than ``parent`` (the parent's operations;
    None when not given)."""
    numbers = [int(z) for z in cell_structure.numbers]
    types = _typed(numbers, signs, moments, code)
    d = cell_structure.periodicity
    if d == 0:
        marks = list(types)
        count = len(molecule_operations(cell_structure, marks, symprec))
        number = symbol = None
    else:
        rows, frac = _cell(cell_structure)
        if d == 3:
            ds = _dataset(rows, frac, types, symprec)
            if ds is None:
                number, symbol, count = 1, "P1", 1
            else:
                number, symbol, count = int(ds.number), str(ds.international), _point_order(ds)
        else:
            number = symbol = None
            count = _rotation_count(_own_cell_operations(rows, frac, types, cell_structure.pbc, symprec))
    return {"number": number, "symbol": symbol, "operations": count,
            "lower": None if parent is None else count < parent}


def _group(structure, types, tol) -> Dict[str, Any]:
    d = structure.periodicity
    if d == 0:
        return {"number": None, "symbol": None, "operations": len(molecule_operations(structure, list(types), tol))}
    rows, frac = _cell(structure)
    if d == 3:
        ds = _dataset(rows, frac, types, tol)
        if ds is None:
            return {"number": 1, "symbol": "P1", "operations": 1}
        return {"number": int(ds.number), "symbol": str(ds.international), "operations": _point_order(ds)}
    return {"number": None, "symbol": None,
            "operations": _rotation_count(_own_cell_operations(rows, frac, types, structure.pbc, tol))}


def _mark_types(structure) -> List[int]:
    mags = list(structure.magmoms) if structure.magmoms else [0.0] * structure.n_sites
    keys: List[Tuple[int, float]] = []
    out = []
    for z, m in zip(structure.numbers, mags):
        key = (int(z), round(float(m), 2) + 0.0)
        if key not in keys:
            keys.append(key)
        out.append(keys.index(key) + 1)
    return out


def parent_group(structure, tol: float = SYMPREC) -> Dict[str, Any]:
    """The group of ``structure`` with its moments as marks (Z, moment rounded to 0.01) at ``tol``, and the loose
    probe at ``handoff_in.SYMMETRY_PROBE``: ``loose`` = the looser group (symbol, number, operations) when it has
    more operations, else None."""
    from mace.codes.crystal.handoff_in import SYMMETRY_PROBE
    types = _mark_types(structure)
    g = _group(structure, types, tol)
    probe = _group(structure, types, SYMMETRY_PROBE)
    loose = probe if probe["operations"] > g["operations"] else None
    return {"number": g["number"], "symbol": g["symbol"], "operations": g["operations"], "tolerance": tol,
            "loose": loose}


def without_moments(structure, tol: float = SYMPREC) -> Dict[str, Any]:
    """The group of the same cell with the elements as types (round 230 item 3)."""
    return _group(structure, [int(z) for z in structure.numbers], tol)
