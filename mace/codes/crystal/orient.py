"""The cell CRYSTAL's SLAB, POLYMER and MOLECULE decks need, by a rigid motion only (moved from
``mace.gui.structures`` in MACE 1.2.0, which re-exports every name here, so the old imports keep working).

CRYSTAL's writer (``mace convert``) takes a molecule's positions as fraction x (a, b, c), a slab's heights as
c x z and a chain along a; ``standardize_for_dim`` turns any other cell into one it takes as it is. GUI Setup
and ``mace convert`` call the same function. The vacuum test is ``mace.core.dimensionality.detect``. numpy is
imported inside the functions (CODES L6: a module of mace/codes imports alone).
"""
from __future__ import annotations

from typing import Any, Dict, Optional

__all__ = ["DIM_GAP", "OrientError", "standardize_for_dim"]

DIM_GAP = 8.0          # Å of box margin Setup gives a molecule, slab or polymer (Settings › structure.vacuumGap);
                       # the vacuum test is `core.dimensionality.detect`


class OrientError(ValueError):
    pass


def _rotation_to(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The rotation taking a to x and the a-b plane to x-y (b in the +y half)."""
    import numpy as np
    e1 = a / np.linalg.norm(a)
    n = np.cross(a, b)
    if np.linalg.norm(n) < 1e-9:
        raise OrientError("the two periodic vectors are parallel")
    e3 = n / np.linalg.norm(n)
    e2 = np.cross(e3, e1)
    return np.vstack([e1, e2, e3])          # rows: new x, y, z in old coordinates


def _unwrap_through_vacuum(cell: np.ndarray, cart: np.ndarray, axes) -> np.ndarray:
    """The atoms of a periodic cell made whole along ``axes`` (lattice indices): along
    each, the widest empty gap between atoms becomes the cell boundary, so a molecule
    (or a chain's cross-section) stored wrapped across a face is in one piece again.
    Lattice translations only: every periodic image is the same structure."""
    import numpy as np
    if len(cart) == 0:
        return cart
    frac = np.linalg.solve(cell.T, cart.T).T
    for i in axes:
        f = np.mod(frac[:, i], 1.0)
        order = np.sort(f)
        gaps = np.diff(np.concatenate([order, [order[0] + 1.0]]))
        k = int(np.argmax(gaps))
        cut = order[k]
        # atoms above the widest gap's lower edge move down by one period: the gap is now at the face
        frac[:, i] = np.where(f > cut + 1e-12, f - 1.0, f) if k < len(order) - 1 else f
    return frac @ cell


def _vacuum_axes(cell: np.ndarray, cart: np.ndarray, numbers, vacuum_A: Optional[float]):
    """The lattice indices with vacuum: ``core.dimensionality.detect`` (at least ``vacuum_A`` Å, None: 5, of empty
    space between atom surfaces, with the covalent radii ``mace preopt`` uses)."""
    from mace.core.dimensionality import DIM_VACUUM_A, detect
    from mace.preopt.structure_util import _covalent
    flags = detect(cell, cart, _covalent(numbers), DIM_VACUUM_A if vacuum_A is None else vacuum_A)
    return [i for i in range(3) if not flags[i]]


def standardize_for_dim(numbers, cart, cell, pbc, dim: str, gap: float = DIM_GAP,
                        vacuum_A: Optional[float] = None, unwrap=None) -> Dict[str, Any]:
    """The cell and positions the CLI's coordinate writer handles for a SLAB,
    POLYMER or MOLECULE deck, by a rigid motion only (every distance kept):

    * MOLECULE: the Cartesian positions centered in an orthogonal cube of side
      (largest extent + 2 x gap), so fractional x a = Cartesian x;
    * SLAB: the two periodic vectors become a, b with a along x and the plane in
      x-y, and c is rebuilt perpendicular to it (thickness + gap), so CRYSTAL's
      Cartesian z is the true one;
    * POLYMER: the periodic vector becomes a along x, b and c orthogonal to it and
      to each other (extent + gap).

    The periodic vectors are the ones ``pbc`` marks, else (a 3D cell) the ones
    without vacuum; a cell whose vacuum is not along one (SLAB) or two (POLYMER)
    of its vectors is refused. ``unwrap``: (cell, cart, non-periodic axes) -> cart, how a MOLECULE's or POLYMER's
    atoms stored across a face are made whole (default ``_unwrap_through_vacuum``; Setup's rejoin setting passes
    ``core.whole``'s). Returns {cell, cart, moved, note}."""
    import numpy as np
    numbers = [int(n) for n in numbers]
    cart = np.asarray(cart, float).reshape(-1, 3)
    cell = np.asarray(cell, float)
    dim = str(dim).upper()
    if dim == "CRYSTAL":
        return {"cell": cell, "cart": cart, "moved": False, "note": ""}
    if dim == "MOLECULE":
        if all(pbc) and abs(np.linalg.det(cell)) > 1e-9:
            # a molecule in a periodic box (a CIF) may be stored wrapped across the box's faces
            cart = (unwrap or _unwrap_through_vacuum)(cell, cart, range(3))
        span = np.ptp(cart, axis=0) if len(cart) else np.zeros(3)
        side = float(max(span.max(), 1.0) + 2 * gap)
        box = np.eye(3) * side
        center = (cart.max(axis=0) + cart.min(axis=0)) / 2 if len(cart) else np.zeros(3)
        new = cart - center + side / 2
        moved = not (np.allclose(cell, box, atol=1e-6) and np.allclose(new, cart, atol=1e-6))
        return {"cell": box, "cart": new, "moved": bool(moved), "note": f"Molecule centered in a {side:.1f} Å cubic box"}
    want = 2 if dim == "SLAB" else 1
    per = [i for i in range(3) if pbc[i]] if not all(pbc) else None
    if per is None:
        vac = _vacuum_axes(cell, cart, numbers, vacuum_A)
        if len(vac) != 3 - want:
            if dim == "SLAB":
                raise OrientError("MACE cannot orient this cell for a SLAB deck: the vacuum is not along one cell vector. "
                                  "Rotate the cell so the vacuum is along c, or cut the slab with SLABCUT from the bulk.")
            raise OrientError("MACE cannot orient this cell for a POLYMER deck: the chain must run along one cell vector, "
                              "with vacuum along the other two.")
        per = [i for i in range(3) if i not in vac]
    if len(per) != want:
        raise OrientError(f"a {dim} needs {want} periodic direction{'s' if want > 1 else ''}, this structure has {len(per)}")
    if dim == "SLAB":
        a, b = cell[per[0]], cell[per[1]]
        if np.dot(np.cross(a, b), cell[3 - per[0] - per[1]]) < 0 and all(pbc):
            a, b = b, a                    # keep the deck right-handed with c up
        R = _rotation_to(a, b)
        new = cart @ R.T
        A, B = R @ a, R @ b
        # one layer: unwrap along z through the vacuum, so the slab is in one piece
        z = new[:, 2]
        thick = float(np.ptp(z)) if len(z) else 0.0
        if all(pbc):
            old_c = cell[3 - per[0] - per[1]]
            h = float(np.dot(R @ old_c, [0, 0, 1]))
            if abs(h) > 1e-9 and thick > abs(h) - gap:
                # the layer straddles the cell boundary: move atoms by the old c to one side of the vacuum
                f = np.mod((z - z.min()) / abs(h), 1.0)
                order = np.sort(f)
                gaps = np.diff(np.concatenate([order, [order[0] + 1]]))
                cut = order[int(np.argmax(gaps))]
                shift = np.where(f > cut + 1e-9, -1.0, 0.0) * np.sign(h)
                new = new + np.outer(shift, R @ old_c)
                thick = float(np.ptp(new[:, 2]))
        c_len = thick + gap
        newcell = np.vstack([A, B, [0.0, 0.0, c_len]])
        new[:, 2] += -new[:, 2].min() + gap / 2
        return {"cell": newcell, "cart": new, "moved": True,
                "note": f"Oriented for CRYSTAL: vacuum along z, c = {c_len:.2f} Å perpendicular to the layer"}
    # POLYMER
    if all(pbc):
        # the chain may be stored wrapped across the faces of its vacuum directions
        cart = (unwrap or _unwrap_through_vacuum)(cell, cart, [i for i in range(3) if i not in per])
    p = cell[per[0]]
    other = cell[(per[0] + 1) % 3]
    if np.linalg.norm(np.cross(p, other)) < 1e-9:
        other = np.array([0.0, 0.0, 1.0]) if abs(p[2]) < 0.9 * np.linalg.norm(p) else np.array([0.0, 1.0, 0.0])
    R = _rotation_to(p, other)
    new = cart @ R.T
    span = np.ptp(new[:, 1:], axis=0) if len(new) else np.zeros(2)
    b_len, c_len = float(span[0] + gap), float(span[1] + gap)
    new[:, 0] -= new[:, 0].min()              # the chain starts at x = 0 (a whole number of periods: a rigid shift)
    new[:, 1] += -new[:, 1].min() + gap / 2
    new[:, 2] += -new[:, 2].min() + gap / 2
    newcell = np.array([[np.linalg.norm(p), 0, 0], [0, b_len, 0], [0, 0, c_len]])
    return {"cell": newcell, "cart": new, "moved": True,
            "note": f"Oriented for CRYSTAL: the chain along x, b and c orthogonal ({b_len:.1f}, {c_len:.1f} Å)"}
