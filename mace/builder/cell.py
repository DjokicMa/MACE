"""The cell builders of the code-neutral Builder (decision 47; BUILDER §1.1, §15.1): supercell, slab,
point defects, transform cell, symmetrize, and the pool's clean job. They lived in
``mace/gui/builders.py``, which re-exports every name of this module on first use (a lazy shim that
keeps ``file_details``), so the GUI, ``mace supercell`` and the MCP tools call these same functions.

Stateless structure builders (spec section 2.5, plan B1).

Each builder takes plain arrays (the cell's rows in Angstrom, fractional
coordinates, atomic numbers) and returns a new structure as plain arrays,
so it runs the same in a request thread and in a pool worker (pool.py),
where it reports progress and checks for cancellation through ``ctx``.
Nothing here writes a file or touches a session: the server turns a result
into a new document (a session, or a held view-only structure) or the
editor applies the matching in-place operation (editor.py).

The registry's cell kinds (``mace/builder/kinds/cell.py``) call these functions through the arrays
adapter (BK20, BK103); the estimates, the termination choices and the defect checks at the end are
theirs. An area module (BK4): numpy at module level; ``mace.gui.structures``/``settings``,
``mace.preopt``, ase and spglib inside functions (the ``mace.gui`` uses are layering debt for 1.2.0).
"""
from __future__ import annotations

import itertools
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from mace.builder.kinds import cell as _cell_kinds

BUILDER_AREA = True          # BK4: an area module (numpy at module level, everything else in functions)

#: the cell kinds' titles (their manifests'), for BK82's refusal of the plain ase and spglib imports (``_module``)
_TITLES = {k.id.split(".", 1)[1]: k.title for k in _cell_kinds.KINDS}       # the kinds' own (EFG-11)


def _module(name: str, title: str):
    """``name`` imported for the kind titled ``title`` through ``deps.load`` (BK82: a missing or broken package is
    that kind's refusal, never a traceback)."""
    from mace.builder import deps
    return deps.load(name, title)


class _NoCtx:
    """The ctx of a call that nobody follows (tests, inline previews)."""

    def progress(self, fraction: float, message: str = "", force: bool = False) -> None:
        pass

    def check(self) -> None:
        pass

    canceled = False


NOCTX = _NoCtx()


def result(cell, frac, numbers, pbc=(True, True, True), **info) -> Dict[str, Any]:
    out = {"cell": np.asarray(cell, float).reshape(3, 3), "frac": np.asarray(frac, float).reshape(-1, 3),
           "numbers": np.asarray(numbers, dtype=np.int64).ravel(), "pbc": [bool(p) for p in pbc]}
    out.update(info)
    return out


def identity(ctx=NOCTX, cell=None, frac=None, numbers=None, pbc=(True, True, True), delay_s: float = 0.0, **_):
    """Test hook (MACE_GUI_TEST_HOOKS): the source as it is, after a delay
    with progress, so the builder frame can be tested before any builder."""
    t0 = time.time()
    while time.time() - t0 < delay_s:
        ctx.check()
        ctx.progress((time.time() - t0) / max(delay_s, 1e-9), "copying")
        time.sleep(min(0.05, delay_s))
    return result(cell, frac, numbers, pbc, summary=f"{len(numbers)} atoms, unchanged")


# ---------------------------------------------------------------- supercell (T4)
MAX_ENTRY = 30


def check_matrix(matrix) -> np.ndarray:
    """A 3x3 integer matrix with a positive determinant (|m_ij| <= 30)."""
    try:
        m = np.asarray(matrix, dtype=float).reshape(3, 3)
    except (TypeError, ValueError):
        raise ValueError("the matrix is 3 rows of 3 integers")
    if not np.all(np.isfinite(m)) or np.any(np.abs(m - np.round(m)) > 1e-9):
        raise ValueError("the matrix holds integers only")
    m = np.round(m).astype(np.int64)
    if np.abs(m).max() > MAX_ENTRY:
        raise ValueError(f"Matrix entries are limited to ±{MAX_ENTRY}")
    det = int(round(np.linalg.det(m)))
    if det <= 0:
        raise ValueError("The matrix must have a positive determinant")
    return m


def lattice_points(m: np.ndarray, ctx=NOCTX) -> np.ndarray:
    """The integer vectors n (in the old cell) inside the supercell M (rows =
    the new vectors in old units): det(M) of them, lexicographic, z fastest,
    as ase's repeat orders a diagonal supercell's images."""
    det = int(round(np.linalg.det(m)))
    if np.count_nonzero(m - np.diag(np.diag(m))) == 0:
        d = np.diag(m)
        g = np.stack(np.meshgrid(np.arange(d[0]), np.arange(d[1]), np.arange(d[2]), indexing="ij"), -1).reshape(-1, 3)
        return g.astype(np.int64)
    corners = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)]) @ m
    lo, hi = corners.min(0), corners.max(0)
    inv = np.linalg.inv(m.astype(float))
    out = []
    xs = np.arange(lo[0], hi[0] + 1)
    for k, x in enumerate(xs):                 # one plane at a time: bounded memory, a cancel check per plane
        if k % 16 == 0:
            ctx.check()
            ctx.progress(0.6 * k / max(1, len(xs)), "enumerating lattice points")
        yz = np.stack(np.meshgrid(np.arange(lo[1], hi[1] + 1), np.arange(lo[2], hi[2] + 1), indexing="ij"), -1).reshape(-1, 2)
        pts = np.concatenate([np.full((len(yz), 1), x), yz], 1)
        f = pts @ inv
        keep = np.all((f > -1e-9) & (f < 1 - 1e-9), axis=1)
        out.append(pts[keep])
    pts = np.concatenate(out, 0) if out else np.zeros((0, 3), np.int64)
    if len(pts) != det:
        raise ValueError(f"found {len(pts)} lattice points for a determinant of {det}")
    return pts.astype(np.int64)


def check_periodic(m, pbc) -> None:
    """A slab or polymer repeats along its periodic directions only: M leaves
    each non-periodic vector as it is (1 on the diagonal, 0 beside it)."""
    pbc = [bool(p) for p in pbc]
    if not any(pbc):
        raise ValueError("A molecule has no periodic direction to repeat")
    m = np.asarray(m)
    names = "abc"
    along = " and ".join(names[i] for i in range(3) if pbc[i])
    for i in range(3):
        if pbc[i]:
            continue
        if m[i, i] != 1:
            raise ValueError(f"This structure is periodic along {along} only: n{i + 1} must be 1")
        if any(m[i, j] or m[j, i] for j in range(3) if j != i):
            raise ValueError(f"This structure is periodic along {along} only: the matrix must leave {names[i]} as it is "
                             f"(row and column {i + 1}: 1 on the diagonal, 0 elsewhere)")


def nonperiodic_repeats(m, pbc, vacuum=None):
    """(M, counts, spacing vectors) of a supercell of a slab, polymer or molecule (1.1.6):
    along a non-periodic direction the structure repeats only when M asks for more than
    one there (diagonal, nothing beside it) and ``vacuum`` gives that direction's
    spacing vector (Å, the GUI's active vacuum mode); M comes back with 1 there."""
    m = np.array(m, dtype=np.int64)
    pbc = [bool(p) for p in pbc]
    reps, vecs = [1, 1, 1], [None, None, None]
    if vacuum is None or all(pbc):
        return m, reps, vecs
    if not isinstance(vacuum, (list, tuple)) or len(vacuum) != 3:
        raise ValueError("vacuum: one spacing vector (or null) per lattice direction")
    for i in range(3):
        if pbc[i] or vacuum[i] is None:
            continue
        try:
            v = np.asarray(vacuum[i], float).reshape(3)
        except (TypeError, ValueError):
            raise ValueError(f"vacuum along {'abc'[i]}: a vector of three numbers (Å)")
        if not np.all(np.isfinite(v)) or not 0.1 <= float(np.linalg.norm(v)) <= 1000.0:
            raise ValueError(f"vacuum along {'abc'[i]}: a spacing of 0.1 to 1000 Å")
        if m[i, i] > 1 and not any(m[i, j] or m[j, i] for j in range(3) if j != i):
            reps[i], vecs[i] = int(m[i, i]), v
            m[i, i] = 1
    return m, reps, vecs


def check_supercell(m, pbc, vacuum=None):
    """check_periodic, after the non-periodic repeats a vacuum spacing allows."""
    mm, reps, _ = nonperiodic_repeats(m, pbc, vacuum)
    if all(pbc):
        return
    if not any(pbc) and any(r > 1 for r in reps) and np.array_equal(mm, np.eye(3, dtype=np.int64)):
        return                                  # a molecule repeated at the vacuum spacing
    check_periodic(mm, pbc)


def supercell(ctx=NOCTX, cell=None, frac=None, numbers=None, pbc=(True, True, True), matrix=None, vacuum=None, **_):
    """The supercell with new vectors M @ cell: every atom at every lattice
    point, image by image (atoms inside each image in their old order), new
    fractional coordinates wrapped into [0, 1) along the periodic directions
    (a slab or polymer repeats along those only; check_periodic). With
    ``vacuum`` (1.1.6) a multiple along a non-periodic direction repeats the
    whole structure there at that spacing vector (nonperiodic_repeats)."""
    m = check_matrix(matrix)
    if not all(pbc):
        check_supercell(m, pbc, vacuum)
    m, reps, vecs = nonperiodic_repeats(m, pbc, vacuum)
    cell = np.asarray(cell, float).reshape(3, 3)
    frac = np.asarray(frac, float).reshape(-1, 3)
    for k in range(3):
        if vecs[k] is None:
            continue
        # the spacing must clear the structure along the axis's normal (a reversed or short one stacks copies on it)
        nu = np.cross(cell[(k + 1) % 3], cell[(k + 2) % 3])
        nu = nu / np.linalg.norm(nu) * (1.0 if float(nu @ cell[k]) >= 0 else -1.0)
        h = frac @ cell @ nu
        if float(vecs[k] @ nu) <= float(np.ptp(h)) + 1e-6:
            raise ValueError(f"vacuum along {'abc'[k]}: the spacing ({float(vecs[k] @ nu):.2f} Å across) does not clear "
                             f"the structure ({float(np.ptp(h)):.2f} Å thick); the copies would overlap")
    numbers = np.asarray(numbers, dtype=np.int64)
    pts = lattice_points(m, ctx)
    ctx.progress(0.6, "building coordinates")
    inv = np.linalg.inv(m.astype(float))
    n_img, n_at = len(pts), len(frac)
    new = np.empty((n_img * n_at, 3))
    step = max(1, 200000 // max(1, n_at))
    for i0 in range(0, n_img, step):
        ctx.check()
        blk = pts[i0:i0 + step]
        new[i0 * n_at:(i0 + len(blk)) * n_at] = ((blk[:, None, :] + frac[None, :, :]) @ inv).reshape(-1, 3)
        ctx.progress(0.6 + 0.3 * min(1.0, (i0 + len(blk)) / n_img), "building coordinates")
    per = np.array([bool(p) for p in pbc])
    w = new[:, per]
    w -= np.floor(w + 1e-12)
    w[np.abs(w - 1.0) < 1e-12] = 0.0
    new[:, per] = w
    new_cell, nums = m @ cell, np.tile(numbers, n_img)
    n_rep = int(np.prod(reps))
    if n_rep > 1:
        cart = new @ new_cell
        offs = [sum(r[k] * vecs[k] for k in range(3) if vecs[k] is not None) if any(r) else np.zeros(3)
                for r in itertools.product(*(range(c) for c in reps))]
        cart = np.concatenate([cart + o for o in offs])
        nums = np.tile(nums, n_rep)
        new_cell = new_cell.copy()
        for k in range(3):
            if vecs[k] is not None:
                new_cell[k] = new_cell[k] + (reps[k] - 1) * vecs[k]
        new = np.linalg.solve(new_cell.T, cart.T).T
    full = m.copy()
    for k in range(3):
        full[k, k] *= reps[k]
    out = result(new_cell, new, nums, pbc, summary=f"{n_img * n_at * n_rep} atoms ({n_img * n_rep} × {n_at})")
    out["info"] = {"det": n_img * n_rep, "matrix": full.tolist(), "repeats": reps,
                   "spacing": [None if v is None else np.asarray(v, float).tolist() for v in vecs]}
    ctx.progress(0.9, "packing")
    return out


def symmetry_of(ctx=NOCTX, cell=None, frac=None, numbers=None, pbc=(True, True, True), symprec: float = 1e-3, **_):
    """spglib on a big built structure ("Compute now", a pool task)."""
    from mace.gui import structures
    ctx.progress(0.1, "spglib")
    sym = structures.symmetry(np.asarray(cell, float), np.asarray(frac, float), [int(z) for z in numbers], pbc, symprec=symprec)
    ctx.progress(1.0, "done")
    return {"symmetry": sym}


# ---------------------------------------------------------------- slab (T5)
PLANE_TOL = 0.15          # atoms within this height (Å) on the surface normal form one atomic plane


def check_hkl(hkl):
    try:
        h = [float(x) for x in hkl]
    except (TypeError, ValueError):
        raise ValueError("h k l are three whole numbers")
    if len(h) != 3 or any(abs(x - round(x)) > 1e-9 for x in h):
        raise ValueError("h k l are three whole numbers")
    h = tuple(int(round(x)) for x in h)
    if h == (0, 0, 0):
        raise ValueError("h k l can't all be zero")
    if max(abs(x) for x in h) > 12:
        raise ValueError("h k l are limited to ±12")
    return h


def _bulk(cell, frac, numbers):
    Atoms = _module("ase", _TITLES["slab"]).Atoms
    return Atoms(numbers=[int(z) for z in numbers], cell=np.asarray(cell, float).reshape(3, 3),
                 scaled_positions=np.asarray(frac, float).reshape(-1, 3), pbc=True)


def _planes(heights, tol=PLANE_TOL):
    order = np.argsort(heights, kind="stable")
    groups = []
    for i in order:
        if groups and heights[i] - heights[groups[-1][-1]] < tol:
            groups[-1].append(int(i))
        else:
            groups.append([int(i)])
    return groups


def _formula(numbers) -> str:
    """A cell's full formula in ase's "metal" order (mace.utils.formula)."""
    chemical_symbols = _module("ase.data", _TITLES["slab"]).chemical_symbols
    from mace.utils.formula import count_symbols, format_formula
    return format_formula(count_symbols(chemical_symbols[int(z)] for z in numbers), "metal")


def _plane_name(formula: str) -> str:
    """A plane's composition as a reader names its termination: "Mg2O2" -> "MgO", "O4" -> "O"."""
    from mace.utils.formula import parse_formula, reduced_formula
    counts = parse_formula(formula)
    return reduced_formula(counts, "metal")[0] if counts else formula


def _surface_cells(bulk, hkl, n):
    import warnings
    surface = _module("ase.build", _TITLES["slab"]).surface
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return surface(bulk, hkl, n, vacuum=None)


def _plane_info(s):
    """The atomic planes of a surface cell stack, bottom to top: (normal,
    heights, groups, signature per plane: composition and the gap below)."""
    a, b = s.cell[0], s.cell[1]
    nrm = np.cross(a, b)
    nrm /= np.linalg.norm(nrm)
    h = s.positions @ nrm
    groups = _planes(h)
    mean = [float(np.mean(h[g])) for g in groups]
    sigs = []
    for k, g in enumerate(groups):
        gap = round(mean[k] - mean[k - 1], 2) if k else None
        sigs.append((_formula(s.numbers[g]), gap))
    return nrm, h, groups, mean, sigs


def slab_terminations(cell, frac, numbers, hkl):
    """The distinct terminations of the (hkl) surface: one per kind of top
    plane over one period of the plane stack (its composition, and the gap to
    the plane under it, which tells a Si(111) bilayer's two cuts apart)."""
    bulk = _bulk(cell, frac, numbers)
    one = _surface_cells(bulk, hkl, 1)
    period = len(_plane_info(one)[2])
    s = _surface_cells(bulk, hkl, 3)
    nrm, h, groups, mean, sigs = _plane_info(s)
    mid = list(range(period, 2 * period))            # the middle cell: each plane has its real neighbors
    seen, out = {}, []
    for k in reversed(mid):
        if sigs[k] in seen:
            continue
        seen[sigs[k]] = len(out)
        g = groups[k]
        inv = np.linalg.inv(np.array([s.cell[0], s.cell[1], nrm]).T)     # ase leaves c at zero without vacuum
        f = (inv @ s.positions[g].T).T
        out.append({"index": len(out), "formula": sigs[k][0], "name": _plane_name(sigs[k][0]), "gap_below": sigs[k][1],
                    "atoms_per_plane": len(g), "thumb": {"frac": np.round(f[:, :2] % 1.0, 4).tolist(),
                                                         "numbers": [int(z) for z in s.numbers[g]],
                                                         "ab": [s.cell[0][:2].tolist(), s.cell[1][:2].tolist()]}})
    return {"terminations": out, "period": period, "atoms_per_cell": len(one),
            "spacing": float(np.mean(np.diff(mean[period:2 * period + 1]))) if period else 0.0}


def slab(ctx=NOCTX, cell=None, frac=None, numbers=None, pbc=(True, True, True), hkl=(0, 0, 1), layers=5, vacuum=15.0,
         termination=0, symmetric=False, center=True, **_):
    """A slab of ``layers`` atomic planes cut from the bulk along (hkl), its
    top plane the chosen termination, with ``vacuum`` Å between periodic
    images along c (c normal to the slab). Symmetric: the fewest planes >=
    layers whose bottom plane matches the top one."""
    hkl = check_hkl(hkl)
    layers = int(layers)
    if not 1 <= layers <= 200:
        raise ValueError("layers: 1 to 200")
    vacuum = float(vacuum)
    if not 0 <= vacuum <= 200:
        raise ValueError("vacuum: 0 to 200 Å")
    term = slab_terminations(cell, frac, numbers, hkl)
    if not term["terminations"]:
        raise ValueError("no atomic planes along this direction")
    termination = int(termination) % len(term["terminations"])
    want = term["terminations"][termination]
    ctx.progress(0.2, "cutting")
    bulk = _bulk(cell, frac, numbers)
    period = term["period"]
    n_cells = int(np.ceil((layers + 2 * period + 2) / period)) + 1
    s = _surface_cells(bulk, hkl, n_cells)
    ctx.check()
    nrm, h, groups, mean, sigs = _plane_info(s)
    sig_want = (want["formula"], want["gap_below"])
    # the topmost plane of that kind with real planes under it (the stack's own top may be cut short)
    tops = [k for k in range(len(groups) - 1, -1, -1) if sigs[k] == sig_want and k >= layers + period]
    if not tops:
        raise ValueError("this termination does not fit; try more layers")
    t = tops[0]
    L = layers
    if symmetric:
        for L in range(layers, layers + period + 1):
            if sigs[t - L + 1][0] == sigs[t][0]:
                break
        else:
            L = layers
    keep = [i for g in groups[t - L + 1:t + 1] for i in g]
    pos = s.positions[keep]
    hk = pos @ nrm
    bottom, top = float(hk.min()), float(hk.max())
    span = top - bottom
    new_cell = np.array([s.cell[0], s.cell[1], nrm * (span + vacuum)])
    shift = (bottom - (vacuum / 2 if center else 0.0))
    cart = pos - np.outer(np.full(len(pos), shift), nrm)
    f = np.linalg.solve(new_cell.T, cart.T).T
    f[:, :2] -= np.floor(f[:, :2] + 1e-12)
    ctx.progress(0.9, "done")
    nums = s.numbers[keep]
    order = np.lexsort((f[:, 1], f[:, 0], np.round(f[:, 2], 6)))        # bottom plane first
    out = result(new_cell, f[order], nums[order], (True, True, True),
                 summary=f"{L} layers, {len(keep)} atoms, {span:.3f} Å thick")
    out["info"] = {"hkl": list(hkl), "layers": L, "asked_layers": layers, "thickness": span, "c": span + vacuum,
                   "vacuum": vacuum, "termination": termination, "terminations": term["terminations"],
                   "spacing": term["spacing"], "top": want["formula"], "top_name": want["name"]}
    return out


def _slab_arrays(ctx=NOCTX, **kw):
    """The ``cell.slab`` kind's body (BUILDER BK19-BK20): slab()'s result with ``pbc`` (True, True, False),
    so the registry builds a 2D structure with no vector along the normal (CORE I3). slab() itself, which
    the GUI, ``mace supercell`` and the MCP tool call, keeps its 3D box (BK12)."""
    out = slab(ctx=ctx, **kw)
    out["pbc"] = [True, True, False]
    return out


_slab_arrays.__wrapped__ = slab          # its parameters are slab()'s (BK103 reads them)


# ---------------------------------------------------------------- point defects (T6)
INTERSTITIAL_MAX = 2000      # atoms: the interstitial search stops here
GRID_STEP = 0.25             # Å between grid points of the empty-space search
MIN_EMPTY = 1.0              # Å: a candidate is at least this far from every atom
MERGE = 0.5                  # Å: maxima closer than this are one candidate


def _dataset(cell, frac, numbers, symprec=1e-3, *, title):
    spglib = _module("spglib", title)
    from mace.codes.crystal.d12.spglib_compat import attribute_dataset
    return attribute_dataset(spglib.get_symmetry_dataset((np.asarray(cell, float), np.asarray(frac, float) % 1.0,
                                                          [int(z) for z in numbers]), symprec=symprec))


def defect_sites(ctx=NOCTX, cell=None, frac=None, numbers=None, symprec=1e-3, **_):
    """The symmetry-inequivalent atoms: {index (the representative), element,
    wyckoff, multiplicity (conventional cell), orbit (indices)}."""
    chemical_symbols = _module("ase.data", _TITLES["defect"]).chemical_symbols
    from mace.gui import structures
    numbers = [int(z) for z in numbers]
    sym = structures.symmetry(cell, frac, numbers, symprec=symprec)
    out = []
    if not sym.get("available"):
        for i, z in enumerate(numbers):
            out.append({"index": i, "element": chemical_symbols[z % 100 or z], "wyckoff": "a", "multiplicity": 1, "orbit": [i]})
        return {"sites": out, "group": None}
    eq = sym["equivalent_atoms"]
    for rep in sorted(set(eq)):
        orbit = [i for i, e in enumerate(eq) if e == rep]
        out.append({"index": rep, "element": chemical_symbols[numbers[rep] % 100 or numbers[rep]],
                    "wyckoff": sym["wyckoffs"][rep], "multiplicity": int(sym["multiplicity"][rep]), "orbit": orbit})
    return {"sites": out, "group": {"number": sym["number"], "international": sym["international"]}}


def _nearest_distance(cell, frac, points_frac, chunk=20000, ctx=NOCTX):
    """For each point (fractional), the minimum-image distance to the nearest atom."""
    cell = np.asarray(cell, float)
    atoms = (np.asarray(frac, float) % 1.0) @ cell
    shifts = np.array([[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)], float) @ cell
    images = (atoms[None, :, :] + shifts[:, None, :]).reshape(-1, 3)
    pts = (np.asarray(points_frac, float) % 1.0) @ cell
    try:
        from scipy.spatial import cKDTree
        return cKDTree(images).query(pts)[0]
    except ImportError:
        out = np.empty(len(pts))
        for i0 in range(0, len(pts), chunk):
            ctx.check()
            p = pts[i0:i0 + chunk]
            d2 = ((p[:, None, :] - images[None, :, :]) ** 2).sum(-1)
            out[i0:i0 + chunk] = np.sqrt(d2.min(1))
        return out


def interstitial_candidates(ctx=NOCTX, cell=None, frac=None, numbers=None, symprec=1e-3, step=GRID_STEP,
                            min_dist=MIN_EMPTY, merge=MERGE, **_):
    """Empty sites: the local maxima of the distance to the nearest atom on a
    periodic grid (spacing <= ``step`` Å), at least ``min_dist`` from every
    atom, merged within ``merge`` Å, one per symmetry orbit, each with its
    Wyckoff letter and multiplicity."""
    cell = np.asarray(cell, float).reshape(3, 3)
    frac = np.asarray(frac, float).reshape(-1, 3)
    if len(frac) > INTERSTITIAL_MAX:
        raise ValueError(f"Interstitial search is limited to {INTERSTITIAL_MAX} atoms; pick a position instead")
    lengths = np.linalg.norm(cell, axis=1)
    # multiples of 12: the grid holds 1/2, 1/3, 1/4 and 1/6, where special positions sit
    n = np.maximum(12, (np.ceil(lengths / step / 12) * 12).astype(int))
    g = np.stack(np.meshgrid(*[np.arange(k) / k for k in n], indexing="ij"), -1).reshape(-1, 3)
    ctx.progress(0.1, "distances on the grid")
    d = _nearest_distance(cell, frac, g, ctx=ctx).reshape(*n)
    ctx.check()
    ctx.progress(0.6, "local maxima")
    is_max = d >= min_dist
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            for dk in (-1, 0, 1):
                if di or dj or dk:
                    is_max &= d >= np.roll(d, (di, dj, dk), axis=(0, 1, 2)) - 1e-9
    idx = np.argwhere(is_max)
    cand = [(float(d[tuple(i)]), (i / n)) for i in idx]
    cand.sort(key=lambda x: -x[0])
    merged = []
    for dist, f in cand:                          # strongest first; neighbors within `merge` join it
        if any(np.linalg.norm(((f - m[1] + 0.5) % 1.0 - 0.5) @ cell) < merge for m in merged):
            continue
        merged.append((dist, f))
        if len(merged) > 200:
            break
    ctx.progress(0.8, "symmetry")
    ds = _dataset(cell, frac, numbers, symprec, title=_TITLES["defect"])
    if ds is not None:
        # each maximum onto its site's symmetry (the mean of its images under
        # the operations that keep it within 0.3 Å): 8c at 1/4 1/4 1/4, not a grid point near it
        snapped = []
        for dist, f in merged:
            g = np.asarray(f, float)
            for _ in range(3):
                imgs = np.einsum("kij,j->ki", np.asarray(ds.rotations), g) + np.asarray(ds.translations)
                diff = (imgs - g + 0.5) % 1.0 - 0.5
                near = np.linalg.norm(diff @ cell, axis=1) < 0.3
                g = (g + diff[near].mean(0)) % 1.0
            snapped.append((float(_nearest_distance(cell, frac, g[None, :])[0]), g))
        merged = snapped
    out, seen = [], []
    for dist, f in merged:
        if ds is not None:
            orbit = (np.einsum("kij,j->ki", np.asarray(ds.rotations), f) + np.asarray(ds.translations)) % 1.0
        else:
            orbit = f[None, :] % 1.0
        if any(min(np.linalg.norm(((o - s + 0.5) % 1.0 - 0.5) @ cell) for o in orbit) < merge for s in seen):
            continue
        uniq = []
        for o in orbit:
            if not any(np.linalg.norm(((o - u + 0.5) % 1.0 - 0.5) @ cell) < 1e-3 for u in uniq):
                uniq.append(o)
        seen.append(f)
        wy, mult = _wyckoff_of(cell, frac, numbers, np.array(uniq), symprec)
        out.append({"frac": [float(x) for x in f], "distance": dist, "wyckoff": wy, "multiplicity": mult or len(uniq),
                    "orbit_size": len(uniq)})
    ctx.progress(1.0, "done")
    return {"candidates": out, "grid": [int(x) for x in n]}


def _wyckoff_of(cell, frac, numbers, orbit, symprec):
    """The Wyckoff letter of an empty site: spglib on the structure plus
    dummy atoms on the site's whole orbit (so the group is the parent's)."""
    try:
        numbers = [int(z) for z in numbers]
        dummy = max(numbers) + 1
        orbit = np.asarray(orbit, float).reshape(-1, 3)
        from mace.gui import structures
        sym = structures.symmetry(cell, np.vstack([frac, orbit]), numbers + [dummy] * len(orbit), symprec=symprec)
        if not sym.get("available"):
            return "?", None
        return sym["wyckoffs"][-1], int(sym["multiplicity"][-1])
    except Exception:
        return "?", None


def _shortest(basis) -> float:
    """The shortest nonzero lattice vector of a basis (Niggli-reduced first;
    integer combinations within ±3 then hold it)."""
    spglib = _module("spglib", _TITLES["defect"])
    b = np.asarray(basis, float)
    red = spglib.niggli_reduce(b)
    r = np.asarray(red if red is not None else b, float)
    k = np.arange(-3, 4)
    g = np.stack(np.meshgrid(k, k, k, indexing="ij"), -1).reshape(-1, 3)
    g = g[np.any(g != 0, axis=1)]
    return float(np.linalg.norm(g @ r, axis=1).min())


def defect_supercell(cell=None, n_atoms=1, min_dist=10.0, search_matrices=False, ctx=NOCTX, **_):
    """The smallest supercell whose defect images are at least ``min_dist``
    apart (its shortest lattice vector): diagonal n1 n2 n3 from 1 to
    ceil(d / h_i) (h_i: the cell's height across face i), the fewest atoms
    first, then the most isotropic; with ``search_matrices``, integer
    matrices with |m_ij| <= 3 too, taken only when they need fewer atoms."""
    cell = np.asarray(cell, float).reshape(3, 3)
    vol = abs(np.linalg.det(cell))
    heights = [vol / np.linalg.norm(np.cross(cell[(i + 1) % 3], cell[(i + 2) % 3])) for i in range(3)]
    top = [max(1, int(np.ceil(min_dist / h))) for h in heights]
    best = None
    for n1 in range(1, top[0] + 1):
        for n2 in range(1, top[1] + 1):
            for n3 in range(1, top[2] + 1):
                m = np.diag([n1, n2, n3])
                det = n1 * n2 * n3
                if best is not None and det > best[0]:
                    continue
                s = _shortest(m @ cell)
                if s < min_dist - 1e-9:
                    continue
                lens = np.linalg.norm(m @ cell, axis=1)
                iso = float(lens.max() / lens.min())
                if best is None or (det, iso) < (best[0], best[1]):
                    best = (det, iso, m, s)
    if best is None:                               # the ceil bound always suffices; a guard
        m = np.diag(top)
        best = (int(np.prod(top)), 0.0, m, _shortest(m @ cell))
    if search_matrices and best[0] > 1:
        # integer matrices with |m_ij| <= 2 (5^9 of them, vectorized in chunks):
        # those with fewer atoms whose three rows are already long enough, then
        # the exact shortest vector of the fewest-atom ones first
        import itertools
        vals = np.arange(-2, 3)
        rows = np.array(list(itertools.product(vals, repeat=3)))                       # 125 candidate rows
        rl = np.linalg.norm(rows @ cell, axis=1)
        rows = rows[rl >= min_dist - 1e-9]
        combos = np.array([c for c in itertools.product((-1, 0, 1), repeat=3) if any(c)], float)
        found = []
        bc = np.array(list(itertools.product(range(len(rows)), repeat=2)))
        for i0 in range(len(rows)):
            ctx.check()
            if i0 % 8 == 0:
                ctx.progress(0.9 * i0 / max(1, len(rows)), "searching matrices")
            m = np.stack([np.broadcast_to(rows[i0], (len(bc), 3)), rows[bc[:, 0]], rows[bc[:, 1]]], 1)
            det = np.rint(np.linalg.det(m.astype(float))).astype(int)
            ok = (det > 0) & (det < best[0])
            if not ok.any():
                continue
            m, det = m[ok], det[ok]
            # every short combination of the three rows is a lattice vector too: all must reach d
            vec = np.einsum("cr,mrk->mck", combos, (m @ cell))
            ok = np.linalg.norm(vec, axis=2).min(1) >= min_dist - 1e-9
            for mm, dd in zip(m[ok], det[ok]):
                found.append((int(dd), mm))
        for dd, mm in sorted(found, key=lambda x: x[0]):
            if dd >= best[0]:
                break
            s = _shortest(mm @ cell)
            if s >= min_dist - 1e-9:
                lens = np.linalg.norm(mm @ cell, axis=1)
                best = (dd, float(lens.max() / lens.min()), mm, s)
                break
    det, iso, m, s = best
    return {"matrix": np.asarray(m, int).tolist(), "det": int(det), "atoms": int(det * n_atoms), "nearest": float(s),
            "diagonal": bool(np.count_nonzero(np.asarray(m) - np.diag(np.diag(m))) == 0)}


def make_defect(ctx=NOCTX, cell=None, frac=None, numbers=None, pbc=(True, True, True), kind="vacancy", site=0,
                element=None, position=None, matrix=None, **_):
    """One point defect in a supercell (matrix, the identity for none):
    vacancy (the site's atom removed), substitution or antisite (its element
    changed to ``element``), interstitial (an ``element`` atom added at
    ``position``, fractional in the source cell)."""
    atomic_numbers = _module("ase.data", _TITLES["defect"]).atomic_numbers
    cell = np.asarray(cell, float).reshape(3, 3)
    frac = np.asarray(frac, float).reshape(-1, 3)
    numbers = np.asarray(numbers, dtype=np.int64)
    m = check_matrix(matrix if matrix is not None else np.eye(3, dtype=int))
    sc = supercell(ctx, cell, frac, numbers, pbc, m.tolist())
    new_cell, f, z = sc["cell"], sc["frac"], sc["numbers"].copy()
    inv = np.linalg.inv(m.astype(float))
    pts = lattice_points(m)
    image0 = int(np.argmin(np.abs(pts).sum(1)))              # the image nearest the origin
    n_at = len(frac)
    nearest = _shortest(new_cell)
    if kind in ("vacancy", "substitution", "antisite"):
        site = int(site)
        if not 0 <= site < n_at:
            raise ValueError(f"no atom {site + 1}")
        k = image0 * n_at + site
        if kind == "vacancy":
            keep = np.ones(len(z), bool)
            keep[k] = False
            f, z = f[keep], z[keep]
            where = (frac[site] + pts[image0]) @ inv @ new_cell
        else:
            zz = atomic_numbers.get(str(element), 0) if not str(element).isdigit() else int(element)
            if not 1 <= zz <= 103:
                raise ValueError(f"{element!r} is not an element")
            if zz == (z[k] % 100 or z[k]):
                raise ValueError("Pick a different element")
            z[k] = zz
            where = f[k] @ new_cell
    elif kind == "interstitial":
        zz = atomic_numbers.get(str(element), 0)
        if not 1 <= zz <= 103:
            raise ValueError(f"{element!r} is not an element")
        try:
            p = np.asarray(position, float).reshape(3)
        except (TypeError, ValueError):
            raise ValueError("an interstitial needs a position (fractional x y z)")
        q = ((p + pts[image0]) @ inv) % 1.0
        d = _nearest_distance(new_cell, f, q[None, :])[0]
        if d < 0.5:
            raise ValueError(f"an atom already sits there ({d:.2f} Å away)")
        f = np.vstack([f, q])
        z = np.append(z, zz)
        where = q @ new_cell
    else:
        raise ValueError("kind is vacancy, substitution, interstitial or antisite")
    out = result(new_cell, f, z, pbc, summary=f"{kind} in a {len(z)}-atom cell")
    out["info"] = {"kind": kind, "matrix": m.tolist(), "det": int(len(pts)), "nearest_image": nearest,
                   "where": [float(x) for x in where]}
    return out


def defect_info(ctx=NOCTX, cell=None, frac=None, numbers=None, symprec=1e-3, min_dist=10.0, search_matrices=False,
                interstitial=False, **_):
    """The pool's half of /api/defect/info: the supercell search (with
    matrices) and the empty-site search on a big cell."""
    out = {"supercell": defect_supercell(cell, len(numbers), min_dist, search_matrices, ctx=ctx)}
    if interstitial:
        out.update(interstitial_candidates(ctx, cell, frac, numbers, symprec))
    return out


# ---------------------------------------------------------------- transform cell, symmetrize (T7)
SWEEP = [1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 5e-2, 1e-1]      # 13 stops, Å


#: Transform Cell's fourth choice (PB-SYM D-8, §3.5): another setting, origin or axes of the same group
SETTING_HELP = "Another setting, origin or axes of the same space group; keeps every atom where it is"
SETTING_HINT = "CRYSTAL decks are always written in the standard setting"
SETTING_RESET = "Tags, magnetic moments, constraints and atom names are reset."
SETTING_NOT_EXACT = "The symmetry is not exact at this tolerance. Symmetrize first."
SETTING_3D_ONLY = "Primitive, conventional and Niggli-reduced cells are for 3D structures"
SETTING_LOW_DIM = "Setting or origin is for 3D crystals and slabs"
SETTING_LAYER = "Standard setting and origin of the layer group"
SETTING_NO_LAYER = "layer group: needs spglib 2 or newer"
SETTING_LARGER = ("this cell is {times} times the conventional cell of {symbol}: the move would keep only the "
                  "smaller cell; change the setting first, then make the supercell")


def _setting_3d(cell, frac, numbers, value, symprec):
    """(matrix, shift, new cell, new fractions, new numbers, the source's name, the target's label and name) of
    the move of a 3D structure into the setting ``value`` of its own space group (mace.utils.setting.target_hall):
    spglib's (P, p) for that Hall entry, the shift alone tried first (spglib's P may only rename the axes),
    applied by mace.builder.crystal.change_cell (the Builder's one cell-changing path: the structure's own
    vectors recombined, nothing idealized); refused unless the new cell is then in that setting."""
    spglib = _module("spglib", _TITLES["standardize"])
    from mace.builder import crystal
    from mace.utils import setting
    ds = spglib.get_symmetry_dataset((cell, frac % 1.0, numbers), symprec=symprec)
    if ds is None:
        raise ValueError(SETTING_NOT_EXACT)
    number = int(ds.number)
    target = setting.target_hall(number, value)
    now = setting.setting_of(cell, frac, numbers, symprec)
    asked = spglib.get_symmetry_dataset((cell, frac % 1.0, numbers), symprec=symprec, hall_number=int(target))
    if asked is None:
        raise ValueError(SETTING_NOT_EXACT)
    P = np.array(asked.transformation_matrix, float)
    p = np.array(asked.origin_shift, float)
    shrinks = False
    for matrix, shift in _setting_moves(cell, ds, P, p, target, symprec):
        if now is not None and now.times > 1 and abs(np.linalg.det(matrix)) > 1.0 + 1e-6:
            shrinks = True                 # MACE never shrinks a larger cell on its own (editor.py's rule)
            continue
        try:
            lat, f, z = crystal.change_cell(cell, frac, numbers, matrix, shift, tol=symprec)
        except ValueError:
            continue
        got = setting.setting_of(lat, f, z, symprec, deck=target)
        if got is not None and got.kind in ("standard", "larger_cell"):
            return (crystal._rational(matrix), shift, lat, f, z, _setting_names(number, now),
                    setting.setting_label(number, target), setting.setting_name(number, target))
    if shrinks:
        raise ValueError(SETTING_LARGER.format(times=now.times, symbol=setting.type_symbol(number)))
    raise ValueError(SETTING_NOT_EXACT)


def _setting_moves(cell, ds, P, p, target, symprec):
    """The moves (matrix, shift) that put the cell's operations onto the target setting's, the least first: the
    shift alone before spglib's matrix (which may only rename the axes), and of the shifts that work the shortest
    (spglib's origin is any of the group's equivalent origins, which differ by halves and quarters of the cell:
    the least move keeps a structure already in the target as it is and makes A -> B -> A give A back)."""
    from mace.utils import setting
    ops = list(zip(ds.rotations, ds.translations))
    wanted = setting.operators(target)
    edge = float(np.linalg.norm(cell, axis=1).min())
    grid = np.array(list(itertools.product((0.0, 0.25, 0.5, 0.75), repeat=3)))
    out = []
    for matrix, base in ((np.eye(3), np.linalg.solve(P, p)), (P, p)):
        if abs(abs(np.linalg.det(matrix)) - 1.0) > 1e-6:
            # another volume (rhombohedral <-> hexagonal axes, a primitive -> a centered cell): the moved
            # operations lack the new cell's centering, so spglib's own move is tried as it is
            out.append((matrix, np.asarray(base, float) % 1.0))
            continue
        found = []
        for step in grid:
            s = (np.asarray(base, float) + step) % 1.0
            s[np.abs(s - 1.0) < 1e-9] = 0.0
            if setting.has_operators(setting._moved_ops(ops, matrix, s), wanted, symprec, edge):
                found.append((float(np.linalg.norm((s + 0.5) % 1.0 - 0.5)), tuple(np.round(s, 9)), s))
        out += [(matrix, s) for _n, _k, s in sorted(found, key=lambda x: (round(x[0], 9), x[1]))]
    return out


def _setting_names(number, now):
    """The source's setting as the list names it, or in words when it is none of the table's."""
    from mace.utils import setting
    if now is None:
        return "unknown"
    if now.kind in ("standard", "larger_cell"):
        return setting.setting_label(number, now.deck_hall)
    if now.hall is not None:
        return setting.setting_label(number, now.hall)
    return "origin shifted" if now.kind == "origin" else "non-standard axes"


def _setting_2d(cell, frac, numbers, value, symprec):
    """(matrix, shift, new cell, new fractions) of a slab moved onto CRYSTAL's axes and origin of its layer group
    (mace.utils.setting.layer_setting_of: the in-plane move, the normal and every z kept), applied rigidly by
    setting.carry (change_cell wraps z as well); the cell as it is when it is already on them."""
    from mace.utils import setting
    if str(value or "standard") != "standard":
        raise ValueError(setting.UNKNOWN_SETTING.format(value=value, number="the layer group", valid="standard"))
    if setting._layer_finder() is None:
        raise ValueError(SETTING_NO_LAYER)
    ls = setting.layer_setting_of(cell, frac, numbers, symprec)
    if ls is None or not ls.proved:
        raise ValueError(SETTING_NOT_EXACT)
    if ls.in_plane_standard:
        return np.eye(3), np.zeros(3), cell, frac
    m = None if ls.matrix is None else np.asarray(ls.matrix, float)
    if m is None or not (np.allclose(m[2], [0, 0, 1]) and np.allclose(m[:, 2], [0, 0, 1])):
        raise ValueError(SETTING_NOT_EXACT)
    shift = np.array([float(ls.shift[0]) % 1.0, float(ls.shift[1]) % 1.0, 0.0])
    lat, f = setting.carry(cell, frac, m, shift)
    f = np.array(f, float)
    f[:, :2] -= np.floor(f[:, :2])
    after = setting.layer_setting_of(lat, f, numbers, symprec)
    if after is None or not after.in_plane_standard:
        raise ValueError(SETTING_NOT_EXACT)
    return m, shift, lat, f


def move_to_setting(cell, frac, numbers, pbc=(True, True, True), setting="standard", symprec=1e-3):
    """The structure in another setting of its own group, nothing idealized: {cell, frac, numbers, info}; the
    one body of Transform Cell's Setting or origin (the New-tab build, the editor's in-place op, MCP, the CLI)."""
    from mace.builder import crystal
    from mace.utils import setting as S
    cell = np.asarray(cell, float).reshape(3, 3)
    frac = np.asarray(frac, float).reshape(-1, 3)
    numbers = [int(z) for z in numbers]
    symprec = _check_symprec(symprec)
    if all(pbc):
        m, s, lat, f, z, before, after, name = _setting_3d(cell, frac, numbers, setting, symprec)
    elif tuple(bool(x) for x in pbc) == (True, True, False):
        m, s, lat, f = _setting_2d(cell, frac, numbers, setting, symprec)
        z, before, after, name = numbers, "", SETTING_LAYER, SETTING_LAYER
    else:
        raise ValueError(SETTING_LOW_DIM)
    unchanged = np.allclose(m, np.eye(3)) and np.allclose(s, 0.0)
    info = {"kind": "setting", "setting": str(setting or "standard"), "from": before, "to": after, "name": name,
            "matrix": np.asarray(m, float).tolist(), "shift": np.asarray(s, float).tolist(),
            "change": "" if unchanged else crystal.cell_change(m, s).text,
            "words": "" if unchanged else S.change_text(m, s), "before": len(numbers), "after": len(z)}
    return {"cell": lat, "frac": f, "numbers": z, "info": info}


def standardize(ctx=NOCTX, cell=None, frac=None, numbers=None, pbc=(True, True, True), kind="primitive", symprec=1e-3,
                setting="standard", **_):
    """Transform Cell: spglib's primitive or conventional standard cell, or
    the Niggli-reduced cell with the atoms mapped into it, or (``setting``)
    the same structure in another setting, origin or axes of its group."""
    spglib = _module("spglib", _TITLES["standardize"])
    cell = np.asarray(cell, float).reshape(3, 3)
    frac = np.asarray(frac, float).reshape(-1, 3)
    numbers = [int(z) for z in numbers]
    if kind == "setting":
        moved = move_to_setting(cell, frac, numbers, pbc, setting, symprec)
        info = moved["info"]
        text = f"{info['from']} → {info['to']}" if info["change"] else f"already in {info['to']}"
        out = result(moved["cell"], moved["frac"], moved["numbers"], pbc, summary=text)
        out["info"] = {**info, "a_before": float(np.linalg.norm(cell[0])),
                       "a_after": float(np.linalg.norm(out["cell"][0]))}
        return out
    if kind in ("primitive", "conventional", "niggli") and not all(pbc):
        raise ValueError(SETTING_3D_ONLY)
    if kind in ("primitive", "conventional"):
        res = spglib.standardize_cell((cell, frac % 1.0, numbers), to_primitive=kind == "primitive", no_idealize=False,
                                      symprec=symprec)
        if res is None:
            raise ValueError(f"Couldn't standardize this cell at {symprec:g} Å")
        lat, pos, nums = res
        out = result(lat, pos, nums, pbc, summary=f"{len(numbers)} → {len(nums)} atoms")
    elif kind == "niggli":
        red = spglib.niggli_reduce(cell)
        if red is None:
            raise ValueError("spglib could not Niggli-reduce this cell")
        red = np.asarray(red, float)
        f = (frac @ cell) @ np.linalg.inv(red)
        f -= np.floor(f + 1e-12)
        out = result(red, f, numbers, pbc, summary=f"{len(numbers)} atoms, Niggli-reduced cell")
    else:
        raise ValueError("kind is primitive, conventional, niggli or setting")
    out["info"] = {"kind": kind, "before": len(numbers), "after": len(out["numbers"]),
                   "a_before": float(np.linalg.norm(cell[0])), "a_after": float(np.linalg.norm(out["cell"][0]))}
    return out


def _group(cell, frac, numbers, symprec):
    ds = _dataset(cell, frac, numbers, symprec, title=_TITLES["symmetrize"])
    return (None, None) if ds is None else (int(ds.number), str(ds.international))


def symmetrize_sweep(ctx=NOCTX, cell=None, frac=None, numbers=None, stops=None, **_):
    """The space group spglib finds at each tolerance (1e-5 to 0.1 Å)."""
    stops = list(stops or SWEEP)
    out = []
    for k, tol in enumerate(stops):
        ctx.check()
        ctx.progress(k / len(stops), f"{tol:g} Å")
        num, sym = _group(cell, frac, numbers, tol)
        out.append({"symprec": tol, "number": num, "international": sym,
                    "change": bool(out) and out[-1]["number"] != num})
    ctx.progress(1.0, "done")
    return {"sweep": out}


def symmetrize(ctx=NOCTX, cell=None, frac=None, numbers=None, pbc=(True, True, True), symprec=1e-3, **_):
    """Symmetrize: spglib's refined (conventional, idealized) cell at
    ``symprec``, as the editor's op_symmetrize makes it, and how far each atom
    moved: every original atom matched, by spglib's own transformation, to
    the nearest refined atom of its element (minimum image)."""
    spglib = _module("spglib", _TITLES["symmetrize"])
    cell = np.asarray(cell, float).reshape(3, 3)
    frac = np.asarray(frac, float).reshape(-1, 3)
    numbers = [int(z) for z in numbers]
    ds = _dataset(cell, frac, numbers, symprec, title=_TITLES["symmetrize"])
    if ds is None:
        raise ValueError(f"spglib found no symmetry at {symprec:g} Å; try a larger tolerance")
    res = spglib.standardize_cell((cell, frac % 1.0, numbers), to_primitive=False, no_idealize=False, symprec=symprec)
    if res is None:
        raise ValueError(f"Couldn't standardize this cell at {symprec:g} Å")
    lat, pos, nums = (np.asarray(x) for x in res)
    P, p = np.asarray(ds.transformation_matrix, float), np.asarray(ds.origin_shift, float)
    A_s = np.linalg.inv(P).T @ cell                      # the standard cell before idealizing
    xs = (frac @ P.T + p) % 1.0                          # each original atom in its fractional coordinates
    disp = np.empty(len(numbers))
    vec = np.zeros((len(numbers), 3))
    for i, (x, z) in enumerate(zip(xs, numbers)):
        same = pos[nums == z]
        if not len(same):
            disp[i] = 0.0
            continue
        d = ((same - x + 0.5) % 1.0 - 0.5) @ A_s           # Cartesian, in the original frame
        j = int(np.argmin(np.linalg.norm(d, axis=1)))
        vec[i] = d[j]
        disp[i] = float(np.linalg.norm(d[j]))
    out = result(lat, pos, nums, pbc, summary=f"{int(ds.number)} {ds.international}")
    out["info"] = {"number": int(ds.number), "international": str(ds.international), "symprec": symprec,
                   "max_shift": float(disp.max()) if len(disp) else 0.0,
                   "rms_shift": float(np.sqrt((disp ** 2).mean())) if len(disp) else 0.0,
                   "before": len(numbers), "after": int(len(nums)), "vectors": np.round(vec, 6).tolist()}
    return out


# ---------------------------------------------------------------- Clean geometry in the pool (T8)
def clean_job(ctx=NOCTX, cell=None, frac=None, numbers=None, pbc=(True, True, True), keep_symmetry=True,
              relax_cell=False, symprec=1e-3, time_limit=10.0, max_steps=2000, charge=0, uhf=0, method="springs",
              symmetrize_tol=None, fmax=None, threads=1, mlip_lease=None, bonds=None, bonds_held="shown", **_):
    """Clean geometry in a worker, through ``mace.preopt.core.preoptimize``
    (the CLI's ``mace preopt`` runs the same pipeline). For the springs the
    one hook (once per FIRE step) is, as before, the cancel check and the
    progress (steps or elapsed time, whichever is further along); a GFN-FF or
    ML run polls the pure cancel check and reports progress separately. The
    document's charge (and spin) travel with the job and are recorded in the
    report: the spring model ignores them, the other tiers need them. ``bonds``: the
    document's bond settings (structures.bond_rule), so the springs hold the bonds its
    viewer draws; ``bonds_held`` (Clean › Bonds held): that rule, the lenient one or none."""
    from ase import Atoms
    from mace.core.dimensionality import DIM_VACUUM_A
    from mace.preopt import core
    from mace.gui import settings as gui_settings, structures
    dim_vacuum = gui_settings.load().get("structure.dimVacuum")      # Settings › structure.dimVacuum
    atoms = Atoms(numbers=[int(z) for z in numbers], cell=np.asarray(cell, float), scaled_positions=np.asarray(frac, float),
                  pbc=[bool(p) for p in pbc])          # a slab, polymer or molecule keeps its periodicity (1.1.6)
    springs = method == "springs"
    r = core.preoptimize(atoms, method, charge=int(charge), uhf=int(uhf), keep_symmetry=bool(keep_symmetry),
                         symprec=max(float(symprec), 1e-5), symmetrize_tol=symmetrize_tol, relax_cell=bool(relax_cell),
                         fmax=fmax, steps=int(max_steps) if (springs or max_steps) else None,
                         time_limit=float(time_limit), threads=int(threads), canceled=lambda: ctx.canceled,
                         progress=lambda f, m: ctx.progress(f, m), mlip_lease=mlip_lease, route="gui",
                         bond_rule=structures.bond_rule(bonds), bonds_held=bonds_held,
                         vacuum_A=DIM_VACUUM_A if dim_vacuum is None else float(dim_vacuum))
    ctx.check()
    a = r.atoms
    out = result(a.cell.array, a.get_scaled_positions(wrap=False), a.numbers, pbc, summary="clean")
    out["report"] = {k: (float(v) if isinstance(v, (np.floating,)) else v) for k, v in (r.report or {}).items()}
    out["report"]["charge"], out["report"]["uhf"] = int(charge), int(uhf)
    import os
    out["report"]["worker_pid"], out["report"]["worker_nice"] = os.getpid(), os.nice(0)
    out["preopt"] = {"method_requested": r.method_requested, "method_ran": r.method_ran, "label": r.label_ran,
                     "attempts": r.attempts, "fell_back": r.fell_back, "summary": r.summary,
                     "warnings": r.warnings, "notes": r.notes, "provenance": core.provenance(r),
                     "citation": core.citation_text(r), "tier": {k: v for k, v in (r.tier_info or {}).items()
                                                                 if isinstance(v, (str, int, float, list, dict))},
                     "symmetrize": core.provenance(r)["symmetrize"], "nothing_to_clean": r.nothing_to_clean,
                     "params": {k: v for k, v in r.params.items() if isinstance(v, (str, int, float, bool, type(None)))}}
    return out


# ---------------------------------------------------------------- the registry's estimates, choices, checks
# BUILDER §15.1 and PB-X1b X1b-08: the one body of each estimate (arrays in, today's estimate dict out);
# mace/gui/server.py's _*_estimate functions are still their own copies until PB-A4 delegates to these
# bodies, and tests/test_bld_cell_shim.py pins the two equal on one fixture per estimate.
MAX_BUILD_ATOMS = 250000     # builds stop here: mace/gui/server.py's MAX_BUILD_ATOMS, defined again because an
#                              estimate imports no mace.gui module (BK15); kept equal to the server's copy by
#                              tests/test_bld_cell_shim.py


def _check_symprec(value) -> float:
    """A symmetry tolerance in Å, 1e-6 to 0.5, checked as mace.gui.editor.check_symprec checks it
    (the same texts; BK15). spglib crashes the whole process on a negative one."""
    try:
        s = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"tolerance {value!r} is not a number")
    if not (np.isfinite(s) and 1e-6 <= s <= 0.5):
        raise ValueError("tolerance must be between 1e-6 and 0.5 Å")
    return s


def _need_3d(pbc, what: str) -> None:
    if not all(pbc):
        raise ValueError(f"{what} are built from 3D cells")


def _supercell_estimate(cell=None, frac=None, numbers=None, pbc=(True, True, True), matrix=None, vacuum=None, **_):
    """The supercell's size before it is built: {n, cell, det}."""
    m = check_matrix(matrix)
    if not all(pbc):          # a slab or polymer: along its periodic directions (or at a vacuum spacing)
        check_supercell(m, pbc, vacuum)
    det = int(round(np.linalg.det(m)))
    n = det * len(numbers)
    if n > MAX_BUILD_ATOMS:
        raise ValueError(f"This makes {n:,} atoms; builds stop at {MAX_BUILD_ATOMS:,}")
    return {"n": n, "cell": (m @ np.asarray(cell, float).reshape(3, 3)).tolist(), "det": det}


def _slab_estimate(cell=None, frac=None, numbers=None, pbc=(True, True, True), hkl=(0, 0, 1), layers=5, vacuum=15.0,
                   symmetric=False, **_):
    """The slab's size before it is cut: {n, terminations, spacing}."""
    if not all(pbc):
        raise ValueError("Slabs are cut from 3D bulk cells")
    hkl, layers, vacuum = list(check_hkl(hkl)), int(layers), float(vacuum)
    if not 1 <= layers <= 200:
        raise ValueError("layers: 1 to 200")
    if not 0 <= vacuum <= 200:
        raise ValueError("vacuum: 0 to 200 Å")
    t = slab_terminations(cell, frac, numbers, hkl)
    per_plane = t["atoms_per_cell"] / max(1, t["period"])
    n = int(round(per_plane * (layers + (t["period"] if symmetric else 0))))
    if n > MAX_BUILD_ATOMS:
        raise ValueError(f"This makes about {n:,} atoms; builds stop at {MAX_BUILD_ATOMS:,}")
    return {"n": n, "terminations": t["terminations"], "spacing": t["spacing"]}


def _defect_problem(kind, site, element, numbers) -> str:
    """Why a defect's element can't be used, or "": a substitution, antisite or interstitial needs an
    element, and a substitution or antisite one other than its site's (``site`` 0-based, None when not
    known yet)."""
    if kind in ("substitution", "antisite", "interstitial") and not element:
        return "Pick an element"
    if kind in ("substitution", "antisite") and site is not None:
        chemical_symbols = _module("ase.data", _TITLES["defect"]).chemical_symbols
        z = int(numbers[site])
        if str(element) == chemical_symbols[z % 100 or z]:
            return "Pick a different element"
    return ""


def _defect_estimate(cell=None, frac=None, numbers=None, pbc=(True, True, True), kind="vacancy", site=0, element=None,
                     matrix=None, **_):
    """The defect supercell's size before it is built: {n, cell, det, nearest_image}."""
    _need_3d(pbc, "Defect supercells")
    kind = str(kind or "vacancy")
    if kind not in ("vacancy", "substitution", "interstitial", "antisite"):
        raise ValueError("kind is vacancy, substitution, interstitial or antisite")
    m = check_matrix(matrix if matrix is not None else [[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    site = int(site)
    if kind != "interstitial" and not 0 <= site < len(numbers):
        raise ValueError(f"no atom {site + 1}")
    problem = _defect_problem(kind, None if kind == "interstitial" else site, element, numbers)
    if problem:
        raise ValueError(problem)
    det = int(round(np.linalg.det(m)))
    n = det * len(numbers) + {"vacancy": -1, "interstitial": 1}.get(kind, 0)
    if n > MAX_BUILD_ATOMS:
        raise ValueError(f"This makes {n:,} atoms; builds stop at {MAX_BUILD_ATOMS:,}")
    sc = m @ np.asarray(cell, float).reshape(3, 3)
    return {"n": n, "cell": sc.tolist(), "det": det, "nearest_image": _shortest(sc)}


def _standardize_estimate(cell=None, frac=None, numbers=None, pbc=(True, True, True), kind="primitive", symprec=1e-3,
                          setting="standard", **_):
    """The transformed cell's size before it is built: {n, cell}, or {n} for a Niggli reduction."""
    spglib = _module("spglib", _TITLES["standardize"])
    kind = str(kind or "primitive")
    if kind == "setting":            # a rigid move of the cell given: as cheap to make as to estimate
        moved = move_to_setting(cell, frac, numbers, pbc, setting, symprec)
        return {"n": len(moved["numbers"]), "cell": np.asarray(moved["cell"]).tolist()}
    if kind in ("primitive", "conventional", "niggli") and not all(pbc):
        raise ValueError(SETTING_3D_ONLY)
    _need_3d(pbc, "Cell transforms")
    if kind not in ("primitive", "conventional", "niggli"):
        raise ValueError("kind is primitive, conventional, niggli or setting")
    if kind == "niggli":
        return {"n": len(numbers)}
    symprec = _check_symprec(symprec)
    res = spglib.standardize_cell((np.asarray(cell, float).reshape(3, 3), np.asarray(frac, float).reshape(-1, 3) % 1.0,
                                   [int(z) for z in numbers]), to_primitive=kind == "primitive", symprec=symprec)
    if res is None:
        raise ValueError(f"Couldn't standardize this cell at {symprec:g} Å")
    return {"n": len(res[2]), "cell": np.asarray(res[0]).tolist()}


def _symmetrize_estimate(cell=None, frac=None, numbers=None, pbc=(True, True, True), symprec=1e-3, **_):
    """The symmetrized (refined) cell's size before it is built: {n, cell}."""
    spglib = _module("spglib", _TITLES["symmetrize"])
    _need_3d(pbc, "Space groups")
    symprec = _check_symprec(symprec)
    res = spglib.standardize_cell((np.asarray(cell, float).reshape(3, 3), np.asarray(frac, float).reshape(-1, 3) % 1.0,
                                   [int(z) for z in numbers]), to_primitive=False, symprec=symprec)
    if res is None:
        raise ValueError(f"spglib found no symmetry at {symprec:g} Å; try a larger tolerance")
    return {"n": len(res[2]), "cell": np.asarray(res[0]).tolist()}


def _source_arrays(source) -> Dict[str, Any]:
    """A source Structure's arrays as the registry's arrays adapter passes them (BK20,
    ``Registry._call_arrays``): ``to_ase`` with the GUI box on non-periodic axes."""
    from mace.builder.base import GUI_BOX_VACUUM_A
    atoms = source.to_ase(vacuum=GUI_BOX_VACUUM_A)
    return {"cell": np.asarray(atoms.cell[:], float), "frac": atoms.get_scaled_positions(wrap=False),
            "numbers": np.asarray(atoms.numbers), "pbc": tuple(source.pbc)}


def _estimate(body, kind_id: str, source, values):
    """``body``'s estimate for a kind's (source, values) as an ``Estimate`` (BK15), the values passed
    as the kind function gets them (BK103)."""
    from mace.builder import arrays_kwargs, get
    from mace.builder.base import Estimate
    given = {k: v for k, v in dict(values or {}).items() if v is not None}
    est = body(**_source_arrays(source), **arrays_kwargs(get(kind_id).params, given, body))
    rows = est.get("cell")
    return Estimate(n_atoms=int(est["n"]),
                    cell=None if rows is None else tuple(tuple(float(x) for x in r) for r in rows))


def supercell_estimate(source, values):
    """cell.supercell's estimate: the atom count and the new cell."""
    return _estimate(_supercell_estimate, "cell.supercell", source, values)


def slab_estimate(source, values):
    """cell.slab's estimate: the atom count (the cell depends on the cut)."""
    return _estimate(_slab_estimate, "cell.slab", source, values)


def defect_estimate(source, values):
    """cell.defect's estimate: the atom count and the supercell."""
    return _estimate(_defect_estimate, "cell.defect", source, values)


def standardize_estimate(source, values):
    """cell.standardize's estimate: the atom count and the new cell (none for a Niggli reduction)."""
    return _estimate(_standardize_estimate, "cell.standardize", source, values)


def symmetrize_estimate(source, values):
    """cell.symmetrize's estimate: the atom count and the refined cell."""
    return _estimate(_symmetrize_estimate, "cell.symmetrize", source, values)


def termination_choices(values, ctx):
    """slab.termination's choices: one per entry of ``slab_terminations(...)["terminations"]``, valued by
    its index as text (a dynamic choice's values are text) and labeled by its plane name; none until a
    3D source and a valid (hkl) are known."""
    from mace.core.refusal import Choice
    source = getattr(ctx, "structure", None)
    if source is None or source.periodicity != 3:
        return []
    try:
        hkl = check_hkl((values or {}).get("slab.hkl") or (0, 0, 1))
    except ValueError:
        return []
    a = _source_arrays(source)
    t = slab_terminations(a["cell"], a["frac"], a["numbers"], hkl)
    return [Choice(str(e["index"]), e["name"], True) for e in t["terminations"]]


def setting_choices(values, ctx):
    """standardize.setting's choices: every setting of the source's space group (mace.utils.setting.setting_choices:
    "P n m a (standard)", "P b n m (cab)", "F d -3 m, origin choice 1"), valued by the names
    ``--standardize-setting`` takes; for a slab the one row of its layer group's standard setting; none for a
    chain or a molecule or a structure spglib finds no group for."""
    from mace.core.refusal import Choice
    from mace.utils import setting
    source = getattr(ctx, "structure", None)
    if source is None:
        return []
    if source.periodicity == 2:
        return [Choice("standard", SETTING_LAYER, True)]
    if source.periodicity != 3:
        return []
    a = _source_arrays(source)
    symprec = _check_symprec((values or {}).get("standardize.symprec") or 1e-3)
    spglib = _module("spglib", _TITLES["standardize"])
    ds = spglib.get_symmetry_dataset((a["cell"], a["frac"] % 1.0, [int(z) for z in a["numbers"]]), symprec=symprec)
    if ds is None:
        return []
    number = int(ds.number)
    return [Choice(v, label, True) for v, label in setting.setting_values(number)]


def check_defect_site(values, structure, ctx):
    """R-cell-1, defect.site's check: a vacancy, substitution or antisite needs a site."""
    from mace.core.refusal import Refusal
    kind = str(values.get("defect.kind") or "vacancy")
    if kind != "interstitial" and values.get("defect.site") is None:
        return [Refusal(f"{kind.capitalize()} needs a site", axis="defect.site", category="setting")]
    return []


def check_defect_position(values, structure, ctx):
    """R-cell-1, defect.position's check: an interstitial needs a position."""
    from mace.core.refusal import Refusal
    if values.get("defect.kind") == "interstitial" and values.get("defect.position") is None:
        return [Refusal("An interstitial needs a position", axis="defect.position", category="setting")]
    return []


def check_defect_element(values, structure, ctx):
    """R-cell-4 and R-cell-2, defect.element's check: "Pick an element" when it is needed, "Pick a
    different element" when a substitution or antisite keeps its site's (``_defect_problem``)."""
    from mace.core.refusal import Refusal
    kind = str(values.get("defect.kind") or "vacancy")
    element, site = values.get("defect.element"), values.get("defect.site")
    numbers = getattr(structure, "numbers", None)
    i = int(site[0]) if site else None
    if i is not None and (numbers is None or not 0 <= i < len(numbers)):
        i = None
    problem = _defect_problem(kind, i, str(element[0]) if element else None, numbers)
    return [Refusal(problem, axis="defect.element", category="setting")] if problem else []
