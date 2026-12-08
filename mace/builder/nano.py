"""The nanostructure builders of the code-neutral Builder (BUILDER §15.7, PB-N2): nanotubes, graphene
nanoribbons, nanowires cut from a bulk crystal, Wulff nanoparticles and clusters, all through ASE.

Every result goes to MACE's canonical frame with its periodicity passed explicitly (CORE I1-I3): a tube,
ribbon or wire is 1D along +x (``Structure.from_ase``/``from_cell`` rotate ASE's z axis onto x and record the
rotation), a particle or cluster is 0D, and no vacuum is passed to ASE or stored. Each kind's atom count is
known before ASE builds anything (closed forms; the decahedron by an integer count of ASE's own site loop;
the wire by its count per period), so nothing above ``cell.MAX_BUILD_ATOMS`` is ever built. The Wulff
particle is the one exception: ASE rounds its target size, so its estimate is the build itself (bounded by
``wulff.size`` <= 20,000).

An area module (BK4): numpy, ``mace.core`` and ``mace.builder`` at module level; ASE inside functions.
"""
from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from mace.builder import deps
from mace.builder.base import GUI_BOX_VACUUM_A, NOCTX, Built, Estimate
from mace.builder.cell import MAX_BUILD_ATOMS, check_hkl
from mace.builder.kinds import nano as _nano_kinds
from mace.core.refusal import Refusal, RefusedError
from mace.core.structure import Structure

BUILDER_AREA = True          # BK4: an area module (numpy at module level, ASE inside functions)

# --- refusals (BK104; CODES R-1: one sentence, no trailing period) ---------------------------------------
R_NANO_2 = "The wire's radius leaves no atom"
R_NANO_3 = _nano_kinds.WULFF_ENERGY     # the GUI's hint too (the kind's one_of): one sentence, one source
R_NANO_4 = "ASE has no {structure} lattice constant for {element}; give {key}"
R_NANO_5 = "ASE builds tubes of up to 6,000 atoms per unit cell; ({n}, {m}) needs {k:,}"
R_NANO_6 = "ASE's Wulff construction needs surface energies within a factor of {limit:g}; these differ by {ratio:.3g}"
R_NANO_7 = "Surface energies must be positive; {key} is {value:g}"
CUTOFF_TEXT = "An octahedron of edge length {length} takes a corner cut of at most {max}"
#: the size refusal, word for word cell.py's message (an f-string there, `_supercell_estimate`), pinned equal
#: by tests/test_bld_nano.py
SIZE_TEXT = "This makes {n:,} atoms; builds stop at {max:,}"

#: ASE's own limit: ase/build/tube.py sets nk = 6000 and raises "parameter nk is too small!" when a unit
#: cell has more atoms (ASE 3.25.0 and 3.29.0; PB-N2 decision 1)
TUBE_CELL_MAX = 6000
#: the largest max/min ratio of the Wulff surface energies: ASE fails only from ratio 10 on PB-N2's step-0 grid,
#: and ratio 2 keeps the worst inline build at 3.1 s at size 20,000 (ratio 5 passes 20 s);
#: tests/test_bld_nano.py::test_wulff_ratio_bound cites both sweeps (PB-N2 decision 2 and the follow-up decision)
WULFF_RATIO_MAX = 2.0
WULFF_FAMILIES = (("wulff.e100", (1, 0, 0)), ("wulff.e110", (1, 1, 0)), ("wulff.e111", (1, 1, 1)))

#: the kinds' titles (their manifests'), for BK82's refusal of ASE's plain imports (``deps.load``)
_TITLES = {k.id.split(".", 1)[1]: k.title for k in _nano_kinds.KINDS}       # the kinds' own (EFG-11)

_AXIS_EPS = 1e-9             # periods: the wire's window along its axis is [-eps, length - eps)
_RADIUS_EPS = 1e-8           # Å added to the wire's radius


# --- shared helpers --------------------------------------------------------------------------------------

def _values(kind_id: str, values: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """The kind's spec defaults, overlaid with the given values that are not None (an estimate may be
    asked with only some values; the kind function gets the resolved visible ones)."""
    from mace.builder.kinds.nano import KINDS
    kind = next(k for k in KINDS if k.id == kind_id)
    out = {s.key: s.default for s in kind.params}
    out.update({k: v for k, v in dict(values or {}).items() if v is not None})
    return out


def _symbol(value: Any) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    items = list(value)
    return str(items[0]) if items else None


def _refuse(reason: str, *, axis: str = "", category: str = "input", value: Any = None) -> RefusedError:
    return RefusedError([Refusal(reason, axis=axis, category=category, value=value)])


def check_size(n: int) -> int:
    """``n`` when it is within ``MAX_BUILD_ATOMS``; else the size refusal (raised before anything is built)."""
    if n > MAX_BUILD_ATOMS:
        raise _refuse(SIZE_TEXT.format(n=n, max=MAX_BUILD_ATOMS))
    return n


def _formula(numbers: Sequence[int], title: str) -> str:
    chemical_symbols = deps.load("ase.data", title).chemical_symbols
    counts: Dict[str, int] = {}
    for z in numbers:
        counts[chemical_symbols[int(z)]] = counts.get(chemical_symbols[int(z)], 0) + 1
    return "".join(f"{el}{n if n > 1 else ''}" for el, n in sorted(counts.items()))


def _summary(structure: Structure, title: str) -> str:
    n = len(structure.numbers)
    text = f"{_formula(structure.numbers, title)}, {n:,} atoms"
    if structure.periodicity == 1:
        text += f", period {structure.lattice[0][0]:.3f} Å"
    return text


def _box(positions: np.ndarray, period: Optional[float] = None) -> Tuple[Tuple[float, float, float], ...]:
    """The outline cell (BK15): the 1D period along x, and on each non-periodic axis the extent plus
    ``GUI_BOX_VACUUM_A`` (the box ``Structure.to_ase(vacuum=GUI_BOX_VACUUM_A)`` makes, BK20)."""
    pos = np.asarray(positions, float).reshape(-1, 3)
    ext = (pos.max(axis=0) - pos.min(axis=0)) if len(pos) else np.zeros(3)
    sides = [float(ext[i]) + GUI_BOX_VACUUM_A for i in range(3)]
    if period is not None:
        sides[0] = float(period)
    return ((sides[0], 0.0, 0.0), (0.0, sides[1], 0.0), (0.0, 0.0, sides[2]))


def _reference(element: str, structure: str, key: str) -> float:
    """ASE's reference lattice constant of ``element`` for ``structure``; R-nano-4 when ASE has none for
    that lattice (the rule ``ase.cluster.wulff_construction`` applies; PB-N2 decision 3)."""
    data = deps.load("ase.data", _TITLES["cluster" if key.startswith("cluster.") else "wulff"])
    atomic_numbers, reference_states = data.atomic_numbers, data.reference_states
    ref = reference_states[atomic_numbers[element]]
    if not ref or ref.get("symmetry") != structure or "a" not in ref:
        raise _refuse(R_NANO_4.format(structure=structure, element=element, key=key), axis=key, category="setting")
    return float(ref["a"])


# --- nano.tube ------------------------------------------------------------------------------------------

def tube_cell_count(n: int, m: int) -> int:
    """Atoms in one unit cell of the (n, m) tube: 2 × 2(n² + nm + m²)/d_R hexagons' worth, d_R =
    gcd(2n + m, 2m + n) (|C_h × T| over the hexagon area, two atoms per hexagon)."""
    d = math.gcd(2 * n + m, 2 * m + n)
    return 4 * (n * n + n * m + m * m) // d


def _tube_nm(v: Mapping[str, Any]) -> Tuple[int, int]:
    n = int(v["tube.n"])
    kind = v.get("tube.kind") or "armchair"
    if kind == "armchair":
        return n, n
    if kind == "zigzag":
        return n, 0
    return n, int(v.get("tube.m") or 0)


def check_tube_cell(values, structure, ctx):
    """R-nano-5, tube.m's check: a chiral tube's unit cell stays within ASE's ``nk`` limit."""
    if (values or {}).get("tube.kind") != "chiral" or values.get("tube.n") is None:
        return []
    n, m = int(values["tube.n"]), int(values.get("tube.m") or 0)
    k = tube_cell_count(n, m)
    if k > TUBE_CELL_MAX:
        return [Refusal(R_NANO_5.format(n=n, m=m, k=k), axis="tube.m", category="setting", value=m)]
    return []


def _tube_plan(values) -> Tuple[int, int, int, int, str, float]:
    v = _values("nano.tube", values)
    n, m = _tube_nm(v)
    per = tube_cell_count(n, m)
    if per > TUBE_CELL_MAX:
        raise _refuse(R_NANO_5.format(n=n, m=m, k=per), axis="tube.m", category="setting", value=m)
    length = int(v["tube.length"])
    check_size(per * length)
    return n, m, per, length, _symbol(v["tube.element"]) or "C", float(v["tube.bond"])


def tube(source, values, *, ctx=NOCTX, seed=None) -> Built:
    """nano.tube: ``ase.build.nanotube`` (its axis z, made +x here), no vacuum."""
    n, m, _, length, element, bond = _tube_plan(values)
    nanotube = deps.load("ase.build", _TITLES["tube"]).nanotube
    atoms = nanotube(n, m, length=length, bond=bond, symbol=element)
    s = Structure.from_ase(atoms, pbc=(False, False, True))
    # BK31: the m the type resolves (armchair m = n, zigzag m = 0) goes into the recipe's params, where the default
    # id reads it (tube-6-6-1)
    return Built(structure=s, summary=f"({n}, {m}) tube, {_summary(s, _TITLES['tube'])}", resolved={"tube.m": m})


def tube_estimate(source, values) -> Estimate:
    """nano.tube's estimate: the closed-form count, and the box of one unit cell (≤ 6,000 atoms)."""
    n, m, per, length, element, bond = _tube_plan(values)
    nanotube = deps.load("ase.build", _TITLES["tube"]).nanotube
    cell = Structure.from_ase(nanotube(n, m, length=1, bond=bond, symbol=element), pbc=(False, False, True))
    return Estimate(n_atoms=per * length, cell=_box(cell.positions, cell.lattice[0][0] * length))


# --- nano.ribbon ----------------------------------------------------------------------------------------

def ribbon_cell_count(width: int, edge: str, saturated: bool) -> int:
    """Atoms per unit of ASE's graphene_nanoribbon: zigzag 2·width (+2 H), armchair 4·width (+4 H)."""
    if edge == "armchair":
        return 4 * width + (4 if saturated else 0)
    return 2 * width + (2 if saturated else 0)


def _ribbon_plan(values) -> Tuple[int, int, str, bool, int]:
    v = _values("nano.ribbon", values)
    width, length = int(v["ribbon.width"]), int(v["ribbon.length"])
    edge, saturated = str(v["ribbon.edge"]), bool(v["ribbon.saturated"])
    per = ribbon_cell_count(width, edge, saturated)
    check_size(per * length)
    return width, length, edge, saturated, per


def ribbon(source, values, *, ctx=NOCTX, seed=None) -> Built:
    """nano.ribbon: ``ase.build.graphene_nanoribbon`` with ASE's own C-C and C-H distances (its axis z, made +x)."""
    width, length, edge, saturated, _ = _ribbon_plan(values)
    graphene_nanoribbon = deps.load("ase.build", _TITLES["ribbon"]).graphene_nanoribbon
    atoms = graphene_nanoribbon(width, length, type=edge, saturated=saturated)
    s = Structure.from_ase(atoms, pbc=(False, False, True))
    return Built(structure=s, summary=f"{edge} ribbon, {_summary(s, _TITLES['ribbon'])}")


def ribbon_estimate(source, values) -> Estimate:
    """nano.ribbon's estimate: the closed-form count, and the box of one unit (≤ 204 atoms)."""
    width, length, edge, saturated, per = _ribbon_plan(values)
    graphene_nanoribbon = deps.load("ase.build", _TITLES["ribbon"]).graphene_nanoribbon
    unit = Structure.from_ase(graphene_nanoribbon(width, 1, type=edge, saturated=saturated), pbc=(False, False, True))
    return Estimate(n_atoms=per * length, cell=_box(unit.positions, unit.lattice[0][0] * length))


# --- nano.wulff -----------------------------------------------------------------------------------------

def check_wulff_energies(values, structure, ctx):
    """R-nano-3, R-nano-7 and R-nano-6, the check of the three wulff.e* specs: at least one energy, every
    energy positive (the spec's minimum, checked here too so a direct call never divides by zero), and the
    energies within ``WULFF_RATIO_MAX`` of each other."""
    given = [(k, float(values[k])) for k, _ in WULFF_FAMILIES if (values or {}).get(k) is not None]
    if not given:
        return [Refusal(R_NANO_3, axis="wulff.e100", category="setting")]
    for key, value in given:
        if not value > 0:
            return [Refusal(R_NANO_7.format(key=key, value=value), axis=key, category="setting")]
    energies = [value for _, value in given]
    ratio = max(energies) / min(energies)
    if ratio > WULFF_RATIO_MAX:
        return [Refusal(R_NANO_6.format(limit=WULFF_RATIO_MAX, ratio=ratio), axis="wulff.e100", category="setting")]
    return []


def _wulff_atoms(values):
    v = _values("nano.wulff", values)
    problems = check_wulff_energies(v, None, None)
    if problems:
        raise RefusedError(problems)
    element = _symbol(v.get("wulff.element"))
    if element is None:
        raise _refuse("Pick an element", axis="wulff.element", category="setting")
    structure = str(v["wulff.structure"])
    lattice = v.get("wulff.lattice")
    resolved: Dict[str, Any] = {}
    if lattice is None:
        lattice = _reference(element, structure, "wulff.lattice")
        resolved["wulff.lattice"] = lattice
    surfaces = [miller for key, miller in WULFF_FAMILIES if v.get(key) is not None]
    energies = [float(v[key]) for key, _ in WULFF_FAMILIES if v.get(key) is not None]
    wulff_construction = deps.load("ase.cluster", _TITLES["wulff"]).wulff_construction
    atoms = wulff_construction(element, surfaces, energies, int(v["wulff.size"]), structure, rounding="closest",
                               latticeconstant=float(lattice))
    check_size(len(atoms))
    return atoms, resolved


def wulff(source, values, *, ctx=NOCTX, seed=None) -> Built:
    """nano.wulff: ``ase.cluster.wulff_construction`` (``rounding="closest"``) for the given families."""
    atoms, resolved = _wulff_atoms(values)
    s = Structure.from_ase(atoms, pbc=(False, False, False))
    return Built(structure=s, summary=f"Wulff particle, {_summary(s, _TITLES['wulff'])}", resolved=resolved)


def wulff_estimate(source, values) -> Estimate:
    """nano.wulff's estimate: the build itself (ASE's ``size`` is a target, not a count; ≤ 20,000 atoms)."""
    atoms, _ = _wulff_atoms(values)
    return Estimate(n_atoms=len(atoms), cell=_box(atoms.positions))


# --- nano.cluster ---------------------------------------------------------------------------------------

def icosahedron_count(shells: int) -> int:
    """(10k³ - 15k² + 11k - 3)/3: shell k adds 10(k - 1)² + 2 atoms (1, 13, 55, 147, ...)."""
    k = shells
    return (10 * k ** 3 - 15 * k ** 2 + 11 * k - 3) // 3


def octahedron_count(length: int, cutoff: int) -> int:
    """(2L³ + L)/3 atoms in the octahedron of edge L, less six corner pyramids of c(c + 1)(2c + 1)/6 each."""
    return (2 * length ** 3 + length) // 3 - cutoff * (cutoff + 1) * (2 * cutoff + 1)


def decahedron_count(p: int, q: int, r: int) -> int:
    """The atoms ``ase.cluster.Decahedron(symbol, p, q, r)`` places, counted from its own site loop with no
    build: h = p + q + 2r - 1 axis atoms, then for each ring n = 1 … min(h, g) - 1 (g = p + 2r) five sides of
    c(n) sites, each a column of h - n atoms, c(n) = #{0 ≤ i < n : n - i < p + r and i < p + r}."""
    h = p + q + 2 * r - 1
    g = h - q + 1
    k = g - r
    n_at = h
    for n in range(1, min(h, g)):
        c = max(0, min(n, k) - max(0, n - k + 1))
        n_at += 5 * c * (h - n)
    return n_at


def check_cluster_cutoff(values, structure, ctx):
    """cluster.cutoff's check (PB-N2 §1.7 (c)): at most (length - 1) // 2, ASE's own rule."""
    if (values or {}).get("cluster.shape") != "octahedron":
        return []
    length, cutoff = int(values.get("cluster.length") or 1), int(values.get("cluster.cutoff") or 0)
    if cutoff > (length - 1) // 2:
        return [Refusal(CUTOFF_TEXT.format(length=length, max=(length - 1) // 2), axis="cluster.cutoff",
                        category="setting", value=cutoff)]
    return []


def _cluster_plan(values):
    v = _values("nano.cluster", values)
    shape = str(v["cluster.shape"])
    element = _symbol(v.get("cluster.element"))
    if element is None:
        raise _refuse("Pick an element", axis="cluster.element", category="setting")
    problems = check_cluster_cutoff(v, None, None)
    if problems:
        raise RefusedError(problems)
    if shape == "icosahedron":
        n = icosahedron_count(int(v["cluster.shells"]))
    elif shape == "octahedron":
        n = octahedron_count(int(v["cluster.length"]), int(v["cluster.cutoff"]))
    else:
        n = decahedron_count(int(v["cluster.p"]), int(v["cluster.q"]), int(v["cluster.r"]))
    check_size(n)
    lattice = v.get("cluster.lattice")
    resolved: Dict[str, Any] = {}
    if lattice is None:
        lattice = _reference(element, "fcc", "cluster.lattice")
        resolved["cluster.lattice"] = lattice
    return v, shape, element, float(lattice), n, resolved


def cluster(source, values, *, ctx=NOCTX, seed=None) -> Built:
    """nano.cluster: ``ase.cluster.Icosahedron``, ``Octahedron`` or ``Decahedron`` (fcc lattice constant)."""
    v, shape, element, lattice, _, resolved = _cluster_plan(values)
    ac = deps.load("ase.cluster", _TITLES["cluster"])
    if shape == "icosahedron":
        atoms = ac.Icosahedron(element, int(v["cluster.shells"]), latticeconstant=lattice)
    elif shape == "octahedron":
        atoms = ac.Octahedron(element, int(v["cluster.length"]), cutoff=int(v["cluster.cutoff"]),
                              latticeconstant=lattice)
    else:
        atoms = ac.Decahedron(element, int(v["cluster.p"]), int(v["cluster.q"]), int(v["cluster.r"]),
                              latticeconstant=lattice)
    s = Structure.from_ase(atoms, pbc=(False, False, False))
    return Built(structure=s, summary=f"{shape}, {_summary(s, _TITLES['cluster'])}", resolved=resolved)


def _decahedron_extent(p: int, q: int, r: int, lattice: float) -> np.ndarray:
    """The x, y, z extent of ASE's decahedron from its ring vertices (its rings are convex pentagons)."""
    b = lattice / math.sqrt(2.0)
    a = b * math.sqrt(3.0) / 2.0
    ang = 2.0 * math.pi / 5.0 * np.arange(5) + math.pi / 2.0
    vert = a * np.stack([np.cos(ang), np.sin(ang)], axis=1)
    h = p + q + 2 * r - 1
    g = h - q + 1
    k = g - r
    pts = [np.zeros((1, 2))]
    for n in range(1, min(h, g)):
        i = np.arange(n)
        i = i[(n - i < k) & (i < k)]
        if len(i):
            for mm in range(5):
                pts.append(np.outer(n - i, vert[mm - 1]) + np.outer(i, vert[mm]))
    xy = np.concatenate(pts)
    ext = xy.max(axis=0) - xy.min(axis=0)
    return np.array([ext[0], ext[1], (h - 1) * b])


def cluster_estimate(source, values) -> Estimate:
    """nano.cluster's estimate: the count (closed forms; the decahedron by ``decahedron_count``) and the box
    from the shape's geometry, with no build."""
    v, shape, element, lattice, n, _ = _cluster_plan(values)
    if shape == "icosahedron":
        t = 0.5 + math.sqrt(5.0) / 2.0          # ASE's vertex shells: (±t, 0, ±1) and cyclic, scaled
        side = 2 * (int(v["cluster.shells"]) - 1) * t * lattice / math.sqrt(2.0 * (1.0 + t * t))
        ext = np.array([side, side, side])
    elif shape == "octahedron":
        ext = np.full(3, (int(v["cluster.length"]) - 1 - int(v["cluster.cutoff"])) * lattice)
    else:
        ext = _decahedron_extent(int(v["cluster.p"]), int(v["cluster.q"]), int(v["cluster.r"]), lattice)
    return Estimate(n_atoms=n, cell=_box(np.stack([np.zeros(3), ext])))


# --- nano.wire ------------------------------------------------------------------------------------------

def check_wire_direction(values, structure, ctx):
    """wire.direction's check: three whole numbers within ±12, not all zero (``cell.check_hkl``'s rule)."""
    try:
        check_hkl((values or {}).get("wire.direction") or ())
    except ValueError as exc:
        return [Refusal(str(exc), axis="wire.direction", category="setting")]
    return []


def unimodular_completion(w: Sequence[int]) -> np.ndarray:
    """An integer matrix of determinant ±1 whose last row is ``w`` (its gcd 1): integer column operations
    (Euclid) take ``w`` to a unit vector, and the inverse of their product has ``w`` as a row."""
    w = [int(x) for x in w]
    v = np.eye(3, dtype=np.int64)
    while sum(1 for x in w if x) > 1:
        nz = [i for i in range(3) if w[i]]
        i = min(nz, key=lambda k: abs(w[k]))
        for j in nz:
            if j != i:
                f = w[j] // w[i]
                w[j] -= f * w[i]
                v[:, j] -= f * v[:, i]
    i = next(k for k in range(3) if w[k])
    if w[i] < 0:
        v[:, i] = -v[:, i]
    v = v[:, [k for k in range(3) if k != i] + [i]]
    return np.rint(np.linalg.inv(v)).astype(np.int64)


def _wire_period(source: Structure, values) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """(positions of one period, their source atom indices, the axis vector t, wire.length): every atom of
    the infinite source crystal within the radius of the line through the lattice origin along t, its
    coordinate along t in [0, 1) periods, in the order of (i, j) translations then atom index."""
    v = _values("nano.wire", values)
    try:
        u = check_hkl(v["wire.direction"])
    except ValueError as exc:
        raise _refuse(str(exc), axis="wire.direction", category="setting") from None
    g = math.gcd(math.gcd(u[0], u[1]), u[2])
    m = unimodular_completion([x // g for x in u])
    basis = m.astype(float) @ np.asarray(source.lattice, float)       # rows p, q, t (Cartesian Å)
    t = basis[2]
    tl = float(np.linalg.norm(t))
    th = t / tl
    pq = basis[:2] - np.outer(basis[:2] @ th, th)
    e1 = pq[0] / np.linalg.norm(pq[0])
    e2 = np.cross(th, e1)
    b = [np.array([x @ e1, x @ e2]) for x in pq]
    p3 = [basis[0].copy(), basis[1].copy()]
    while True:                                   # Lagrange-Gauss reduction of the projected pair (CRT-W18b m-b1)
        if b[0] @ b[0] > b[1] @ b[1]:
            b.reverse()
            p3.reverse()
        mu = int(round(float(b[0] @ b[1]) / float(b[0] @ b[0])))
        if mu == 0:
            break
        b[1] = b[1] - mu * b[0]
        p3[1] = p3[1] - mu * p3[0]
    radius = float(v["wire.radius"])
    xyz = np.asarray(source.positions, float).reshape(-1, 3)
    xp = np.stack([xyz @ e1, xyz @ e2], axis=1)
    reach = radius + _RADIUS_EPS + float(np.max(np.linalg.norm(xp, axis=1)))
    inv = np.linalg.inv(np.array(b))
    lim = [int(math.ceil(reach * np.linalg.norm(inv[:, k]))) + 1 for k in range(2)]
    ii, jj = np.meshgrid(np.arange(-lim[0], lim[0] + 1), np.arange(-lim[1], lim[1] + 1), indexing="ij")
    ij = np.stack([ii.ravel(), jj.ravel()], axis=1)
    lat2 = ij @ np.array(b)
    lat3 = ij @ np.array(p3)
    keep_pos, keep_idx, keep_ij = [], [], []
    r2 = (radius + _RADIUS_EPS) ** 2
    for a in range(len(xyz)):
        inside = np.sum((lat2 + xp[a]) ** 2, axis=1) <= r2
        if not inside.any():
            continue
        pos = xyz[a] + lat3[inside]
        s = pos @ th / tl
        pos = pos - np.outer(np.floor(s + _AXIS_EPS), t)
        keep_pos.append(pos)
        keep_idx.append(np.full(len(pos), a))
        keep_ij.append(ij[inside])
    if not keep_pos:
        raise _refuse(R_NANO_2, axis="wire.radius", category="setting", value=radius)
    pos, idx, tij = np.concatenate(keep_pos), np.concatenate(keep_idx), np.concatenate(keep_ij)
    order = np.lexsort((idx, tij[:, 1], tij[:, 0]))
    return pos[order], idx[order], t, int(v["wire.length"])


def wire(source, values, *, ctx=NOCTX, seed=None) -> Built:
    """nano.wire: the atoms of the source crystal within ``wire.radius`` of the axis through the lattice
    origin along ``wire.direction``, ``wire.length`` periods long (1D, the axis made +x)."""
    pos, idx, t, length = _wire_period(source, values)
    check_size(len(pos) * length)
    ctx.check()
    allpos = np.concatenate([pos + k * t for k in range(length)])
    allidx = np.tile(idx, length)
    fields: Dict[str, Any] = {}
    for name in ("labels", "groups", "magmoms"):
        got = getattr(source, name, ())
        if got:
            fields[name] = [got[i] for i in allidx]
    numbers = [int(source.numbers[i]) for i in allidx]
    s = Structure.from_cell(numbers, allpos.tolist(), (None, None, (length * t).tolist()),
                            pbc=(False, False, True), **fields)
    return Built(structure=s, summary=f"wire, {_summary(s, _TITLES['wire'])}")


def _onto_x(t: np.ndarray) -> np.ndarray:
    """The rotation ``Structure.from_cell`` gives a 1D cell along ``t`` (read from its record)."""
    s = Structure.from_cell([1], [[0.0, 0.0, 0.0]], (None, None, list(map(float, t))), pbc=(False, False, True))
    rot = dict(s.provenance).get("frame_rotation")
    return np.eye(3) if rot is None else np.array(json.loads(rot), float)


def wire_estimate(source, values) -> Estimate:
    """nano.wire's estimate: the count per period × ``wire.length`` (taken before anything is repeated) and
    the box of the rotated period; ``Estimate(None)`` with no 3D source."""
    if source is None or getattr(source, "periodicity", None) != 3:
        return Estimate(None)
    pos, _, t, length = _wire_period(source, values)
    n = check_size(len(pos) * length)
    rotated = pos @ _onto_x(t).T
    return Estimate(n_atoms=n, cell=_box(rotated, float(np.linalg.norm(t)) * length))
