"""Interfaces and adsorbates on a 2D layer (BUILDER §15.7, PB-N1a): ``surface.interface`` and ``surface.adsorbate``.

The interface (``interface``). pymatgen's ``ZSLGenerator`` (the Zur-McGill lattice match: A. Zur and T. C. McGill,
J. Appl. Phys. 55, 378 (1984)) is called on the two layers' in-plane vectors alone, never on bulk cells (its
coherent-interface builder cuts slabs out of bulk structures by Miller index, which a 2D layer is not). Each match
it yields carries the two supercells' vector pairs; MACE reads them as integer matrices of the two layers' own cells
and builds the result itself: the open structure (the substrate) keeps its lattice and is repeated into its supercell,
the film (``interface.film``) is cut into its supercell and strained onto the substrate's (its fractional coordinates
kept), and it is placed ``interface.gap`` above the substrate's highest atoms. ZSL compares lengths and unsigned
angles only, so a match may pair a left-handed film supercell with a right-handed substrate one, which would mirror the
film (pymatgen turns such a film over); MACE keeps the film's +z up by reflecting one supercell's second vector across
its first when that is a lattice vector (same lengths and angle), drops the match otherwise, and keeps equal integer
pairs once.
The film's strain is reported per supercell vector, ε = (L_substrate − L_film) / L_film (tension positive), with the
angle strain θ_substrate / θ_film − 1 (ZSL's own two measures, which its limits bound); pymatgen's own strain of the
chosen match (``Deformation(match.match_transformation).green_lagrange_strain`` along the same vectors, as its
coherent-interface builder reports it) is recorded beside it. Matches are sorted by the supercell's area, then the
largest |ε|, then the integer matrices, so ``interface.match`` (from 1) names the same cell on every machine.

The adsorbate (``adsorbate``). The layer (in its ``adsorbate.supercell``) is handed to pymatgen as a ``Slab`` whose c is
the layer's thickness plus ``SITE_PAD_A`` along +z, the layer in its middle (the site finder needs a 3D cell; that c
never leaves this function); ``AdsorbateSiteFinder(slab).find_adsorption_sites(distance=adsorbate.height,
positions=(adsorbate.site,))`` lists the sites in its own order. The molecule is ``molecule.from_smiles``'s seeded
ETKDG embedding; its bonded atom (the first heavy atom, else atom 1) goes on the site, the rest of the molecule turned
to point along +z.

Both results are 2D in MACE's frame (xy in-plane, +z normal, no vacuum: CORE I2-I3). An area module (BK4): numpy,
``mace.core`` and ``mace.builder`` at module level; pymatgen and RDKit are imported inside the kind functions only,
through ``deps.require`` (both kinds are pool kinds, BK14). A film file is read through MACE's one structure reader
(``mace.builder.cli.read_structure``), as the twisted bilayer reads its top layer.
"""
from __future__ import annotations

import functools
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from mace.builder import deps
from mace.builder.base import GUI_BOX_VACUUM_A, NOCTX, Built, Estimate
from mace.builder.moire import translations
from mace.core.refusal import Refusal, RefusedError
from mace.core.structure import Structure

BUILDER_AREA = True          # BK4: an area module (numpy at module level, pymatgen and RDKit inside functions)

# --- refusals (BK104; CODES R-1: one sentence, no trailing period) ---------------------------------------
R_SURF_1 = "No lattice match within {area} Å² and {strain} strain; raise the limits"
R_SURF_2 = "Match {k} does not exist; there are {n}"
R_SURF_3 = "The surface has no {site} site"
#: two surface atoms are "at one distance" from a site within this, Å (a hexagon's six atoms: graphene, h-BN)
RING_TOL_A = 0.05
#: a film file that is not one 2D layer (R_MOIRE_TOP's wording for this kind; provisional)
R_SURF_FILM = "The film must be a 2D structure; {name} is {dim}"
#: a site number beyond the sites of that type (provisional: the contract has no text for it)
R_SURF_SITE = "Site {k} does not exist; the surface has {n} {site} site{s}"

INTERFACE_TITLE = "Interface (lattice matched)"
ADSORBATE_TITLE = "Adsorbate on a surface"
#: Å: the room the adsorption-site search's temporary cell gives above and below the layer (half each); more than the
#: highest ``adsorbate.height`` (6 Å) on each side, so no site wraps through the cell. A design value; never recorded
SITE_PAD_A = 15.0
#: integer matrices of a match: entries within this of a whole number (pymatgen's coherent-interface builder checks
#: its own with 1e-7 relative)
_INT_TOL = 1e-5
_WRAP_EPS = 1e-9             # fractional coordinates within this below 1 wrap to 0
#: the match lists of the last few layer pairs and limits, keyed by the two cells exactly: ZSL's list of a cell that
#: differs only in its last bits can start with another equivalent match (a hexagonal 1 × 1 one turned by 60°), so a
#: list is never reused for another cell (F2-SURF-FLOAT)
_MATCH_CACHE: Dict[Tuple[Any, ...], Tuple["Match", ...]] = {}
_CACHE_SIZE = 4
#: SMILES atoms: a bracket atom, a two-letter organic-subset atom, a one-letter one (aromatic in lower case), or *
_SMILES_ATOM = re.compile(r"\[[^\]]*\]|Br|Cl|[BCNOSPFI]|[bcnosp]|\*")


def _refuse(reason: str, *, axis: str = "", category: str = "setting", value: Any = None) -> RefusedError:
    return RefusedError([Refusal(reason, axis=axis, category=category, value=value)])


def _values(kind_id: str, values: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """The kind's spec defaults, overlaid with the given values that are not None."""
    from mace.builder.kinds.surfaces import KINDS
    kind = next(k for k in KINDS if k.id == kind_id)
    out = {s.key: s.default for s in kind.params}
    out.update({k: v for k, v in dict(values or {}).items() if v is not None})
    return out


def _pct(fraction: float) -> str:
    """A signed percentage to two decimals (a value that rounds to 0 is shown as +0.00)."""
    return f"{round(100.0 * fraction, 2) + 0.0:+.2f}"


def _limit(fraction: float) -> str:
    return f"{100.0 * fraction:g} %"


# --- layers -------------------------------------------------------------------------------------------------

class Layer(NamedTuple):
    numbers: Tuple[int, ...]
    xy: np.ndarray               # k × 2: in-plane Cartesian positions (Å)
    z: np.ndarray                # k: heights (Å)
    basis: np.ndarray            # 2 × 2: rows a, b (Å, the layer's xy frame; a.x > 0, b.y > 0)
    labels: Tuple[str, ...]
    magmoms: Tuple[float, ...]
    name: str


def layer_of(s: Structure, name: str = "the source") -> Layer:
    """The in-plane cell, positions and heights of a 2D structure (MACE's frame: a along +x, b in xy)."""
    pos = np.asarray(s.positions, float).reshape(-1, 3)
    basis = np.array([[float(v[0]), float(v[1])] for v in s.lattice[:2]])
    return Layer(tuple(int(z) for z in s.numbers), pos[:, :2].copy(), pos[:, 2].copy(), basis, tuple(s.labels),
                 tuple(s.magmoms), name)


def cut(layer: Layer, m: np.ndarray, cell: np.ndarray) -> np.ndarray:
    """The layer's atoms in its supercell ``m`` (integer rows in ``layer.basis``; det > 0), one per atom and cell,
    their fractional coordinates in that supercell wrapped into [0, 1) and put into ``cell`` (2 × 2 rows, Å): the
    supercell itself for the substrate, the substrate's supercell for a strained film. Order: cell-major (the
    translations of ``moire.translations``), then the layer's own atom order."""
    frac = layer.xy @ np.linalg.inv(layer.basis)
    t = translations(np.asarray(m, dtype=np.int64))
    f = (t[:, None, :].astype(float) + frac[None, :, :]).reshape(-1, 2) @ np.linalg.inv(np.asarray(m, float))
    f = f - np.floor(f + _WRAP_EPS)
    return f @ cell


def stack(cell: np.ndarray, bottom: Tuple[Sequence[int], np.ndarray, np.ndarray],
          top: Tuple[Sequence[int], np.ndarray, np.ndarray], gap: float, **fields: Any) -> Structure:
    """Two layers on one 2D cell (2 × 2 rows, Å), each given as (numbers, in-plane positions k × 2, heights k): the top
    one moved up so its lowest atoms are ``gap`` above the bottom's highest. The result is 2D in MACE's frame
    (``Structure.from_cell`` with ``pbc=(True, True, False)``: no vacuum, +z normal, the bottom layer first)."""
    zb, zt = np.asarray(bottom[2], float), np.asarray(top[2], float)
    zt = zt - float(zt.min()) + float(zb.max()) + float(gap)
    positions = np.concatenate([np.column_stack([bottom[1], zb]), np.column_stack([top[1], zt])])
    numbers = [int(z) for z in bottom[0]] + [int(z) for z in top[0]]
    rows = [[float(cell[0, 0]), float(cell[0, 1]), 0.0], [float(cell[1, 0]), float(cell[1, 1]), 0.0], None]
    return Structure.from_cell(numbers, positions.tolist(), rows, pbc=(True, True, False), **fields)


def _fields(bottom: Layer, n_bottom: int, top: Layer, n_top: int) -> Dict[str, Any]:
    """Labels and magnetic moments of the joined layers, kept when both layers have them (as the twisted bilayer
    keeps them)."""
    out: Dict[str, Any] = {}
    for name in ("labels", "magmoms"):
        lo, hi = getattr(bottom, name), getattr(top, name)
        if lo and hi:
            out[name] = list(lo) * n_bottom + list(hi) * n_top
    return out


def _dim(structure: Structure) -> str:
    return deps.period_label(structure.periodicity)


@functools.lru_cache(maxsize=4)
def _read_film(path: str, mtime_ns: int, size: int) -> Structure:
    """The film's file through MACE's one reader (cached by path, time and size: the form checks it at every
    change)."""
    from mace.builder import cli
    try:
        return cli.read_structure(Path(path))
    except cli.Refused as exc:
        raise RefusedError([Refusal(r, axis="interface.film", category="input") for r in exc.reasons]) from None


def film_of(value: Any) -> Tuple[Structure, str]:
    """The film structure of an ``interface.film`` value (a path or ``{"path": ...}``) and its file name; refused
    when the file is missing or unreadable, or is not 2D (``R_SURF_FILM``)."""
    path = value.get("path") if isinstance(value, Mapping) else value
    p = Path(str(path))
    try:
        st = p.stat()
    except OSError:
        from mace.builder import cli
        raise _refuse(cli.NOT_A_FILE.format(path=p), axis="interface.film", category="input") from None
    s = _read_film(str(p), int(st.st_mtime_ns), int(st.st_size))
    if s.periodicity != 2:
        raise _refuse(R_SURF_FILM.format(name=p.name, dim=_dim(s)), axis="interface.film", category="input")
    return s, p.name


def check_film(values, structure, ctx) -> List[Refusal]:
    """interface.film's check: a film file that cannot be read or is not 2D, before a pool task starts."""
    value = (values or {}).get("interface.film")
    if value is None:
        return []
    try:
        film_of(value)
    except RefusedError as exc:
        return list(exc.refusals)
    return []


def _in_plane(m: Any) -> np.ndarray:
    return np.asarray(m, dtype=np.int64).reshape(3, 3)


def check_supercell(values, structure, ctx) -> List[Refusal]:
    """adsorbate.supercell's check: in-plane only (``cell.check_periodic``) with a positive determinant."""
    m = (values or {}).get("adsorbate.supercell")
    if m is None or structure is None or getattr(structure, "periodicity", None) != 2:
        return []
    from mace.builder import cell
    try:
        cell.check_periodic(cell.check_matrix(m), structure.pbc)
    except ValueError as exc:
        return [Refusal(str(exc), axis="adsorbate.supercell", category="setting")]
    return []


# --- the lattice match --------------------------------------------------------------------------------------

class Match(NamedTuple):
    film: np.ndarray             # 2 × 2 integers: the film's supercell in its own cell (det > 0)
    substrate: np.ndarray        # 2 × 2 integers: the substrate's supercell in its own cell (det > 0)
    area: float                  # Å²: the substrate supercell's (the result's cell)
    strain: Tuple[float, float]  # the film's ε per supercell vector, (L_substrate − L_film) / L_film
    angle_strain: float          # θ_substrate / θ_film − 1
    zsl: Any                     # pymatgen's ZSLMatch (for its own strain)


def _int_matrix(sl: Any, basis: np.ndarray) -> np.ndarray:
    m = np.asarray(sl, float)[:, :2] @ np.linalg.inv(basis)
    r = np.rint(m)
    if float(np.abs(m - r).max()) > _INT_TOL:
        raise RuntimeError(f"a ZSL supercell is not a whole-number supercell of its layer ({m.tolist()})")
    return r.astype(np.int64)


def _mirrored(m: np.ndarray, basis: np.ndarray) -> Optional[np.ndarray]:
    """The supercell ``m`` with its second vector reflected across its first, when that is a lattice vector of the
    layer (a hexagonal, square or rectangular layer has that mirror): the same lengths and angle, the other
    handedness; None otherwise."""
    a, b = (m @ basis).astype(float)
    u = a / float(np.linalg.norm(a))
    x = (2.0 * float(b @ u) * u - b) @ np.linalg.inv(basis)
    r = np.rint(x)
    if float(np.abs(x - r).max()) > _INT_TOL:
        return None
    return np.array([m[0], r.astype(np.int64)], dtype=np.int64)


def _angle(v: np.ndarray) -> float:
    return math.atan2(abs(float(v[0, 0] * v[1, 1] - v[0, 1] * v[1, 0])), float(v[0] @ v[1]))


def _matches(film: Layer, substrate: Layer, limits: Tuple[float, float, float, float], ctx: Any) -> Tuple[Match, ...]:
    """Every proper ZSL match of the two layers within ``limits`` (max_area, max_strain, max_angle_strain,
    max_area_ratio), sorted (module docstring); cached for the last few layer pairs and limits (``_MATCH_CACHE``)."""
    key = (tuple(float(x) for x in film.basis.ravel()), tuple(float(x) for x in substrate.basis.ravel()), limits)
    hit = _MATCH_CACHE.get(key)
    if hit is not None:
        return hit
    with deps.require("pymatgen", INTERFACE_TITLE):
        from pymatgen.analysis.interfaces.zsl import ZSLGenerator
    max_area, max_strain, max_angle, max_ratio = limits
    gen = ZSLGenerator(max_area_ratio_tol=max_ratio, max_area=max_area, max_length_tol=max_strain,
                       max_angle_tol=max_angle, bidirectional=False)
    zero = np.zeros((2, 1))
    seen = set()
    found: List[Match] = []
    for n, m in enumerate(gen(np.hstack([film.basis, zero]), np.hstack([substrate.basis, zero]), lowest=False)):
        if n % 2000 == 0:
            ctx.check()
        mf, ms = _int_matrix(m.film_sl_vectors, film.basis), _int_matrix(m.substrate_sl_vectors, substrate.basis)
        df, ds = int(round(np.linalg.det(mf))), int(round(np.linalg.det(ms)))
        if df * ds < 0:                               # opposite handedness: as given, the film would be mirrored
            alt = _mirrored(mf, film.basis)
            if alt is not None:
                mf, df = alt, -df
            else:
                alt = _mirrored(ms, substrate.basis)
                if alt is None:
                    continue
                ms, ds = alt, -ds
        if df < 0:
            mf, ms = mf * np.array([[1], [-1]]), ms * np.array([[1], [-1]])
        tag = (tuple(mf.ravel()), tuple(ms.ravel()))
        if tag in seen:
            continue
        seen.add(tag)
        f, s = mf @ film.basis, ms @ substrate.basis
        lf, ls = np.linalg.norm(f, axis=1), np.linalg.norm(s, axis=1)
        eps = (float(ls[0] / lf[0] - 1.0), float(ls[1] / lf[1] - 1.0))
        found.append(Match(mf, ms, abs(float(np.linalg.det(s))), eps, _angle(s) / _angle(f) - 1.0, m))
    found.sort(key=lambda x: (round(x.area, 6), round(max(abs(x.strain[0]), abs(x.strain[1])), 9),
                              tuple(x.film.ravel()), tuple(x.substrate.ravel())))
    out = tuple(found)
    if len(_MATCH_CACHE) >= _CACHE_SIZE:
        _MATCH_CACHE.pop(next(iter(_MATCH_CACHE)))
    _MATCH_CACHE[key] = out
    return out


def pymatgen_strain(match: Match) -> Tuple[float, float]:
    """pymatgen's own strain of a match along the film's two supercell vectors: the Green-Lagrange strain E of
    ``match_transformation`` (``Deformation(...).green_lagrange_strain``, what its coherent-interface builder reports),
    v̂ᵀ E v̂ along each of the match's film vectors (it differs from ε by ε²/2; a match whose vector was reflected to
    keep the film's +z up has the same lengths, so the same values)."""
    with deps.require("pymatgen", INTERFACE_TITLE):
        from pymatgen.analysis.elasticity.strain import Deformation
    e = np.asarray(Deformation(np.asarray(match.zsl.match_transformation, float)).green_lagrange_strain, float)
    out = []
    for v in np.asarray(match.zsl.film_sl_vectors, float):     # the match's own film vectors, as ZSL pairs them
        u = v / float(np.linalg.norm(v))
        out.append(float(u @ e @ u))
    return out[0], out[1]


def _limits(v: Mapping[str, Any]) -> Tuple[float, float, float, float]:
    return (float(v["interface.max_area"]), float(v["interface.max_strain"]), float(v["interface.max_angle_strain"]),
            float(v["interface.max_area_ratio"]))


def interface(source, values, *, ctx=NOCTX, seed=None) -> Built:
    """surface.interface: the source (the substrate) in the chosen match's supercell, with the film strained onto
    it ``interface.gap`` above; 2D in MACE's frame, no vacuum."""
    v = _values("surface.interface", values)
    film_s, name = film_of(v["interface.film"])
    film, sub = layer_of(film_s, name), layer_of(source)
    ctx.progress(0.05, "matching the lattices")
    matches = _matches(film, sub, _limits(v), ctx)
    if not matches:
        raise _refuse(R_SURF_1.format(area=f"{float(v['interface.max_area']):g}",
                                      strain=_limit(float(v["interface.max_strain"]))), axis="interface.max_strain")
    k = int(v["interface.match"])
    if k > len(matches):
        raise _refuse(R_SURF_2.format(k=k, n=len(matches)), axis="interface.match", value=k)
    match = matches[k - 1]
    ctx.check()
    cell = match.substrate @ sub.basis
    n_sub, n_film = int(round(np.linalg.det(match.substrate))), int(round(np.linalg.det(match.film)))
    s = stack(cell, (list(sub.numbers) * n_sub, cut(sub, match.substrate, cell), np.tile(sub.z, n_sub)),
              (list(film.numbers) * n_film, cut(film, match.film, cell), np.tile(film.z, n_film)),
              float(v["interface.gap"]), **_fields(sub, n_sub, film, n_film))
    pm = pymatgen_strain(match)
    from mace.utils.formula import ELEMENTS, count_symbols, format_formula
    formula = format_formula(count_symbols(ELEMENTS[z - 1] for z in s.numbers), "hill")
    cells = f"{n_film} film and {n_sub} substrate cell{'s' if n_sub != 1 else ''}"
    text = (f"Interface {formula}, {s.n_sites:,} atoms; film {name} strained onto this layer: match {k} of "
            f"{len(matches):,}, {cells}, area {match.area:.2f} Å²; film strain {_pct(match.strain[0])} % and "
            f"{_pct(match.strain[1])} %, angle strain {_pct(match.angle_strain)} %; pymatgen's Green-Lagrange strain "
            f"{_pct(pm[0])} % and {_pct(pm[1])} %")
    info = {"match": k, "matches": len(matches), "area": match.area, "film_cells": n_film, "substrate_cells": n_sub,
            "film_matrix": match.film.tolist(), "substrate_matrix": match.substrate.tolist(),
            "strain": list(match.strain), "angle_strain": match.angle_strain, "pymatgen_strain": list(pm)}
    return Built(structure=s, summary=text, report=info, info=info)


# --- the adsorbate ------------------------------------------------------------------------------------------

def _supercell_layer(source: Structure, m: Any) -> Tuple[Layer, int, np.ndarray]:
    """The source repeated by the in-plane part of ``adsorbate.supercell`` (refused as ``check_supercell`` says):
    (the repeated layer, its cell count, the 2 × 2 integer matrix)."""
    refusals = check_supercell({"adsorbate.supercell": m}, source, None)
    if refusals:
        raise RefusedError(refusals)
    m2 = _in_plane(m)[:2, :2]
    layer = layer_of(source)
    n = int(round(np.linalg.det(m2)))
    if n == 1 and np.array_equal(m2, np.eye(2, dtype=np.int64)):
        return layer, 1, m2                           # no supercell: the source's atoms as they are
    cell = m2 @ layer.basis
    xy = cut(layer, m2, cell)
    rep = Layer(tuple(layer.numbers) * n, xy, np.tile(layer.z, n), cell, tuple(layer.labels) * n if layer.labels
                else (), tuple(layer.magmoms) * n if layer.magmoms else (), layer.name)
    return rep, n, m2


def _bonded(numbers: Sequence[int]) -> int:
    """The bonded atom: the first heavy atom, else the first atom."""
    return next((i for i, z in enumerate(numbers) if int(z) > 1), 0)


def _upright(positions: np.ndarray, b: int) -> np.ndarray:
    """The molecule turned so the vector from the bonded atom to the centroid of the others points along +z, the
    bonded atom at the origin (a single atom: the origin)."""
    p = np.asarray(positions, float) - np.asarray(positions, float)[b]
    if len(p) < 2:
        return p
    d = np.delete(p, b, axis=0).mean(axis=0)
    nd = float(np.linalg.norm(d))
    if nd < 1e-9:
        return p
    d = d / nd
    z = np.array([0.0, 0.0, 1.0])
    c = float(d @ z)
    if c > 1.0 - 1e-12:
        return p
    if c < -1.0 + 1e-12:
        return p * np.array([1.0, -1.0, -1.0])        # a half turn about x
    axis = np.cross(d, z)
    s = float(np.linalg.norm(axis))
    k = axis / s
    kx = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    r = np.eye(3) + s * kx + (1.0 - c) * (kx @ kx)    # Rodrigues: d onto +z
    return p @ r.T


def sites(layer: Layer, site: str, height: float) -> List[Tuple[float, float, float]]:
    """pymatgen's adsorption sites of ``site`` type on the layer (its order), each as (x, y, z) in the layer's frame,
    ``height`` above the surface atoms (the site finder's ``distance``)."""
    with deps.require("pymatgen", ADSORBATE_TITLE):
        from pymatgen.analysis.adsorption import AdsorbateSiteFinder
        from pymatgen.core import Lattice
        from pymatgen.core import Structure as PmgStructure
        from pymatgen.core.surface import Slab
    lo = float(layer.z.min())
    c = float(layer.z.max()) - lo + SITE_PAD_A
    shift = 0.5 * SITE_PAD_A - lo
    lattice = Lattice([[layer.basis[0, 0], layer.basis[0, 1], 0.0], [layer.basis[1, 0], layer.basis[1, 1], 0.0],
                       [0.0, 0.0, c]])
    coords = np.column_stack([layer.xy, layer.z + shift])
    species = [int(z) for z in layer.numbers]
    unit = PmgStructure(lattice, species, coords, coords_are_cartesian=True)
    slab = Slab(lattice, species, coords, miller_index=(0, 0, 1), oriented_unit_cell=unit, shift=0.0,
                scale_factor=np.eye(3, dtype=int), reorient_lattice=False, coords_are_cartesian=True)
    finder = AdsorbateSiteFinder(slab)
    found = finder.find_adsorption_sites(distance=float(height), positions=(site,))
    out = list(found.get(site, []))
    if site in ("bridge", "hollow"):
        # pymatgen labels a ring center (graphene's, h-BN's hexagon) a bridge: a site whose nearest surface atoms are
        # three or more at one distance is a hollow site, and no bridge (F456-80)
        bridges = out if site == "bridge" else finder.find_adsorption_sites(
            distance=float(height), positions=("bridge",)).get("bridge", [])
        surface = np.asarray([x.coords[:2] for x in finder.surface_sites], float)
        ring = [_rings(np.asarray(p, float)[:2], surface, layer.basis) for p in bridges]
        out = ([p for p, r in zip(bridges, ring) if not r] if site == "bridge"
               else out + [p for p, r in zip(bridges, ring) if r])
    return [(float(p[0]), float(p[1]), float(p[2]) - shift) for p in out]


def _rings(xy: np.ndarray, surface: np.ndarray, basis: np.ndarray) -> bool:
    """Whether the nearest surface atoms of the in-plane point ``xy`` are three or more at one distance (within
    ``RING_TOL_A``), counting the layer's periodic images (a ring center: graphene's, h-BN's hexagon)."""
    if not len(surface):
        return False
    shifts = np.array([i * basis[0] + j * basis[1] for i in range(-2, 3) for j in range(-2, 3)], float)
    d = np.sort(np.linalg.norm((surface[None, :, :] + shifts[:, None, :]).reshape(-1, 2) - xy, axis=1))
    return len(d) >= 3 and d[2] - d[0] <= RING_TOL_A


#: R456-D-10: an adsorbate that is one atom needs no RDKit: an element in brackets ("[H]", "[Pt]": SMILES adds no
#: hydrogen to a bracket atom), or one of SMILES' organic-subset elements written alone while hydrogens are not added
#: ("O" is one oxygen atom, the help's own example). Any other text (a charge, an isotope, a molecule) goes to RDKit.
_ONE_ATOM = re.compile(r"^\s*(?:\[([A-Z][a-z]?)\]|(Br|Cl|[BCNOPSFI]))\s*$")


def _one_atom(values: Mapping[str, Any]) -> Optional[Built]:
    """The adsorbate as one atom at the origin, or None when it is not one atom (R456-D-10)."""
    from mace.utils.formula import ELEMENTS
    m = _ONE_ATOM.match(str(values["adsorbate.molecule"]))
    if m is None or (m.group(2) and values.get("adsorbate.hydrogens")) or (m.group(1) or m.group(2)) not in ELEMENTS:
        return None
    symbol = m.group(1) or m.group(2)
    atom = Structure.from_cell([ELEMENTS.index(symbol) + 1], [[0.0, 0.0, 0.0]], None, pbc=(False, False, False))
    return Built(structure=atom, summary=f"{symbol}, 1 atom; one atom")


def _molecule(values: Mapping[str, Any], ctx: Any, seed: Optional[int]) -> Built:
    one = _one_atom(values)
    if one is not None:
        return one
    from mace.builder import molecule
    try:
        return _from_smiles(molecule, values, ctx, seed)
    except RefusedError as exc:                  # a broken RDKit is the adsorbate kind's refusal (F456-182)
        raise deps.retitled(exc, ADSORBATE_TITLE) from None


def _from_smiles(molecule: Any, values: Mapping[str, Any], ctx: Any, seed: Optional[int]) -> Built:
    return molecule.from_smiles(None, {"smiles.text": values["adsorbate.molecule"],
                                       "smiles.hydrogens": bool(values["adsorbate.hydrogens"]),
                                       "smiles.forcefield": values["adsorbate.forcefield"],
                                       "smiles.clean": False}, ctx=ctx, seed=seed)


def adsorbate(source, values, *, ctx=NOCTX, seed=None) -> Built:
    """surface.adsorbate: the source (in ``adsorbate.supercell``) with one molecule whose bonded atom sits on site
    ``adsorbate.index`` of the chosen type, ``adsorbate.height`` above the surface; 2D in MACE's frame, no vacuum."""
    v = _values("surface.adsorbate", values)
    layer, n_cells, _ = _supercell_layer(source, v["adsorbate.supercell"])
    site, k = str(v["adsorbate.site"]), int(v["adsorbate.index"])
    ctx.progress(0.1, "finding the sites")
    found = sites(layer, site, float(v["adsorbate.height"]))
    if not found:
        raise _refuse(R_SURF_3.format(site=site), axis="adsorbate.site", value=site)
    if k > len(found):
        raise _refuse(R_SURF_SITE.format(k=k, n=len(found), site=site, s="" if len(found) == 1 else "s"),
                      axis="adsorbate.index", value=k)
    ctx.check()
    ctx.progress(0.4, "embedding the molecule")
    mol = _molecule(v, ctx, seed)
    m = mol.structure
    b = _bonded(m.numbers)
    placed = _upright(np.asarray(m.positions, float), b) + np.asarray(found[k - 1])
    numbers = list(layer.numbers) + [int(z) for z in m.numbers]
    positions = np.concatenate([np.column_stack([layer.xy, layer.z]), placed])
    fields: Dict[str, Any] = {}
    from mace.utils.formula import ELEMENTS, count_symbols, format_formula
    if layer.labels:
        fields["labels"] = list(layer.labels) + list(m.labels or [ELEMENTS[z - 1] for z in m.numbers])
    if layer.magmoms:
        fields["magmoms"] = list(layer.magmoms) + [0.0] * m.n_sites
    rows = [[float(layer.basis[0, 0]), float(layer.basis[0, 1]), 0.0],
            [float(layer.basis[1, 0]), float(layer.basis[1, 1]), 0.0], None]
    s = Structure.from_cell(numbers, positions.tolist(), rows, pbc=(True, True, False), **fields)
    x, y, z = (round(c, 3) + 0.0 for c in found[k - 1])      # no "-0.000" in the summary
    formula = format_formula(count_symbols(ELEMENTS[q - 1] for q in m.numbers), "hill")
    total = format_formula(count_symbols(ELEMENTS[q - 1] for q in numbers), "hill")
    text = (f"{total}, {s.n_sites:,} atoms; {formula} on {site} site {k} of {len(found)} at ({x:.3f}, {y:.3f}, "
            f"{z:.3f}) Å, {float(v['adsorbate.height']):g} Å above the surface, {ELEMENTS[m.numbers[b] - 1]} bonded, "
            f"{n_cells} cell{'s' if n_cells != 1 else ''}; {mol.summary.split('; ', 1)[-1]}")
    info = {"site": site, "index": k, "sites": len(found), "position": list(found[k - 1]), "bonded": b + 1,
            "cells": n_cells}
    return Built(structure=s, summary=text, report=info, info=info)


def _smiles_atoms(text: str) -> int:
    """The atoms a SMILES writes (bracket atoms, organic-subset atoms and *), its implicit hydrogens left out."""
    return len(_SMILES_ATOM.findall(str(text)))


def adsorbate_estimate(source, values) -> Estimate:
    """surface.adsorbate's estimate (BK15, numpy only): the layer's atoms times the supercell's cells plus the
    molecule's written atoms, and the supercell (with the box ``Structure.to_ase(vacuum=GUI_BOX_VACUUM_A)`` makes);
    ``Estimate(None)`` before a 2D source and a molecule are given, or when implicit hydrogens are added (their
    count needs RDKit)."""
    v = _values("surface.adsorbate", values)
    if source is None or getattr(source, "periodicity", None) != 2 or not v.get("adsorbate.molecule"):
        return Estimate(None)
    if check_supercell(v, source, None) or v.get("adsorbate.hydrogens"):
        return Estimate(None)
    m2 = _in_plane(v["adsorbate.supercell"])[:2, :2]
    n = int(round(np.linalg.det(m2)))
    k = _smiles_atoms(v["adsorbate.molecule"])
    basis = m2 @ layer_of(source).basis
    a, b = basis[0], basis[1]
    na = float(math.hypot(a[0], a[1]))
    bx = float(b[0] * a[0] + b[1] * a[1]) / na
    by = math.sqrt(max(0.0, float(b @ b) - bx * bx))
    z = [p[2] for p in source.positions]
    height = (max(z) - min(z)) + float(v["adsorbate.height"]) + GUI_BOX_VACUUM_A
    return Estimate(n_atoms=source.n_sites * n + k, cell=((na, 0.0, 0.0), (bx, by, 0.0), (0.0, 0.0, height)),
                    summary=f"{source.n_sites * n + k:,} atoms")
