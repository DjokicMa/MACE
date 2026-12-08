"""The fragment kinds' functions (BUILDER §15.4, PB-F1): identify a fragment from a selection and the bonds
it cuts, place a new fragment by aligning its attachment points on those bonds (Kabsch), cap or remove,
then MACE's Clean; molecules and crystals alike.

**The graph.** A structure's own ``bonds`` when it has them (the images from the minimum-image vector along
the periodic axes), else the viewer's bond rule (``mace.preopt.clean.bonded_pairs`` with its images). A
selection is unwrapped by a breadth-first walk over the bonds inside it, so a fragment that crosses a cell
face is whole; a selection that reaches one of its own atoms at a second image percolates (R-frag-6).

**A new fragment** is a library group (``data/fragments.json``) or a SMILES fragment, embedded by
``mace.builder.molecule.from_smiles`` (one SMILES → 3D path; UFF when MMFF has no parameters). Its
attachment points are the H placeholders labeled ``"*n"`` (K1b-C8); the anchor of each is its one bonded
atom. The new bonds are anchor–outside atom at the covalent-radius sum (``mace.preopt.structure_util``'s
table, the one Clean's springs use): one point is placed exactly and turned about the bond in
``TORSION_STEPS`` steps to the angle that keeps it farthest from the host; two to ``MAX_MATCH`` points are
matched by the proper rotation with the smallest RMSD over every assignment.

**The result.** The host's untouched atoms keep their positions, order, labels, magnetic moments and groups;
new atoms are appended; the cell and periodicity are the source's; symmetry is reset. Clean runs with
``keep_symmetry=False`` when asked; R-frag-5 is checked on the final geometry.

An area module (BK4): numpy, ``mace.core`` and ``mace.builder`` at module level; ``rdkit`` (through
``mace.builder.molecule``), ``ase`` and ``mace.preopt`` inside functions.
"""
from __future__ import annotations

import functools
import itertools
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from mace.core.refusal import Choice, Refusal, RefusedError
from mace.core.structure import Structure

from . import deps
from .base import GUI_BOX_VACUUM_A, NOCTX, Built, Estimate

BUILDER_AREA = True          # BK4: an area module (numpy at module level, RDKit and ASE inside functions)

__all__ = ["R_FRAG_1", "R_FRAG_2", "R_FRAG_3", "R_FRAG_4", "R_FRAG_5", "R_FRAG_6", "R_FRAG_7", "R_FRAG_8",
           "R_FRAG_9", "MAX_MATCH", "TORSION_STEPS", "OPEN_MIN", "COLLINEAR_TOL", "OVERLAP_RULE", "LIBRARY_PATH",
           "Cut", "Fragment", "library", "library_choices", "identify", "component", "open_site", "place", "swap",
           "attach", "remove", "remove_estimate", "check_swap", "check_attach", "check_remove",
           "OVERLAP", "OVERLAP_IMAGE", "MAX_IMAGES", "overlap", "overlap_refusal"]

# --- refusals (BK104; CODES R-1: one sentence, no trailing period; atom numbers count from 1) -----------
R_FRAG_1 = "The selection cuts {n} bonds but the new fragment has {m} attachment points"
R_FRAG_2 = "The selected atoms are not one connected fragment"
R_FRAG_3 = "The group needs exactly one attachment point [*]"
R_FRAG_4 = "Removing these atoms leaves no atom"
R_FRAG_5 = "The new fragment overlaps atom {n} after alignment; choose another site or turn on Clean"
#: PB-F1 §1.10 (b)-(d): refusals §15.4 does not list (a percolating selection, too many cut bonds for the
#: exhaustive matching, a heavy atom without a free direction)
R_FRAG_6 = "The selected atoms join their own periodic image; select a finite fragment"
R_FRAG_7 = "The selection cuts {n} bonds; a swap matches at most {max}"
R_FRAG_8 = "Atom {n} has no free direction for a new group; select one of its hydrogens"
#: REV-W19 nit 26: an atom with no bonds (a heavy atom has no direction to take, an H nothing it replaces)
R_FRAG_9 = "Atom {n} has no bonds, so a new group has nothing to align on"

# The four design constants of PB-F1 §1.4-§1.6 (accepted with Q-b4 (i); no independent source). The tests
# read each from here and try it at half and twice (BUILDER.md BK107's practice, round 17).
#: the most cut bonds a swap matches: every assignment is tried (6! = 720, PB-F1 §1.5)
MAX_MATCH = 6
#: the one-point torsion scan: 36 steps of 10° about the new bond (PB-F1 §1.4)
TORSION_STEPS = 36
#: a heavy atom's open direction (minus the sum of its unit bond vectors) shorter than this has no free
#: direction for a new group (PB-F1 §1.6). |sum| is 0 for a saturated tetrahedral site and for a planar or
#: linear one, 1.0 for a tetrahedral site missing one bond; three bonds at a mutual angle θ give
#: sqrt(3 + 6 cos θ), 0.30 at 119°: a site flatter than that has no free side
OPEN_MIN = 0.3
#: Å: attachment and anchor points this close to one line leave the rotation about it to the torsion scan
#: (PB-F1 §1.5)
COLLINEAR_TOL = 0.1
#: R-frag-5: the shared bond rule at half its sum, every pair kind included (BUILDER.md §15.4)
OVERLAP_RULE: Mapping[str, Any] = {"tolerance": 0.5, "bond_min": 0.0, "metal_metal": True}

#: the overlap refusal of a whole built structure (F456-58; one text for every kind that calls ``overlap_refusal``)
OVERLAP = ("Atoms {i} ({a}) and {j} ({b}) are {d} Å apart, under the overlap limit {limit} × the sum of their bond "
           "radii ({cut} Å); nothing was built")
#: the same for an atom and its own periodic image (a cell vector shorter than the limit: a collapsed cell)
OVERLAP_IMAGE = ("Atom {i} ({a}) is {d} Å from its own periodic image, under the overlap limit {limit} × twice its "
                 "bond radius ({cut} Å); nothing was built")
#: the most periodic images the search visits; a cell that needs more is collapsed (F456-58: PORMAKE built nbo here
#: with a volume of 0.2 Å³, a cell vector of 0.0009 Å)
MAX_IMAGES = 20000


def overlap(structure: Structure, limit: float = OVERLAP_RULE["tolerance"],
            rule: Optional[Mapping[str, Any]] = None) -> Optional[Tuple[int, int, float, float]]:
    """The overlap rule on a whole structure (R-frag-5's form, F456-58): the closest pair of atoms nearer than
    ``limit`` × the sum of their bond radii (``structures.bond_pairs``' rule: covalent radii for two metals), as
    ``(i, j, d, cut)`` with 0-based atoms, the distance and that pair's limit in Å; None when no pair is that close
    or ``limit`` is 0. Periodic images count along the structure's periodic directions only (0D to 3D), every image
    within reach. ``rule``: the other keys of ``structures.bond_pairs`` (``metal_metal``, ``bond_min``, ``pairs``),
    OVERLAP_RULE's by default. ``mace.preopt.clean.bonded_pairs`` finds the pairs; without ASE the same rule runs
    in numpy (``_close_pairs``; tests/test_fix_p456e_overlap.py holds the two equal). The search runs on a short
    basis of the lattice (``_reduced``); a cell vector shorter than an atom's own limit, or a cell so flat that more
    than MAX_IMAGES images would be searched (a collapsed cell), is reported as ``(i, i, its length, the limit)``
    without a search."""
    if not limit or not structure.n_sites:
        return None
    opts = dict(OVERLAP_RULE, **dict(rule or {}))
    opts["tolerance"] = float(limit)
    pbc = tuple(bool(p) for p in structure.pbc)
    cell = _reduced(np.array([v if v is not None else (0.0, 0.0, 0.0) for v in structure.lattice], float), pbc)
    pos = np.array(structure.positions, float)
    nums = [int(n) for n in structure.numbers]
    lo, hi = _pair_limits(nums, opts)
    # a cell vector shorter than an atom's own limit, or a cell too flat to search: the atom overlaps its image
    rows = [k for k in range(3) if pbc[k]]
    if rows:
        k = min(rows, key=lambda r: float(np.linalg.norm(cell[r])))
        short = float(np.linalg.norm(cell[k]))
        own = [i for i in range(len(nums)) if lo[i, i] < short < hi[i, i]]
        if own or _image_count(cell, pbc, float(hi.max())) > MAX_IMAGES:
            i = own[0] if own else int(np.argmax(np.diag(hi)))
            return i, i, short, float(hi[i, i])
    try:
        import ase  # noqa: F401
    except ImportError:
        hits = _close_pairs(cell, pos, nums, pbc, opts)
    else:
        from mace.preopt.clean import bonded_pairs
        atoms = structure.to_ase(vacuum=GUI_BOX_VACUUM_A)
        cell = np.array([cell[k] if pbc[k] else atoms.cell.array[k] for k in range(3)])
        atoms.set_cell(cell, scale_atoms=False)
        pos = atoms.positions
        hits = bonded_pairs(atoms, opts)
    if not hits:
        return None
    found = []
    for i, j, image in hits:
        d = float(np.linalg.norm(pos[j] + np.asarray(image, float) @ cell - pos[i]))
        found.append((round(d, 6), int(i), int(j), d, float(hi[i, j])))
    _, i, j, d, cut = min(found)            # the closest pair; equal distances (to 1e-6 Å) by the atoms' order
    return i, j, d, cut


def _pair_limits(nums: Sequence[int], opts: Mapping[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """``structures.bond_pairs``' bounds for every pair of atoms: (bond_min, tolerance × the radii sum), the
    ``pairs`` entries replacing them for their elements; a pair that is never bonded gets an empty range."""
    from mace.gui import structures as S
    z = np.array([n % 100 or n if n > 118 else n for n in nums])
    rb, rc, metal = S._bond_radii(nums), S._covalent(nums), S._is_metal(nums)
    mm = metal[:, None] & metal[None, :]
    mm_on = metal.all() if opts.get("metal_metal") is None else bool(opts.get("metal_metal"))
    hi = float(opts["tolerance"]) * np.where(mm, rc[:, None] + rc[None, :], rb[:, None] + rb[None, :])
    lo = np.full(hi.shape, float(opts.get("bond_min", S.BOND_MIN)))
    hi = np.where(mm & (not mm_on), -1.0, hi)
    for (za, zb), e in (opts.get("pairs") or {}).items():
        sel = ((z[:, None] == za) & (z[None, :] == zb)) | ((z[:, None] == zb) & (z[None, :] == za))
        if e["never"]:
            hi[sel] = -1.0
            continue
        if e["max"]:
            hi[sel] = e["max"]
        if e["min"] is not None:
            lo[sel] = e["min"]
    return lo, hi


def _reduced(cell: np.ndarray, pbc: Sequence[bool]) -> np.ndarray:
    """``cell`` with its periodic rows replaced by a short basis of the same lattice (each vector shortened by
    integer multiples of the others, and of their sum and difference, until none gets shorter), so the image search
    of a skewed cell stays small; the other rows unchanged. Distances do not change: the lattice is the same."""
    out = np.array(cell, float)
    idx = [k for k in range(3) if pbc[k] and np.linalg.norm(out[k]) > 0]
    v = [out[k].copy() for k in idx]
    for _ in range(200):
        changed = False
        for a in range(len(v)):
            for b in range(len(v)):
                n2 = float(v[a] @ v[a])
                if a == b or n2 <= 0:
                    continue
                w = v[b] - round(float(v[b] @ v[a]) / n2) * v[a]
                if w @ w < v[b] @ v[b] - 1e-12:
                    v[b], changed = w, True
        if len(v) == 3:
            for c in range(3):
                a, b = [k for k in range(3) if k != c]
                for s1, s2 in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                    w = v[c] + s1 * v[a] + s2 * v[b]
                    if w @ w < v[c] @ v[c] - 1e-12:
                        v[c], changed = w, True
        if not changed:
            break
    for k, row in zip(idx, v):
        out[k] = row
    return out


def _image_counts(cell: np.ndarray, pbc: Sequence[bool], reach: float) -> List[int]:
    """How many images along each direction can come within ``reach`` (0 along a non-periodic one)."""
    n = []
    for k in range(3):
        if not (pbc[k] and np.linalg.norm(cell[k]) > 0):
            n.append(0)
            continue
        # the distance between neighboring lattice planes (lines) across direction k: a_k's part
        # perpendicular to the other periodic vectors
        a, others = cell[k], [cell[m] for m in range(3) if m != k and pbc[m]]
        if len(others) == 2:
            normal = np.cross(*others)
            spacing = abs(float(a @ normal)) / max(float(np.linalg.norm(normal)), 1e-300)
        elif len(others) == 1:
            u = others[0] / np.linalg.norm(others[0])
            spacing = float(np.linalg.norm(a - (a @ u) * u))
        else:
            spacing = float(np.linalg.norm(a))
        n.append(int(min(np.ceil(reach / max(spacing, 1e-12)), 1e9)))
    return n


def _image_count(cell: np.ndarray, pbc: Sequence[bool], reach: float) -> float:
    return float(np.prod([2.0 * m + 1 for m in _image_counts(cell, pbc, reach)]))


def _close_pairs(cell: np.ndarray, pos: np.ndarray, nums: Sequence[int], pbc: Sequence[bool],
                 opts: Mapping[str, Any]) -> List[Tuple[int, int, Tuple[int, int, int]]]:
    """``structures.bond_pairs`` in numpy (no ASE): (i, j, image) with bond_min < d < the pair's limit, each pair
    once (i < j, or an atom's own image on the positive side), every image along the periodic directions that
    can reach the largest limit."""
    import itertools
    lo, hi = _pair_limits(nums, opts)
    reach = float(hi.max())
    if reach <= 0:
        return []
    n = _image_counts(cell, pbc, reach)
    out = []
    for image in itertools.product(*(range(-m, m + 1) for m in n)):
        shift = np.asarray(image, float) @ cell
        for a in range(0, len(pos), 512):
            d = np.linalg.norm(pos[None, :, :] + shift - pos[a:a + 512, None, :], axis=2)
            ok = (d > lo[a:a + 512]) & (d < hi[a:a + 512])
            for i, j in zip(*np.nonzero(ok)):
                i = int(i) + a
                if i < int(j) or (i == int(j) and image > (0, 0, 0)):
                    out.append((i, int(j), tuple(int(x) for x in image)))
    return out


def overlap_refusal(structure: Structure, limit: float = OVERLAP_RULE["tolerance"], *, axis: str = "",
                    rule: Optional[Mapping[str, Any]] = None) -> Optional[Refusal]:
    """``overlap`` as the OVERLAP refusal (atoms counted from 1; ``axis`` the kind's limit setting), or None."""
    hit = overlap(structure, limit, rule)
    if hit is None:
        return None
    from mace.utils.formula import ELEMENTS
    i, j, d, cut = hit

    def sym(k: int) -> str:
        z = int(structure.numbers[k])
        z = z % 100 or z if z > 118 else z
        return ELEMENTS[z - 1] if 0 < z <= len(ELEMENTS) else f"Z{z}"
    text = OVERLAP_IMAGE if i == j else OVERLAP
    return Refusal(text.format(i=i + 1, a=sym(i), j=j + 1, b=sym(j), d=f"{d:.2f}", limit=f"{float(limit):g}",
                               cut=f"{cut:.2f}"), axis=axis, value=float(limit), category="structure")


LIBRARY_PATH = Path(__file__).resolve().parent / "data" / "fragments.json"
LIBRARY_SCHEMA = "mace.builder.fragments/1"

_TITLES = {"swap": "Replace fragment", "attach": "Attach group", "remove": "Remove and cap"}
_SAME = 1e-12                # numerically parallel unit vectors (the rotation is the identity or a half turn)

Vec3 = Tuple[float, float, float]
Image = Tuple[int, int, int]


def _refuse(text: str, *, axis: str = "", category: str = "structure") -> RefusedError:
    return RefusedError([Refusal(text, axis=axis, category=category)])


# --- the library ---------------------------------------------------------------------------------------

@functools.lru_cache(maxsize=1)
def _library() -> Tuple[Tuple[str, str, str], ...]:
    doc = json.loads(LIBRARY_PATH.read_text(encoding="utf-8"))
    if doc.get("schema") != LIBRARY_SCHEMA:
        raise ValueError(f"{LIBRARY_PATH.name}: schema {doc.get('schema')!r} is not {LIBRARY_SCHEMA}")
    return tuple((name, str(e["smiles"]), str(e["label"])) for name, e in doc["groups"].items())


def library() -> Dict[str, Dict[str, str]]:
    """The fragment library: name -> {"smiles", "label"}, in file order (MACE-authored, MIT)."""
    return {name: {"smiles": smiles, "label": label} for name, smiles, label in _library()}


def library_choices(values: Mapping[str, Any], ctx: Any) -> List[Choice]:
    """``<p>.group``'s choices: every library group, in file order (no RDKit needed)."""
    return [Choice(name, label, True) for name, _, label in _library()]


def _points(smiles: str) -> int:
    """Attachment points in a SMILES text: ``*`` is SMILES's dummy atom and nothing else."""
    return str(smiles).count("*")


# --- the graph -----------------------------------------------------------------------------------------

def _cell(structure: Structure) -> np.ndarray:
    return np.array([v if v is not None else (0.0, 0.0, 0.0) for v in structure.lattice], float)


def _min_image(d: np.ndarray, structure: Structure) -> Image:
    """The image ``n`` (zero on non-periodic axes) that makes ``d + n @ cell`` shortest."""
    axes = [k for k in range(3) if structure.pbc[k]]
    if not axes:
        return (0, 0, 0)
    cell = _cell(structure)
    rows = cell[axes]
    f = np.linalg.lstsq(rows.T, d, rcond=None)[0]
    base = -np.round(f)
    best, out = None, None
    for step in itertools.product((-1, 0, 1), repeat=len(axes)):
        n = base + np.asarray(step, float)
        v = d + n @ rows
        dist = float(v @ v)
        if best is None or dist < best - 1e-12:
            best, out = dist, n
    img = [0, 0, 0]
    for k, a in enumerate(axes):
        img[a] = int(out[k])
    return tuple(img)


def _edges(structure: Structure) -> List[Tuple[int, int, Image]]:
    """(i, j, image) per bond: ``structure.bonds`` with minimum images, else the viewer's bond rule."""
    if structure.bonds:
        pos = np.asarray(structure.positions, float)
        return [(i, j, _min_image(pos[j] - pos[i], structure)) for i, j, _ in structure.bonds]
    from mace.preopt.clean import bonded_pairs
    return [(int(i), int(j), tuple(int(x) for x in img))
            for i, j, img in bonded_pairs(structure.to_ase(vacuum=GUI_BOX_VACUUM_A))]


def _adjacency(structure: Structure) -> List[List[Tuple[int, Image]]]:
    adj: List[List[Tuple[int, Image]]] = [[] for _ in range(structure.n_sites)]
    for i, j, img in _edges(structure):
        adj[i].append((j, img))
        adj[j].append((i, tuple(-x for x in img)))
    return adj


def _add(a: Image, b: Image) -> Image:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


@dataclass(frozen=True)
class Cut:
    """A bond the fragment cuts: ``inside`` (a fragment atom; -1 for an open site) to ``outside`` (a kept
    atom) seen at ``image`` from the fragment's unwrapped frame; positions in that frame."""
    inside: int
    outside: int
    image: Image
    inside_xyz: Vec3
    outside_xyz: Vec3


@dataclass(frozen=True)
class Fragment:
    """A selection's atoms (sorted), their unwrapped positions and the bonds it cuts, ordered by
    (inside, outside, image)."""
    atoms: Tuple[int, ...]
    positions: Tuple[Vec3, ...]
    cuts: Tuple[Cut, ...]


def _xyz(structure: Structure, i: int, image: Image) -> np.ndarray:
    return np.asarray(structure.positions[i], float) + np.asarray(image, float) @ _cell(structure)


def identify(structure: Structure, atoms: Sequence[int], *, adjacency=None) -> Fragment:
    """The fragment of ``atoms`` (0-based): R-frag-2 when the bonds inside it do not connect it, R-frag-6
    when it joins its own periodic image."""
    sel = sorted({int(a) for a in atoms})
    if not sel:
        raise _refuse(R_FRAG_2)
    inside = set(sel)
    adj = _adjacency(structure) if adjacency is None else adjacency
    offset: Dict[int, Image] = {sel[0]: (0, 0, 0)}
    queue = [sel[0]]
    while queue:
        i = queue.pop(0)
        for j, img in adj[i]:
            if j not in inside:
                continue
            n = _add(offset[i], img)
            if j not in offset:
                offset[j] = n
                queue.append(j)
            elif offset[j] != n:
                raise _refuse(R_FRAG_6)
    if len(offset) != len(sel):
        raise _refuse(R_FRAG_2)
    cuts = []
    for a in sel:
        for o, img in adj[a]:
            if o not in inside:
                n = _add(offset[a], img)
                cuts.append((a, o, n))
    cuts.sort()
    return Fragment(
        atoms=tuple(sel), positions=tuple(tuple(float(x) for x in _xyz(structure, a, offset[a])) for a in sel),
        cuts=tuple(Cut(a, o, n, tuple(float(x) for x in _xyz(structure, a, offset[a])),
                       tuple(float(x) for x in _xyz(structure, o, n))) for a, o, n in cuts))


def component(structure: Structure, atom: int) -> Tuple[int, ...]:
    """The connected component of ``atom`` (0-based, sorted), periodic bonds included."""
    adj = _adjacency(structure)
    seen = {int(atom)}
    queue = [int(atom)]
    while queue:
        i = queue.pop()
        for j, _ in adj[i]:
            if j not in seen:
                seen.add(j)
                queue.append(j)
    return tuple(sorted(seen))


def open_site(structure: Structure, atom: int, *, adjacency=None) -> Fragment:
    """An attachment site on a kept atom: the open direction, minus the sum of its unit bond vectors
    (R-frag-8 when shorter than ``OPEN_MIN``, R-frag-9 with no bond), as one cut with no inside atom."""
    adj = _adjacency(structure) if adjacency is None else adjacency
    here = np.asarray(structure.positions[atom], float)
    total = np.zeros(3)
    for j, img in adj[atom]:
        v = _xyz(structure, j, img) - here
        total -= v / np.linalg.norm(v)
    if not adj[atom]:
        raise _refuse(R_FRAG_9.format(n=atom + 1), axis="attach.atom")
    size = float(np.linalg.norm(total))
    if size < OPEN_MIN:
        raise _refuse(R_FRAG_8.format(n=atom + 1), axis="attach.atom")
    point = here + total / size
    return Fragment(atoms=(), positions=(), cuts=(Cut(-1, int(atom), (0, 0, 0), tuple(float(x) for x in point),
                                                      tuple(float(x) for x in here)),))


def _attach_site(structure: Structure, atom: int, adjacency=None) -> Fragment:
    """``attach.atom``: a hydrogen (an H placeholder too) is replaced, another atom gains the group."""
    adj = _adjacency(structure) if adjacency is None else adjacency
    if structure.numbers[atom] == 1:
        if not adj[atom]:
            raise _refuse(R_FRAG_9.format(n=atom + 1), axis="attach.atom")
        frag = identify(structure, [atom], adjacency=adj)
        if len(frag.cuts) != 1:
            raise _refuse(R_FRAG_1.format(n=len(frag.cuts), m=1), axis="attach.atom")
        return frag
    return open_site(structure, atom, adjacency=adj)


# --- geometry --------------------------------------------------------------------------------------------

def _covalent(numbers: Sequence[int]) -> np.ndarray:
    from mace.preopt.structure_util import _covalent as cov
    return cov(numbers)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def _rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues: the rotation by ``angle`` (radians) about the unit vector ``axis``."""
    k = _unit(axis)
    kx = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + math.sin(angle) * kx + (1.0 - math.cos(angle)) * (kx @ kx)


def _turn(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The smallest rotation taking the unit vector ``a`` onto the unit vector ``b``."""
    c = float(np.clip(a @ b, -1.0, 1.0))
    if c > 1.0 - _SAME:
        return np.eye(3)
    if c < -1.0 + _SAME:
        helper = np.eye(3)[int(np.argmin(np.abs(a)))]
        return _rotation(np.cross(a, helper), math.pi)
    return _rotation(np.cross(a, b), math.acos(c))


def _kabsch(src: np.ndarray, dst: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """The proper rotation ``r`` and translation ``t`` minimizing |src @ r.T + t - dst|; and the RMSD."""
    cs, cd = src.mean(axis=0), dst.mean(axis=0)
    h = (src - cs).T @ (dst - cd)
    u, _, vt = np.linalg.svd(h)
    d = 1.0 if np.linalg.det(vt.T @ u.T) >= 0 else -1.0
    r = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    t = cd - cs @ r.T
    rmsd = float(math.sqrt(((src @ r.T + t - dst) ** 2).sum() / len(src)))
    return r, t, rmsd


def _axis(points: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """The best line through ``points``: centroid, direction and the largest distance of a point from it."""
    c = points.mean(axis=0)
    q = points - c
    _, _, vt = np.linalg.svd(q)
    u = vt[0]
    off = q - np.outer(q @ u, u)
    return c, u, float(np.sqrt((off ** 2).sum(axis=1)).max())


class _Host:
    """The host atoms a new fragment must clear, with minimum-image distances along periodic axes."""

    def __init__(self, structure: Structure, atoms: Sequence[int]):
        self.pos = np.asarray([structure.positions[i] for i in atoms], float).reshape(-1, 3)
        axes = [k for k in range(3) if structure.pbc[k]]
        rows = _cell(structure)[axes]
        self.rows = rows
        self.shifts = (np.asarray(list(itertools.product((-1, 0, 1), repeat=len(axes))), float) @ rows
                       if axes else np.zeros((1, 3)))
        self.inv = np.linalg.pinv(rows.T) if axes else None

    def nearest(self, xyz: np.ndarray) -> float:
        """The smallest distance from any point of ``xyz`` to any host atom."""
        if not len(self.pos) or not len(xyz):
            return math.inf
        d = xyz[:, None, :] - self.pos[None, :, :]
        if self.inv is not None:
            d = d - np.round(d @ self.inv.T) @ self.rows
            d = d[:, :, None, :] + self.shifts[None, None, :, :]
        return float(np.sqrt((d ** 2).sum(axis=-1)).min())


def _torsion(x: np.ndarray, keep: Sequence[int], center: np.ndarray, axis: np.ndarray, host: _Host) -> np.ndarray:
    """``x`` turned about ``axis`` through ``center`` to the first of ``TORSION_STEPS`` angles with the
    largest smallest distance from the kept fragment atoms to the host."""
    best, best_x = -1.0, x
    for k in range(TORSION_STEPS):
        r = _rotation(axis, 2.0 * math.pi * k / TORSION_STEPS)
        y = (x - center) @ r.T + center
        score = host.nearest(y[list(keep)])
        if score > best + 1e-9:
            best, best_x = score, y
    return best_x


@dataclass(frozen=True)
class _New:
    """An embedded new fragment: positions, its attachment points (placeholder, anchor) in point order."""
    structure: Structure
    points: Tuple[Tuple[int, int], ...]


def _new_of(new: Structure) -> _New:
    from mace.builder.molecule import placeholders_of
    places = placeholders_of(new)
    pairs = []
    for site, _ in sorted(places.items(), key=lambda kv: (kv[1], kv[0])):
        nb = [j if i == site else i for i, j, _ in new.bonds if site in (i, j)]
        if len(nb) != 1 or nb[0] in places:
            raise _refuse(R_FRAG_3, category="input")
        pairs.append((site, nb[0]))
    return _New(new, tuple(pairs))


def _align(structure: Structure, frag: Fragment, new: _New, removed: Sequence[int]
           ) -> Tuple[np.ndarray, List[Tuple[int, int]], Optional[float]]:
    """The new fragment's positions in the fragment's frame, the new bonds (outside atom, new site) and the
    largest bond-length residual (None when the bonds are exact)."""
    x0 = np.asarray(new.structure.positions, float)
    zs = new.structure.numbers
    places = {p for p, _ in new.points}
    keep = [i for i in range(len(zs)) if i not in places]
    outside = {c.outside for c in frag.cuts}
    host = _Host(structure, [i for i in range(structure.n_sites) if i not in set(removed) and i not in outside])
    n = len(frag.cuts)
    if n == 0:
        target = np.asarray(frag.positions, float).mean(axis=0)
        return x0 - x0[keep].mean(axis=0) + target, [], None
    if n == 1:
        cut, (p, q) = frag.cuts[0], new.points[0]
        o, a = np.asarray(cut.outside_xyz, float), np.asarray(cut.inside_xyz, float)
        u = _unit(a - o)
        anchor = o + float(_covalent([structure.numbers[cut.outside], zs[q]]).sum()) * u
        r = _turn(_unit(x0[p] - x0[q]), -u)
        x = (x0 - x0[q]) @ r.T + anchor
        return _torsion(x, keep, anchor, u, host), [(cut.outside, q)], None
    best = None
    for perm in itertools.permutations(range(n)):
        src, dst = [], []
        for k, c in zip(perm, frag.cuts):
            p, q = new.points[k]
            d = float(_covalent([zs[q], structure.numbers[c.outside]]).sum())
            src += [x0[q] + d * _unit(x0[p] - x0[q]), x0[q]]
            dst += [c.outside_xyz, c.inside_xyz]
        src_a, dst_a = np.asarray(src, float), np.asarray(dst, float)
        r, t, rmsd = _kabsch(src_a, dst_a)
        if best is None or rmsd < best[0] - 1e-12:
            best = (rmsd, perm, r, t, src_a, dst_a)
    _, perm, r, t, src_a, dst_a = best
    x = x0 @ r.T + t
    center, u, off = _axis(dst_a)
    if off < COLLINEAR_TOL or _axis(src_a)[2] < COLLINEAR_TOL:      # the rotation about the line is free
        x = _torsion(x, keep, center, u, host)
    links = [(c.outside, new.points[k][1]) for k, c in zip(perm, frag.cuts)]
    residual = 0.0
    for k, c in zip(perm, frag.cuts):
        q = new.points[k][1]
        d = float(np.linalg.norm(x[q] - np.asarray(c.outside_xyz, float)))
        residual = max(residual, abs(d - float(_covalent([zs[q], structure.numbers[c.outside]]).sum())))
    return x, links, residual


# --- the result --------------------------------------------------------------------------------------------

def _symbols(numbers: Sequence[int]) -> List[str]:
    from ase.data import chemical_symbols
    return [chemical_symbols[int(z)] for z in numbers]


def _formula(numbers: Sequence[int]) -> str:
    """Hill order: C, H, then the rest alphabetically (all alphabetically without carbon)."""
    counts: Dict[str, int] = {}
    for s in _symbols(numbers):
        counts[s] = counts.get(s, 0) + 1
    first = [s for s in ("C", "H") if s in counts] if "C" in counts else []
    order = first + sorted(s for s in counts if s not in first)
    return "".join(f"{s}{counts[s] if counts[s] > 1 else ''}" for s in order) or "nothing"


def _assemble(source: Structure, removed: Sequence[int], numbers: Sequence[int], positions: np.ndarray,
              inner: Sequence[Tuple[int, int, float]], links: Sequence[Tuple[int, int]], *, charge: int = 0,
              unpaired: int = 0) -> Tuple[Structure, List[int]]:
    """The host without ``removed``, then the new atoms (``inner``: their own bonds, local indices;
    ``links``: (host atom, new atom) bonds of order 1). Returns the result and the kept host indices."""
    gone = set(removed)
    kept = [i for i in range(source.n_sites) if i not in gone]
    index = {old: new for new, old in enumerate(kept)}
    base = len(kept)
    nums = [source.numbers[i] for i in kept] + [int(z) for z in numbers]
    pos = [source.positions[i] for i in kept] + [tuple(float(v) for v in p) for p in positions]
    fields: Dict[str, Any] = {}
    if source.labels:
        fields["labels"] = tuple(source.labels[i] for i in kept) + tuple(_symbols(numbers))
    if source.magmoms:
        fields["magmoms"] = tuple(source.magmoms[i] for i in kept) + (0.0,) * len(numbers)
    if source.groups:
        fields["groups"] = tuple(source.groups[i] for i in kept) + ("",) * len(numbers)
    if source.bonds:
        bonds = {(index[i], index[j], float(o)) for i, j, o in source.bonds if i in index and j in index}
        bonds |= {(min(base + i, base + j), max(base + i, base + j), float(o)) for i, j, o in inner}
        bonds |= {(min(index[h], base + k), max(index[h], base + k), 1.0) for h, k in links}
        fields["bonds"] = tuple(sorted(bonds))
    n_unpaired = source.n_unpaired
    if unpaired:
        n_unpaired = (n_unpaired or 0) + int(unpaired)
    lic = tuple(p for p in source.provenance if p[0] == "source_license")
    result = Structure.from_cell(nums, pos, source.lattice, pbc=source.pbc, charge=int(source.charge + charge),
                                 n_unpaired=n_unpaired, provenance=lic, **fields)
    return result, kept


def _clean(structure: Structure) -> Tuple[Structure, str]:
    """MACE's Clean with ``keep_symmetry=False`` on a boxed copy, positions mapped back (PB-S1's rule), with the
    Builder workers' thread cap (``envs.THREADS``): uncapped, BLAS took every core and was slower than one."""
    import dataclasses
    from mace.preopt import clean as clean_mod
    from mace.properties.registry import _capped
    from . import envs
    atoms = structure.to_ase(vacuum=GUI_BOX_VACUUM_A)
    shift = [float(atoms.positions[0][k]) - structure.positions[0][k] for k in range(3)]
    try:
        with _capped(envs.THREADS):
            res = clean_mod.clean(atoms, keep_symmetry=False)
    except clean_mod.NothingToClean:
        return structure, "MACE Clean: nothing to clean"
    pos = tuple(tuple(float(p[k]) - shift[k] for k in range(3)) for p in res["atoms"].positions)
    return dataclasses.replace(structure, positions=pos), "MACE Clean" + ("" if res.get("converged") else
                                                                        " (stopped before converging)")


def _check_overlap(result: Structure, kept: Sequence[int]) -> None:
    """R-frag-5: a new atom closer to a host atom than half the bond-rule sum (the final geometry)."""
    from mace.preopt.clean import bonded_pairs
    base = len(kept)
    hits = sorted(min(i, j) for i, j, _ in bonded_pairs(result.to_ase(vacuum=GUI_BOX_VACUUM_A), dict(OVERLAP_RULE))
                  if (i >= base) != (j >= base))
    if hits:
        raise _refuse(R_FRAG_5.format(n=kept[hits[0]] + 1), category="build")


def _bookkeeping(source: Structure, result: Structure, kept: Sequence[int], added: int) -> List[str]:
    """PB-F1 §1.7 and §1.10 (e): the result's charge (the source's plus the new fragment's) and unpaired
    electrons, stated; MACE does not know the removed atoms' share of a charge."""
    out = []
    removed = len(kept) < source.n_sites
    if result.charge or added or (source.charge and removed):
        why = ([f"the new fragment's {added:+d} added"] if added else []) + \
            (["the removed atoms' share is not known"] if removed and (source.charge or added) else [])
        out.append(f"total charge {result.charge:+d}" + (f" ({', '.join(why)})" if why else ""))
    if result.n_unpaired:
        out.append(f"{result.n_unpaired} unpaired electron{'s' if result.n_unpaired != 1 else ''}")
    return out


def _finish(kind: str, source: Structure, result: Structure, kept: Sequence[int], values: Mapping[str, Any],
            parts: List[str], ctx: Any, *, added: int = 0) -> Built:
    parts += _bookkeeping(source, result, kept, added)
    if values.get(kind + ".clean", True):
        ctx.progress(0.7, "MACE Clean")
        result, note = _clean(result)
        parts.append(note)
    else:
        parts.append("no Clean")
    _check_overlap(result, kept)
    if source.velocities:
        parts.append("velocities dropped")
    head = f"{_formula(result.numbers)}, {result.n_sites:,} atoms"
    return Built(structure=result, summary="; ".join([head] + [p for p in parts if p]))


# --- the new fragment ------------------------------------------------------------------------------------

def _smiles_of(values: Mapping[str, Any], prefix: str) -> Tuple[str, str]:
    """(SMILES, what to call it in the summary)."""
    if values.get(prefix + ".with", "library") == "library":
        name = values[prefix + ".group"]
        return library()[name]["smiles"], f"library group {name}"
    return str(values[prefix + ".smiles"]), "SMILES fragment"


def _embed(smiles: str, *, ctx: Any, seed: Optional[int], title: Optional[str] = None) -> Tuple[_New, List[str]]:
    """``molecule.from_smiles`` with MMFF, else UFF when MMFF has no parameters (PB-F1 §1.10 (h)); a missing or
    broken component's refusal under the calling kind's ``title`` (BK82, F456-54), not Molecule from SMILES'."""
    from mace.builder import molecule
    vals = {"smiles.text": smiles, "smiles.hydrogens": True, "smiles.forcefield": "mmff", "smiles.clean": False}
    notes: List[str] = []
    try:
        try:
            built = molecule.from_smiles(None, vals, ctx=ctx, seed=seed)
        except RefusedError as exc:
            if exc.refusals[0].reason != molecule.R_MOL_3:
                raise
            built = molecule.from_smiles(None, dict(vals, **{"smiles.forcefield": "uff"}), ctx=ctx, seed=seed)
            notes.append("UFF for the new fragment (MMFF has no parameters for it)")
    except RefusedError as exc:
        if title is None:
            raise
        raise deps.retitled(exc, title) from None
    return _new_of(built.structure), notes


def _new_parts(new: _New) -> Tuple[List[int], List[Tuple[int, int, float]]]:
    """The new fragment's atoms without its placeholders (their indices) and its own bonds, renumbered."""
    places = {p for p, _ in new.points}
    keep = [i for i in range(new.structure.n_sites) if i not in places]
    local = {old: k for k, old in enumerate(keep)}
    inner = [(local[i], local[j], float(o)) for i, j, o in new.structure.bonds if i in local and j in local]
    return keep, inner


def place(structure: Structure, fragment: Fragment, new: Any, *, seed: Optional[int] = None,
          clean: bool = False, ctx: Any = NOCTX) -> Structure:
    """The core of ``fragment.swap`` and ``fragment.attach``: ``fragment`` (from ``identify`` or
    ``open_site``) replaced by ``new`` (an embedded ``Structure`` with H placeholders ``"*n"``, or a SMILES
    text embedded with ``seed``), then Clean when ``clean``; R-frag-1, R-frag-5 and R-frag-7 apply."""
    if isinstance(new, Structure):
        emb = _new_of(new)
    else:
        with deps.require("rdkit", _TITLES["swap"]):
            emb, _ = _embed(str(new), ctx=ctx, seed=seed, title=_TITLES["swap"])
    built = _replace(structure, fragment, emb, {"x.clean": bool(clean)}, "x", [], ctx)
    return built.structure


def _replace(source: Structure, frag: Fragment, new: _New, values: Mapping[str, Any], kind: str,
             parts: List[str], ctx: Any) -> Built:
    n = len(frag.cuts)
    if n > MAX_MATCH:
        raise _refuse(R_FRAG_7.format(n=n, max=MAX_MATCH))
    if len(new.points) != n:
        raise _refuse(R_FRAG_1.format(n=n, m=len(new.points)), category="input")
    ctx.progress(0.4, "placing the new fragment")
    x, links, residual = _align(source, frag, new, frag.atoms)
    keep, inner = _new_parts(new)
    local = {old: k for k, old in enumerate(keep)}
    result, kept = _assemble(source, frag.atoms, [new.structure.numbers[i] for i in keep], x[keep], inner,
                             [(h, local[q]) for h, q in links], charge=new.structure.charge,
                             unpaired=new.structure.n_unpaired or 0)
    if n == 1:
        parts.append("1 cut bond at the covalent-radius sum")
    elif n:
        parts.append(f"{n} cut bonds matched (largest bond-length residual {residual:.3f} Å)")
    else:
        parts.append("no cut bond: placed at the fragment's center")
    ctx.check()
    return _finish(kind, source, result, kept, values, parts, ctx, added=new.structure.charge)


# --- the kinds ----------------------------------------------------------------------------------------------

def swap(source: Structure, values: Mapping[str, Any], *, ctx: Any = NOCTX, seed: Optional[int] = None) -> Built:
    """``fragment.swap``: the selection and its cut bonds, a library group or SMILES fragment with as many
    attachment points, matched by Kabsch on the cut bonds, then Clean."""
    with deps.require("rdkit", _TITLES["swap"]):
        frag = identify(source, values["swap.atoms"])
        n = len(frag.cuts)
        if n > MAX_MATCH:
            raise _refuse(R_FRAG_7.format(n=n, max=MAX_MATCH))
        smiles, what = _smiles_of(values, "swap")
        if _points(smiles) != n:
            raise _refuse(R_FRAG_1.format(n=n, m=_points(smiles)), category="input")
        ctx.progress(0.1, "embedding the new fragment")
        new, notes = _embed(smiles, ctx=ctx, seed=seed, title=_TITLES["swap"])
        old = [source.numbers[i] for i in frag.atoms]
        parts = [f"replaced {_formula(old)} ({len(old)} atoms) with {what} {smiles}"] + notes
        return _replace(source, frag, new, values, "swap", parts, ctx)


def attach(source: Structure, values: Mapping[str, Any], *, ctx: Any = NOCTX, seed: Optional[int] = None) -> Built:
    """``fragment.attach``: a group in place of a hydrogen, or on another atom along its open direction."""
    with deps.require("rdkit", _TITLES["attach"]):
        atom = int(values["attach.atom"][0])
        site = _attach_site(source, atom)
        smiles, what = _smiles_of(values, "attach")
        if _points(smiles) != 1:
            raise _refuse(R_FRAG_3, axis="attach.smiles", category="input")
        ctx.progress(0.1, "embedding the group")
        new, notes = _embed(smiles, ctx=ctx, seed=seed, title=_TITLES["attach"])
        z = _symbols([source.numbers[atom]])[0]
        where = f"in place of H {atom + 1}" if site.atoms else f"on {z} {atom + 1}"
        parts = [f"attached {what} {smiles} {where}"] + notes
        return _replace(source, site, new, values, "attach", parts, ctx)


def _cut_bonds(source: Structure, removed: Sequence[int]) -> List[Tuple[int, int, Image]]:
    """(removed atom, kept atom, image of the kept atom seen from the removed one) per bond cut."""
    gone = set(removed)
    return sorted((i, j, img) if i in gone else (j, i, tuple(-x for x in img)) for i, j, img in _edges(source)
                  if (i in gone) != (j in gone))


def remove(source: Structure, values: Mapping[str, Any], *, ctx: Any = NOCTX, seed: Optional[int] = None) -> Built:
    """``fragment.remove``: delete the atoms; with ``remove.cap == "H"`` each kept atom that loses a bond gets
    an H along it at the covalent-radius sum."""
    gone = sorted({int(a) for a in values["remove.atoms"]})
    if len(gone) >= source.n_sites:
        raise _refuse(R_FRAG_4, axis="remove.atoms")
    cap = values.get("remove.cap", "H") == "H"
    caps, links = [], []
    if cap:
        r_h = float(_covalent([1])[0])
        for k, (a, o, img) in enumerate(_cut_bonds(source, gone)):
            here = np.asarray(source.positions[o], float)
            toward = _xyz(source, a, tuple(-x for x in img)) - here
            caps.append(here + (float(_covalent([source.numbers[o]])[0]) + r_h) * _unit(toward))
            links.append((o, k))
    result, kept = _assemble(source, gone, [1] * len(caps), np.asarray(caps, float).reshape(-1, 3), [], links)
    old = [source.numbers[i] for i in gone]
    parts = [f"removed {_formula(old)} ({len(gone)} atom{'s' if len(gone) != 1 else ''})",
             f"{len(caps)} H cap{'s' if len(caps) != 1 else ''}" if cap else "no caps"]
    return _finish("remove", source, result, kept, values, parts, ctx)


def remove_estimate(source: Optional[Structure], values: Mapping[str, Any]) -> Estimate:
    """BK15, count arithmetic: n - removed + (cut bonds when capped); the source's outline cell."""
    atoms = (values or {}).get("remove.atoms")
    if source is None or not atoms:
        return Estimate(None)
    gone = {int(a) for a in atoms}
    cap = (values or {}).get("remove.cap") or "H"
    n = source.n_sites - len(gone) + (len(_cut_bonds(source, gone)) if cap == "H" else 0)
    cell = source.to_ase(vacuum=GUI_BOX_VACUUM_A).cell[:]
    return Estimate(n_atoms=n, cell=tuple(tuple(float(x) for x in row) for row in cell),
                    summary=f"{n:,} atoms")


# --- checks before a run (BK104: the surfaces show these before a pool task starts) -----------------------

def _selection(values: Mapping[str, Any], key: str, structure: Any) -> Optional[List[int]]:
    atoms = values.get(key)
    if structure is None or not atoms or not isinstance(structure, Structure):
        return None
    atoms = [int(a) for a in atoms]
    return atoms if all(0 <= a < structure.n_sites for a in atoms) else None


def check_swap(values: Mapping[str, Any], structure: Any, ctx: Any) -> List[Refusal]:
    """R-frag-2, R-frag-6, R-frag-7 and R-frag-1 for the selection and the chosen fragment."""
    atoms = _selection(values, "swap.atoms", structure)
    if atoms is None:
        return []
    try:
        n = len(identify(structure, atoms).cuts)
    except RefusedError as exc:
        return list(exc.refusals)
    except ImportError:
        return []
    if n > MAX_MATCH:
        return [Refusal(R_FRAG_7.format(n=n, max=MAX_MATCH), axis="swap.atoms", category="structure")]
    if (values.get("swap.with") or "library") == "library":
        group = library().get(values.get("swap.group") or "")
        m = _points(group["smiles"]) if group else None
    else:
        m = _points(values["swap.smiles"]) if values.get("swap.smiles") else None
    if m is not None and m != n:
        return [Refusal(R_FRAG_1.format(n=n, m=m), axis="swap.atoms", category="input")]
    return []


def check_attach(values: Mapping[str, Any], structure: Any, ctx: Any) -> List[Refusal]:
    """R-frag-8 or R-frag-1 for the atom, R-frag-3 for a SMILES group."""
    atoms = _selection(values, "attach.atom", structure)
    if atoms is None:
        return []
    out: List[Refusal] = []
    try:
        _attach_site(structure, atoms[0])
    except RefusedError as exc:
        out += list(exc.refusals)
    except ImportError:
        return []
    if (values.get("attach.with") or "library") == "smiles" and values.get("attach.smiles") \
            and _points(values["attach.smiles"]) != 1:
        out.append(Refusal(R_FRAG_3, axis="attach.smiles", category="input"))
    return out


def check_remove(values: Mapping[str, Any], structure: Any, ctx: Any) -> List[Refusal]:
    """R-frag-4."""
    atoms = _selection(values, "remove.atoms", structure)
    if atoms is not None and len(set(atoms)) >= structure.n_sites:
        return [Refusal(R_FRAG_4, axis="remove.atoms", category="structure")]
    return []
