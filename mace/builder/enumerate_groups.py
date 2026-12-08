"""The enumeration of functional groups (BUILDER §15.5, PB-E2a): ``enumerate.groups`` places a set of library
groups on chosen sites of a molecule, chain, slab or crystal, one candidate per symmetry-distinct placement,
streamed into a job folder by ``mace.builder.jobs``.

**Symmetry.** The base's symmetry is a group of atom permutations. A periodic base (1D, 2D or 3D) takes spglib's
operations (``cell._dataset`` at ``SYMPREC``) of its cell, the non-periodic axes boxed with
``GUI_BOX_VACUUM_A`` of vacuum; an operation maps atom ``i`` to the atom of the same element within twice
``SYMPREC`` of its image (minimum image along the periodic axes, one common shift across the box), and an
operation that does not map every atom is dropped. A box keeps the operations of a slab's layer group and the
two-fold and mirror operations of a chain; a three-, four- or six-fold axis along a chain is not one of a
rectangular box's, so such a chain is treated with the lower group (a candidate may then appear twice; the count
stays exact for the group used). A molecule (0D) has no cell for spglib: its point group is found from the
coordinates, every orthogonal map (proper or improper) about the centroid that takes a basis of two or three
atoms onto atoms of the same elements at the same distances, kept when it maps every atom within ``MOL_SYMPREC``.
The estimate runs in the GUI's request thread, so this path uses numpy only (BK15), not RDKit.

**Candidates.** For k = 1 ... ``groups.max_per_cell``, every assignment of k distinct selected sites to groups
of the set (a group may repeat) as the sorted tuple of (site, group) pairs. Two assignments are one candidate
when an operation maps one onto the other with the groups matching; the candidate is its smallest member inside
the selection (for a selection the symmetry keeps, the smallest image of all). Candidates come in increasing k,
then in that tuple's order; nothing iterates a set unsorted (BK59).

**Placement.** Each candidate's groups are placed one site at a time through the core of ``fragment.attach``
(``fragments._attach_site``, then ``fragments.place`` without Clean): a hydrogen is replaced, another atom
gains the group along its open direction. Sites go in descending atom number, so a replaced hydrogen never
renumbers a site still to come. The last placement runs MACE's Clean when ``groups.clean``. The embedding seed
of candidate j is the j-th draw of ``random.Random(seed).randrange``, drawn for skipped candidates too, so a
resumed job regenerates equal candidates (BK61). A candidate refused R-frag-5 (overlap) or R-frag-8/9 (no free
direction) is skipped and counted; the job's numbering has no gap.

**Estimate.** Burnside's lemma over the site permutations: for each k, the mean over the operations of the
assignments an operation fixes (a cycle of length L either holds no group or one group on all of its L sites:
the coefficient of x^k in the product of (1 + m x^L)). Exact when the selection is a union of orbits; otherwise
the selection's candidates are counted by the enumeration itself when its assignments times the operations
are at most ``EXACT_LIMIT`` (the estimate runs in the GUI's request thread), else the count over the selection's
orbits is a bound (``count_is_bound``).

An area module (BK4): numpy, ``mace.core`` and ``mace.builder`` at module level; spglib (through
``cell._dataset``), ase and RDKit (through ``fragments``) inside functions. Named ``enumerate_groups``, not
``enumerate``: importing a submodule binds its name in the package's namespace, where ``mace.builder``'s own
code calls the builtin ``enumerate``.
"""
from __future__ import annotations

import logging
import math
import random
import re
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from mace.core.refusal import Refusal, RefusedError
from mace.core.structure import Structure

from . import deps, fragments
from .base import COMMON_SPECS, GUI_BOX_VACUUM_A, NOCTX, Estimate
from .kinds import enumerate_groups as _groups_kinds

BUILDER_AREA = True          # BK4: an area module (numpy at module level, spglib, ase and RDKit inside functions)

__all__ = ["R_ENUM_1", "UNKNOWN_GROUP", "SKIPPED", "SYMPREC", "MOL_SYMPREC", "EXACT_LIMIT", "permutations",
           "orbits", "is_invariant", "burnside", "count", "candidates", "groups", "estimate", "check_set",
           "check_count"]

log = logging.getLogger(__name__)

#: the kind's title (its manifest's): a component's refusal raised while a candidate is placed is shown under it
TITLE = next(k.title for k in _groups_kinds.KINDS if k.id == "enumerate.groups")     # the kind's own (EFG-11)
#: BUILDER §15.5's refusal, word for word
R_ENUM_1 = "The selected sites have no symmetry-distinct placement for {n} groups per cell"
UNKNOWN_GROUP = "{name} is not a group of MACE's fragment library"
#: the line a job shows when candidates were skipped (a forced ``ctx.progress`` at the end: the CLI prints it)
SKIPPED = "{n:,} of {m:,} placements skipped ({why})"
_WHY = {"direction": "{n:,} with a site that has no free direction", "overlap": "{n:,} with overlapping atoms"}

#: Å: spglib's tolerance for a periodic base (BUILDER §15.5 names ``cell._dataset``; its default)
SYMPREC = 1e-3
#: Å: a molecule's symmetry operation maps every atom within this distance of an atom of the same element
#: (a design constant: an optimized or force-field geometry is symmetric to about 1e-3 Å, and this stays far below
#: the 0.4 Å by which ethylene carbonate's twisted ring breaks its graph's other symmetries)
MOL_SYMPREC = 0.1
#: the most assignment-operation checks the estimate makes to count a selection the symmetry does not keep exactly
#: (about a second; beyond it the count is a bound)
EXACT_LIMIT = 2000000
#: Å: a basis atom of the 0D search is at least this far from the centroid, the first atom's line and the plane
_BASIS_MIN = 0.3


def _refuse(text: str, *, axis: str = "", category: str = "input") -> RefusedError:
    return RefusedError([Refusal(text, axis=axis, category=category)])


def _pattern(template: str) -> "re.Pattern[str]":
    return re.compile("^" + re.escape(template).replace(re.escape("{n}"), r"\d+") + "$")


#: the placement refusals that skip a candidate, by reason
_SKIP = (("overlap", _pattern(fragments.R_FRAG_5)), ("direction", _pattern(fragments.R_FRAG_8)),
         ("direction", _pattern(fragments.R_FRAG_9)))

Perm = Tuple[int, ...]
Pair = Tuple[int, str]


# --- the site permutations -----------------------------------------------------------------------------------

def _closure(perms: Sequence[Perm], n: int) -> Tuple[Perm, ...]:
    """The group the permutations generate (they normally are one already), sorted, identity first."""
    ident = tuple(range(n))
    gens = [np.asarray(p, dtype=np.int64) for p in sorted(set(perms)) if p != ident]
    seen = {ident: None}
    queue = [np.arange(n, dtype=np.int64)]
    while queue:
        e = queue.pop()
        for g in gens:
            c = g[e]
            key = tuple(int(v) for v in c)
            if key not in seen:
                seen[key] = None
                queue.append(c)
    return tuple(sorted(seen))


def _space_permutations(structure: Structure, symprec: float) -> List[Perm]:
    """spglib's operations of the (boxed) cell as atom permutations."""
    from .cell import _dataset
    atoms = structure.to_ase(vacuum=GUI_BOX_VACUUM_A)
    cell = np.asarray(atoms.cell[:], float)
    frac = np.asarray(atoms.get_scaled_positions(wrap=False), float)
    numbers = np.asarray(structure.numbers, dtype=np.int64)
    n = len(numbers)
    ds = _dataset(cell, frac, numbers, symprec, title=TITLE)
    if ds is None:
        return [tuple(range(n))]
    fixed = [k for k in range(3) if not structure.pbc[k]]
    species = [np.flatnonzero(numbers == z) for z in sorted(set(numbers.tolist()))]
    out = []
    for rot, trans in zip(np.asarray(ds.rotations, float), np.asarray(ds.translations, float)):
        image = frac @ rot.T + trans
        perm = np.full(n, -1, dtype=np.int64)
        shift = np.zeros((n, 3))
        ok = True
        for idx in species:
            for start in range(0, len(idx), 512):
                rows = idx[start:start + 512]
                d = image[rows][:, None, :] - frac[idx][None, :, :]
                whole = np.round(d)
                dist = np.linalg.norm((d - whole) @ cell, axis=2)
                best = np.argmin(dist, axis=1)
                if dist[np.arange(len(rows)), best].max() > 2 * symprec:
                    ok = False
                    break
                perm[rows] = idx[best]
                shift[rows] = whole[np.arange(len(rows)), best]
            if not ok:
                break
        if not ok or len(set(perm.tolist())) != n:
            continue
        if fixed and np.ptp(shift[:, fixed], axis=0).max() > 0:      # one rigid image of a slab or chain
            continue
        out.append(tuple(int(v) for v in perm))
    return out or [tuple(range(n))]


def _orthogonal(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """The orthogonal matrix ``r`` (proper or improper) with ``src @ r`` closest to ``dst``."""
    u, _, vt = np.linalg.svd(src.T @ dst)
    return u @ vt


def _match(y: np.ndarray, x: np.ndarray, numbers: np.ndarray, tol: float) -> Optional[Perm]:
    """``perm[i]`` = the atom of atom i's element at ``y[i]`` within ``tol``; None when one has none or two meet."""
    d = np.linalg.norm(y[:, None, :] - x[None, :, :], axis=2)
    d[numbers[:, None] != numbers[None, :]] = np.inf
    best = np.argmin(d, axis=1)
    if d[np.arange(len(x)), best].max() > tol or len(set(best.tolist())) != len(x):
        return None
    return tuple(int(v) for v in best)


def _point_permutations(structure: Structure, tol: float) -> List[Perm]:
    """A molecule's point group as atom permutations (the module docstring)."""
    x = np.asarray(structure.positions, float)
    n = len(x)
    numbers = np.asarray(structure.numbers, dtype=np.int64)
    if n < 2:
        return [tuple(range(n))]
    x = x - x.mean(axis=0)
    r = np.linalg.norm(x, axis=1)
    size = {z: int((numbers == z).sum()) for z in sorted(set(numbers.tolist()))}
    by_size: Dict[int, List[int]] = {}
    for i in range(n):
        by_size.setdefault(size[int(numbers[i])], []).append(i)
    classes = [by_size[s] for s in sorted(by_size)]

    def pick(score) -> Optional[int]:
        for members in classes:                      # the smallest element class with a usable atom, its best one
            best = max(members, key=lambda i: (score(i), -i))
            if score(best) > _BASIS_MIN:
                return best
        return None

    basis = []
    a = pick(lambda i: r[i])
    if a is not None:
        basis.append(a)
        ua = x[a] / r[a]
        b = pick(lambda i: float(np.linalg.norm(x[i] - (x[i] @ ua) * ua)))
        if b is not None:
            basis.append(b)
            normal = np.cross(x[a], x[b])
            normal /= np.linalg.norm(normal)
            c = pick(lambda i: abs(float(x[i] @ normal)))
            if c is not None:
                basis.append(c)
    if not basis:
        return [tuple(range(n))]
    src = x[basis]
    ref = [[float(np.linalg.norm(x[p] - x[q])) for q in basis] for p in basis]
    flips = [np.eye(3)]
    if len(basis) < 3:                               # planar or linear: the mirror through the basis plane too
        m = (np.cross(x[basis[0]], x[basis[1]]) if len(basis) == 2
             else np.cross(x[basis[0]], np.eye(3)[int(np.argmin(np.abs(x[basis[0]])))]))
        m /= np.linalg.norm(m)
        flips.append(np.eye(3) - 2.0 * np.outer(m, m))
    found = {}

    def extend(chosen: List[int]) -> None:
        k = len(chosen)
        if k == len(basis):
            dst = x[chosen]
            for f in flips:
                rot = _orthogonal(src @ f, dst)
                perm = _match(x @ f @ rot, x, numbers, tol)
                if perm is not None:
                    found[perm] = None
            return
        want = basis[k]
        for j in range(n):
            if numbers[j] != numbers[want] or abs(r[j] - r[want]) > 2 * tol or j in chosen:
                continue
            if all(abs(float(np.linalg.norm(x[j] - x[chosen[q]])) - ref[k][q]) <= 2 * tol for q in range(k)):
                extend(chosen + [j])

    extend([])
    return sorted(found) or [tuple(range(n))]


def permutations(structure: Structure, *, symprec: Optional[float] = None) -> Tuple[Perm, ...]:
    """The base's symmetry as atom permutations (``perm[i]`` is the atom that atom i goes to), a group, sorted,
    the identity first: spglib's operations for a periodic base, the point group for a molecule. ``symprec`` is
    ``groups.symprec`` (Å); None is ``MOL_SYMPREC`` for a molecule and ``SYMPREC`` for a periodic base."""
    if structure.periodicity == 0:
        perms = _point_permutations(structure, MOL_SYMPREC if symprec is None else float(symprec))
    else:
        perms = _space_permutations(structure, SYMPREC if symprec is None else float(symprec))
    return _closure(perms, structure.n_sites)


def is_invariant(perms: Sequence[Perm], sites: Sequence[int]) -> bool:
    """Whether every operation maps the selection onto itself (a union of orbits)."""
    keep = set(int(s) for s in sites)
    return all(p[s] in keep for p in perms for s in sorted(keep))


def orbits(perms: Sequence[Perm], sites: Optional[Sequence[int]] = None) -> List[Tuple[int, ...]]:
    """The orbits of ``sites`` (default every atom) under ``perms``, each sorted, in order of their first atom; an
    orbit keeps only its selected atoms."""
    n = len(perms[0]) if perms else 0
    sel = sorted(set(int(s) for s in (range(n) if sites is None else sites)))
    chosen = set(sel)
    done = set()
    out = []
    for s in sel:
        if s in done:
            continue
        orbit = tuple(sorted(t for t in set(p[s] for p in perms) if t in chosen))
        done.update(orbit)
        out.append(orbit)
    return out


def _cycles(perm: Perm, sites: Sequence[int]) -> List[int]:
    seen = set()
    out = []
    for s in sites:
        if s in seen:
            continue
        length, t = 0, s
        while t not in seen:
            seen.add(t)
            t = perm[t]
            length += 1
        out.append(length)
    return out


def burnside(perms: Sequence[Perm], sites: Sequence[int], n_groups: int, k: int) -> int:
    """Burnside's lemma: the number of orbits of the assignments of ``k`` of the ``sites`` (a union of orbits) to
    ``n_groups`` groups under ``perms`` (a group)."""
    sel = sorted(set(int(s) for s in sites))
    total = 0
    for p in perms:
        poly = [1] + [0] * k                        # the product of (1 + m x^L) over the cycles, up to x^k
        for length in _cycles(p, sel):
            for e in range(k, length - 1, -1):
                poly[e] += n_groups * poly[e - length]
        total += poly[k]
    q, rest = divmod(total, len(perms))
    if rest:
        raise ValueError("BK63: the site permutations are not a group")
    return q


def _assignments(sites: Sequence[int], names: Sequence[str], k: int, start: int = 0,
                 prefix: Tuple[Pair, ...] = ()) -> Iterator[Tuple[Pair, ...]]:
    """Every sorted ``((site, group), ...)`` of k distinct sites, in tuple order."""
    if k == 0:
        yield prefix
        return
    for i in range(start, len(sites) - k + 1):
        for g in names:
            yield from _assignments(sites, names, k - 1, i + 1, prefix + ((sites[i], g),))


def candidates(perms: Sequence[Perm], sites: Sequence[int], names: Sequence[str], max_per_cell: int
               ) -> Iterator[Tuple[Pair, ...]]:
    """The symmetry-distinct assignments, each the smallest of its class inside the selection, in increasing k
    and then tuple order."""
    sel = sorted(set(int(s) for s in sites))
    names = sorted(set(names))
    n = len(perms[0]) if perms else 0
    inside = [False] * n
    for s in sel:
        inside[s] = True
    others = [p for p in perms if p != tuple(range(n))]
    for k in range(1, max_per_cell + 1):
        for a in _assignments(sel, names, k):
            smallest = True
            for p in others:
                image = [(p[s], g) for s, g in a]
                if all(inside[t] for t, _ in image) and tuple(sorted(image)) < a:
                    smallest = False
                    break
            if smallest:
                yield a


def count(perms: Sequence[Perm], sites: Sequence[int], n_groups: int, max_per_cell: int,
          names: Optional[Sequence[str]] = None) -> Tuple[int, bool]:
    """(the number of candidates for k = 1 ... max_per_cell, whether it is exact)."""
    sel = sorted(set(int(s) for s in sites))
    if is_invariant(perms, sel):
        return sum(burnside(perms, sel, n_groups, k) for k in range(1, max_per_cell + 1)), True
    total = sum(math.comb(len(sel), k) * n_groups ** k for k in range(1, max_per_cell + 1))
    if total * len(perms) <= EXACT_LIMIT:
        names = list(names) if names is not None else [f"g{i}" for i in range(n_groups)]
        return sum(1 for _ in candidates(perms, sel, names, max_per_cell)), True
    closed = sorted(set(p[s] for p in perms for s in sel))      # the selection's orbits: an upper bound
    return sum(burnside(perms, closed, n_groups, k) for k in range(1, max_per_cell + 1)), False


# --- the values ----------------------------------------------------------------------------------------------

def _names(text: Any) -> List[str]:
    return sorted(set(t.strip() for t in str(text or "").split(",") if t.strip()))


def _inputs(source: Structure, values: Mapping[str, Any]) -> Tuple[List[int], List[str], int]:
    """(sorted sites, sorted group names, max_per_cell), with R-enum-1 and the library check."""
    sites = sorted(set(int(a) for a in values.get("groups.sites") or ()))
    names = _names(values.get("groups.set"))
    lib = fragments.library()
    for name in names:
        if name not in lib:
            raise _refuse(UNKNOWN_GROUP.format(name=name), axis="groups.set")
    k = int(values.get("groups.max_per_cell", 1))
    if not names or len(sites) < k:
        raise _refuse(R_ENUM_1.format(n=k), axis="groups.max_per_cell", category="structure")
    return sites, names, k


def check_set(values: Mapping[str, Any], structure: Any, ctx: Any) -> List[Refusal]:
    """``groups.set``: every name is a library group."""
    lib = fragments.library()
    return [Refusal(UNKNOWN_GROUP.format(name=name), axis="groups.set", category="input")
            for name in _names(values.get("groups.set")) if name not in lib][:1]


def check_count(values: Mapping[str, Any], structure: Any, ctx: Any) -> List[Refusal]:
    """R-enum-1: fewer selected sites than groups per cell."""
    sites = values.get("groups.sites")
    k = values.get("groups.max_per_cell")
    if not sites or k is None:
        return []
    if len(set(int(a) for a in sites)) < int(k):
        return [Refusal(R_ENUM_1.format(n=int(k)), axis="groups.max_per_cell", category="structure")]
    return []


# --- the kind ------------------------------------------------------------------------------------------------

def estimate(source: Optional[Structure], values: Mapping[str, Any]) -> Estimate:
    """BK63: the candidate count by Burnside's lemma (exact, or a bound for a selection the symmetry does not keep
    whose enumeration would pass ``EXACT_LIMIT``); seconds and bytes from the job's probe. numpy and spglib only."""
    if source is None:
        return Estimate(None)
    values = values or {}
    sites, names, k = _inputs(source, values)
    perms = permutations(source, symprec=values.get("groups.symprec"))
    n, exact = count(perms, sites, len(names), k, names)
    n_orbits = len(orbits(perms, sites))
    summary = (f"{n:,} symmetry-distinct placement{'s' if n != 1 else ''} of {len(names)} group"
               f"{'s' if len(names) != 1 else ''} on {len(sites)} site{'s' if len(sites) != 1 else ''} "
               f"({n_orbits} orbit{'s' if n_orbits != 1 else ''}, {len(perms)} symmetry operation"
               f"{'s' if len(perms) != 1 else ''})")
    return Estimate(n_atoms=None, count=n, count_is_bound=not exact, summary=summary)


def _skip_reason(exc: RefusedError) -> Optional[str]:
    text = exc.refusals[0].reason if exc.refusals else ""
    for why, pattern in _SKIP:
        if pattern.match(text):
            return why
    return None


def _own_title(exc: RefusedError) -> RefusedError:
    """A missing or broken component's refusal from the placement (``fragment.attach``'s core, ``molecule``) under
    this kind's title (BK82); every other refusal as it is."""
    out = []
    for r in exc.refusals:
        own = deps.refusal(r.value, TITLE) if r.axis == "component" and r.value in deps.COMPONENTS else None
        out.append(own or r)
    return RefusedError(out)


def _place(source: Structure, cand: Tuple[Pair, ...], smiles: Mapping[str, str], seed: int,
           clean: bool) -> Structure:
    """One candidate: its groups in descending site order through ``fragment.attach``'s core, Clean at the end."""
    s = source
    order = sorted(cand, reverse=True)
    for j, (site, name) in enumerate(order):
        site_frag = fragments._attach_site(s, site)
        s = fragments.place(s, site_frag, smiles[name], seed=seed, clean=clean and j == len(order) - 1)
    return s


def _variant(cand: Tuple[Pair, ...]) -> Dict[str, Any]:
    return {"sites": [s for s, _ in cand], "groups": [g for _, g in cand], "k": len(cand),
            "label": "-".join(f"{g}{s + 1}" for s, g in cand)}


def groups(source: Structure, values: Mapping[str, Any], *, ctx: Any = NOCTX, seed: Optional[int] = None
           ) -> Iterator[Tuple[Structure, Dict[str, Any]]]:
    """``enumerate.groups``: every symmetry-distinct placement of the groups on the selected sites, yielded as
    ``(Structure, {"sites", "groups", "k", "label"})`` (the module docstring)."""
    sites, names, k = _inputs(source, values)
    clean = bool(values.get("groups.clean", True))
    lib = fragments.library()
    smiles = {name: lib[name]["smiles"] for name in names}
    perms = permutations(source, symprec=values.get("groups.symprec"))
    rng = random.Random(0 if seed is None else int(seed))
    cap = int(values.get("jobs.max_candidates") or COMMON_SPECS["jobs.max_candidates"].default)
    skipped: Dict[str, int] = {}
    seen = 0
    capped = False
    for cand in candidates(perms, sites, names, k):
        ctx.check()                                    # BK62: between candidates, the skipped ones too
        seen += 1
        cseed = rng.randrange(2 ** 31)
        try:
            built = _place(source, cand, smiles, cseed, clean)
        except RefusedError as exc:
            why = _skip_reason(exc)
            if why is None:
                raise _own_title(exc) from None
            skipped[why] = skipped.get(why, 0) + 1
            log.info("enumerate.groups: %s skipped: %s", _variant(cand)["label"], exc.refusals[0].reason)
            if seen > cap:                             # BK60: the cap bounds the walk, the skipped candidates too
                capped = True
                break
            continue
        yield built, _variant(cand)
    if skipped:
        why = ", ".join(_WHY[w].format(n=skipped[w]) for w in sorted(skipped))
        ctx.progress(1.0, SKIPPED.format(n=sum(skipped.values()), m=seen, why=why), force=True)
    if capped:
        from .jobs import CAPPED
        ctx.progress(1.0, CAPPED.format(n=cap), force=True)
