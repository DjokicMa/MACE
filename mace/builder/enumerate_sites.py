"""The site enumerations (BUILDER §15.5, PB-E2b): ``enumerate.substitute`` (bsym), ``enumerate.enumlib`` (the user's
enumlib programs through pymatgen's adaptor) and ``enumerate.sqs`` (icet), streamed into a job folder by
``mace.builder.jobs``.

**The sites.** ``subst.site`` names an element (every site of it) or one symmetry orbit of it (``"<El>@<n>"``, n the
orbit's first atom, counted from 1), the orbits from PB-E2a's atom permutations (spglib at ``SYMPREC``). The source is
repeated by ``subst.supercell`` (``cell.supercell``: image by image, the atoms of each image in their old order), and
the chosen sites are every image of the chosen ones.

**Substitutions (bsym).** Each element of ``subst.with`` (and the vacancy, ``subst.vacancy``, written ``X``) takes
``subst.fraction`` of the n chosen sites, a whole number of atoms (R-enum-2). bsym's pymatgen interface finds the
supercell's space group (pymatgen's analyzer) and returns the symmetry-distinct configurations with their
degeneracies. Each configuration is named by its smallest image under the supercell's permutations (PB-E2a's, spglib at
``SYMPREC``) and yielded with ``{"sites", "elements", "degeneracy", "label"}`` in the order of those (site, element)
tuples, a vacancy removing its atom. **Orderings (enumlib)** take the same values: the supercell with the chosen sites
partly occupied goes to pymatgen's ``EnumlibAdaptor`` at cell size 1 (the supercell is the contract's fixed
parameter, so enumlib's own search over cell shapes is not used); ``enum.x`` enumerates, ``makestr.x`` writes the
structures, each is mapped back onto the supercell's sites and named the same way (its degeneracy is the number of its
images), so both kinds yield the same candidates in the same order. Both programs are looked up on PATH before the
adaptor is imported (MACE's probe checks ``enum.x`` only).

**Quasirandom structures (icet).** The mixed sites are the source's sites of the elements ``sqs.composition`` names;
a cluster space on the source with the cutoffs ``sqs.cutoffs``, and icet's annealing in the supercell
``sqs.supercell`` for ``sqs.steps`` trial swaps with the job's seed. One seed gives the same structure again on the
same machine; another processor may break a tie in the score the other way and give a different structure of the
same quality (positions and cell never change: only the occupation), so the kind's replay is ``stored``.

**Estimate** (the GUI's request thread: numpy, spglib and ase only, BK15): the number of arrangements (the
multinomial over the chosen sites) as a bound; with one kind of replacement and a cheap symmetry, Burnside's count
through ``enumerate_groups.burnside`` over the supercell's permutations, exact. ``sqs``: one candidate.

An area module (BK4): numpy, ``mace.core`` and ``mace.builder`` at module level; spglib and ase inside functions;
pymatgen, bsym and icet (which pull pandas) only inside the kind functions (critique 6).
"""
from __future__ import annotations

import logging
import math
import os
import shutil
import tempfile
import warnings
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from mace.core.refusal import Refusal, RefusedError
from mace.core.structure import Structure

from . import deps
from . import enumerate_groups as groups_area
from .base import NOCTX, Estimate

BUILDER_AREA = True          # BK4: an area module (numpy at module level, the tools inside functions)

log = logging.getLogger(__name__)

__all__ = ["R_ENUM_2", "R_ENUM_3", "NOTHING_TO_PLACE", "SAME_ELEMENT", "NO_ATOM", "TOO_MANY", "UNKNOWN_SITE",
           "NOT_MAPPED", "NO_SYMMETRY_MAP", "SQS_SUM", "SQS_NO_SITES", "SQS_CUTOFFS", "SQS_FORM", "SQS_EMPTY",
           "SQS_PAIRS", "SQS_ELEMENT", "SQS_RANGE", "VACANCY", "MAKESTR_NAMES", "ENUM_NAMES", "site_choices",
           "check_with", "check_fraction", "check_composition", "check_cutoffs", "estimate", "sqs_estimate",
           "substitute", "enumlib", "sqs"]

#: BUILDER §15.5's refusals, word for word
R_ENUM_2 = "{fraction} of {n} sites is not a whole number of atoms; use a larger supercell"
R_ENUM_3 = "enum.x found no ordering for this cell and fraction"
NOTHING_TO_PLACE = "Choose an element to replace with, or vacancies"
SAME_ELEMENT = "{el} already holds the chosen sites; replace them with another element"
NO_ATOM = "{fraction} of {n} sites replaces no atom; choose a larger fraction or supercell"
TOO_MANY = "{m} replacements of {k} atoms each need {total} sites, but the chosen sites are {n}"
UNKNOWN_SITE = "{site} is not an element or a symmetry orbit of this structure"
NOT_MAPPED = "enumlib returned a structure whose atoms do not lie on the supercell's sites"
NO_SYMMETRY_MAP = "bsym could not map the structure's symmetry onto its sites; symmetrize the structure first"
SQS_FORM = "Cu=0.5, Au=0.5"
SQS_SUM = "The fractions add up to {total}, not 1; write them as Cu=0.5, Au=0.5"
SQS_NO_SITES = "The fractions name no element of this structure; include the element of the sites to mix"
SQS_CUTOFFS = "Cluster cutoffs are positive lengths in Å separated by commas, not {text}"
SQS_EMPTY = "Give each element's fraction on the mixed sites, as Cu=0.5, Au=0.5"
SQS_PAIRS = "{part} is not Element=fraction; write the fractions as Cu=0.5, Au=0.5"
SQS_ELEMENT = "{name} in {part} is not an element symbol; write the fractions as Cu=0.5, Au=0.5"
SQS_RANGE = "{value} in {part} is not a fraction from 0 to 1; write the fractions as Cu=0.5, Au=0.5"

#: the vacancy's symbol in the variants and labels (pymatgen's and icet's dummy species)
VACANCY = "X"
#: the programs pymatgen's adaptor accepts, in its order of preference (``enumlib_caller.py``)
ENUM_NAMES = ("enum.x", "multienum.x")
MAKESTR_NAMES = ("makestr.x", "makeStr.x", "makeStr.py")
_HINT = deps.COMPONENTS["enumlib"].hint     # the manifest's hint: conda-forge's enumlib ships enum.x and makestr.x
#: fractional tolerance of bsym's site mapping (its own default, 1e-5, refuses coordinates written to 6 decimals)
_BSYM_ATOL = 1e-3
#: Å: an enumlib structure's atom lies on a supercell site within this distance (the adaptor's own symm_prec is 0.1)
_MAP_TOL = 0.2
#: the adaptor's warnings a MACE user cannot act on (pymatgen 2026.10.24: Enumlib.jl advice; POSCAR species names)
_ADAPTOR_NOTES = ("You appear to be using the legacy Fortran", "Elements in POSCAR would be overwritten")
#: a fraction is a whole number of atoms within this
_WHOLE = 1e-6

_TITLES = {"substitute": "Enumerate substitutions (bsym)", "enumlib": "Enumerate orderings (enumlib)",
           "sqs": "Special quasirandom structures"}


def _refuse(text: str, *, axis: str = "", category: str = "input") -> RefusedError:
    return RefusedError([Refusal(text, axis=axis, category=category)])


def _num(x: float) -> str:
    """A fraction as the user typed it (0.25, not 0.25000000000000001)."""
    return f"{float(x):g}"


def _symbols() -> Sequence[str]:
    from ase.data import chemical_symbols
    return chemical_symbols


# --- the sites ------------------------------------------------------------------------------------------------

def _orbits(source: Structure) -> Dict[str, List[Tuple[int, ...]]]:
    """element -> its symmetry orbits (0-based atoms, each sorted, by first atom)."""
    syms = _symbols()
    perms = groups_area.permutations(source)
    out: Dict[str, List[Tuple[int, ...]]] = {}
    for orbit in groups_area.orbits(perms):
        out.setdefault(syms[source.numbers[orbit[0]]], []).append(orbit)
    return out


def _wyckoff(source: Structure) -> Dict[int, str]:
    """atom -> spglib's Wyckoff letter (nothing when spglib finds no group)."""
    try:
        from .cell import _dataset
        atoms = source.to_ase()
        ds = _dataset(np.asarray(atoms.cell[:], float), atoms.get_scaled_positions(wrap=False), source.numbers,
                      groups_area.SYMPREC)
        return {i: str(w) for i, w in enumerate(ds.wyckoffs)} if ds is not None else {}
    except (TypeError, ValueError):     # spglib's check of a cell it cannot read; a label only (the orbits are the
        return {}                       # permutations'), and spglib's own failure is the None above


def site_choices(values, ctx):
    """``subst.site``'s choices: each element of the source (all of its sites), then, for an element with more than
    one symmetry orbit, each orbit (``"<El>@<first atom>"``, its Wyckoff letter and size); none until a structure is
    open (a 2D, 1D or 0D one is listed too, so its only refusal is the kind's own WRONG_INPUT)."""
    from mace.core.refusal import Choice
    source = getattr(ctx, "structure", None)
    if source is None or source.n_sites == 0:
        return []
    orbits = _orbits(source)
    letters = _wyckoff(source)
    out = []
    for el in sorted(orbits, key=lambda e: orbits[e][0][0]):
        n = sum(len(o) for o in orbits[el])
        out.append(Choice(el, f"{el} (all {n} site{'s' if n != 1 else ''})", True))
        if len(orbits[el]) > 1:
            for o in orbits[el]:
                w = letters.get(o[0], "")
                out.append(Choice(f"{el}@{o[0] + 1}", f"{el}, orbit of atom {o[0] + 1}"
                                  f"{f' (Wyckoff {w})' if w else ''}: {len(o)} site{'s' if len(o) != 1 else ''}",
                                  True))
    return out


def _selected(source: Structure, value: Any) -> Tuple[str, Tuple[int, ...]]:
    """(the element, its chosen atoms of the source) for a ``subst.site`` value."""
    text = str(value or "").strip()
    orbits = _orbits(source)
    el, _, first = text.partition("@")
    if el in orbits:
        if not first:
            return el, tuple(sorted(i for o in orbits[el] for i in o))
        for o in orbits[el]:
            if first.isdigit() and int(first) == o[0] + 1:
                return el, o
    raise _refuse(UNKNOWN_SITE.format(site=text or "Nothing"), axis="subst.site")


def _matrix(value: Any):
    from .cell import check_matrix
    try:
        return check_matrix(value if value is not None else np.eye(3))
    except ValueError as exc:
        raise _refuse(str(exc), axis="subst.supercell") from None


def _supercell(source: Structure, matrix) -> Tuple[Structure, List[int]]:
    """(the supercell, the source atom of each of its atoms)."""
    from .cell import supercell
    lat = np.asarray(source.lattice, float)
    frac = np.linalg.solve(lat.T, np.asarray(source.positions, float).T).T
    out = supercell(cell=lat, frac=frac, numbers=source.numbers, matrix=matrix)
    n = source.n_sites
    cell = out["cell"]
    pos = out["frac"] @ cell
    s = Structure(numbers=tuple(int(z) for z in out["numbers"]), positions=tuple(tuple(map(float, p)) for p in pos),
                  lattice=tuple(tuple(map(float, r)) for r in cell))
    return s, [j % n for j in range(len(out["numbers"]))]


class _Plan:
    """The substitution's values, checked: the supercell, its chosen sites, the replacements and their counts."""

    def __init__(self, source: Structure, values: Mapping[str, Any]):
        self.element, chosen = _selected(source, values.get("subst.site"))
        self.matrix = _matrix(values.get("subst.supercell"))
        det = int(round(np.linalg.det(self.matrix)))
        self.n = len(chosen) * det
        self.replace = _replacements(values, self.element)
        fraction = values.get("subst.fraction")
        if fraction is None:
            raise _refuse(R_ENUM_2.format(fraction="Nothing", n=self.n), axis="subst.fraction")
        self.fraction = float(fraction)
        self.k = _count(self.fraction, self.n)
        total = self.k * len(self.replace)
        if total > self.n:
            raise _refuse(TOO_MANY.format(m=len(self.replace), k=self.k, total=total, n=self.n),
                          axis="subst.fraction", category="structure")
        self._source, self._chosen = source, set(chosen)

    def build(self) -> Tuple[Structure, List[int]]:
        """(the supercell, its chosen sites, sorted)."""
        sup, src = _supercell(self._source, self.matrix)
        return sup, [j for j, i in enumerate(src) if i in self._chosen]

    def what(self) -> str:
        names = [e for e in self.replace if e != VACANCY] + (["vacancies"] if VACANCY in self.replace else [])
        return " and ".join(names) if len(names) < 3 else ", ".join(names[:-1]) + " and " + names[-1]

    def composition(self) -> str:
        return "".join(f"{e}{self.k}" for e in self.replace)


def _replacements(values: Mapping[str, Any], host: str) -> List[str]:
    els = [str(e) for e in (values.get("subst.with") or ())]
    if host in els:
        raise _refuse(SAME_ELEMENT.format(el=host), axis="subst.with")
    if values.get("subst.vacancy"):
        els.append(VACANCY)
    if not els:
        raise _refuse(NOTHING_TO_PLACE, axis="subst.with")
    return els


def _count(fraction: float, n: int) -> int:
    k = fraction * n
    if abs(k - round(k)) > _WHOLE:
        raise _refuse(R_ENUM_2.format(fraction=_num(fraction), n=n), axis="subst.fraction", category="structure")
    if round(k) == 0:
        raise _refuse(NO_ATOM.format(fraction=_num(fraction), n=n), axis="subst.fraction", category="structure")
    return int(round(k))


def _refusals(fn, *args) -> List[Refusal]:
    try:
        fn(*args)
    except RefusedError as exc:
        return list(exc.refusals[:1])
    return []


def check_with(values: Mapping[str, Any], structure: Any, ctx: Any) -> List[Refusal]:
    """``subst.with``: something to place, and not the chosen sites' own element."""
    host = None
    if structure is not None and structure.periodicity == 3 and values.get("subst.site"):
        try:
            host = _selected(structure, values.get("subst.site"))[0]
        except RefusedError:
            host = None
    return _refusals(_replacements, values, host or "")


def check_fraction(values: Mapping[str, Any], structure: Any, ctx: Any) -> List[Refusal]:
    """R-enum-2 and the counts, once the structure, the sites and the replacements are known."""
    if structure is None or structure.periodicity != 3 or values.get("subst.fraction") is None:
        return []
    if not values.get("subst.site") or not (values.get("subst.with") or values.get("subst.vacancy")):
        return []
    found = _refusals(_Plan, structure, values)
    return [r for r in found if r.axis == "subst.fraction"]


# --- the estimate ---------------------------------------------------------------------------------------------

def _multinomial(n: int, parts: Sequence[int]) -> int:
    out, left = 1, n
    for k in parts:
        out *= math.comb(left, k)
        left -= k
    return out


def estimate(source: Optional[Structure], values: Mapping[str, Any]) -> Estimate:
    """BK63 for ``enumerate.substitute`` and ``enumerate.enumlib``: the arrangements of the replacements on the chosen
    sites (the multinomial) as a bound; with one kind of replacement and a symmetry of at most ``EXACT_LIMIT``
    checks, Burnside's count over the supercell's permutations (exact). numpy, spglib and ase only."""
    if source is None:
        return Estimate(None)
    plan = _Plan(source, values or {})
    det = int(round(np.linalg.det(plan.matrix)))
    n_atoms = source.n_sites * det
    count = _multinomial(plan.n, [plan.k] * len(plan.replace))
    exact = False
    ops = None
    n_orbits = None
    if len(plan.replace) == 1:
        src_ops = len(groups_area.permutations(source))
        if src_ops * det * n_atoms <= groups_area.EXACT_LIMIT:
            sup, sites = plan.build()
            perms = groups_area.permutations(sup)
            if len(perms) * len(sites) <= groups_area.EXACT_LIMIT:
                count, exact, ops = groups_area.burnside(perms, sites, 1, plan.k), True, len(perms)
                n_orbits = len(groups_area.orbits(perms, sites))
    s = "s" if count != 1 else ""
    summary = (f"{'' if exact else 'at most '}{count:,} symmetry-distinct substitution{s} of {plan.what()} "
               f"on {plan.n} site{'s' if plan.n != 1 else ''}")
    if exact:
        summary += (f" ({n_orbits} orbit{'s' if n_orbits != 1 else ''}, {ops} symmetry operation"
                    f"{'s' if ops != 1 else ''})")
    return Estimate(n_atoms=n_atoms - (plan.k if VACANCY in plan.replace else 0), count=count,
                    count_is_bound=not exact, summary=summary)


# --- the candidates -------------------------------------------------------------------------------------------

def _place(sup: Structure, sites: Sequence[int], elements: Sequence[str]) -> Structure:
    """The supercell with ``elements[i]`` on ``sites[i]`` (a vacancy removes the atom)."""
    z_of = {s: i for i, s in enumerate(_symbols())}
    numbers = list(sup.numbers)
    gone = set()
    for site, el in zip(sites, elements):
        if el == VACANCY:
            gone.add(site)
        else:
            numbers[site] = z_of[el]
    keep = [i for i in range(sup.n_sites) if i not in gone]
    return Structure(numbers=tuple(numbers[i] for i in keep), positions=tuple(sup.positions[i] for i in keep),
                     lattice=sup.lattice)


def _canonical(perms: np.ndarray, pairs: Sequence[Tuple[int, str]], names: Sequence[str]
               ) -> Tuple[Tuple[Tuple[int, str], ...], int]:
    """(the smallest image of a configuration under the supercell's permutations, as sorted (site, element) pairs;
    the number of its distinct images), so both kinds name a class by the same member."""
    m = len(names)
    rank = {e: i for i, e in enumerate(names)}
    sites = np.array([s for s, _ in pairs], dtype=np.int64)
    ranks = np.array([rank[e] for _, e in pairs], dtype=np.int64)
    rows = np.sort(perms[:, sites] * m + ranks, axis=1)
    rows = np.unique(rows, axis=0)                       # sorted lexicographically: the first row is the smallest
    return tuple((int(c) // m, names[int(c) % m]) for c in rows[0]), len(rows)


def _stream(plan: _Plan, sup: Structure, configs: Sequence[Tuple[Tuple[int, str], ...]],
            degeneracies: Optional[Sequence[int]], ctx: Any) -> Iterator[Tuple[Structure, Dict[str, Any]]]:
    """Each configuration ((site, element) pairs) as its smallest image under the supercell's symmetry, in the order
    of those pairs, as (Structure, variant); the degeneracy is the tool's, else the number of images."""
    perms = np.asarray(groups_area.permutations(sup), dtype=np.int64)
    names = list(plan.replace)
    found: Dict[Tuple[Tuple[int, str], ...], int] = {}
    for i, pairs in enumerate(configs):
        ctx.check()
        rep, images = _canonical(perms, pairs, names)
        if rep in found:                                 # the tool's symmetry is lower than spglib's: one class
            log.info("%s: two configurations are one class under spglib's symmetry", plan.composition())
            continue
        found[rep] = int(degeneracies[i]) if degeneracies is not None else images
    comp = plan.composition()
    for j, rep in enumerate(sorted(found)):
        ctx.check()
        sites = [s for s, _ in rep]
        els = [e for _, e in rep]
        yield _place(sup, sites, els), {"sites": sites, "elements": els, "degeneracy": found[rep],
                                        "label": f"{comp}-{j + 1}"}


def _pymatgen(sup: Structure, title: str):
    with deps.require("pymatgen", title):
        from pymatgen.core import Lattice, Structure as PStructure
    lat = np.asarray(sup.lattice, float)
    frac = np.linalg.solve(lat.T, np.asarray(sup.positions, float).T).T
    syms = _symbols()
    return PStructure(Lattice(lat), [syms[z] for z in sup.numbers], frac), PStructure


def substitute(source: Structure, values: Mapping[str, Any], *, ctx: Any = NOCTX, seed: Optional[int] = None
               ) -> Iterator[Tuple[Structure, Dict[str, Any]]]:
    """``enumerate.substitute``: every symmetry-distinct arrangement by bsym (the module docstring)."""
    title = _TITLES["substitute"]
    plan = _Plan(source, values)
    sup, sites = plan.build()
    pmg, _ = _pymatgen(sup, title)
    with deps.require("bsym", title):
        from bsym.interface.pymatgen import configuration_space_from_structure
    ctx.progress(0.0, "finding the supercell's symmetry (bsym)")
    try:
        space = configuration_space_from_structure(pmg, subset=list(sites), atol=_BSYM_ATOL)
    except ValueError:
        raise _refuse(NO_SYMMETRY_MAP, category="structure") from None
    labels = {1: plan.element, **{i + 2: e for i, e in enumerate(plan.replace)}}
    dist = {1: plan.n - plan.k * len(plan.replace), **{i + 2: plan.k for i in range(len(plan.replace))}}
    dist = {lab: c for lab, c in dist.items() if c}
    ctx.progress(0.0, "enumerating the configurations (bsym)")
    configs, counts = [], []
    for conf in space.unique_configurations(dist):
        configs.append(tuple((sites[i], labels[lab]) for i, lab in enumerate(conf.tolist()) if lab != 1))
        counts.append(int(conf.count))
    yield from _stream(plan, sup, configs, counts, ctx)


def _which(names: Sequence[str]) -> Optional[str]:
    for name in names:
        path = shutil.which(name)
        if path:
            return path
    return None


def _missing_program(program: str, title: str) -> RefusedError:
    return RefusedError([Refusal(deps.MISSING_PROGRAM.format(kind=title, program=program, hint=_HINT),
                                 axis="component", value="enumlib", category="build")])


def enumlib(source: Structure, values: Mapping[str, Any], *, ctx: Any = NOCTX, seed: Optional[int] = None
            ) -> Iterator[Tuple[Structure, Dict[str, Any]]]:
    """``enumerate.enumlib``: every symmetry-distinct arrangement by enum.x and makestr.x (the module docstring)."""
    title = _TITLES["enumlib"]
    plan = _Plan(source, values)
    enum_x = _which(ENUM_NAMES)
    if enum_x is None:
        raise _missing_program(ENUM_NAMES[0], title)
    makestr = _which(MAKESTR_NAMES)
    if makestr is None:                                  # the probe checks enum.x only; the adaptor needs both
        raise _missing_program(MAKESTR_NAMES[0], title)
    sup, sites = plan.build()
    pmg, _ = _pymatgen(sup, title)
    with deps.require("pymatgen", title):
        from pymatgen.command_line import enumlib_caller
    enumlib_caller.ENUM_CMD, enumlib_caller.MAKESTR_CMD = enum_x, makestr     # PATH as it is now, not at import
    host_share = (plan.n - plan.k * len(plan.replace)) / plan.n
    occupancy = {e: plan.k / plan.n for e in plan.replace if e != VACANCY}
    if host_share > _WHOLE:
        occupancy = {plan.element: host_share, **occupancy}
    disordered = pmg.copy()
    for i in sites:
        disordered.replace(i, occupancy)
    ctx.progress(0.0, "enumerating the orderings (enum.x)")
    here = os.getcwd()
    with tempfile.TemporaryDirectory(prefix="mace-enumlib-") as tmp, warnings.catch_warnings():
        for text in _ADAPTOR_NOTES:                      # the adaptor's advice to the developer, not to the user
            warnings.filterwarnings("ignore", message=text, category=UserWarning)
        adaptor = enumlib_caller.EnumlibAdaptor(disordered, 1, 1)
        os.chdir(tmp)                                    # the adaptor writes struct_enum.* in the working folder
        try:
            adaptor.run()
        except enumlib_caller.EnumError:
            raise _refuse(R_ENUM_3, axis="subst.fraction", category="structure") from None
        finally:
            os.chdir(here)
    lat = np.asarray(sup.lattice, float)
    inv = np.linalg.inv(lat)
    ref = np.asarray(sup.positions, float)
    syms = _symbols()
    configs = []
    for s in adaptor.structures:
        pairs = []
        hit = set()
        for site in s:
            d = (np.asarray(site.coords, float) - ref) @ inv
            d -= np.round(d)
            dist = np.linalg.norm(d @ lat, axis=1)
            j = int(np.argmin(dist))
            if dist[j] > _MAP_TOL or j in hit:
                raise _refuse(NOT_MAPPED, category="structure")
            hit.add(j)
            el = site.specie.symbol
            if el != syms[sup.numbers[j]]:
                pairs.append((j, el))
        pairs += [(j, VACANCY) for j in sites if j not in hit]
        if len(hit) + sum(1 for _, e in pairs if e == VACANCY) != sup.n_sites:
            raise _refuse(NOT_MAPPED, category="structure")
        configs.append(tuple(sorted(pairs)))
    yield from _stream(plan, sup, configs, None, ctx)


# --- quasirandom structures -----------------------------------------------------------------------------------

def _cutoffs(text: Any) -> List[float]:
    raw = str("6.0" if text is None else text)
    try:
        out = [float(t) for t in raw.replace(";", ",").split(",") if t.strip()]
    except ValueError:
        out = []
    if not out or any(not math.isfinite(c) or c <= 0 for c in out):
        raise _refuse(SQS_CUTOFFS.format(text=raw.strip() or "nothing"), axis="sqs.cutoffs")
    return out


def check_cutoffs(values: Mapping[str, Any], structure: Any, ctx: Any) -> List[Refusal]:
    """``sqs.cutoffs``: positive lengths."""
    return _refusals(_cutoffs, values.get("sqs.cutoffs"))


def _composition(value: Any) -> Dict[str, float]:
    """``sqs.composition``'s text ("Cu=0.5, Au=0.5") as element -> fraction (a mapping is taken as it is)."""
    if isinstance(value, Mapping):
        pairs = [(f"{k}={v}", str(k), v) for k, v in value.items()]
    else:
        pairs = []
        for token in str(value or "").replace(";", ",").split(","):
            part = token.strip()
            if not part:
                continue
            el, sep, frac = part.partition("=")
            if not sep or not el.strip() or not frac.strip():
                raise _refuse(SQS_PAIRS.format(part=part), axis="sqs.composition")
            pairs.append((part, el.strip(), frac.strip()))
    if not pairs:
        raise _refuse(SQS_EMPTY, axis="sqs.composition")
    by_lower = {s.lower(): s for s in _symbols()[1:]}
    out: Dict[str, float] = {}
    for part, el, frac in pairs:
        sym = by_lower.get(el.lower())
        if sym is None:
            raise _refuse(SQS_ELEMENT.format(name=el, part=part), axis="sqs.composition")
        try:
            x = float(frac)
        except (TypeError, ValueError):
            raise _refuse(SQS_PAIRS.format(part=part), axis="sqs.composition") from None
        if not (math.isfinite(x) and 0.0 <= x <= 1.0):
            raise _refuse(SQS_RANGE.format(value=frac, part=part), axis="sqs.composition")
        out[sym] = out.get(sym, 0.0) + x
    return out


class _SqsPlan:
    """The quasirandom structure's values, checked: the mixed sites, the counts in the supercell."""

    def __init__(self, source: Structure, values: Mapping[str, Any]):
        comp = _composition(values.get("sqs.composition"))
        total = sum(comp.values())
        if abs(total - 1.0) > _WHOLE:
            raise _refuse(SQS_SUM.format(total=_num(total)), axis="sqs.composition")
        syms = _symbols()
        self.symbols = [syms[z] for z in source.numbers]
        self.mixed = [i for i, s in enumerate(self.symbols) if s in comp]
        if not self.mixed:
            raise _refuse(SQS_NO_SITES, axis="sqs.composition", category="structure")
        matrix = values.get("sqs.supercell")
        if matrix is None:
            raise _refuse("A quasirandom structure needs its supercell", axis="sqs.supercell")
        self.matrix = _matrix(matrix)
        det = int(round(np.linalg.det(self.matrix)))
        self.n = len(self.mixed) * det
        self.n_atoms = source.n_sites * det
        self.counts = {}
        for el in comp:                                  # in the order given: the first wrong one is named
            k = comp[el] * self.n
            if abs(k - round(k)) > _WHOLE:
                raise _refuse(R_ENUM_2.format(fraction=_num(comp[el]), n=self.n), axis="sqs.composition",
                              category="structure")
            self.counts[el] = int(round(k))
        self.comp = comp

    def composition(self) -> str:
        return "".join(f"{el}{k}" for el, k in sorted(self.counts.items()) if k)


def check_composition(values: Mapping[str, Any], structure: Any, ctx: Any) -> List[Refusal]:
    """``sqs.composition``: Element=fraction pairs adding up to 1, naming an element of the structure, each a whole
    number of atoms."""
    if values.get("sqs.composition") is None:
        return []
    if structure is None or structure.periodicity != 3 or values.get("sqs.supercell") is None:
        try:
            total = sum(_composition(values.get("sqs.composition")).values())
        except RefusedError as exc:
            return list(exc.refusals[:1])
        return [] if abs(total - 1.0) <= _WHOLE else [Refusal(SQS_SUM.format(total=_num(total)),
                                                             axis="sqs.composition", category="input")]
    return [r for r in _refusals(_SqsPlan, structure, values) if r.axis == "sqs.composition"]


def sqs_estimate(source: Optional[Structure], values: Mapping[str, Any]) -> Estimate:
    """BK63 for ``enumerate.sqs``: one candidate (the checks of the values first)."""
    if source is None:
        return Estimate(None)
    plan = _SqsPlan(source, values or {})
    return Estimate(n_atoms=plan.n_atoms, count=1,
                    summary=f"1 quasirandom structure of {plan.n_atoms} atoms ({plan.composition()} on {plan.n} "
                            f"mixed site{'s' if plan.n != 1 else ''})")


def sqs(source: Structure, values: Mapping[str, Any], *, ctx: Any = NOCTX, seed: Optional[int] = None
        ) -> Iterator[Tuple[Structure, Dict[str, Any]]]:
    """``enumerate.sqs``: icet's special quasirandom structure in the supercell (the module docstring)."""
    title = _TITLES["sqs"]
    plan = _SqsPlan(source, values)
    cutoffs = _cutoffs(values.get("sqs.cutoffs"))
    steps = int(values.get("sqs.steps", 10000))
    with deps.require("icet", title):
        from icet import ClusterSpace
        from icet.tools.structure_generation import generate_sqs_from_supercells
    prim = source.to_ase()
    allowed = [sorted(plan.comp) if s in plan.comp else [s] for s in plan.symbols]
    space = ClusterSpace(prim, cutoffs, allowed)
    target: Dict[str, Any] = {}
    for sub in space.get_sublattices(space.primitive_structure):
        names = list(sub.chemical_symbols)
        target[sub.symbol] = ({el: plan.comp[el] for el in names} if len(names) > 1 else {names[0]: 1.0})
    if len(target) == 1:
        target = next(iter(target.values()))
    sup, _ = _supercell(source, plan.matrix)
    atoms = sup.to_ase()
    ctx.progress(0.0, f"annealing {steps:,} steps (icet)")
    ctx.check()
    best = generate_sqs_from_supercells(space, [atoms], target, n_steps=steps,
                                        random_seed=0 if seed is None else int(seed))
    z_of = {s: i for i, s in enumerate(_symbols())}
    numbers = tuple(z_of[s] for s in best.get_chemical_symbols())
    out = Structure(numbers=numbers, positions=sup.positions, lattice=sup.lattice)
    yield out, {"composition": {el: k for el, k in sorted(plan.counts.items())}, "label": plan.composition()}
