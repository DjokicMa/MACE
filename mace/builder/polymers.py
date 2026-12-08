"""The polymer kinds' functions (BUILDER §15.8, PB-P1): a periodic chain (1D, the repeat closed across the cell
along x), a capped oligomer (0D) and a copolymer (0D or 1D) from monomer SMILES with two attachment points,
``[*:1]`` (head) and ``[*:2]`` (tail), with tacticity.

How a chain is made. The monomers are joined head to tail in RDKit (``molzip``, which keeps each unit's
stereo), then given coordinates unit by unit: every unit is embedded once with its two neighbors (a seeded
ETKDG embedding of that short segment, its backbone set all-trans, a force-field clean-up with the
backbone held), and the units are laid end to end by fitting each segment onto the three backbone atoms
already placed before the unit (backbone atoms only: the two fluorines of a CF2 or the hydrogens of a CH2
have no fixed order between two embeddings; the last three: the junction then has the segment's own bond
length and angle whatever the units further back look like). One
embedding of a whole chain is not used: ETKDG fails from a few hundred atoms on and its time grows with the
cube of the size, and a force-field pass over a whole chain grows as fast, while the segments make a chain
of any length in a time that grows with its length. A chain is also straightened: an all-trans backbone
whose bond angles differ (CH2 and CH in a vinyl polymer) turns by a few degrees per monomer and would close
into an arc, so the net turn of each stretch that must repeat is spread over its backbone angles (in the
segment, before a second force-field pass that holds them, and once more on the whole chain). A double bond
of the backbone keeps the cis or trans the SMILES gives it and is trans when the SMILES says neither.

Which cell closes. A planar zigzag repeats by a pure translation only over an even number of backbone atoms;
over an odd number the next unit is the mirror image across the chain axis, and a cell cut there has a
straight (180°) bond angle at its boundary although the bond length and every valence look right. So the cell
holds ``polymer.repeats`` monomers when the chain's image one cell on falls onto the chain, and twice as many
when it does not or when a syndiotactic pattern has an odd number of monomers. The result is checked twice:
the bond that closes the cell is a bond by the viewer's rule (R-poly-2), and the chain meets its own image
at the cell boundary: the backbone angle there equals the same angle of the open chain and the image falls
onto the chain (R-poly-4; a backbone that stays bent or twisted when all-trans, as a siloxane's or one
through a saturated ring, ends here).

Tacticity is set on the stereocenters of the backbone (the atoms on the shortest path from the head atom to
the tail atom) by the chiral tag of each unit, written in head-to-tail order: the same tag in every unit is
isotactic, alternating tags syndiotactic, a seeded draw atactic. CIP labels are not used (in a capped chain
the two branches differ only by length, so the CIP priority flips at the middle of the chain, and CIP is
undefined for the periodic chain). A stereocenter of a side group keeps what the SMILES says.

Everything RDKit runs inside ``deps.require("rdkit", title)`` (BK82). Area module (BK4): numpy and guarded
``mace.*`` at module level; ``rdkit``, ``ase``, ``mace.builder.molecule`` and ``mace.gui.structures`` are
imported inside functions.
"""
from __future__ import annotations

import dataclasses
import math
import random
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from mace.core.refusal import Refusal, RefusedError
from mace.core.structure import Structure

from . import deps
from .base import NOCTX, Built

BUILDER_AREA = True          # BK4: an area module (numpy at module level, RDKit and ASE inside functions)

__all__ = ["R_POLY_1", "R_POLY_2", "R_POLY_3", "R_POLY_4", "R_POLY_5", "R_POLY_6", "CONTACT", "CONTACT_HINT",
           "CONTACT_OFF", "CONTACT_APART", "CLOSE_MAX", "ANGLE_TOL", "IMAGE_TOL", "STRAIGHTEN_MAX", "SEQUENCE_SHOWN",
           "vdw_radii", "contact", "contact_refusal", "chain", "oligomer", "copolymer"]

# BK104: the refusals of BUILDER.md §15.8 (R-1 once filled); R-poly-4 came with the cell rule above
R_POLY_1 = "A monomer needs exactly two attachment points, [*:1] and [*:2]; this one has {n}"
R_POLY_2 = "The chain does not close across the cell: the head and tail atoms are {d} Å apart after embedding"
R_POLY_3 = "Tacticity needs a stereocenter in the monomer; this monomer has none"
R_POLY_4 = ("The chain closes across the cell only with a bent backbone ({a}° at the boundary, {b}° inside); "
            "raise the repeats")
#: R456-D-2: R-poly-4 when no number of repeats can close the chain: the all-trans backbone turns in its own
#: plane (a siloxane's: it closes into a ring), or winds about the chain and no cell of up to CLOSE_MAX monomers
#: brings it back onto itself
R_POLY_5 = ("The all-trans backbone turns {t}° per monomer in its own plane and closes into a ring, not a straight "
            "chain; no number of repeats builds it")
R_POLY_6 = ("The all-trans backbone winds {t}° per monomer about the chain and no cell of up to {n} monomers closes "
            "it; no number of repeats builds it")

#: R456-D-1: two atoms three or more bonds apart closer than the contact limit times the sum of their van der
#: Waals radii (``contact``; ``polymer.contact``, its default ``kinds.polymers.CONTACT_LIMIT``)
CONTACT = ("Atoms {i} ({a}) and {j} ({b}) are {d} Å apart, {r} × the sum of their van der Waals radii, under the "
           "contact limit {limit}")
#: what the polymer kinds add to CONTACT: syndiotactic first where the chain has stereocenters (reviewer D: the
#: syndiotactic all-trans chains build clean), then the limit
CONTACT_HINT = "; try syndiotactic, or lower the limit (0 turns the check off)"
CONTACT_OFF = "; lower the limit (0 turns the check off)"
#: bonds: pairs this many bonds apart or more in the bond graph are checked (1-2 and 1-3 pairs are the bonds and
#: their angles)
CONTACT_APART = 3

#: degrees: the backbone angle at the cell boundary may differ this much from the open chain's (R-poly-4); a
#: design tolerance with no independent source
ANGLE_TOL = 5.0
#: Å: the chain's image one cell on must fall this close onto the chain's own backbone atoms, else the cell
#: is doubled. A zigzag's mirror image is off by twice its amplitude (about 0.9 Å for a C-C backbone); the end
#: unit of the open chain differs from an inner one by a few hundredths of an Å. A design value between them
IMAGE_TOL = 0.3
#: degrees: the most the straightening changes one backbone angle; a stretch that needs more is left as it is
#: (isotactic polypropylene, held all-trans, needs about 7°). A design value
STRAIGHTEN_MAX = 15.0
#: monomers: a copolymer's summary spells its sequence out up to this length, and counts A and B beyond it
SEQUENCE_SHOWN = 60
#: monomers: the largest cell R-poly-4 looks for (``polymer.repeats`` at most 50, doubled when the chain closes
#: only so): no cell up to this size closes a winding backbone, R-poly-6
CLOSE_MAX = 100

_TITLES = {"chain": "Periodic polymer chain", "oligomer": "Oligomer", "copolymer": "Copolymer"}
_UNIT, _ATOM = "_mace_unit", "_mace_atom"
_K_TORSION = 100.0           # RDKit's force constants of the restraints that hold the backbone
_K_ANGLE = 100.0
_FF_ITERATIONS = 2000
_LINEAR = 175.0              # degrees: a backbone angle wider than this has no torsion to set
_PLANAR = math.cos(math.radians(15.0))     # a backbone whose turns stay this close to one plane is planar
_FIT_ATOMS = 3               # a segment is fitted on this many backbone atoms before the unit
_PAD = 2                     # units of the open chain beyond each end of the cell


def _refuse(reason: str, *, axis: str = "", category: str = "input") -> RefusedError:
    return RefusedError([Refusal(reason, axis=axis, category=category)])


# --- the contact rule (R456-D-1; any kind that has a bond graph) -----------------------------------------------

def vdw_radii(numbers: Sequence[int]) -> np.ndarray:
    """Van der Waals radii, Å: the CCDC table (Bondi, J. Phys. Chem. 68, 441 (1964); 2.0 where Bondi gives none),
    ``mace.analysis._radii_data.CCDC``, the radii of MACE's pore analysis."""
    from mace.analysis._radii_data import CCDC
    from mace.utils.formula import ELEMENTS
    out = []
    for z in numbers:
        z = int(z)
        z = z % 100 or z if z > 118 else z
        out.append(float(CCDC.get(ELEMENTS[z - 1], 2.0)) if 0 < z <= len(ELEMENTS) else 2.0)
    return np.array(out)


def _near(adjacent: Mapping[int, Sequence[Tuple[int, Tuple[int, int, int]]]], i: int,
          depth: int) -> set:
    """(atom, image) within ``depth`` bonds of atom ``i`` in cell (0, 0, 0), itself included."""
    seen = {(i, (0, 0, 0))}
    front = [(i, (0, 0, 0))]
    for _ in range(depth):
        nxt = []
        for x, img in front:
            for y, step in adjacent.get(x, ()):
                k = (y, (img[0] + step[0], img[1] + step[1], img[2] + step[2]))
                if k not in seen:
                    seen.add(k)
                    nxt.append(k)
        front = nxt
    return seen


def contact(structure: Structure, bonds: Sequence[Tuple[int, int, Sequence[int]]], limit: float,
            apart: int = CONTACT_APART) -> Optional[Tuple[int, int, float, float]]:
    """The closest clash of ``structure``: two atoms ``apart`` or more bonds apart in the bond graph ``bonds``
    (``(i, j, image)``: atom j in the cell ``image`` of the periodic directions is bonded to atom i in cell 0) whose
    distance is under ``limit`` × the sum of their van der Waals radii (``vdw_radii``), as ``(i, j, d, ratio)``
    with 0-based atoms (j may be in another cell, or i itself in one); None when there is none or ``limit`` is 0.
    Periodic images count along ``structure.pbc`` only, every image within reach (``fragments._image_counts``)."""
    import itertools
    from .fragments import _image_counts
    n = structure.n_sites
    if not limit or n < 2:
        return None
    pbc = tuple(bool(p) for p in structure.pbc)
    cell = np.array([v if v is not None else (0.0, 0.0, 0.0) for v in structure.lattice], float)
    pos = np.array(structure.positions, float)
    rad = vdw_radii(structure.numbers)
    sums = rad[:, None] + rad[None, :]
    adjacent: Dict[int, List[Tuple[int, Tuple[int, int, int]]]] = {}
    for i, j, img in bonds:
        img = tuple(int(x) for x in img)
        adjacent.setdefault(int(i), []).append((int(j), img))
        adjacent.setdefault(int(j), []).append((int(i), (-img[0], -img[1], -img[2])))
    found = []
    for image in itertools.product(*(range(-m, m + 1) for m in _image_counts(cell, pbc, float(limit) * sums.max()))):
        shift = np.asarray(image, float) @ cell
        for a in range(0, n, 512):
            d = np.linalg.norm(pos[None, :, :] + shift - pos[a:a + 512, None, :], axis=2)
            ratio = d / sums[a:a + 512]
            for i, j in zip(*np.nonzero(ratio < float(limit))):
                i = int(i) + a
                if i < int(j) or (i == int(j) and image > (0, 0, 0)):
                    found.append((float(ratio[i - a, j]), i, int(j), tuple(image), float(d[i - a, j])))
    near: Dict[int, set] = {}
    for ratio, i, j, image, d in sorted(found):
        if i not in near:
            near[i] = _near(adjacent, i, apart - 1)
        if (j, image) not in near[i]:
            return i, j, d, ratio
    return None


def contact_refusal(structure: Structure, bonds: Sequence[Tuple[int, int, Sequence[int]]], limit: float, *,
                    axis: str = "", hint: str = "") -> Optional[Refusal]:
    """``contact`` as the CONTACT refusal (atoms counted from 1, ``hint`` appended; ``axis`` the kind's limit
    setting), or None."""
    hit = contact(structure, bonds, limit)
    if hit is None:
        return None
    from mace.utils.formula import ELEMENTS
    i, j, d, ratio = hit

    def sym(k: int) -> str:
        z = int(structure.numbers[k])
        z = z % 100 or z if z > 118 else z
        return ELEMENTS[z - 1] if 0 < z <= len(ELEMENTS) else f"Z{z}"
    return Refusal(CONTACT.format(i=i + 1, a=sym(i), j=j + 1, b=sym(j), d=f"{d:.2f}", r=f"{ratio:.2f}",
                                  limit=f"{float(limit):g}") + hint, axis=axis, value=float(limit),
                   category="structure")


def _limit(values: Mapping[str, Any], key: str) -> float:
    v = values.get(key)
    if v is None:
        from mace.builder.kinds import polymers as K
        v = K.CONTACT_LIMIT if key == "polymer.contact" else K.OVERLAP_LIMIT
    return float(v)


def _check_result(structure: Structure, bonds: Sequence[Tuple[int, int, Sequence[int]]], values: Mapping[str, Any],
                  tacticity: str, monomers: Sequence[_Monomer]) -> None:
    """Every polymer result: the overlap rule of the whole structure (``fragments.overlap``, ``polymer.overlap``,
    F456-58's rule) and the contact rule on the chain's own bond graph (``contact``, ``polymer.contact``)."""
    from .fragments import overlap_refusal
    r = overlap_refusal(structure, _limit(values, "polymer.overlap"), axis="polymer.overlap")
    if r is None:
        stereo = tacticity != "syndiotactic" and any(m.centers for m in monomers)
        r = contact_refusal(structure, bonds, _limit(values, "polymer.contact"), axis="polymer.contact",
                            hint=CONTACT_HINT if stereo else CONTACT_OFF)
    if r is not None:
        raise RefusedError([r])


# --- the monomer -----------------------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class _Monomer:
    mol: Any                     # sanitized, the two dummies kept with the map numbers 1 and 2
    ends: Tuple[int, int]        # the dummies [*:1] and [*:2]
    path: Tuple[int, ...]        # the backbone: the head atom ... the tail atom
    centers: Tuple[int, ...]     # the stereocenters on the backbone (tacticity acts on these)
    doubles: Tuple[Tuple[int, bool], ...]      # (k, cis): the double bond path[k]=path[k+1] along the backbone


def _monomer(text: Any, axis: str) -> _Monomer:
    """Parse one monomer SMILES (R-mol-1 for an unreadable one) and check its attachment points (R-poly-1)."""
    from rdkit import Chem
    from .molecule import _rdkit_log, _sanitized
    params = Chem.SmilesParserParams()
    params.removeHs = False
    params.sanitize = False
    try:
        with _rdkit_log() as lines:
            mol = Chem.RWMol(_sanitized(Chem.MolFromSmiles(str(text), params), "SMILES", lines))
    except RefusedError as exc:
        raise _refuse(exc.refusals[0].reason, axis=axis) from None
    dummies = [a for a in mol.GetAtoms() if a.GetAtomicNum() == 0]
    taken = {a.GetAtomMapNum() for a in dummies if a.GetAtomMapNum() > 0}
    points: Dict[int, int] = {}
    nxt = 1
    for a in dummies:
        n = a.GetAtomMapNum()
        if n <= 0:                                 # an unnumbered [*] takes the next free number, in atom order
            while nxt in taken:
                nxt += 1
            n = nxt
            taken.add(n)
        bonds = a.GetBonds()
        if (len(bonds) == 1 and bonds[0].GetBondType() == Chem.BondType.SINGLE
                and bonds[0].GetOtherAtom(a).GetAtomicNum() != 0 and n in (1, 2)):
            points[n] = a.GetIdx()
    if len(dummies) != 2 or len(points) != 2:
        raise _refuse(R_POLY_1.format(n=len(dummies) if len(dummies) != 2 else len(points)), axis=axis)
    for a in mol.GetAtoms():
        a.SetAtomMapNum(0)
    for n, i in points.items():
        a = mol.GetAtomWithIdx(i)
        a.SetAtomMapNum(n)
        a.SetIsotope(0)
    head = mol.GetAtomWithIdx(points[1]).GetNeighbors()[0].GetIdx()
    tail = mol.GetAtomWithIdx(points[2]).GetNeighbors()[0].GetIdx()
    path = (head,) if head == tail else tuple(Chem.GetShortestPath(mol, head, tail))
    # stereocenters: the two attachment points count as different neighbors (isotopes on a copy)
    probe = Chem.RWMol(mol)
    for n, i in points.items():
        probe.GetAtomWithIdx(i).SetIsotope(n)
    found = {i for i, _ in Chem.FindMolChiralCenters(probe, force=True, includeUnassigned=True,
                                                     useLegacyImplementation=False)}
    centers = tuple(i for i in path if i in found)
    for i in sorted(found):                        # an unwritten center gets a definite tag (the reference
        a = mol.GetAtomWithIdx(i)                  # of the tacticity on the backbone; one choice elsewhere)
        if a.GetChiralTag() == Chem.ChiralType.CHI_UNSPECIFIED:
            a.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CW)
    # the backbone's double bonds: cis or trans between the two backbone neighbors (trans when unwritten)
    along = (points[1],) + path + (points[2],)
    doubles = []
    for k in range(len(path) - 1):
        bond = mol.GetBondBetweenAtoms(path[k], path[k + 1])
        if bond.GetBondType() != Chem.BondType.DOUBLE or bond.IsInRing():
            continue
        cis = False
        if bond.GetStereo() in (Chem.BondStereo.STEREOZ, Chem.BondStereo.STEREOCIS, Chem.BondStereo.STEREOE,
                                Chem.BondStereo.STEREOTRANS):
            cis = bond.GetStereo() in (Chem.BondStereo.STEREOZ, Chem.BondStereo.STEREOCIS)
            named = set(bond.GetStereoAtoms())
            for neighbor in (along[k], along[k + 3]):          # the backbone atom before and the one after
                if neighbor not in named:
                    cis = not cis
        doubles.append((k, cis))
    return _Monomer(mol=mol.GetMol(), ends=(points[1], points[2]), path=path, centers=centers,
                    doubles=tuple(doubles))


# --- joining ---------------------------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class _Unit:
    index: Mapping[int, int]     # monomer atom index -> chain atom index (a capped dummy included)
    real: Tuple[int, ...]        # the unit's own atoms and their added hydrogens, in a fixed order
    caps: Tuple[int, ...]        # the cap atoms of an end unit and their hydrogens, in a fixed order
    path: Tuple[int, ...]        # the backbone atoms, head to tail


def _cap(atom: Any, cap: str) -> None:
    atom.SetAtomMapNum(0)
    atom.SetIsotope(0)
    atom.SetFormalCharge(0)
    atom.SetNumExplicitHs(0)
    atom.SetAtomicNum(1 if cap == "H" else 6)
    atom.SetNoImplicit(cap == "H")


def _join(units: Sequence[Tuple[_Monomer, bool]], caps: Tuple[str, str]) -> Tuple[Any, List[_Unit]]:
    """The chain of ``units`` (monomer, inverted) with hydrogens, and each unit's atoms in it. Junction k
    joins the tail of unit k - 1 to the head of unit k; the two outer attachment points become the caps."""
    from rdkit import Chem
    n = len(units)
    parts = []
    for i, (mono, flip) in enumerate(units):
        part = Chem.RWMol(mono.mol)
        for a in part.GetAtoms():
            a.SetIntProp(_UNIT, i)
            a.SetIntProp(_ATOM, a.GetIdx())
        if flip:
            for c in mono.centers:
                part.GetAtomWithIdx(c).InvertChirality()
        for end, junction in ((0, i), (1, i + 1)):
            a = part.GetAtomWithIdx(mono.ends[end])
            if junction in (0, n):
                _cap(a, caps[end])
            else:
                a.SetAtomMapNum(junction)
        parts.append(part.GetMol())
    while len(parts) > 1:                          # pairwise, so a long chain is not copied n times
        parts = [Chem.CombineMols(parts[k], parts[k + 1]) if k + 1 < len(parts) else parts[k]
                 for k in range(0, len(parts), 2)]
    mol = Chem.RWMol(Chem.molzip(parts[0]) if n > 1 else parts[0])
    Chem.SanitizeMol(mol)
    index: List[Dict[int, int]] = [{} for _ in range(n)]
    owner: Dict[int, Tuple[int, int]] = {}         # chain atom -> (unit, monomer atom)
    for a in mol.GetAtoms():
        u, k = a.GetIntProp(_UNIT), a.GetIntProp(_ATOM)
        index[u][k] = a.GetIdx()
        owner[a.GetIdx()] = (u, k)
    for i, (mono, _) in enumerate(units):          # the backbone's double bonds, between their backbone neighbors
        for k, cis in mono.doubles:
            b, c = index[i][mono.path[k]], index[i][mono.path[k + 1]]
            before = index[i][mono.path[k - 1]] if k > 0 else (
                index[i][mono.ends[0]] if i == 0 else index[i - 1][units[i - 1][0].path[-1]])
            after = index[i][mono.path[k + 2]] if k + 2 < len(mono.path) else (
                index[i][mono.ends[1]] if i == n - 1 else index[i + 1][units[i + 1][0].path[0]])
            bond = mol.GetBondBetweenAtoms(b, c)
            bond.SetStereoAtoms(*((before, after) if bond.GetBeginAtomIdx() == b else (after, before)))
            bond.SetStereo(Chem.BondStereo.STEREOCIS if cis else Chem.BondStereo.STEREOTRANS)
    mol = Chem.AddHs(mol.GetMol())
    added: List[List[Tuple[int, int]]] = [[] for _ in range(n)]      # per unit: (monomer atom, hydrogen)
    for a in mol.GetAtoms():
        if not a.HasProp(_UNIT):
            u, k = owner[a.GetNeighbors()[0].GetIdx()]
            added[u].append((k, a.GetIdx()))
    out = []
    for i, (mono, _) in enumerate(units):
        ends = set(mono.ends)
        real = [index[i][k] for k in sorted(index[i]) if k not in ends]
        real += [h for k, h in sorted(added[i]) if k not in ends]
        capped = [index[i][k] for k in sorted(index[i]) if k in ends]
        capped += [h for k, h in sorted(added[i]) if k in ends]
        out.append(_Unit(index=index[i], real=tuple(real), caps=tuple(capped),
                         path=tuple(index[i][k] for k in mono.path)))
    return mol, out


def _backbone(units: Sequence[_Unit]) -> List[int]:
    return [x for u in units for x in u.path]


# --- coordinates -----------------------------------------------------------------------------------------

def _positions(mol: Any) -> np.ndarray:
    return np.array(mol.GetConformer().GetPositions(), float)


def _set_positions(mol: Any, pos: np.ndarray) -> None:
    from rdkit import Chem
    if mol.GetNumConformers() == 0:
        conf = Chem.Conformer(mol.GetNumAtoms())
        conf.Set3D(True)
        mol.AddConformer(conf, assignId=True)
    conf = mol.GetConformer()
    for i, p in enumerate(pos):
        conf.SetAtomPosition(i, [float(p[0]), float(p[1]), float(p[2])])


def _embed(mol: Any, seed: Optional[int]) -> None:
    """The seeded ETKDG v3 embedding of the molecule kinds (R-mol-2 when RDKit finds none)."""
    from .molecule import _embed_mol
    _embed_mol(mol, seed)


def _angle(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> float:
    u, v = p - q, r - q
    c = float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v)))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def _set_trans(mol: Any, backbone: Sequence[int]) -> List[Tuple[int, int, int, int]]:
    """Set every backbone torsion about a single bond outside a ring to 180°; returns those torsions. A double
    bond keeps the SMILES's cis or trans, a ring its shape, and a straight (sp) atom has no torsion."""
    from rdkit.Chem import rdMolTransforms
    conf = mol.GetConformer()
    done = []
    for a, b, c, d in zip(backbone, backbone[1:], backbone[2:], backbone[3:]):
        bond = mol.GetBondBetweenAtoms(b, c)
        if bond.IsInRing() or bond.GetBondTypeAsDouble() != 1.0:
            continue
        if max(rdMolTransforms.GetAngleDeg(conf, a, b, c), rdMolTransforms.GetAngleDeg(conf, b, c, d)) > _LINEAR:
            continue
        rdMolTransforms.SetDihedralDeg(conf, a, b, c, d, 180.0)
        done.append((a, b, c, d))
    return done


def _relax(mol: Any, torsions: Sequence[Tuple[int, int, int, int]] = (),
           angles: Sequence[Tuple[int, int, int]] = ()) -> str:
    """RDKit's force-field clean-up (MMFF94, else UFF) with the given torsions and angles held where they
    are; returns what ran."""
    from rdkit.Chem import rdForceFieldHelpers
    from .molecule import _rdkit_log
    with _rdkit_log():
        ff = None
        if rdForceFieldHelpers.MMFFHasAllMoleculeParams(mol):
            props = rdForceFieldHelpers.MMFFGetMoleculeProperties(mol)
            ff = rdForceFieldHelpers.MMFFGetMoleculeForceField(mol, props) if props is not None else None
            if ff is not None:
                name, hold_torsion, hold_angle = "MMFF94", ff.MMFFAddTorsionConstraint, ff.MMFFAddAngleConstraint
        if ff is None and rdForceFieldHelpers.UFFHasAllMoleculeParams(mol):
            ff = rdForceFieldHelpers.UFFGetMoleculeForceField(mol)
            if ff is not None:
                name, hold_torsion, hold_angle = "UFF", ff.UFFAddTorsionConstraint, ff.UFFAddAngleConstraint
        if ff is None:
            return "no force field (neither MMFF94 nor UFF has parameters for every atom)"
        for a, b, c, d in torsions:
            hold_torsion(a, b, c, d, True, 0.0, 0.0, _K_TORSION)
        for a, b, c in angles:
            hold_angle(a, b, c, True, 0.0, 0.0, _K_ANGLE)
        ff.Initialize()
        rc = ff.Minimize(maxIts=_FF_ITERATIONS)
    return name + (" (not converged in %d iterations)" % _FF_ITERATIONS if rc else "")


def _turns(pos: np.ndarray, backbone: Sequence[int]) -> Optional[np.ndarray]:
    """The signed turn (degrees) of the backbone at each of its atoms, about the normal of the backbone's
    plane; 0 at the two ends and at a straight atom. None when the backbone is not planar."""
    pts = pos[list(backbone)]
    if len(pts) < 3:
        return np.zeros(len(pts))
    u = pts[1:-1] - pts[:-2]
    v = pts[2:] - pts[1:-1]
    cross = np.cross(u, v)
    size = np.linalg.norm(cross, axis=1)
    scale = np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1)
    bent = size > math.sin(math.radians(180.0 - _LINEAR)) * scale
    out = np.zeros(len(pts))
    if not bent.any():
        return out
    unit = cross[bent] / size[bent][:, None]
    normal = (unit * np.sign(unit @ unit[0])[:, None]).sum(axis=0)
    normal /= np.linalg.norm(normal)
    if (np.abs(unit @ normal) < _PLANAR).any():
        return None
    angle = np.degrees(np.arctan2(cross @ normal, np.einsum("ij,ij->i", u, v)))
    out[1:-1] = np.where(bent, angle, 0.0)
    return out


def _straighten(mol: Any, backbone: Sequence[int], blocks: Sequence[Sequence[int]],
                twins: Optional[Mapping[int, int]] = None) -> List[Tuple[int, int, int]]:
    """Take the net turn out of each block (positions in ``backbone`` that must end pointing the way they
    began) by spreading it over the block's backbone angles outside rings; ``twins`` maps a position to the
    one whose change it copies (the images of the cell's atoms). Returns the angles that were changed."""
    from rdkit.Chem import rdMolTransforms
    turns = _turns(_positions(mol), backbone)
    if turns is None:
        return []
    last = len(backbone) - 1

    def free(k: int) -> bool:
        if not 0 < k < last or abs(turns[k]) < 180.0 - _LINEAR:
            return False
        return not (mol.GetBondBetweenAtoms(backbone[k - 1], backbone[k]).IsInRing()
                    or mol.GetBondBetweenAtoms(backbone[k], backbone[k + 1]).IsInRing())

    change: Dict[int, float] = {}
    for block in blocks:
        open_ = [k for k in block if free(k)]
        if not open_:
            continue
        each = float(sum(turns[k] for k in block)) / len(open_)
        if abs(each) > STRAIGHTEN_MAX:
            continue
        for k in open_:
            change[k] = each
    for k, source in (twins or {}).items():
        if source in change and free(k):
            change[k] = change[source]
    conf = mol.GetConformer()
    moved = []
    for k in sorted(change):
        if abs(change[k]) < 1e-6:
            continue
        rdMolTransforms.SetAngleDeg(conf, backbone[k - 1], backbone[k], backbone[k + 1],
                                    180.0 - abs(float(turns[k]) - change[k]))
        moved.append((backbone[k - 1], backbone[k], backbone[k + 1]))
    return moved


def _frame(pos: np.ndarray, backbone: Sequence[int], ex: np.ndarray) -> np.ndarray:
    """The rows x, y, z of the frame with x along ``ex`` and the backbone's plane as the xy plane."""
    normal = None
    pts = pos[list(backbone)]
    for k in range(1, len(pts) - 1):
        c = np.cross(pts[k] - pts[k - 1], pts[k + 1] - pts[k])
        c = c - float(c @ ex) * ex
        if np.linalg.norm(c) > 1e-3:
            normal = c / np.linalg.norm(c)
            break
    if normal is None:                             # a straight rod: any direction across it
        trial = np.array([0.0, 0.0, 1.0]) if abs(ex[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
        normal = trial - float(trial @ ex) * ex
        normal = normal / np.linalg.norm(normal)
    return np.array([ex, np.cross(normal, ex), normal])


def _lay_along_x(mol: Any, backbone: Sequence[int]) -> None:
    """Turn an open chain so that it runs along +x with its backbone in the xy plane, centered on the origin."""
    pos = _positions(mol)
    a = pos[backbone[-1]] - pos[backbone[0]]
    if np.linalg.norm(a) < 1e-6:
        return
    frame = _frame(pos, backbone, a / np.linalg.norm(a))
    _set_positions(mol, (pos - pos[list(backbone)].mean(axis=0)) @ frame.T)


def _fit(source: np.ndarray, target: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The rotation and translation that lay ``source`` onto ``target`` (least squares)."""
    cs, ct = source.mean(axis=0), target.mean(axis=0)
    u, _, vt = np.linalg.svd((source - cs).T @ (target - ct))
    sign = np.sign(np.linalg.det(vt.T @ u.T)) or 1.0
    rot = vt.T @ np.diag([1.0, 1.0, sign]) @ u.T
    return rot, ct - rot @ cs


def _blocks(units: Sequence[_Unit], pos: np.ndarray, first: int, stop: int, single: bool = False) -> List[List[int]]:
    """The backbone positions of the units ``first`` to ``stop - 1`` in stretches that repeat by a translation:
    a stretch ends where an even number of its backbone bonds is trans (each trans bond turns the zigzag
    over). A stretch left open at the end is not returned; with ``single`` only stretches of one unit are."""
    backbone = _backbone(units)
    start = [0]
    for u in units:
        start.append(start[-1] + len(u.path))
    blocks, block, flips, held = [], [], 0, 0
    for i in range(first, stop):
        held += 1
        for k in range(start[i], start[i + 1]):
            block.append(k)
            if 1 <= k and k + 2 < len(backbone):
                a, b, c, d = (pos[backbone[x]] for x in (k - 1, k, k + 1, k + 2))
                n1, n2 = np.cross(b - a, c - b), np.cross(c - b, d - c)
                flips += 1 if float(np.dot(n1, n2)) <= 0.0 else 0       # trans: the two turns are opposite
            else:
                flips += 1
        if flips % 2 == 0:
            if held == 1 or not single:
                blocks.append(block)
            block, flips, held = [], 0, 0
    return blocks


def _segment(window: Sequence[Tuple[_Monomer, bool]], ends: Tuple[str, str],
             seed: Optional[int]) -> Tuple[np.ndarray, List[_Unit], str]:
    """One short chain, embedded and cleaned: ETKDG, the backbone all-trans, the force field with the backbone
    held, each unit that repeats on its own straightened, then the force field again with those angles held
    too. Returns its positions, its units and the force-field note."""
    seg, units = _join(window, ends)
    _embed(seg, seed)
    backbone = _backbone(units)
    torsions = _set_trans(seg, backbone)
    note = _relax(seg, torsions)
    _set_trans(seg, backbone)
    moved = _straighten(seg, backbone, _blocks(units, _positions(seg), 0, len(units), single=True))
    if moved:
        _relax(seg, torsions, moved)
        _set_trans(seg, backbone)
    return _positions(seg), units, note


def _coordinates(mol: Any, units: Sequence[_Unit], spec: Sequence[Tuple[str, _Monomer, bool]],
                 caps: Tuple[str, str], seed: Optional[int], cache: Dict[Any, Any], ctx: Any) -> str:
    """Lay the chain out unit by unit from embedded segments (see the module docstring): each unit comes from
    the segment that holds it between the unit after it and as many units before it as carry ``_FIT_ATOMS``
    backbone atoms. Returns the segments' force-field note."""
    n = len(units)
    sizes = [len(u.path) for u in units]
    pos = np.zeros((mol.GetNumAtoms(), 3))
    notes: List[str] = []

    def segment(lo: int, hi: int) -> Tuple[np.ndarray, List[_Unit]]:
        ends = (caps[0] if lo == 0 else "H", caps[1] if hi == n - 1 else "H")
        key = (tuple((name, flip) for name, _, flip in spec[lo:hi + 1]), ends)
        if key not in cache:
            cache[key] = _segment([(mono, flip) for _, mono, flip in spec[lo:hi + 1]], ends, seed)
        seg_pos, seg_units, note = cache[key]
        if note not in notes:
            notes.append(note)
        return seg_pos, seg_units

    def place(i: int, src: np.ndarray, unit: _Unit) -> None:
        pos[list(units[i].real + units[i].caps)] = src[list(unit.real + unit.caps)]

    # the first units, taken together from one segment, until they carry the backbone atoms a fit needs
    head = 0
    while head < n - 1 and sum(sizes[:head + 1]) < _FIT_ATOMS:
        head += 1
    hi = min(n - 1, head + 1)
    seg_pos, seg_units = segment(0, hi)
    done = list(range(head + 1)) + ([hi] if hi == n - 1 and hi > head else [])
    for i in done:
        place(i, seg_pos, seg_units[i])
    for i in range(done[-1] + 1, n):
        ctx.check()
        lo = i - 1
        while lo > 0 and sum(sizes[lo:i]) < _FIT_ATOMS:
            lo -= 1
        seg_pos, seg_units = segment(lo, min(n - 1, i + 1))
        rot, shift = _fit(seg_pos[[x for u in seg_units[:i - lo] for x in u.path][-_FIT_ATOMS:]],
                          pos[[x for u in units[lo:i] for x in u.path][-_FIT_ATOMS:]])
        place(i, seg_pos @ rot.T + shift, seg_units[i - lo])
    _set_positions(mol, pos)
    return ", ".join(notes)


def _check_junctions(mol: Any, units: Sequence[_Unit], seed: Optional[int]) -> None:
    """Every junction of the laid-out chain is a bond by the viewer's rule (it is, unless two embeddings of
    one unit differ beyond what the fit absorbs); else R-mol-2, the molecule kinds' embedding refusal."""
    pos = _positions(mol)
    for before, unit in zip(units, units[1:]):
        tail, head = before.path[-1], unit.path[0]
        if not _bonded([mol.GetAtomWithIdx(x).GetAtomicNum() for x in (tail, head)], pos[tail], pos[head]):
            from .molecule import R_MOL_2
            raise _refuse(R_MOL_2.format(seed=0 if seed is None else int(seed)), category="build")


def _true_up(mol: Any, units: Sequence[_Unit], first: int, stop: int,
             twins: Optional[Mapping[int, int]] = None) -> None:
    """The laid-out chain made exact: every backbone torsion at 180°, then what is left of the net turn of
    each repeating stretch of the units ``first`` to ``stop - 1`` taken out (no force field: the segments
    are clean and nearly straight already)."""
    backbone = _backbone(units)
    _set_trans(mol, backbone)
    _straighten(mol, backbone, _blocks(units, _positions(mol), first, stop), twins)


# --- what to build -----------------------------------------------------------------------------------------

def _flips(tacticity: str, monomers: Sequence[_Monomer], rng: random.Random) -> List[bool]:
    if tacticity == "syndiotactic":
        return [i % 2 == 1 for i in range(len(monomers))]
    if tacticity == "atactic":
        return [rng.random() < 0.5 for _ in monomers]
    return [False] * len(monomers)


def _check_tacticity(tacticity: str, monomers: Sequence[_Monomer]) -> None:
    if tacticity != "isotactic" and not any(m.centers for m in monomers):
        raise _refuse(R_POLY_3, axis="polymer.tacticity")


def _hill(numbers: Sequence[int]) -> str:
    from rdkit import Chem
    table = Chem.GetPeriodicTable()
    counts: Dict[str, int] = {}
    for z in numbers:
        el = table.GetElementSymbol(int(z))
        counts[el] = counts.get(el, 0) + 1
    order = sorted(counts, key=lambda el: (el != "C", el != "H" if "C" in counts else False, el))
    return "".join(f"{el}{counts[el] if counts[el] > 1 else ''}" for el in order)


def _check_size(mol: Any) -> None:
    from .nano import check_size
    check_size(mol.GetNumAtoms())


def _seed_note(seed: Optional[int]) -> str:
    return f"ETKDG v3 seed {0 if seed is None else int(seed)}"


def _tacticity_note(tacticity: str, monomers: Sequence[_Monomer], cell: Optional[int] = None) -> str:
    if not any(m.centers for m in monomers):
        return ""
    if tacticity == "atactic" and cell is not None:
        return f"atactic within the cell ({cell} monomer{'s' if cell != 1 else ''})"
    return tacticity


def _open_chain(names: Sequence[str], monomers: Mapping[str, _Monomer], tacticity: str, cap: str,
                seed: Optional[int], rng: random.Random, ctx: Any) -> Tuple[Structure, str, str, List[Any]]:
    """A capped all-trans chain (0D) of the named monomers: (structure, force-field note, tacticity note, its
    bonds for ``contact``)."""
    from .molecule import _structure_of
    row = [monomers[name] for name in names]
    _check_tacticity(tacticity, row)
    spec = [(name, mono, flip) for name, mono, flip in zip(names, row, _flips(tacticity, row, rng))]
    mol, units = _join([(mono, flip) for _, mono, flip in spec], (cap, cap))
    _check_size(mol)
    ctx.progress(0.1, "embedding")
    note = _coordinates(mol, units, spec, (cap, cap), seed, {}, ctx)
    ctx.progress(0.8, "straightening")
    _true_up(mol, units, 0, len(units))
    _check_junctions(mol, units, seed)
    _lay_along_x(mol, _backbone(units))
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx(), (0, 0, 0)) for b in mol.GetBonds()]
    return _structure_of(mol, {}), note, _tacticity_note(tacticity, row), bonds


def _periodic_chain(names: Sequence[str], monomers: Mapping[str, _Monomer], tacticity: str,
                    seed: Optional[int], rng: random.Random, axis: str,
                    ctx: Any) -> Tuple[Structure, int, str, str, List[Any]]:
    """The 1D chain whose cell holds ``names`` once, or twice when it closes only so: (structure, monomers
    in the cell, force-field note, tacticity note, the cell's bonds for ``contact``). Raises R-poly-2 and
    R-poly-4 (R-poly-5 or R-poly-6 when no number of repeats can close it, ``_never_closes``).

    The cell is cut from an open chain that carries ``_PAD`` more units at each end, the images of the cell's
    last and first units, so that the units next to the cell are inner units too (an end unit, beside its
    cap, differs a little from an inner one)."""
    _check_tacticity(tacticity, [monomers[name] for name in names])
    cache: Dict[Any, Any] = {}
    for double in (1, 2):
        cell = list(names) * double
        m = len(cell)
        if double == 1 and tacticity == "syndiotactic" and m % 2 == 1:
            continue
        row = [monomers[name] for name in cell]
        inner = [(name, mono, flip) for name, mono, flip in zip(cell, row, _flips(tacticity, row, rng))]
        image = [(k - _PAD) % m for k in range(_PAD)] + list(range(m)) + [k % m for k in range(_PAD)]
        spec = [inner[k] for k in image]
        mol, units = _join([(mono, flip) for _, mono, flip in spec], ("H", "H"))
        _check_size(mol)
        ctx.progress(0.1 if double == 1 else 0.5, "embedding")
        note = _coordinates(mol, units, spec, ("H", "H"), seed, cache, ctx)
        start = [0]
        for u in units:
            start.append(start[-1] + len(u.path))
        first, stop = _PAD, _PAD + m                       # the cell's units
        twins = {}
        for i in list(range(first)) + list(range(stop, stop + _PAD)):
            twin = first + image[i]
            twins.update({k: start[twin] + k - start[i] for k in range(start[i], start[i + 1])})
        _true_up(mol, units, first, stop, twins)
        pos = _positions(mol)
        a = pos[units[stop].path[0]] - pos[units[first].path[0]]
        off = max(float(np.linalg.norm(pos[x] - (pos[y] - a)))
                  for x, y in zip(units[first - 1].path, units[stop - 1].path))
        if double == 1 and off > IMAGE_TOL:
            continue
        break
    ctx.check()
    backbone = _backbone(units)
    head, tail, before = units[first].path[0], units[stop - 1].path[-1], units[first - 1].path[-1]
    # the bond that closes the cell: the cell's tail atom to the image of its head atom, one cell on
    closing = pos[units[stop].path[0]]
    if not _bonded([mol.GetAtomWithIdx(x).GetAtomicNum() for x in (tail, head)], pos[tail], closing):
        gap = float(np.linalg.norm(pos[tail] - closing))
        raise _refuse(R_POLY_2.format(d=f"{gap:.2f}"), axis=axis, category="build")
    _check_junctions(mol, units, seed)
    # the backbone angle at the head atom, with the tail atom's image and with the open chain's own neighbor
    after = backbone[start[first] + 1]
    seen = _angle(pos[tail] - a, pos[head], pos[after])
    inside = _angle(pos[before], pos[head], pos[after])
    if abs(seen - inside) > ANGLE_TOL or off > IMAGE_TOL:
        never = _never_closes(pos, units, first, 1 if len(set(names)) == 1 else len(names))
        raise _refuse(never or R_POLY_4.format(a=f"{seen:.0f}", b=f"{inside:.0f}"), axis=axis, category="build")
    structure, wraps = _cell(mol, units[first:stop], pos, a, pos[before], backbone)
    return structure, m, note, _tacticity_note(tacticity, row, m), _cell_bonds(mol, units, first, m, wraps)


def _never_closes(pos: np.ndarray, units: Sequence[_Unit], first: int, period: int) -> Optional[str]:
    """R456-D-2: R-poly-5 or R-poly-6 when no number of repeats can close the laid-out chain, else None. The
    rigid motion that lays the backbone of units ``first - 1`` and ``first`` onto that of the units one sequence
    ``period`` on is a screw: a turn of φ about an axis and an advance along it. A turn with no advance (under
    IMAGE_TOL) closes into a ring at any repeats (R-poly-5); a winding one closes only in a cell of c periods
    with c·φ a whole number of turns within ANGLE_TOL, none up to CLOSE_MAX monomers is R-poly-6."""
    src = [x for u in units[first - 1:first + 1] for x in u.path]
    dst = [x for u in units[first - 1 + period:first + 1 + period] for x in u.path]
    if len(src) != len(dst) or len(src) < 3:
        return None
    rot, shift = _fit(pos[src], pos[dst])
    phi = math.degrees(math.acos(max(-1.0, min(1.0, (float(np.trace(rot)) - 1.0) / 2.0))))
    if phi <= ANGLE_TOL:
        return None
    w = np.array([rot[2, 1] - rot[1, 2], rot[0, 2] - rot[2, 0], rot[1, 0] - rot[0, 1]])
    if np.linalg.norm(w) < 1e-9:                    # a half turn: its axis is the eigenvector of eigenvalue 1
        vals, vecs = np.linalg.eig(rot)
        w = np.real(vecs[:, int(np.argmin(np.abs(vals - 1.0)))])
    advance = abs(float(shift @ (w / np.linalg.norm(w))))
    per = phi / period
    if advance < IMAGE_TOL:
        return R_POLY_5.format(t=f"{per:.0f}")
    for c in range(2, CLOSE_MAX // period + 1):
        off = (c * phi) % 360.0
        if min(off, 360.0 - off) <= ANGLE_TOL:
            return None
    return R_POLY_6.format(t=f"{per:.0f}", n=CLOSE_MAX)


def _cell_bonds(mol: Any, units: Sequence[_Unit], first: int, m: int, wraps: Sequence[int]) -> List[Any]:
    """The cell's bonds as ``contact`` takes them, ``(i, j, (n, 0, 0))``: every bond of the open chain with both
    atoms in the cell or the units around it (each such unit the image of a cell unit, ``(k - first) % m``, one
    cell on per ``m`` units), the image corrected by how far ``_cell`` wrapped each atom (``wraps``)."""
    sites: List[List[int]] = []
    k = 0
    for c in range(m):
        sites.append(list(range(k, k + len(units[first + c].real))))
        k += len(units[first + c].real)
    where: Dict[int, Tuple[int, int]] = {}
    for i, u in enumerate(units):
        c, n = (i - first) % m, (i - first) // m
        if len(u.real) == len(sites[c]):
            where.update({x: (s, n) for x, s in zip(u.real, sites[c])})
    out = set()
    for b in mol.GetBonds():
        p, q = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if p in where and q in where:
            (sp, n_p), (sq, n_q) = where[p], where[q]
            step = n_q - n_p + int(wraps[sq]) - int(wraps[sp])
            if (sq, sp, -step) not in out:
                out.add((sp, sq, step))
    return [(i, j, (n, 0, 0)) for i, j, n in sorted(out)]


def _cell(mol: Any, units: Sequence[_Unit], pos: np.ndarray, a: np.ndarray, before: np.ndarray,
          backbone: Sequence[int]) -> Tuple[Structure, List[int]]:
    """The cell's atoms in MACE's 1D frame (BK19): a along +x, the backbone's plane the xy plane, the chain
    axis through the origin, x = 0 midway in the bond that closes the cell, atoms wrapped into the cell; and how
    many cells each atom was wrapped back by."""
    length = float(np.linalg.norm(a))
    frame = _frame(pos, backbone, a / length)
    atoms = [x for u in units for x in u.real]
    site = {x: k for k, x in enumerate(atoms)}
    local = (pos[atoms] - 0.5 * (before + pos[units[0].path[0]])) @ frame.T
    local[:, 1:] -= local[[site[x] for u in units for x in u.path], 1:].mean(axis=0)
    unwrapped = local[:, 0].copy()
    local[:, 0] = np.mod(local[:, 0], length)
    local[np.abs(local[:, 0] - length) < 1e-9, 0] = 0.0
    wraps = [int(round(w)) for w in (unwrapped - local[:, 0]) / length]
    numbers = [mol.GetAtomWithIdx(x).GetAtomicNum() for x in atoms]
    return Structure.from_cell(
        numbers, local.tolist(), ((length, 0.0, 0.0), None, None), pbc=(True, False, False),
        charge=sum(mol.GetAtomWithIdx(x).GetFormalCharge() for x in atoms),
        n_unpaired=sum(mol.GetAtomWithIdx(x).GetNumRadicalElectrons() for x in atoms)), wraps


def _bonded(numbers: Sequence[int], p: np.ndarray, q: np.ndarray) -> bool:
    """Whether two atoms at ``p`` and ``q`` are bonded by the viewer's bond rule
    (``mace.gui.structures.bond_pairs``, the rule of ``mace.analysis.topology.bonds``)."""
    from mace.gui.structures import bond_pairs
    return bool(bond_pairs(np.zeros((3, 3)), np.array([p, q], float), [int(z) for z in numbers],
                           (False, False, False)))


def _sequence(kind: str, length: int, fraction_a: float, rng: random.Random) -> str:
    """ABAB…; a seeded shuffle of round(fraction × length) A among the B; or that many A, then the B (a half
    rounds up)."""
    if kind == "alternating":
        return "".join("AB"[i % 2] for i in range(length))
    n_a = min(length, max(0, int(math.floor(fraction_a * length + 0.5))))
    letters = ["A"] * n_a + ["B"] * (length - n_a)
    if kind == "random":
        for i in range(length - 1, 0, -1):         # Fisher-Yates on the generator's floats (stable everywhere)
            k = int(rng.random() * (i + 1))
            letters[i], letters[k] = letters[k], letters[i]
    return "".join(letters)


def _plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def _summary(structure: Structure, what: str, parts: Sequence[str]) -> str:
    """One line: the formula, the atoms and ``what``, then the clauses the dialog's readout lists as notes."""
    return "; ".join([f"{_hill(structure.numbers)}, {_plural(structure.n_sites, 'atom')}, {what}"]
                     + [p for p in parts if p])


def _cell_words(m: int, asked: int) -> str:
    return f"{_plural(m, 'monomer')} per cell" + (" (doubled so the chain closes)" if m != asked else "")


# --- the kinds ---------------------------------------------------------------------------------------------

def chain(source: Optional[Structure], values: Mapping[str, Any], *, ctx: Any = NOCTX,
          seed: Optional[int] = None) -> Built:
    """``polymer.chain``: ``polymer.repeats`` monomers per cell (twice when the chain closes only so), the
    backbone all-trans, 1D along +x."""
    with deps.require("rdkit", _TITLES["chain"]):
        mono = _monomer(values["polymer.monomer"], "polymer.monomer")
        repeats = int(values.get("polymer.repeats", 1))
        tacticity = values.get("polymer.tacticity", "isotactic")
        rng = random.Random(0 if seed is None else int(seed))
        structure, m, note, tact, bonds = _periodic_chain(["A"] * repeats, {"A": mono}, tacticity, seed, rng,
                                                          "polymer.repeats", ctx)
        _check_result(structure, bonds, values, tacticity, [mono])
        summary = _summary(structure, f"a = {structure.lattice[0][0]:.3f} Å",
                           [_cell_words(m, repeats), tact, _seed_note(seed), note])
        return Built(structure=structure, summary=summary, info={"cell_monomers": m})


def oligomer(source: Optional[Structure], values: Mapping[str, Any], *, ctx: Any = NOCTX,
             seed: Optional[int] = None) -> Built:
    """``polymer.oligomer``: ``polymer.length`` monomers, the two ends capped with H or CH3, all-trans (0D)."""
    with deps.require("rdkit", _TITLES["oligomer"]):
        mono = _monomer(values["polymer.monomer"], "polymer.monomer")
        n = int(values.get("polymer.length", 10))
        cap = values.get("polymer.cap", "H")
        rng = random.Random(0 if seed is None else int(seed))
        tacticity = values.get("polymer.tacticity", "isotactic")
        structure, note, tact, bonds = _open_chain(["A"] * n, {"A": mono}, tacticity, cap, seed, rng, ctx)
        _check_result(structure, bonds, values, tacticity, [mono])
        summary = _summary(structure, f"{_plural(n, 'monomer')} with {cap} caps", [tact, _seed_note(seed), note])
        return Built(structure=structure, summary=summary)


def copolymer(source: Optional[Structure], values: Mapping[str, Any], *, ctx: Any = NOCTX,
              seed: Optional[int] = None) -> Built:
    """``polymer.copolymer``: two monomers in an alternating, random (seeded) or block sequence of
    ``polymer.length``; capped (0D), or with ``polymer.periodic`` one sequence period per 1D cell."""
    with deps.require("rdkit", _TITLES["copolymer"]):
        monomers = {"A": _monomer(values["polymer.monomer_a"], "polymer.monomer_a"),
                    "B": _monomer(values["polymer.monomer_b"], "polymer.monomer_b")}
        n = int(values.get("polymer.length", 10))
        tacticity = values.get("polymer.tacticity", "isotactic")
        rng = random.Random(0 if seed is None else int(seed))
        names = _sequence(values.get("polymer.sequence", "alternating"), n,
                          float(values.get("polymer.fraction_a", 0.5)), rng)
        info: Dict[str, Any] = {}
        if values.get("polymer.periodic", False):
            structure, m, note, tact, bonds = _periodic_chain(list(names), monomers, tacticity, seed, rng,
                                                              "polymer.periodic", ctx)
            names = names * (m // n)
            what, cell = f"a = {structure.lattice[0][0]:.3f} Å", _cell_words(m, n)
            info["cell_monomers"] = m
        else:
            cap = values.get("polymer.cap", "H")
            structure, note, tact, bonds = _open_chain(list(names), monomers, tacticity, cap, seed, rng, ctx)
            what, cell = f"{_plural(n, 'monomer')} with {cap} caps", ""
        _check_result(structure, bonds, values, tacticity, list(monomers.values()))
        shown = f"sequence {names}" if len(names) <= SEQUENCE_SHOWN else \
            f"a sequence of {names.count('A')} A and {names.count('B')} B"
        info["sequence"] = names
        summary = _summary(structure, what, [cell, shown, tact, _seed_note(seed), note])
        return Built(structure=structure, summary=summary, info=info)
