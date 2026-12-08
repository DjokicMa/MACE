"""The molecule kinds' functions (BUILDER §15.2, PB-S1): SMILES, molfile and SDF in; a seeded RDKit ETKDG
embedding; RDKit's MMFF or UFF, then optionally MACE's Clean; 3D → bond graph → 2D depiction; SMILES and
molfile out.

Everything RDKit runs inside ``deps.require("rdkit", title)`` (BK82), so a broken or missing RDKit refuses
with the reason the manifest shows. Only ``rdkit.Chem`` and its submodules are used (never ``rdkit.Contrib``).

One graph rule (``structure_graph``) serves ``perceive``, ``embed`` and ``depict``: a structure's own
``bonds`` when it has them, else the viewer's bond rule (``mace.preopt.clean.bonded_pairs``); bond orders and
formal charges from ``rdDetermineBonds.DetermineBondOrders`` for the structure's total charge. Group-1 and
group-2 metals are left unbonded before the order assignment, with formal charge +1 or +2 (the ionic reading;
§1.3 of the PB-S1 brief, taken because the contract rule fails on the corpus LiFSI output). Attachment points
(``[*:n]``, Z 0, which a ``Structure`` cannot hold, CORE I4) become H placeholders labeled ``"*n"`` (K1b-C8)
and are written back as ``[*:n]`` dummy atoms in every SMILES and molfile output.

Area module (BK4): numpy-free at module level; ``rdkit``, ``ase`` and ``mace.preopt.clean`` are imported
inside functions.
"""
from __future__ import annotations

import contextlib
import dataclasses
import logging
import re
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

from mace.core.refusal import Refusal, RefusedError
from mace.core.structure import Structure

from . import deps
from .base import GUI_BOX_VACUUM_A, NOCTX, Built

BUILDER_AREA = True

__all__ = ["R_MOL_1", "R_MOL_2", "R_MOL_3", "R_MOL_4", "R_MOL_5", "IONIC_CHARGE", "FLAT_Z", "from_smiles",
           "from_file", "embed", "perceive", "depict", "structure_graph", "placeholders_of"]

log = logging.getLogger(__name__)

# BK104: the refusals of BUILDER.md §15.2 (R-1 once filled)
R_MOL_1 = "RDKit could not read this {syntax}: {message}"
R_MOL_2 = "RDKit could not embed this molecule in 3D (seed {seed}); try another seed"
R_MOL_3 = "MMFF has no parameters for this molecule; choose UFF or none"
R_MOL_4 = "{path} has {n} records; record {k} does not exist"
R_MOL_5 = "No bonds were found between these atoms; check the structure or the bond rule"

#: the ionic reading of group-1 and group-2 metals (hydrogen excluded): atomic number -> formal charge
IONIC_CHARGE: Mapping[int, int] = {3: 1, 11: 1, 19: 1, 37: 1, 55: 1, 87: 1, 4: 2, 12: 2, 20: 2, 38: 2, 56: 2, 88: 2}
#: Å: a molfile whose z coordinates are all within this of 0 is flat (``file.coordinates="auto"`` embeds it)
FLAT_Z = 1e-4

_TITLES = {"from_smiles": "Molecule from SMILES", "from_file": "Molecule from a molfile or SDF",
           "embed": "Re-embed molecule", "perceive": "Perceive bonds", "depict": "2D depiction and SMILES"}
_PLACEHOLDER = re.compile(r"^\*(\d+)$")
_STAMP = re.compile(r"^\[\d{2}:\d{2}:\d{2}\]\s*")
_MARKUP_LIKE = re.compile(r"\[(?=/?[a-z][a-z0-9 _#.-]*\])")      # what R-1's Rich-markup lint would flag
_REASON_MAX = 200                                                  # R-1


def _refuse(text: str, category: str = "input") -> RefusedError:
    return RefusedError([Refusal(text, category=category)])


# --- RDKit messages -----------------------------------------------------------------------------------

@contextlib.contextmanager
def _rdkit_log() -> Iterator[List[str]]:
    """Collect RDKit's log lines instead of printing them (RDKit's Python logger, its own handlers set
    aside for the block); they go to MACE's debug log, and the first one can fill R-mol-1."""
    from rdkit import rdBase
    lines: List[str] = []

    class _Keep(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            lines.append(record.getMessage())

    logger = logging.getLogger("rdkit")
    saved = (list(logger.handlers), logger.propagate)
    rdBase.LogToPythonLogger()
    for h in saved[0]:
        logger.removeHandler(h)
    keep = _Keep()
    logger.addHandler(keep)
    logger.propagate = False
    try:
        yield lines
    finally:
        logger.removeHandler(keep)
        for h in saved[0]:
            logger.addHandler(h)
        logger.propagate = saved[1]
        for line in lines:
            log.debug("rdkit: %s", line)


def _first_line(lines: Sequence[str], exc: Optional[BaseException] = None) -> str:
    for raw in list(lines) + ([str(exc)] if exc is not None else []):
        for line in str(raw).splitlines():
            line = _STAMP.sub("", line).strip()
            if line:
                return line
    return "no message"


def _unreadable(syntax: str, lines: Sequence[str], exc: Optional[BaseException] = None) -> RefusedError:
    """R-mol-1 with RDKit's first message line, made one sentence and cut to R-1's length."""
    msg = re.sub(r"[.!?] (?=[A-Z])", "; ", _first_line(lines, exc))
    msg = _MARKUP_LIKE.sub("[ ", msg).rstrip(" .:;")
    room = _REASON_MAX - len(R_MOL_1.format(syntax=syntax, message=""))
    if len(msg) > room:
        msg = msg[:room - 1].rstrip(" .:;") + "…"
    return _refuse(R_MOL_1.format(syntax=syntax, message=msg or "no message"))


# --- attachment points ----------------------------------------------------------------------------------

def placeholders_of(structure: Structure) -> Dict[int, int]:
    """Site index -> n for each H placeholder labeled ``"*n"`` (K1b-C8)."""
    out: Dict[int, int] = {}
    for i, label in enumerate(structure.labels):
        m = _PLACEHOLDER.match(label)
        if m and structure.numbers[i] == 1:
            out[i] = int(m.group(1))
    return out


def _dummies_to_placeholders(mol: Any) -> Dict[int, int]:
    """Turn every Z 0 atom into an H placeholder; returns index -> n (its map number, else the next free n
    in atom order)."""
    from rdkit import Chem
    dummies = [a for a in mol.GetAtoms() if a.GetAtomicNum() == 0]
    if not dummies:
        return {}
    taken = {a.GetAtomMapNum() for a in dummies if a.GetAtomMapNum() > 0}
    out: Dict[int, int] = {}
    nxt = 1
    for a in dummies:
        n = a.GetAtomMapNum()
        if n <= 0:
            while nxt in taken:
                nxt += 1
            n = nxt
            taken.add(n)
        out[a.GetIdx()] = n
        a.SetAtomicNum(1)
        a.SetAtomMapNum(0)
        a.SetIsotope(0)
        a.SetFormalCharge(0)
        a.SetNumExplicitHs(0)
        a.SetNoImplicit(True)
        a.SetIsAromatic(False)
        for key in ("_MolFileRLabel", "dummyLabel"):
            if a.HasProp(key):
                a.ClearProp(key)
    Chem.SanitizeMol(mol)
    return out


def _placeholders_read(mol: Any, syntax: str, lines: List[str]) -> Dict[int, int]:
    try:
        return _dummies_to_placeholders(mol)
    except (ValueError, RuntimeError) as exc:      # an attachment point that is not a single bond
        raise _unreadable(syntax, lines, exc) from None


def _placeholders_to_dummies(mol: Any, places: Mapping[int, int]) -> None:
    for i, n in places.items():
        a = mol.GetAtomWithIdx(i)
        a.SetAtomicNum(0)
        a.SetAtomMapNum(n)
        a.SetNoImplicit(True)


def _placeholder_note(places: Mapping[int, int]) -> str:
    if not places:
        return ""
    names = ", ".join("*%d" % n for n in sorted(places.values()))
    k = len(places)
    return f"{k} attachment point{'s' if k != 1 else ''} kept as H placeholder{'s' if k != 1 else ''} {names}"


# --- the graph of a structure -----------------------------------------------------------------------------

def _pairs(structure: Structure) -> List[Tuple[int, int]]:
    if structure.bonds:
        return sorted({(i, j) for i, j, _ in structure.bonds})
    from mace.preopt.clean import bonded_pairs
    return sorted({(min(i, j), max(i, j)) for i, j, _ in bonded_pairs(structure.to_ase(vacuum=GUI_BOX_VACUUM_A))
                   if i != j})


def _skeleton(numbers: Sequence[int], positions: Sequence[Sequence[float]], pairs: Sequence[Tuple[int, int]]):
    from rdkit import Chem
    mol = Chem.RWMol()
    for z in numbers:
        mol.AddAtom(Chem.Atom(int(z)))
    for i, j in pairs:
        mol.AddBond(int(i), int(j), Chem.BondType.SINGLE)
    conf = Chem.Conformer(len(numbers))
    for k, p in enumerate(positions):
        conf.SetAtomPosition(k, [float(x) for x in p])
    conf.Set3D(True)
    mol.AddConformer(conf, assignId=True)
    return mol


def _drop_resonance_stereo(mol: Any) -> None:
    """Clear the 3D chiral tags that only the kept resonance form makes: an atom with two neighbors of equal
    rank in the form-independent graph (single bonds, no charges) is no stereocenter (FSI-'s N=S(=O)[O-]
    sulfur). FEC's ring carbon and a sulfoxide's sulfur keep their labels."""
    from rdkit import Chem
    skel = Chem.RWMol(mol)
    for b in skel.GetBonds():
        b.SetBondType(Chem.BondType.SINGLE)
        b.SetIsAromatic(False)
    for a in skel.GetAtoms():
        a.SetIsAromatic(False)
        a.SetFormalCharge(0)
        a.SetNumRadicalElectrons(0)
    skel.UpdatePropertyCache(strict=False)
    rank = list(Chem.CanonicalRankAtoms(skel, breakTies=False, includeChirality=False))
    cleared = False
    for a in mol.GetAtoms():
        if a.GetChiralTag() in (Chem.ChiralType.CHI_TETRAHEDRAL_CW, Chem.ChiralType.CHI_TETRAHEDRAL_CCW):
            seen = [rank[n.GetIdx()] for n in a.GetNeighbors()]
            if len(set(seen)) < len(seen):
                a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
                cleared = True
    if cleared:
        Chem.AssignStereochemistry(mol, cleanIt=True, force=True)


def structure_graph(structure: Structure, *, orders: bool = True, charge: Optional[int] = None):
    """The RDKit graph of a 0D structure on its own atoms and coordinates: ``(mol, placeholders, notes)``.

    Connectivity: ``structure.bonds`` when present, else ``bonded_pairs`` (the viewer's rule). With
    ``orders`` the bond orders, formal charges and 3D stereo come from ``DetermineBondOrders`` for
    ``charge`` (default: ``structure.charge``), after the ionic rule; without, every bond is single and the
    mol is not sanitized. Raises R-mol-5 for two or more atoms with no bond, R-mol-1 when RDKit finds no
    valid bond orders."""
    from rdkit import Chem
    from rdkit.Chem import rdDetermineBonds
    total = structure.charge if charge is None else int(charge)
    pairs = _pairs(structure)
    if structure.n_sites >= 2 and not pairs:
        raise _refuse(R_MOL_5, "structure")
    places = placeholders_of(structure)
    notes: List[str] = []
    if not orders:
        mol = _skeleton(structure.numbers, structure.positions, pairs)
        for a in mol.GetAtoms():
            a.SetNoImplicit(True)
        mol.UpdatePropertyCache(strict=False)
        return mol, places, notes
    ions = {i: IONIC_CHARGE[z] for i, z in enumerate(structure.numbers) if z in IONIC_CHARGE}
    if len(ions) == structure.n_sites:
        ions = {}
    rest = [i for i in range(structure.n_sites) if i not in ions]
    index = {old: new for new, old in enumerate(rest)}
    sub = _skeleton([structure.numbers[i] for i in rest], [structure.positions[i] for i in rest],
                    [(index[i], index[j]) for i, j in pairs if i in index and j in index])
    if ions:
        cut = sorted({i for p in pairs for i in p if i in ions})
        symbols = sorted({Chem.Atom(int(structure.numbers[i])).GetSymbol() for i in ions})
        notes.append(f"ionic contacts: {', '.join(symbols)} left unbonded as ions before the bond orders"
                     + (f" ({len(cut)} {'atom' if len(cut) == 1 else 'atoms'} had contacts)" if cut else ""))
    with _rdkit_log() as lines:
        try:
            if sub.GetNumAtoms():
                rdDetermineBonds.DetermineBondOrders(sub, charge=total - sum(ions.values()))
        except (ValueError, RuntimeError) as exc:
            raise _unreadable("3D structure", lines, exc) from None
    mol = _skeleton(structure.numbers, structure.positions, [])
    for old, new in index.items():
        src, dst = sub.GetAtomWithIdx(new), mol.GetAtomWithIdx(old)
        dst.SetFormalCharge(src.GetFormalCharge())
        dst.SetNumRadicalElectrons(src.GetNumRadicalElectrons())
        dst.SetNumExplicitHs(src.GetNumExplicitHs())
        dst.SetNoImplicit(True)
    for i, q in ions.items():
        a = mol.GetAtomWithIdx(i)
        a.SetFormalCharge(q)
        a.SetNoImplicit(True)
    for b in sub.GetBonds():
        mol.AddBond(rest[b.GetBeginAtomIdx()], rest[b.GetEndAtomIdx()], b.GetBondType())
    with _rdkit_log() as lines:
        try:
            Chem.SanitizeMol(mol)
        except (ValueError, RuntimeError) as exc:
            raise _unreadable("3D structure", lines, exc) from None
    Chem.AssignStereochemistryFrom3D(mol)
    _drop_resonance_stereo(mol)
    return mol, places, notes


# --- building ------------------------------------------------------------------------------------------------

def _formula(mol: Any) -> str:
    from rdkit.Chem import rdMolDescriptors
    return rdMolDescriptors.CalcMolFormula(mol)


def _embed_mol(mol: Any, seed: Optional[int]) -> None:
    from rdkit.Chem import rdDistGeom
    seed = 0 if seed is None else int(seed)
    params = rdDistGeom.ETKDGv3()
    params.randomSeed = seed
    params.numThreads = 1
    params.useRandomCoords = False
    with _rdkit_log():
        cid = rdDistGeom.EmbedMolecule(mol, params)
    if cid < 0:
        raise _refuse(R_MOL_2.format(seed=seed), "build")


def _force_field(mol: Any, choice: str) -> str:
    from rdkit.Chem import rdForceFieldHelpers
    if choice == "none":
        return "no force field"
    with _rdkit_log():
        if choice == "mmff":
            if not rdForceFieldHelpers.MMFFHasAllMoleculeParams(mol):
                raise _refuse(R_MOL_3)
            rc = rdForceFieldHelpers.MMFFOptimizeMolecule(mol)
            if rc < 0:
                raise _refuse(R_MOL_3)
            return "MMFF94" + (" (not converged in RDKit's default iterations)" if rc == 1 else "")
        if not rdForceFieldHelpers.UFFHasAllMoleculeParams(mol):
            return "UFF skipped: UFF has no parameters for some atoms"
        rc = rdForceFieldHelpers.UFFOptimizeMolecule(mol)
        return "UFF" + (" (not converged in RDKit's default iterations)" if rc == 1 else
                        " failed to set up" if rc < 0 else "")


def _clean(structure: Structure) -> Tuple[Structure, str]:
    """MACE's Clean (``mace.preopt.clean.clean`` with its defaults) on a boxed copy, positions mapped back."""
    from mace.preopt import clean as clean_mod
    atoms = structure.to_ase(vacuum=GUI_BOX_VACUUM_A)
    shift = [float(atoms.positions[0][k]) - structure.positions[0][k] for k in range(3)]
    try:
        res = clean_mod.clean(atoms)
    except clean_mod.NothingToClean:
        return structure, "MACE Clean: nothing to clean"
    pos = tuple(tuple(float(p[k]) - shift[k] for k in range(3)) for p in res["atoms"].positions)
    return dataclasses.replace(structure, positions=pos), "MACE Clean" + ("" if res.get("converged") else
                                                                        " (stopped before converging)")


def _labels(n: int, symbols: Sequence[str], places: Mapping[int, int], base: Sequence[str] = ()) -> Tuple[str, ...]:
    if not places and not base:
        return ()
    out = [base[i] if i < len(base) else symbols[i] for i in range(n)]
    for i, k in places.items():
        out[i] = "*%d" % k
    return tuple(out)


def _structure_of(mol: Any, places: Mapping[int, int], base_labels: Sequence[str] = ()) -> Structure:
    from rdkit import Chem
    atoms = list(mol.GetAtoms())
    pos = mol.GetConformer().GetPositions().tolist()
    bonds = sorted((min(b.GetBeginAtomIdx(), b.GetEndAtomIdx()), max(b.GetBeginAtomIdx(), b.GetEndAtomIdx()),
                    float(b.GetBondTypeAsDouble())) for b in mol.GetBonds())
    return Structure.from_cell([a.GetAtomicNum() for a in atoms], pos, None, pbc=(False, False, False),
                               labels=_labels(len(atoms), [a.GetSymbol() for a in atoms], places, base_labels),
                               charge=Chem.GetFormalCharge(mol),
                               n_unpaired=sum(a.GetNumRadicalElectrons() for a in atoms), bonds=bonds)


def _finish(mol: Any, places: Mapping[int, int], values: Mapping[str, Any], prefix: str, *, seed: Optional[int],
            embed_new: bool, ctx: Any, notes: Sequence[str] = (), base_labels: Sequence[str] = ()) -> Built:
    """Hydrogens, embedding, force field, then MACE Clean; the result and its one-line summary."""
    from rdkit import Chem
    parts: List[str] = list(notes)
    if values.get(prefix + ".hydrogens", True):
        mol = Chem.AddHs(mol, addCoords=not embed_new and mol.GetNumConformers() > 0)
    ctx.check()
    if embed_new:
        _embed_mol(mol, seed)
        parts.append(f"ETKDG v3 seed {0 if seed is None else int(seed)}")
    else:
        parts.append("coordinates kept")
    ctx.progress(0.5, "force field")
    parts.append(_force_field(mol, values.get(prefix + ".forcefield", "mmff")))
    ctx.check()
    structure = _structure_of(mol, places, base_labels)
    if values.get(prefix + ".clean", False):
        structure, note = _clean(structure)
        parts.append(note)
    note = _placeholder_note(places)
    if note:
        parts.append(note)
    summary = f"{_formula(mol)}, {structure.n_sites} atoms; " + "; ".join(p for p in parts if p)
    return Built(structure=structure, summary=summary)


def _sanitized(mol: Any, syntax: str, lines: List[str]) -> Any:
    from rdkit import Chem
    if mol is None:
        raise _unreadable(syntax, lines)
    try:
        Chem.SanitizeMol(mol)
    except (ValueError, RuntimeError) as exc:
        raise _unreadable(syntax, lines, exc) from None
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    return mol


def from_smiles(source: Optional[Structure], values: Mapping[str, Any], *, ctx: Any = NOCTX,
                seed: Optional[int] = None) -> Built:
    """``molecule.from_smiles``: parse and sanitize (R-mol-1), H placeholders for ``[*:n]``, hydrogens, ETKDG,
    the force field, then MACE Clean."""
    with deps.require("rdkit", _TITLES["from_smiles"]):
        from rdkit import Chem
        params = Chem.SmilesParserParams()
        params.removeHs = False
        params.sanitize = False
        with _rdkit_log() as lines:
            mol = Chem.MolFromSmiles(str(values["smiles.text"]), params)
            mol = Chem.RWMol(_sanitized(mol, "SMILES", lines))
            places = _placeholders_read(mol, "SMILES", lines)
        return _finish(mol.GetMol(), places, values, "smiles", seed=seed, embed_new=True, ctx=ctx)


def _read_file(path: Path, record: int):
    from rdkit import Chem
    if path.suffix.lower() == ".sdf":
        syntax = "SDF record"
        with _rdkit_log() as lines:
            supplier = Chem.SDMolSupplier(str(path), sanitize=False, removeHs=False)
            n = len(supplier)
            if record > n:
                raise _refuse(R_MOL_4.format(path=path.name, n=n, k=record))
            return _sanitized(supplier[record - 1], syntax, lines)
    if record > 1:
        raise _refuse(R_MOL_4.format(path=path.name, n=1, k=record))
    with _rdkit_log() as lines:
        try:
            mol = Chem.MolFromMolFile(str(path), sanitize=False, removeHs=False)
        except OSError as exc:
            raise _unreadable("molfile", lines, exc) from None
        return _sanitized(mol, "molfile", lines)


def from_file(source: Optional[Structure], values: Mapping[str, Any], *, ctx: Any = NOCTX,
              seed: Optional[int] = None) -> Built:
    """``molecule.from_file``: one molfile or one SDF record (R-mol-4), the file's own bonds; coordinates kept
    or embedded by ``file.coordinates`` (``auto``: a flat file is embedded)."""
    with deps.require("rdkit", _TITLES["from_file"]):
        from rdkit import Chem
        entry = values["file.input"]
        path = Path(entry["path"] if isinstance(entry, Mapping) else entry)
        mol = Chem.RWMol(_read_file(path, int(values.get("file.record", 1))))
        with _rdkit_log() as lines:
            places = _placeholders_read(mol, "SDF record" if path.suffix.lower() == ".sdf" else "molfile", lines)
        mode = values.get("file.coordinates", "auto")
        flat = mol.GetNumConformers() == 0 or all(
            abs(p[2]) <= FLAT_Z for p in mol.GetConformer().GetPositions().tolist())
        embed_new = mode == "embed" or (mode == "auto" and flat) or mol.GetNumConformers() == 0
        notes = ["flat file embedded"] if mode == "auto" and flat else []
        return _finish(mol.GetMol(), places, values, "file", seed=seed, embed_new=embed_new, ctx=ctx, notes=notes)


def embed(source: Structure, values: Mapping[str, Any], *, ctx: Any = NOCTX, seed: Optional[int] = None) -> Built:
    """``molecule.embed``: the source's graph (``structure_graph``), its 3D stereo kept by
    ``embed.keep_stereo``, a new ETKDG embedding, the force field, then MACE Clean."""
    with deps.require("rdkit", _TITLES["embed"]):
        from rdkit import Chem
        mol, places, notes = structure_graph(source)
        if not values.get("embed.keep_stereo", True):
            Chem.RemoveStereochemistry(mol)
        return _finish(mol.GetMol(), places, values, "embed", seed=seed, embed_new=True, ctx=ctx, notes=notes,
                       base_labels=source.labels)


def perceive(source: Structure, values: Mapping[str, Any], *, ctx: Any = NOCTX, seed: Optional[int] = None) -> Built:
    """``molecule.perceive``: the source with the bonds (and orders) of ``structure_graph``; no atom moves."""
    with deps.require("rdkit", _TITLES["perceive"]):
        from rdkit import Chem
        charge = values.get("perceive.charge")
        charge = source.charge if charge is None else int(charge)
        orders = bool(values.get("perceive.orders", True))
        mol, _, notes = structure_graph(source, orders=orders, charge=charge)
        bonds = tuple(sorted((min(b.GetBeginAtomIdx(), b.GetEndAtomIdx()), max(b.GetBeginAtomIdx(),
                              b.GetEndAtomIdx()), float(b.GetBondTypeAsDouble()) if orders else 1.0)
                             for b in mol.GetBonds()))
        fields: Dict[str, Any] = {"bonds": bonds, "charge": charge, "origin": None}
        if orders:
            fields["n_unpaired"] = sum(a.GetNumRadicalElectrons() for a in mol.GetAtoms())
        structure = dataclasses.replace(source, **fields)
        k = len(bonds)
        what = "bonds and bond orders" if orders else "bonds (single)"
        summary = "; ".join([f"{k} {what}, total charge {charge:+d}" if charge else f"{k} {what}"] + notes)
        if orders:
            summary = f"{_formula(mol)}: " + summary
        return Built(structure=structure, summary=summary, resolved={"perceive.charge": charge})


def depict(source: Structure, values: Mapping[str, Any], *, ctx: Any = NOCTX, seed: Optional[int] = None) -> Built:
    """``molecule.depict``: the graph without explicit hydrogens (those stereo needs are kept), 2D coordinates,
    then an SVG drawing, canonical SMILES or a 2D molfile; attachment points written back as ``[*:n]``."""
    with deps.require("rdkit", _TITLES["depict"]):
        from rdkit import Chem
        from rdkit.Chem import rdDepictor
        from rdkit.Chem.Draw import rdMolDraw2D
        mol, places, notes = structure_graph(source)
        formula = _formula(mol)
        _placeholders_to_dummies(mol, places)
        with _rdkit_log():
            mol = Chem.RemoveHs(mol.GetMol())
            fmt = values.get("depict.format", "svg")
            if fmt == "smiles":
                text = Chem.MolToSmiles(mol)
            else:
                rdDepictor.Compute2DCoords(mol)
                if fmt == "molfile":
                    text = Chem.MolToMolBlock(mol)
                else:
                    size = int(values.get("depict.size", 300))
                    drawer = rdMolDraw2D.MolDraw2DSVG(size, size)
                    rdMolDraw2D.PrepareAndDrawMolecule(drawer, mol)
                    drawer.FinishDrawing()
                    text = drawer.GetDrawingText()
        name = {"svg": "2D drawing", "smiles": "SMILES", "molfile": "2D molfile"}[fmt]
        summary = "; ".join([f"{name} of {formula}"] + notes + ([_placeholder_note(places)] if places else []))
        return Built(structure=None, summary=summary, report={"format": fmt, "text": text})
