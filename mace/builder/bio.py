"""Biomolecules (BUILDER §15.9, BK110): the residue reader of PDB and mmCIF files, and the kinds ``bio.repair``
(PDBFixer), ``bio.protonate`` (PDB2PQR with PROPKA) and ``bio.trim`` (a cluster model around a residue or atoms).

Residue identity rides on the structure itself (BK110): ``labels`` are the PDB atom names and ``groups``
``"<chain>:<resName>:<resSeq><iCode>"`` (``"A:LEU:8"``), the form ``fetch.read_atom_site`` writes. ``read_residues``
reads a PDB file by its fixed columns (PDB format version 3.3: name 13-16, altLoc 17, resName 18-20, chain 22,
resSeq 23-26, iCode 27, x/y/z 31-54, element 77-78) and an mmCIF file through ``fetch.read_atom_site``, with the same
rules: one model, the first alternate location of each atom, no waters unless asked, and always 0D (a ``CRYST1``
record or ``_cell`` is the crystal's, not the molecule's). ``source_for`` makes it the source of every bio kind on the
three surfaces (the GUI's open document read from such a file, ``mace build run --input``, MCP ``path``).

PDBFixer and PDB2PQR run where the kind runs: a pool worker in the GUI (BK14), the ``mace build`` process on the
command line. Their imports go through ``deps.require`` (BK82); every failure of theirs is a refusal with the tool's
first output line (R-bio-2, R-bio-3). PDB2PQR runs through its ``run_pdb2pqr`` API on a PDB file in a temporary
folder (the packing kinds' rule: ``ctx.work_dir`` when the caller gives one, else the system's temporary folder).
Area module (BK4): standard library, numpy and guarded ``mace.builder`` modules at module level; ASE, PDBFixer,
OpenMM, PDB2PQR and PROPKA are imported inside the functions that need them.
"""
from __future__ import annotations

import dataclasses
import io
import logging
import random
import re
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from mace.core.refusal import Choice, Refusal, RefusedError
from mace.core.structure import Structure

from . import deps
from .base import GUI_BOX_VACUUM_A, NOCTX, Built, Estimate
from .naming import ELEMENTS

BUILDER_AREA = True

__all__ = ["SUFFIXES", "WATERS", "R_BIO_1", "R_BIO_2", "R_BIO_3", "R_BIO_4", "CAP_LABEL", "TOOL_SEED", "TOOL_PLATFORM",
           "KEPT_A", "read_residues", "source_for", "repair", "protonate", "trim", "trim_estimate", "residue_choices",
           "check_repair", "check_protonate", "check_trim", "split_group", "cap_positions"]

log = logging.getLogger(__name__)

#: the file suffixes ``read_residues`` reads (PDB and mmCIF)
SUFFIXES = (".pdb", ".ent", ".cif", ".mmcif")
#: the residue name of water (``fetch.read_atom_site``'s rule)
WATERS = ("HOH",)
#: the label of a hydrogen cap ``bio.trim`` puts on a cut bond
CAP_LABEL = "HCAP"
#: OpenMM's Modeller puts each new hydrogen at a random point near its atom (Python's ``random``) before it minimizes,
#: and PDBFixer's addMissingAtoms seeds its integrator: both seeded with this, and the minimizations run on OpenMM's
#: single-threaded Reference platform (the multithreaded CPU platform's sums vary from run to run), so a rebuild
#: repeats the placement
TOOL_SEED = 0
TOOL_PLATFORM = "Reference"

#: R-bio-1 to R-bio-4 (contracts/BUILDER.md §15.9); ``{first line}`` is the tool's first output line
R_BIO_1 = ("{kind} needs residue and atom names; fetch the structure from the PDB or AlphaFold DB, or give a "
           "PDB/mmCIF file as the input")
R_BIO_2 = "PDBFixer stopped: {first line}"
R_BIO_3 = "PDB2PQR could not assign residue {group}: {first line}"
R_BIO_4 = "Residue {group} is not in this structure"

_TITLES = {"repair": "Repair protein (PDBFixer)", "protonate": "Protonate (PDB2PQR and PROPKA)",
           "trim": "Trim to a cluster model"}
_Z = {s.upper(): i + 1 for i, s in enumerate(ELEMENTS)}
#: a heavy atom within this of its source position (each coordinate) was not moved by the tool: the PDB format's
#: 0.001 Å columns round by at most half of it
KEPT_A = 0.001
#: the residues written as ATOM records for the tools (the standard amino acids and nucleotides); the rest HETATM
_STD = frozenset(("ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU", "LYS", "MET", "PHE",
                  "PRO", "SER", "THR", "TRP", "TYR", "VAL", "DA", "DC", "DG", "DT", "A", "C", "G", "U"))
_SEQ = re.compile(r"^(-?\d+)(.*)$")


# --- reading ----------------------------------------------------------------------------------------------

def _element(symbol: str, name: str) -> int:
    s = symbol.strip().upper()
    if not s:
        # no element columns (an old file): the name's first letters, a four-character H name is hydrogen
        s = "H" if len(name) == 4 and name[0] == "H" else re.sub(r"[^A-Z]", "", name[:2].upper())[:1]
    if s in ("D", "T"):
        return 1
    if s not in _Z:
        raise ValueError(f"unknown element symbol {symbol or name!r}")
    return _Z[s]


def _read_pdb(text: str, model: int, waters: bool, b: Optional[List[Optional[float]]] = None) -> Structure:
    numbers: List[int] = []
    positions: List[Tuple[float, float, float]] = []
    labels: List[str] = []
    groups: List[str] = []
    seen = set()
    current, models = 1, False
    for raw in text.splitlines():
        rec = raw[:6]
        if rec.startswith("MODEL"):
            models = True
            current = int(raw[10:14] if raw[10:14].strip() else raw.split()[1])
            continue
        if rec not in ("ATOM  ", "HETATM") or (models and current != int(model)) or (not models and int(model) != 1):
            continue
        line = raw.ljust(80)
        name, alt, res = line[12:16].strip(), line[16].strip(), line[17:20].strip()
        if res in WATERS and not waters:
            continue
        group = f"{line[21].strip()}:{res}:{line[22:26].strip()}{line[26].strip()}"
        key = (group, name)
        if alt and key in seen:                    # a later alternate location of a kept atom
            continue
        seen.add(key)
        numbers.append(_element(line[76:78], line[12:16]))
        positions.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
        labels.append(name)
        groups.append(group)
        if b is not None:                          # tempFactor, columns 61-66
            try:
                b.append(float(line[60:66]))
            except ValueError:
                b.append(None)
    if not numbers:
        raise LookupError(f"model {model}")
    return Structure.from_cell(numbers, positions, None, pbc=(False, False, False), labels=tuple(labels),
                               groups=tuple(groups))


def read_residues(path: Any, *, model: int = 1, waters: bool = False, b: Optional[list] = None) -> Structure:
    """The 0D structure of a PDB or mmCIF file with ``labels`` (atom names) and ``groups`` (``"A:LEU:8"``),
    BK110: model ``model``, the first alternate location of each atom, waters only with ``waters``. Raises
    ``ValueError`` for a file it cannot read and ``LookupError`` when the model has no atoms. A list given as ``b``
    receives each atom's B-factor (PDB tempFactor, mmCIF ``B_iso_or_equiv``; None where the file has none)."""
    from . import fetch
    path = Path(path)
    text = path.read_text(encoding="utf-8", errors="replace")
    if path.suffix.lower() in (".cif", ".mmcif"):
        return fetch.read_atom_site(text, model=model, waters=waters, b=b)
    return _read_pdb(text, model, waters, b)


#: the suffixes of the extended XYZ files ``read_named`` reads (``store._structure_bytes`` writes ``.extxyz``)
NAMED_SUFFIXES = (".extxyz", ".xyz")
#: an empty atom name or group on disk: ASE writes an empty string as nothing, and the file cannot be read back
NO_NAME = "."
_NAMES = ("labels", "groups")


def _packed(value: Any) -> str:
    # extended XYZ splits a row at whitespace: a run of it inside a name is one "_" (PDB and mmCIF names hold none)
    text = "_".join(str(value).split())
    return text or NO_NAME


def pack_names(atoms: Any) -> Any:
    """``atoms``' ``labels`` and ``groups`` arrays in their on-disk form, in place: an empty name is ``NO_NAME``
    (``"."``). Every writer of a file with names calls it; ``unpack_names`` undoes it on reading."""
    for key in _NAMES:
        if atoms.has(key):
            atoms.set_array(key, np.array([_packed(v) for v in atoms.arrays[key]], dtype=object), dtype=object)
    return atoms


def unpack_names(atoms: Any) -> Any:
    """``atoms``' ``labels`` and ``groups`` arrays as read from a file, in memory form, in place: ``NO_NAME`` is
    ``""`` again (an atom added without a name: a fragment kind's, an editor's)."""
    for key in _NAMES:
        if atoms.has(key):
            atoms.set_array(key, np.array(["" if str(v) == NO_NAME else str(v) for v in atoms.arrays[key]],
                                          dtype=object), dtype=object)
    return atoms


def read_named(path: Any, frame: Optional[int] = None) -> Optional[Structure]:
    """The structure of an extended XYZ file that carries both ``labels`` and ``groups`` (the file
    ``store._structure_bytes`` writes for a structure with names), its names unpacked; periodic as the file's
    ``pbc`` says (0D unless the file is periodic). Frame ``frame`` from 0, the last one when None. None for a file
    of another suffix or without both arrays; ``OSError``/``ValueError``/``LookupError`` for one ASE cannot read."""
    if Path(str(path)).suffix.lower() not in NAMED_SUFFIXES:
        return None
    import ase.io
    atoms = ase.io.read(str(path), index=-1 if frame is None or int(frame) < 0 else int(frame), format="extxyz")
    if not all(atoms.has(key) for key in _NAMES):
        return None
    unpack_names(atoms)
    pbc = tuple(bool(x) for x in atoms.pbc)
    cell = [[float(x) for x in row] if f else None for row, f in zip(atoms.cell[:], pbc)]
    return Structure.from_cell([int(z) for z in atoms.numbers], [[float(x) for x in p] for p in atoms.positions],
                               cell, pbc=pbc, labels=tuple(str(x) for x in atoms.arrays["labels"]),
                               groups=tuple(str(x) for x in atoms.arrays["groups"]))


def input_problem(kind: Any, structure: Any) -> Optional[Refusal]:
    """The refusal a bio kind gives its source before any setting is checked (WRONG_INPUT for a periodic one,
    R-bio-1 for one without names), so a surface can show that cause alone; None for any other kind."""
    if getattr(kind, "group", None) != "bio" or not getattr(kind, "accepts", ()):
        return None
    return _input_problem(structure, kind.title)


def source_for(kind: Any, path: Any, frame: Optional[int] = None) -> Optional[Structure]:
    """The source of a bio kind (``group == "bio"``) given as a PDB or mmCIF file: ``read_residues`` of model 1
    (frame ``n`` from 0: model ``n + 1``); given as an extended XYZ file with names (``read_named``): its molecule,
    0D even when the file is periodic (a saved protein crystal, as a ``CRYST1`` record is read). None for any other
    kind or file, or a file it cannot read, which the surface then reads as it reads every file (the kind refuses a
    structure without names, R-bio-1)."""
    suffix = Path(str(path)).suffix.lower()
    if getattr(kind, "group", None) != "bio" or suffix not in SUFFIXES + NAMED_SUFFIXES:
        return None
    if suffix in NAMED_SUFFIXES:
        try:
            s = read_named(path, frame)
        except (OSError, ValueError, LookupError, KeyError):
            return None
        if s is None or s.periodicity == 0:
            return s
        return Structure.from_cell(list(s.numbers), list(s.positions), None, pbc=(False, False, False),
                                   labels=s.labels, groups=s.groups)
    model = 1 if frame is None or int(frame) < 0 else int(frame) + 1
    try:
        return read_residues(path, model=model)
    except (OSError, ValueError, LookupError, KeyError):
        return None


def split_group(group: str) -> Tuple[str, str, str, str]:
    """``"A:LEU:8B"`` -> ``("A", "LEU", "8", "B")`` (chain, residue name, number, insertion code)."""
    chain, res, seq = (group.split(":", 2) + ["", ""])[:3]
    m = _SEQ.match(seq)
    return (chain, res, m.group(1), m.group(2)) if m else (chain, res, seq, "")


# --- checks (BK104: every surface shows them before a pool task starts) -------------------------------------

def _refused(text: str, axis: str = "", value: Any = None, category: str = "input") -> RefusedError:
    return RefusedError([Refusal(text, axis=axis, value=value, category=category)])


def _input_problem(structure: Any, title: str) -> Optional[Refusal]:
    """WRONG_INPUT for a periodic structure (the kinds take a molecule; a PDB/mmCIF file is read as one), R-bio-1
    for one without residue and atom names."""
    if not isinstance(structure, Structure):
        return None
    if structure.periodicity != 0:
        return Refusal(deps.WRONG_INPUT.format(kind=title, accepted="0D",
                                               actual=deps.period_label(structure.periodicity)),
                       axis="source", value=structure.periodicity, category="structure")
    if not structure.labels or not structure.groups:
        return Refusal(R_BIO_1.format(kind=title), axis="source", category="structure")
    return None


def _check(structure: Any, title: str) -> None:
    problem = _input_problem(structure, title)
    if problem is not None:
        raise RefusedError([problem])


def check_repair(values: Mapping[str, Any], structure: Any, ctx: Any) -> List[Refusal]:
    p = _input_problem(structure, _TITLES["repair"])
    return [p] if p else []


def check_protonate(values: Mapping[str, Any], structure: Any, ctx: Any) -> List[Refusal]:
    p = _input_problem(structure, _TITLES["protonate"])
    return [p] if p else []


def check_trim(values: Mapping[str, Any], structure: Any, ctx: Any) -> List[Refusal]:
    p = _input_problem(structure, _TITLES["trim"])
    return [p] if p else []


def _is_ion(n_atoms: int, res: str) -> bool:
    return n_atoms == 1 and res not in WATERS


def residue_choices(values: Mapping[str, Any], ctx: Any) -> List[Choice]:
    """``trim.residue``'s choices: the source's ``groups`` in file order, waters and single-atom ions last; a value
    that is not one of them is refused by the schema's list check in R-bio-4's words (``unknown``, F456-131 (4))."""
    source = getattr(ctx, "structure", None)
    groups = tuple(getattr(source, "groups", ()) or ())
    count: Dict[str, int] = {}
    for g in groups:
        count[g] = count.get(g, 0) + 1
    order = sorted(count, key=lambda g: (split_group(g)[1] in WATERS, _is_ion(count[g], split_group(g)[1])))
    return [Choice(g, g, True) for g in order]


#: the schema's list check names a value this list never offers in the kind's own words (R-bio-4)
residue_choices.unknown = R_BIO_4.replace("{group}", "{value}")


# --- PDB text for the tools ----------------------------------------------------------------------------------

def _pdb_name(label: str, element: str) -> str:
    return f" {label:<3}" if len(label) < 4 and len(element) == 1 else f"{label:<4}"[:4]


def _pdb_text(structure: Structure, std: Sequence[str] = _STD) -> str:
    """The structure as PDB ATOM/HETATM records (chain, residue and atom names from ``groups``/``labels``), the
    form PDBFixer and PDB2PQR read; ``std`` names the residues written as ATOM."""
    lines = []
    for i, (z, xyz, label, group) in enumerate(zip(structure.numbers, structure.positions, structure.labels,
                                                   structure.groups)):
        chain, res, seq, ins = split_group(group)
        el = ELEMENTS[z - 1]
        rec = "ATOM" if res in std else "HETATM"
        lines.append("%-6s%5d %4s %3s %1s%4s%1s   %8.3f%8.3f%8.3f%6.2f%6.2f          %2s" % (
            rec, (i + 1) % 100000, _pdb_name(label, el), res[:3], chain[:1], seq[-4:], ins[:1], xyz[0], xyz[1],
            xyz[2], 1.0, 0.0, el.upper()))
    return "\n".join(lines + ["END"]) + "\n"


def _first_line(exc: BaseException) -> str:
    text = str(exc).strip() or type(exc).__name__
    return text.splitlines()[0]


def _restore(structure: Structure, source: Structure) -> Structure:
    """``structure`` with the coordinates of every heavy atom the tool left where it was (same group and label, within
    ``KEPT_A`` of the source's) set back to the source's: the tools read them through the PDB format's 0.001 Å
    columns. An atom a tool moved (PDB2PQR flips Asn, Gln and His side chains) keeps the tool's position."""
    where = {(g, l): p for g, l, p, z in zip(source.groups, source.labels, source.positions, source.numbers)
             if z != 1}
    pos = []
    for g, l, p, z in zip(structure.groups, structure.labels, structure.positions, structure.numbers):
        q = where.get((g, l)) if z != 1 else None
        pos.append(q if q is not None and max(abs(a - b) for a, b in zip(p, q)) <= KEPT_A else p)
    return Structure.from_cell(list(structure.numbers), pos, None, pbc=(False, False, False),
                               labels=structure.labels, groups=structure.groups, charge=structure.charge)


def _source_groups(groups: Sequence[str], source: Structure, keep_name: bool) -> Tuple[str, ...]:
    """The tool's groups with the source's chain, number and insertion code (the PDB format holds one character of
    chain, four of number and one of insertion code); with ``keep_name`` the source's residue name too, else the
    tool's (PDBFixer's replacement of a nonstandard residue renames it)."""
    key = {}
    for g in dict.fromkeys(source.groups):
        c, r, n, i = split_group(g)
        key.setdefault((c[:1], n[-4:], i[:1]), (c, r, n, i))
    out = []
    for g in groups:
        c, r, n, i = split_group(g)
        hit = key.get((c, n, i))
        out.append(g if hit is None else f"{hit[0]}:{hit[1] if keep_name else r}:{hit[2]}{hit[3]}")
    return tuple(out)


def _counts(structure: Structure) -> Tuple[int, int]:
    return structure.n_sites, sum(1 for z in structure.numbers if z == 1)


# --- bio.repair ------------------------------------------------------------------------------------------------

def _from_openmm(topology: Any, positions: Any) -> Structure:
    from openmm import unit
    xyz = positions.value_in_unit(unit.angstrom)
    numbers, pos, labels, groups = [], [], [], []
    for atom, p in zip(topology.atoms(), xyz):
        if atom.element is None:
            raise ValueError(f"atom {atom.name} of {atom.residue.name} {atom.residue.id} has no element")
        r = atom.residue
        numbers.append(int(atom.element.atomic_number))
        pos.append((float(p[0]), float(p[1]), float(p[2])))
        labels.append(atom.name)
        groups.append(f"{r.chain.id}:{r.name}:{r.id}{(r.insertionCode or '').strip()}")
    return Structure.from_cell(numbers, pos, None, pbc=(False, False, False), labels=tuple(labels),
                               groups=tuple(groups))


def _amber_charge(topology: Any, positions: Any) -> Optional[int]:
    """The total charge of the repaired protein from OpenMM's Amber14 templates (the force field PDBFixer adds
    hydrogens with), or None when a residue has no template (a ligand)."""
    try:
        from openmm import NonbondedForce, app
        system = app.ForceField("amber14-all.xml", "amber14/tip3p.xml").createSystem(topology,
                                                                                      nonbondedMethod=app.NoCutoff)
        force = next(f for f in system.getForces() if isinstance(f, NonbondedForce))
        from openmm import unit
        q = sum(force.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge)
                for i in range(force.getNumParticles()))
    except Exception as exc:  # boundary: OpenMM raises ValueError/Exception subclasses for a residue it cannot type
        log.info("no Amber14 charge: %s", exc)
        return None
    return int(round(q)) if abs(q - round(q)) < 0.01 else None


def repair(source: Structure, values: Mapping[str, Any], *, ctx: Any = NOCTX, seed: Any = None) -> Built:
    """``bio.repair``: PDBFixer's missing atoms, nonstandard residues, heterogens and hydrogens at the pH (missing
    residues only when asked: PDBFixer finds them from sequence records, which a structure carries none of, so
    there is nothing to rebuild unless the tool finds a gap it knows)."""
    title = _TITLES["repair"]
    _check(source, title)
    with deps.require("openmm", title):     # first: pdbfixer imports openmm, so a broken openmm is named (BK82)
        import openmm
    with deps.require("pdbfixer", title):
        from pdbfixer import PDBFixer
    ph = float(values.get("repair.ph", 7.0))
    het = str(values.get("repair.heterogens") or "keep")
    notes: List[str] = []
    ctx.check()
    state = random.getstate()
    random.seed(TOOL_SEED)
    try:
        fixer = PDBFixer(pdbfile=io.StringIO(_pdb_text(source)),
                         platform=openmm.Platform.getPlatformByName(TOOL_PLATFORM))
        fixer.findMissingResidues()
        if not values.get("repair.missing_residues"):
            fixer.missingResidues = {}
        n_res = sum(len(v) for v in fixer.missingResidues.values())
        replaced = 0
        if values.get("repair.nonstandard", True):
            fixer.findNonstandardResidues()
            replaced = len(fixer.nonstandardResidues)
            fixer.replaceNonstandardResidues()
        removed = 0
        if het != "keep":
            removed = len(fixer.removeHeterogens(keepWater=(het == "keep_water")) or ())
        fixer.findMissingAtoms()
        if not values.get("repair.missing_atoms", True):
            fixer.missingAtoms, fixer.missingTerminals = {}, {}
        n_atoms = (sum(len(v) for v in fixer.missingAtoms.values())
                   + sum(len(v) for v in fixer.missingTerminals.values()))
        ctx.progress(0.3, "adding missing atoms")
        fixer.addMissingAtoms(seed=TOOL_SEED)
        if values.get("repair.hydrogens", True):
            ctx.progress(0.6, "adding hydrogens")
            fixer.addMissingHydrogens(ph)
        structure = _from_openmm(fixer.topology, fixer.positions)
        charge = _amber_charge(fixer.topology, fixer.positions)
    except (ImportError, RefusedError):
        raise
    except Exception as exc:  # boundary: PDBFixer and OpenMM raise many types for a structure they cannot fix
        raise _refused(R_BIO_2.format(**{"first line": _first_line(exc)}), category="build") from None
    finally:
        random.setstate(state)
    structure = dataclasses.replace(structure, groups=_source_groups(structure.groups, source, keep_name=False))
    structure = _restore(structure, source)
    if charge is not None:
        structure = Structure.from_cell(list(structure.numbers), list(structure.positions), None,
                                        pbc=(False, False, False), labels=structure.labels, groups=structure.groups,
                                        charge=charge)
    n, h = _counts(structure)
    notes.append(f"{n_atoms} missing heavy atoms added" if n_atoms != 1 else "1 missing heavy atom added")
    if values.get("repair.missing_residues"):
        notes.append(f"{n_res} missing residues rebuilt" if n_res else
                     "no missing residues found (no sequence records)")
    if replaced:
        notes.append(f"{replaced} nonstandard residues replaced")
    if removed:
        notes.append(f"{removed} heterogen residues removed")
    if values.get("repair.hydrogens", True):
        notes.append(f"{h - _counts(source)[1]} hydrogens added at pH {ph:g}")
    notes.append(f"total charge {charge:+d}" if charge is not None else "total charge not assigned")
    return Built(structure=structure, summary=f"{n} atoms; " + "; ".join(notes))


# --- bio.protonate ---------------------------------------------------------------------------------------------

class _Lines(logging.Handler):
    """The warning and error lines PDB2PQR and PROPKA log during one run, errors first (the first names a failure)."""

    def __init__(self):
        super().__init__(logging.WARNING)
        self.records: List[Tuple[int, str]] = []

    def emit(self, record: logging.LogRecord) -> None:
        text = record.getMessage().strip()
        if text:
            self.records.append((record.levelno, text.splitlines()[0]))

    @property
    def lines(self) -> List[str]:
        return [t for _, t in sorted(self.records, key=lambda r: -r[0])]


def _tool_loggers() -> List[logging.Logger]:
    """The top loggers of PDB2PQR and PROPKA (``pdb2pqr``, ``PDB2PQR<version>``, ``propka``), held while they run so
    their lines reach the refusal and not the terminal."""
    names = {n.split(".")[0] for n in list(logging.root.manager.loggerDict)}
    return [logging.getLogger(n) for n in sorted(names) if n.lower().startswith(("pdb2pqr", "propka"))]


def _read_pqr(text: str, source: Structure) -> Tuple[Structure, float]:
    """PDB2PQR's PQR records (PDB columns up to z, then charge and radius) as a structure whose groups are the
    source's (``_source_groups``: chain, number and insertion code find the residue, which keeps its name). Elements
    come from the source atom of the same name, else from the name's first letter (PDB2PQR's added atoms are H, C,
    N, O or S)."""
    pos, labels, raw, total = [], [], [], 0.0
    for line in text.splitlines():
        if not line.startswith(("ATOM", "HETATM")):
            continue
        labels.append(line[12:16].strip())
        raw.append(f"{line[21].strip()}:{line[17:20].strip()}:{line[22:26].strip()}{line[26].strip()}")
        pos.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
        total += float(line[54:].split()[0])
    groups = _source_groups(raw, source, keep_name=True)
    z_of = {(g, l): z for g, l, z in zip(source.groups, source.labels, source.numbers)}
    numbers = [z_of.get((g, l)) or _element("", l) for g, l in zip(groups, labels)]
    return Structure.from_cell(numbers, pos, None, pbc=(False, False, False), labels=tuple(labels),
                               groups=groups), total


def protonate(source: Structure, values: Mapping[str, Any], *, ctx: Any = NOCTX, seed: Any = None) -> Built:
    """``bio.protonate``: PDB2PQR's protonation states from PROPKA's pKa values at the pH (``--titration-state-method
    propka --with-ph``), with the force field's charges and radii (``--ff``); missing heavy atoms are added as
    PDB2PQR does. A residue PDB2PQR leaves out (a ligand or residue its force field does not know) is R-bio-3; the
    residues keep their groups, and the total charge is the sum of PDB2PQR's charges."""
    title = _TITLES["protonate"]
    _check(source, title)
    with deps.require("propka", title):     # first: pdb2pqr imports propka, so a broken propka is named (BK82)
        import propka  # noqa: F401  (PDB2PQR's pKa method, its version recorded)
    with deps.require("pdb2pqr", title):
        from pdb2pqr.main import run_pdb2pqr
    ph = float(values.get("protonate.ph", 7.0))
    ff = str(values.get("protonate.forcefield") or "PARSE")
    lines = _Lines()
    loggers = _tool_loggers()
    saved = [(lg.level, lg.propagate) for lg in loggers]
    ctx.check()
    try:
        for lg in loggers:
            lg.addHandler(lines)
            lg.setLevel(logging.WARNING)
            lg.propagate = False
        with tempfile.TemporaryDirectory(prefix="mace-pdb2pqr-", dir=getattr(ctx, "work_dir", None)) as tmp:
            folder = Path(tmp)
            (folder / "in.pdb").write_text(_pdb_text(source), encoding="ascii")
            ctx.progress(0.2, "PROPKA and PDB2PQR")
            missed, _, _ = run_pdb2pqr(["--ff", ff, "--titration-state-method", "propka", "--with-ph", repr(ph),
                                        "--keep-chain", str(folder / "in.pdb"), str(folder / "out.pqr")])
            structure, total = _read_pqr((folder / "out.pqr").read_text(encoding="utf-8", errors="replace"), source)
    except (ImportError, RefusedError):
        raise
    except BaseException as exc:  # boundary: PDB2PQR raises RuntimeError, ValueError, SystemExit (argparse), ...
        if isinstance(exc, (KeyboardInterrupt, GeneratorExit)):
            raise
        first = lines.lines[0] if lines.lines else _first_line(exc)
        raise _refused(R_BIO_3.format(group=_first_group(source, ()), **{"first line": first}),
                       category="build") from None
    finally:
        for lg, (level, prop) in zip(loggers, saved):
            lg.removeHandler(lines)
            lg.setLevel(level)
            lg.propagate = prop
    out_groups = set(structure.groups)
    dropped = [g for g in dict.fromkeys(source.groups) if g not in out_groups]
    if dropped or missed:
        group = dropped[0] if dropped else _first_group(source, missed)
        res = split_group(group)[1]
        said = next((x for x in lines.lines if res and res in x), lines.lines[0] if lines.lines else
                    f"{ff} has no parameters for {res}")
        raise _refused(R_BIO_3.format(group=group, **{"first line": said}), category="build")
    structure = _restore(structure, source)
    charge = int(round(total))
    structure = Structure.from_cell(list(structure.numbers), list(structure.positions), None, pbc=(False, False, False),
                                    labels=structure.labels, groups=structure.groups,
                                    charge=charge if abs(total - charge) < 0.01 else 0)
    n, h = _counts(structure)
    whole = abs(total - charge) < 0.01
    summary = (f"{n} atoms; {h} hydrogens at pH {ph:g} (PROPKA pKa values); {ff} charges and radii; "
               + (f"total charge {charge:+d}" if whole else f"total charge {total:.2f} (not whole)"))
    return Built(structure=structure, summary=summary)


def _first_group(source: Structure, missed: Any) -> str:
    """The group a PDB2PQR failure names: the first missed residue it lists, else the source's first group."""
    for m in missed or ():
        text = str(m)
        hit = next((g for g in source.groups if split_group(g)[1] in text and split_group(g)[2] in text), None)
        if hit:
            return hit
    return source.groups[0] if source.groups else "?"


# --- bio.trim --------------------------------------------------------------------------------------------------

def _centers(source: Structure, values: Mapping[str, Any]) -> List[int]:
    if (values.get("trim.center") or "residue") == "atoms":
        atoms = [int(a) for a in values.get("trim.atoms") or ()]
        if not atoms or not all(0 <= a < source.n_sites for a in atoms):
            raise _refused("Pick the atoms the model is centered on", "trim.atoms", category="setting")
        return sorted(set(atoms))
    group = values.get("trim.residue")
    hit = [i for i, g in enumerate(source.groups) if g == group]
    if not hit:
        raise _refused(R_BIO_4.format(group=group), "trim.residue", None if group is None else str(group),
                       category="setting")
    return hit


def _bonds_near(source: Structure, idx: np.ndarray) -> List[Tuple[int, int]]:
    """The bonds (i, j) among the atoms ``idx`` of ``source``, by the viewer's bond rule (Clean's)."""
    from mace.preopt.clean import bonded_pairs
    sub = Structure.from_cell([source.numbers[i] for i in idx], [source.positions[i] for i in idx], None,
                              pbc=(False, False, False))
    return [(int(idx[i]), int(idx[j])) for i, j, _ in bonded_pairs(sub.to_ase(vacuum=GUI_BOX_VACUUM_A))]


def _plan(source: Structure, values: Mapping[str, Any]) -> Tuple[List[int], List[Tuple[int, int]]]:
    """The atoms kept (source order) and the cut bonds (kept atom, removed atom)."""
    centers = _centers(source, values)
    r = float(values.get("trim.radius", 6.0))
    pos = np.asarray(source.positions, float)
    d = np.full(len(pos), np.inf)
    for c in centers:
        d = np.minimum(d, np.linalg.norm(pos - pos[c], axis=1))
    near = d <= r
    if values.get("trim.whole_residues", True):
        keep_groups = {source.groups[i] for i in np.flatnonzero(near)}
        keep = [i for i, g in enumerate(source.groups) if g in keep_groups]
    else:
        keep = [int(i) for i in np.flatnonzero(near)]
    kept = set(keep)
    # bonds are shorter than 3 Å (the bond rule's largest radius sum is well below it): look only near the cut
    shell = np.flatnonzero(d <= max(d[keep].max() if keep else r, r) + 3.0)
    cut = sorted({(i, j) if i in kept else (j, i) for i, j in _bonds_near(source, shell) if (i in kept) != (j in kept)})
    return keep, cut


def cap_positions(source: Structure, cut: Sequence[Tuple[int, int]]) -> np.ndarray:
    """One hydrogen per cut bond (kept atom ``a``, removed atom ``b``): on the bond, at the covalent-radius sum of
    ``a`` and H from ``a`` (``mace.preopt.structure_util``'s radii, the rule Clean's springs and the fragment
    kinds' caps use)."""
    from mace.preopt.structure_util import _covalent
    pos = np.asarray(source.positions, float)
    r_h = float(_covalent([1])[0])
    out = []
    for a, b in cut:
        u = pos[b] - pos[a]
        out.append(pos[a] + (float(_covalent([source.numbers[a]])[0]) + r_h) * u / np.linalg.norm(u))
    return np.asarray(out, float).reshape(-1, 3)


def trim(source: Structure, values: Mapping[str, Any], *, ctx: Any = NOCTX, seed: Any = None) -> Built:
    """``bio.trim``: the atoms (or whole residues) within the radius of the center, and a hydrogen on each kept
    atom that loses a bond (``trim.cap``); caps carry their atom's group and the label ``HCAP``."""
    _check(source, _TITLES["trim"])
    keep, cut = _plan(source, values)
    capped = (values.get("trim.cap") or "H") == "H"
    caps = cap_positions(source, cut) if capped else np.zeros((0, 3))
    numbers = [source.numbers[i] for i in keep] + [1] * len(caps)
    positions = [source.positions[i] for i in keep] + [tuple(float(x) for x in p) for p in caps]
    labels = tuple(source.labels[i] for i in keep) + (CAP_LABEL,) * len(caps)
    groups = tuple(source.groups[i] for i in keep) + tuple(source.groups[a] for a, _ in cut[:len(caps)])
    structure = Structure.from_cell(numbers, positions, None, pbc=(False, False, False), labels=labels, groups=groups)
    n_res = len({source.groups[i] for i in keep})
    r = float(values.get("trim.radius", 6.0))
    caps_text = f"{len(caps)} hydrogen cap" + ("" if len(caps) == 1 else "s")
    open_text = f"{len(cut)} cut bond" + ("" if len(cut) == 1 else "s") + " left open"
    summary = f"{structure.n_sites} atoms; {n_res} residues within {r:g} Å; " + (caps_text if capped else open_text)
    return Built(structure=structure, summary=summary)


def trim_estimate(source: Optional[Structure], values: Mapping[str, Any]) -> Estimate:
    """BK15, by construction: the kept atoms plus one cap per cut bond; the outline cell of the source's box."""
    values = values or {}
    if source is None or _input_problem(source, _TITLES["trim"]) is not None:
        return Estimate(None)
    try:
        keep, cut = _plan(source, values)
    except RefusedError:
        return Estimate(None)
    n = len(keep) + (len(cut) if (values.get("trim.cap") or "H") == "H" else 0)
    sub = Structure.from_cell([source.numbers[i] for i in keep], [source.positions[i] for i in keep], None,
                              pbc=(False, False, False)) if keep else source
    cell = sub.to_ase(vacuum=GUI_BOX_VACUUM_A).cell[:]
    return Estimate(n_atoms=n, cell=tuple(tuple(float(x) for x in row) for row in cell), summary=f"{n:,} atoms")
