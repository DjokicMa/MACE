"""Biomolecules built from a sequence (BUILDER §15.9, PB-G2): ``bio.peptide`` (PeptideBuilder), ``bio.nucleic`` (MACE's
own A-DNA, B-DNA and A-RNA helices from the fiber models in ``data/fiber/``) and ``bio.nucleic_3dna`` (the 3DNA
``fiber`` program the user installs).

Every result is a molecule (0D) that carries its residue identity as the bio kinds read it (BK110): ``labels`` are the
PDB atom names and ``groups`` ``"<chain>:<resName>:<resSeq>"`` (chain ``A``; a duplex's second strand ``B``), so
``bio.repair``, ``bio.protonate`` and ``bio.trim`` run on it with no further step. ``bio.peptide`` builds heavy atoms
only (PeptideBuilder places no hydrogens); ``bio.repair`` adds them.

Area module (BK4): standard library, numpy and guarded ``mace.builder`` modules at module level; PeptideBuilder and
Biopython are imported inside ``peptide`` through ``deps.require``.
"""
from __future__ import annotations

import functools
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

from mace.core.refusal import Refusal, RefusedError
from mace.core.structure import Structure

from . import deps
from .base import NOCTX, Built, Estimate
from .naming import ELEMENTS

BUILDER_AREA = True

__all__ = ["R_BIO_5", "R_BIO_6", "R_BIO_7", "AMINO_ACIDS", "CONFORMATIONS", "FIBER_DIR", "FORMS", "fiber_model",
           "peptide", "check_peptide", "helix", "helix_estimate", "check_nucleic", "fiber_3dna", "check_fiber"]

#: R-bio-5 to R-bio-7 (contracts/BUILDER.md §15.9)
R_BIO_5 = "{letter} at position {i} is not a standard residue code"
R_BIO_6 = "{form} needs {alphabet}; the sequence has {letter} at position {i}"
R_BIO_7 = "3DNA fiber stopped: {last output line}"

#: the 20 standard amino acids, one-letter code -> PDB residue name (the PDB's Chemical Component Dictionary ids)
AMINO_ACIDS = {"A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS", "Q": "GLN", "E": "GLU", "G": "GLY",
               "H": "HIS", "I": "ILE", "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO", "S": "SER",
               "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL"}
#: the backbone torsions (phi, psi) in degrees of each named conformation: "extended" is PeptideBuilder's default
#: (Tien et al., PeerJ 1, e80 (2013): "The default geometry object specifies an extended conformation (phi = -120°,
#: psi = 140°)"); the right-handed alpha helix and the antiparallel-chain pleated sheet are Table II of the IUPAC-IUB
#: Commission on Biochemical Nomenclature's "Abbreviations and Symbols for the Description of the Conformation of
#: Polypeptide Chains" (Biochemistry 9, 3471-3479; iupac.qmul.ac.uk/misc/ppep3.html, section 3.2.1, read 2026-11-16)
CONFORMATIONS = {"extended": (-120.0, 140.0), "alpha_helix": (-57.0, -47.0), "beta_sheet": (-139.0, 135.0)}
_CHAIN = "A"


def _refused(text: str, axis: str = "", value: Any = None, category: str = "setting") -> RefusedError:
    return RefusedError([Refusal(text, axis=axis, value=value, category=category)])


def _sequence(values: Mapping[str, Any], key: str) -> str:
    """The sequence as given, upper case, whitespace left out (a pasted sequence is often broken into lines)."""
    return "".join(str(values.get(key) or "").split()).upper()


# --- bio.peptide -----------------------------------------------------------------------------------------------

def _peptide_problem(values: Mapping[str, Any]) -> Optional[Refusal]:
    seq = _sequence(values, "peptide.sequence")
    for i, letter in enumerate(seq, 1):
        if letter not in AMINO_ACIDS:
            return Refusal(R_BIO_5.format(letter=letter, i=i), axis="peptide.sequence", value=letter,
                           category="setting")
    return None


def check_peptide(values: Mapping[str, Any], structure: Any, ctx: Any) -> List[Refusal]:
    p = _peptide_problem(values)
    return [p] if p else []


def _torsions(values: Mapping[str, Any]) -> Tuple[float, float]:
    conf = str(values.get("peptide.conformation") or "extended")
    if conf == "custom":
        return float(values.get("peptide.phi", -120.0)), float(values.get("peptide.psi", 140.0))
    return CONFORMATIONS[conf]


def peptide(source: Any, values: Mapping[str, Any], *, ctx: Any = NOCTX, seed: Any = None) -> Built:
    """``bio.peptide``: the sequence as one chain (``A``, residues numbered from 1) with every residue's backbone at the
    conformation's (phi, psi) and trans peptide bonds (PeptideBuilder's omega, 180°), the C-terminal OXT added. Heavy
    atoms only: PeptideBuilder places no hydrogens."""
    title = "Peptide from sequence"
    problem = _peptide_problem(values)
    if problem is not None:
        raise RefusedError([problem])
    seq = _sequence(values, "peptide.sequence")
    if not seq:
        raise _refused("Give the peptide's sequence", "peptide.sequence")
    with deps.require("biopython", title):  # first: PeptideBuilder imports Bio, so a broken Bio is named (BK82)
        import Bio  # noqa: F401  (PeptideBuilder's structure objects are Biopython's)
    with deps.require("peptidebuilder", title):
        import PeptideBuilder
    phi, psi = _torsions(values)
    ctx.check()
    n = len(seq)
    model = PeptideBuilder.make_structure(seq, [phi] * (n - 1), [psi] * (n - 1))
    PeptideBuilder.add_terminal_OXT(model)
    numbers, positions, labels, groups = [], [], [], []
    z_of = {s.upper(): i + 1 for i, s in enumerate(ELEMENTS)}
    for res in model[0][_CHAIN]:
        group = f"{_CHAIN}:{res.get_resname()}:{res.id[1]}"
        for atom in res:
            numbers.append(z_of[str(atom.element).upper()])
            positions.append(tuple(float(x) for x in atom.get_coord()))
            labels.append(atom.get_name())
            groups.append(group)
    structure = Structure.from_cell(numbers, positions, None, pbc=(False, False, False), labels=tuple(labels),
                                    groups=tuple(groups))
    conf = str(values.get("peptide.conformation") or "extended")
    shape = {"extended": "extended", "alpha_helix": "alpha helix", "beta_sheet": "beta sheet"}.get(conf, "custom")
    summary = (f"{structure.n_sites} heavy atoms; {n} residue{'' if n == 1 else 's'}, {shape} (phi {phi:g}°, psi "
               f"{psi:g}°); no hydrogens: Repair Protein adds them")
    return Built(structure=structure, summary=summary)


# --- bio.nucleic: MACE's fiber models ------------------------------------------------------------------------------

#: the folder of the fiber models: one JSON file per form (its source, rise, twist and the nucleotide's atoms)
FIBER_DIR = Path(__file__).resolve().parent / "data" / "fiber"
FORMS = ("B-DNA", "A-DNA", "A-RNA")
#: the bases of each polymer (one-letter code -> PDB residue name) and each base's Watson-Crick partner
DNA = {"A": "DA", "C": "DC", "G": "DG", "T": "DT"}
RNA = {"A": "A", "C": "C", "G": "G", "U": "U"}
PARTNER = {"DNA": {"A": "T", "T": "A", "G": "C", "C": "G"}, "RNA": {"A": "U", "U": "A", "G": "C", "C": "G"}}
_ALPHABET = {"DNA": "A, C, G and T", "RNA": "A, C, G and U"}
#: the atoms of a nucleotide's 5'-phosphate, left out at each strand's 5' end (fd_helix.c's rule: a 5'-OH end)
_PHOSPHATE = ("P", "OP1", "OP2")


@functools.lru_cache(maxsize=None)
def fiber_model(form: str) -> Dict[str, Any]:
    """The fiber model of ``form`` (``data/fiber/<form>.json``), read once."""
    if form not in FORMS:
        raise ValueError(f"no fiber model {form!r} (one of {', '.join(FORMS)})")
    return json.loads((FIBER_DIR / f"{form}.json").read_text(encoding="utf-8"))


def _polymer(form: str) -> str:
    return "RNA" if form.endswith("RNA") else "DNA"


def _nucleic_problem(values: Mapping[str, Any], key: str, form: str) -> Optional[Refusal]:
    seq = _sequence(values, key)
    polymer = _polymer(form)
    codes = DNA if polymer == "DNA" else RNA
    for i, letter in enumerate(seq, 1):
        if letter not in codes:
            return Refusal(R_BIO_6.format(form=form, alphabet=_ALPHABET[polymer], letter=letter, i=i), axis=key,
                           value=letter, category="setting")
    return None


def check_nucleic(values: Mapping[str, Any], structure: Any, ctx: Any) -> List[Refusal]:
    p = _nucleic_problem(values, "nucleic.sequence", str(values.get("nucleic.form") or "B-DNA"))
    return [p] if p else []


def _partner(seq: str, polymer: str) -> str:
    """The complementary strand, 5' to 3'."""
    return "".join(PARTNER[polymer][x] for x in reversed(seq))


def _strand(model: Mapping[str, Any], seq: str, chain: str, sign: int) -> Tuple[list, list, list, list]:
    """One strand, 5' to 3': strand A (``sign`` -1) puts its nucleotide k at helical step k, each table atom (r, phi,
    z) at (r, -phi + k twist, -z + k rise); strand B (``sign`` +1, the dyad's image) puts its nucleotide k, the
    partner of strand A's n - 1 - k, at step n - 1 - k with (r, phi, z) as tabulated. The 5'-terminal nucleotide has
    no phosphate."""
    codes = DNA if model["polymer"] == "DNA" else RNA
    rise, twist = float(model["rise"]), float(model["twist"])
    z_of = {s.upper(): i + 1 for i, s in enumerate(ELEMENTS)}
    numbers, positions, labels, groups = [], [], [], []
    n = len(seq)
    for k, letter in enumerate(seq):
        step = k if sign < 0 else n - 1 - k
        group = f"{chain}:{codes[letter]}:{k + 1}"
        for name, element, r, phi, z in model["nucleotides"][letter]:
            if k == 0 and name in _PHOSPHATE:
                continue
            a = math.radians(sign * float(phi) + step * twist)
            numbers.append(z_of[str(element).upper()])
            positions.append((float(r) * math.cos(a), float(r) * math.sin(a), sign * float(z) + step * rise))
            labels.append(name)
            groups.append(group)
    return numbers, positions, labels, groups


def _count(model: Mapping[str, Any], seq: str) -> int:
    nts = model["nucleotides"]
    return sum(len(nts[x]) for x in seq) - (len(_PHOSPHATE) if seq else 0)


def helix(source: Any, values: Mapping[str, Any], *, ctx: Any = NOCTX, seed: Any = None) -> Built:
    """``bio.nucleic``: the sequence as strand A of the form's fiber model (``data/fiber/``), nucleotide by nucleotide
    along the helical screw (rise, twist), and with ``nucleic.double`` its Watson-Crick partner as strand B by the
    model's dyad. Heavy atoms only; each strand's 5' end is a 5'-OH (no phosphate) and its 3' end a free O3'."""
    form = str(values.get("nucleic.form") or "B-DNA")
    problem = _nucleic_problem(values, "nucleic.sequence", form)
    if problem is not None:
        raise RefusedError([problem])
    seq = _sequence(values, "nucleic.sequence")
    if not seq:
        raise _refused("Give the helix's sequence", "nucleic.sequence")
    ctx.check()
    model = fiber_model(form)
    parts = [_strand(model, seq, "A", -1)]
    double = bool(values.get("nucleic.double", True))
    if double:
        parts.append(_strand(model, _partner(seq, model["polymer"]), "B", 1))
    structure = Structure.from_cell([z for p in parts for z in p[0]], [x for p in parts for x in p[1]], None,
                                    pbc=(False, False, False), labels=tuple(x for p in parts for x in p[2]),
                                    groups=tuple(x for p in parts for x in p[3]))
    n = len(seq)
    pairs = (f"{n} base pair{'' if n == 1 else 's'}" if double else
             f"{n} nucleotide{'' if n == 1 else 's'}, one strand")
    summary = (f"{structure.n_sites} heavy atoms; {form}, {pairs}; rise {float(model['rise']):g} Å, twist "
               f"{float(model['twist']):g}° ({model['source']['short']})")
    return Built(structure=structure, summary=summary)


def helix_estimate(source: Any, values: Mapping[str, Any]) -> Estimate:
    """BK15, exactly: the model's atoms of each nucleotide of each strand, less each 5' end's phosphate."""
    values = values or {}
    form = str(values.get("nucleic.form") or "B-DNA")
    seq = _sequence(values, "nucleic.sequence")
    if form not in FORMS or not seq or _nucleic_problem(values, "nucleic.sequence", form) is not None:
        return Estimate(None)
    model = fiber_model(form)
    n = _count(model, seq)
    if bool(values.get("nucleic.double", True)):
        n += _count(model, _partner(seq, model["polymer"]))
    return Estimate(n_atoms=n, summary=f"{n:,} atoms")


# --- bio.nucleic_3dna: the 3DNA fiber program ----------------------------------------------------------------------

_3DNA_TITLE = "DNA or RNA helix (3DNA fiber)"


def _fiber_problem(values: Mapping[str, Any]) -> Optional[Refusal]:
    """R-bio-6 for a letter that is not a base, or a T in a sequence with U (3DNA builds RNA for a sequence with U)."""
    seq = _sequence(values, "fiber.sequence")
    rna = "U" in seq
    form = "3DNA fiber RNA (-rna)" if rna else f"3DNA fiber model {int(values.get('fiber.model', 4))}"
    codes = RNA if rna else DNA
    for i, letter in enumerate(seq, 1):
        if letter not in codes:
            return Refusal(R_BIO_6.format(form=form, alphabet=_ALPHABET["RNA" if rna else "DNA"], letter=letter, i=i),
                           axis="fiber.sequence", value=letter, category="setting")
    return None


def check_fiber(values: Mapping[str, Any], structure: Any, ctx: Any) -> List[Refusal]:
    p = _fiber_problem(values)
    return [p] if p else []


def _last_line(text: str) -> str:
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    return lines[-1] if lines else "no output"


def fiber_args(values: Mapping[str, Any], out: str) -> List[str]:
    """The ``fiber`` command line (3DNA v2.x, ``fiber -h``: "-num a structure identification number", "-rna RNA
    duplex with arbitrary base sequence", "-seq=string", "-single", then the PDB file): the model by its number, or
    -rna for a sequence with U."""
    seq = _sequence(values, "fiber.sequence")
    args = ["fiber", "-rna" if "U" in seq else f"-{int(values.get('fiber.model', 4))}", f"-seq={seq}"]
    if values.get("fiber.single"):
        args.append("-single")
    return args + [out]


def setup_3dna_nc(*, yes: bool, accept_academic: bool, tty: bool, ask: Any, out: Any) -> int:
    """``mace build setup 3dna-nc``: the dated academic acknowledgment that lets a 3DNA v2.4.8 build run (the forum's
    download, CC-BY-NC-4.0; F456-146, Marcus's answer 13 "a"), recorded through ``license_ack`` (the GUI calls this
    with ``ask=None`` and its record says "gui"). Installs nothing; 2 without consent. 3DNA v2.4.9 or later
    (BSD-3-Clause) needs no acknowledgment."""
    from mace.utils import license_ack
    from . import licenses
    c = licenses.COMPONENTS["3dna-nc"]
    how = license_ack.consent(label=c.label, license=c.license, url=c.url, accept=accept_academic, yes=yes,
                              ask=ask, tty=tty, out=out, texts=licenses.texts_for("3dna-nc"))
    if how is None:
        return 2
    licenses.acknowledge("3dna-nc", "gui" if ask is None else how)
    out(f"acknowledged: a 3DNA v2.4.8 build runs; its results are tagged \"{c.tag}\" (3DNA v2.4.9 or later, "
        "BSD-3-Clause, needs no acknowledgment)\n")
    return 0


def fiber_3dna(source: Any, values: Mapping[str, Any], *, ctx: Any = NOCTX, seed: Any = None) -> Built:
    """``bio.nucleic_3dna``: 3DNA's ``fiber`` writes the model's helix as a PDB file in a temporary folder (the
    packing kinds' rule: ``ctx.work_dir`` when the caller gives one), read with its chain, residue and atom names
    (``bio.read_residues``). A failed run is R-bio-7 with its last output line."""
    import shutil
    import subprocess
    import tempfile
    from . import bio
    problem = _fiber_problem(values)
    if problem is not None:
        raise RefusedError([problem])
    if not _sequence(values, "fiber.sequence"):
        raise _refused("Give the helix's sequence", "fiber.sequence")
    missing = deps.refusal("3dna", _3DNA_TITLE)
    if missing is not None or shutil.which("fiber") is None:
        raise RefusedError([missing or Refusal(deps.MISSING_PROGRAM.format(kind=_3DNA_TITLE, program="fiber",
                                                                            hint=deps.COMPONENTS["3dna"].hint),
                                               axis="component", value="3dna", category="build")])
    ctx.check()
    with tempfile.TemporaryDirectory(prefix="mace-fiber-", dir=getattr(ctx, "work_dir", None)) as tmp:
        out = Path(tmp) / "fiber.pdb"
        try:
            run = subprocess.run(fiber_args(values, out.name), cwd=tmp, capture_output=True, text=True, timeout=600,
                                 stdin=subprocess.DEVNULL)
        except (OSError, subprocess.SubprocessError) as exc:
            raise _refused(R_BIO_7.format(**{"last output line": str(exc).strip() or type(exc).__name__}),
                           category="build") from None
        said = _last_line((run.stdout or "") + "\n" + (run.stderr or ""))
        if run.returncode != 0 or not out.is_file():
            raise _refused(R_BIO_7.format(**{"last output line": said}), category="build")
        try:
            structure = bio.read_residues(out)
        except (OSError, ValueError, LookupError) as exc:
            raise _refused(R_BIO_7.format(**{"last output line": f"{out.name}: {exc}"}), category="build") from None
    chains = sorted({g.split(":", 1)[0] for g in structure.groups})
    n_res = len(dict.fromkeys(structure.groups))
    summary = (f"{structure.n_sites} atoms; {n_res} nucleotides in chain{'' if len(chains) == 1 else 's'} "
               f"{', '.join(chains)}; " + ("3DNA fiber RNA (-rna)" if "U" in _sequence(values, "fiber.sequence")
                                           else f"3DNA fiber model {int(values.get('fiber.model', 4))}"))
    return Built(structure=structure, summary=summary)
