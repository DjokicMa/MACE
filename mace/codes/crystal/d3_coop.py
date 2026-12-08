"""Bonding populations (COOP/COHP): the interactions of a deck and its records.

CRYSTAL23 manual, sec. 14.7 (pp. 321-322): COOP and COHP take the same input, "both can be run
simultaneously", and need the eigenvectors of a NEWK net. Per keyword:

    NINT NPT INZB IFNB IPLO NPOL NPR
    BMI BMA                          (only when INZB and IFNB are negative: hartree, absolute)
    NA / its list, NB / its list     (one pair per interaction: NA > 0 lists AOs, NA < 0 atoms)

The AOs and atoms are numbered in the basis-set order of the SCF output. Measured on HPCC
(CRYSTAL23): IPLO 1 and IPLO 2 write the same fort.25, COOP.DAT and COHP.DAT; fort.25 holds per
keyword one block per interaction and one of the total DOS, all alpha blocks then all beta blocks
(the beta ones negated), so MACE writes IPLO 1 and reads the run's ``<job>.f25``. Text after the
NA or NB count is a format error; after the NB list it is read past, so MACE names each
interaction there ("  #C1-C2"), as a DOSS deck names its projections.

Standard library only: the generator, the GUI and ``mace plotting`` import it.
"""
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

QUANTITIES = ("both", "coop", "cohp")
QUANTITY_KEYWORDS = {"both": ("COOP", "COHP"), "coop": ("COOP",), "cohp": ("COHP",)}
# the default interactions: the symmetry-distinct bonded pairs, at most this many
MAX_DEFAULT_INTERACTIONS = 12
INTERACTION_MODES = ("bonds", "all_bonds")      # or a list of interaction specs
NPOL_DEFAULT = 14                               # DOSS's default (CRYSTALOptToD3._write_doss_d3)
NPOL_MAX = 25                                   # manual p. 322: "(<= 25)"
SHELLS = ("S", "SP", "P", "D", "F")
WINDOW_PAGE = ("CRYSTAL23 manual, COOP/COHP, p. 322: the energy window's bounds BMI, BMA \"must be in a "
               "band gap\"")


class InteractionError(ValueError):
    """An interaction that cannot be written (the message says why)."""


@dataclass
class Group:
    """One center of an interaction: atoms (NA < 0) or atomic orbitals (NA > 0)."""
    atoms: bool
    members: List[int]
    label: str

    def records(self) -> Tuple[str, str]:
        n = -len(self.members) if self.atoms else len(self.members)
        return str(n), " ".join(str(m) for m in self.members)


@dataclass
class Interaction:
    a: Group
    b: Group
    label: str = ""

    def __post_init__(self):
        if not self.label:
            self.label = f"{self.a.label}-{self.b.label}"

    def records(self) -> List[str]:
        na, la = self.a.records()
        nb, lb = self.b.records()
        return [na, la, nb, f"{lb}  #{self.label}"]


@dataclass
class Basis:
    """The atoms of the SCF output in basis-set order: element per atom and each atom's AOs by shell."""
    elements: List[str]
    aos: List[Dict[str, List[int]]] = field(default_factory=list)

    @property
    def n_atoms(self) -> int:
        return len(self.elements)

    def atom_label(self, i: int) -> str:
        return f"{self.elements[i - 1]}{i}"


def basis_from(atoms: Sequence[str], atoms_shells: Dict[str, Dict[str, int]]) -> Basis:
    """Each atom's AO numbers from ``d3_interactive.get_atoms_and_shells`` (the walk
    ``generate_orbital_indices`` makes: per atom S, SP, P, D, F), kept per atom."""
    out = Basis([str(a).upper() for a in atoms])
    index = 1
    for atom in atoms:
        shells: Dict[str, List[int]] = {}
        for s in SHELLS:
            n = int(atoms_shells[atom].get(s, 0))
            shells[s] = list(range(index, index + n))
            index += n
        out.aos.append(shells)
    return out


def _element(word: str) -> str:
    return word[:1].upper() + word[1:].lower()


def _group(text: str, basis: Basis) -> Group:
    """``3`` (atom 3), ``C`` (every C atom), ``3 p`` (atom 3's p AOs), ``C s`` (every C atom's s AOs)."""
    words = text.split()
    if not words or len(words) > 2:
        raise InteractionError(f"'{text.strip()}' is not an atom number, an element or one of them with a "
                               f"shell (s, sp, p, d, f)")
    head = words[0]
    if head.isdigit():
        i = int(head)
        if not 1 <= i <= basis.n_atoms:
            raise InteractionError(f"atom {i} does not exist: the output has {basis.n_atoms} atoms "
                                   f"(numbered in its basis-set order)")
        atoms, name = [i], basis.atom_label(i)
    else:
        el = head.upper()
        atoms = [k + 1 for k, e in enumerate(basis.elements) if e == el]
        if not atoms:
            have = ", ".join(sorted({_element(e) for e in basis.elements}))
            raise InteractionError(f"the output has no {_element(head)} atom (it has {have})")
        name = _element(head)
    if len(words) == 1:
        return Group(True, atoms, name)
    shell = words[1].upper()
    if shell not in SHELLS:
        raise InteractionError(f"'{words[1]}' is not a shell: s, sp, p, d or f")
    if not basis.aos:
        raise InteractionError("the output's basis set was not read, so its orbitals cannot be numbered")
    aos = [n for i in atoms for n in basis.aos[i - 1][shell]]
    if not aos:
        raise InteractionError(f"{name} has no {shell.lower()} orbitals in this basis set")
    return Group(False, aos, f"{name}({shell.lower()})")


_SPLIT = re.compile(r"\s*/\s*")
_DASH = re.compile(r"^\s*([A-Za-z]{1,2}|\d+)\s*-\s*([A-Za-z]{1,2}|\d+)\s*$")


def parse_interaction(spec: str, basis: Basis) -> Interaction:
    """One interaction: ``1-2`` (atoms 1 and 2), ``C-H`` (every C atom with every H atom), or two centers
    with a slash, each an atom number or an element with an optional shell (``1 s / 2 p``, ``C p / O p``)."""
    spec = str(spec).strip()
    m = _DASH.match(spec)
    if m:
        parts = [m.group(1), m.group(2)]
    else:
        parts = _SPLIT.split(spec)
    if len(parts) != 2 or not all(p.strip() for p in parts):
        raise InteractionError(f"'{spec}' is not an interaction: give two centers, as 1-2, C-H or 1 s / 2 p")
    return Interaction(_group(parts[0], basis), _group(parts[1], basis))


def parse_interactions(specs, basis: Basis) -> List[Interaction]:
    """A comma-separated text or a list of specs (each as ``parse_interaction`` reads it)."""
    if isinstance(specs, str):
        specs = [s for s in specs.split(",") if s.strip()]
    out = [parse_interaction(s, basis) for s in specs]
    if not out:
        raise InteractionError("no interaction given")
    return out


def bonded_pairs(out_file, basis: Basis, distinct: bool = True) -> List[Tuple[int, int, float]]:
    """The bonded atom pairs of the SCF output's structure (the viewer's bond rule,
    ``mace.analysis.topology.bonds``), as (i, j, shortest bond in Å) with i < j numbered from 1.
    ``distinct``: one pair per element pair and bond length (to 0.001 Å), the symmetry-distinct bonds
    of the structure, the first in atom order kept. An empty list when the structure is not read or its
    atoms are not the basis set's atoms. An output that prints no basis set (``basis`` without atoms) takes
    the structure's atoms, which CRYSTAL numbers in the same order: ``basis.elements`` is filled with them."""
    import numpy as np
    from mace.analysis import structure as S, topology as T
    try:
        st = S.load(out_file)                 # reads the structure with ASE
        w = st.wrapped()
        bonds = T.bonds(st)
    except ImportError as exc:
        raise InteractionError(f"the bonded pairs need the structure of the output, which is read with ASE "
                               f"({exc}); give the interactions instead (atoms 1-2, elements C-H or "
                               f"orbitals 1 s / 2 p)") from exc
    except Exception:  # boundary: the default interactions fall back to the refusal that names the choices
        return []
    symbols = [s.upper() for s in w.symbols]
    if not basis.elements:
        basis.elements = list(symbols)
    elif symbols != basis.elements:
        return []
    cart, cell = np.asarray(w.cart, float), np.asarray(w.cell, float)
    shortest: Dict[Tuple[int, int], float] = {}
    for i, j, shift in bonds:
        d = float(np.linalg.norm(cart[j] + np.asarray(shift, float) @ cell - cart[i]))
        key = (min(i, j) + 1, max(i, j) + 1)
        shortest[key] = min(shortest.get(key, math.inf), d)
    pairs = sorted((i, j, d) for (i, j), d in shortest.items())
    if not distinct:
        return pairs
    seen, out = set(), []
    for i, j, d in pairs:
        key = (tuple(sorted((symbols[i - 1], symbols[j - 1]))), round(d, 3))
        if key not in seen:
            seen.add(key)
            out.append((i, j, d))
    return out


def default_interactions(out_file, basis: Basis, mode: str = "bonds") -> List[Interaction]:
    """``bonds``: the symmetry-distinct bonded pairs, at most MAX_DEFAULT_INTERACTIONS; ``all_bonds``: every
    bonded pair. Each named by its atoms (C1-C2)."""
    pairs = bonded_pairs(out_file, basis, distinct=(mode != "all_bonds"))
    if mode != "all_bonds":
        pairs = pairs[:MAX_DEFAULT_INTERACTIONS]
    return [Interaction(Group(True, [i], basis.atom_label(i)), Group(True, [j], basis.atom_label(j)))
            for i, j, _ in pairs]


def block(keyword: str, interactions: Sequence[Interaction], npt: int, first: int, last: int, npol: int,
          window: Optional[Tuple[float, float]] = None) -> List[str]:
    """One COOP or COHP block, IPLO 1 (fort.25), NPR 0."""
    lines = [keyword, f"{len(interactions)} {npt} {first} {last} 1 {npol} 0"]
    if first < 0 and last < 0:
        lines.append(f"{window[0]} {window[1]}")
    for inter in interactions:
        lines.extend(inter.records())
    return lines


# ------------------------------------------------------------------ reading a deck's interactions back
_LABEL = re.compile(r"#\s*(.+?)\s*$")


def deck_labels(deck_text: str) -> Dict[str, List[str]]:
    """The interaction names MACE wrote after each NB list, per keyword (COOP, COHP), in order;
    "1", "2", ... for an interaction without one."""
    lines = [ln.strip() for ln in deck_text.splitlines()]
    out: Dict[str, List[str]] = {}
    i = 0
    while i < len(lines):
        word = lines[i].split()[0].upper() if lines[i].split() else ""
        if word in ("COOP", "COHP") and i + 1 < len(lines):
            try:
                head = [int(x) for x in lines[i + 1].split()[:7]]
            except ValueError:
                i += 1
                continue
            j = i + 2 + (1 if len(head) >= 4 and head[2] < 0 and head[3] < 0 else 0)
            names = []
            for k in range(head[0] if head else 0):
                rec = j + 4 * k + 3
                m = _LABEL.search(lines[rec]) if rec < len(lines) else None
                names.append(m.group(1) if m else str(k + 1))
            out[word] = names
            i = j + 4 * (head[0] if head else 0)
            continue
        i += 1
    return out
