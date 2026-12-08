"""Secondary structure of a protein from its backbone (``bio.secondary``): the hydrogen-bond pattern method of Kabsch
and Sander (W. Kabsch, C. Sander, "Dictionary of protein secondary structure: pattern recognition of hydrogen-bonded
and geometrical features", Biopolymers 22, 2577-2637 (1983)), written here for MACE.

The constants and the rules where the paper leaves a choice are those of DSSP 4 (mkdssp, github.com/PDB-REDO/dssp,
``libdssp/src/dssp.cpp``, BSD-2-Clause, read 2026-11-16), the program that wrote the ``_struct_conf`` records of the
PDB and AlphaFold DB files the tests compare with:

- a residue is a protein residue when it has the four backbone atoms N, CA, C and O; residues follow the structure's
  order, and the chain is broken where the chain name changes or C(i-1)-N(i) is longer than 2.5 Å;
- the amide hydrogen is placed 1 Å from N along C=O of the residue before (a structure's own H atoms are not used,
  as mkdssp does, so a protonated copy gives the same answer); proline has none;
- the electrostatic energy E = q1 q2 f (1/r(ON) + 1/r(CH) - 1/r(OH) - 1/r(CN)), q1 = 0.42 e, q2 = 0.20 e,
  f = 332 Å kcal/mol (the coupling -27.888 kcal/mol Å), rounded to 0.001 kcal/mol and floored at -9.9 kcal/mol
  (also when two of the atoms are closer than 0.5 Å); a hydrogen bond is one of a donor's two lowest energies when
  that is below -0.5 kcal/mol;
- only residue pairs with Cα closer than 9 Å are tested (mkdssp's minimal Cα distance), found with a cell list, so
  memory grows with the residue count, never its square;
- n-turns (n = 3, 4, 5), helices from two consecutive turns (α first; 3-10 and π only over residues not assigned
  yet, π over α too), bridges (parallel and antiparallel), ladders of consecutive bridges joined over bulges (a gap
  of at most 1 residue on one strand and 4 on the other, or 2 and 2), E for a ladder of two or more bridges and B for
  an isolated one; the strands are assigned before the helices, and an α helix overrides them.

The eight DSSP states are drawn in three: helix ``h`` (H, G, I), strand ``s`` (E, B) and coil ``c`` (everything
else: turns, bends, polyproline). Nucleotides are polymer residues drawn as coil; waters, ions and other
non-polymer groups are not in the result. Helices shorter than ``secondary.min_helix`` residues and strands shorter
than ``secondary.min_strand`` are drawn as coil (stated design values: 3 and 2). A file's own HELIX/SHEET or
``_struct_conf`` records are not used: a built, repaired, trimmed or edited protein has none, so every structure gets
the same computation.

Area module (BK4): standard library, numpy and guarded ``mace.builder`` modules at module level.
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from mace.core.refusal import Refusal, RefusedError
from mace.core.structure import Structure

from .base import NOCTX, Built, Estimate

BUILDER_AREA = True

__all__ = ["TITLE", "METHOD", "NO_POLYMER", "COUPLING", "HBOND_MAX", "HBOND_MIN", "MIN_DISTANCE", "CA_CUTOFF",
           "PEPTIDE_MAX", "MIN_HELIX", "MIN_STRAND", "assign", "secondary", "secondary_estimate"]

TITLE = "Secondary structure"
#: the report's method line
METHOD = "hydrogen-bond pattern (Kabsch and Sander 1983), MACE"
#: a named structure with no protein or nucleic-acid residue (R-1: one sentence, no trailing period)
NO_POLYMER = "{kind} found no protein residue (one with the backbone atoms N, CA, C and O) and no nucleotide"

#: q1 q2 f of Kabsch and Sander: -332 × 0.42 × 0.20 kcal/mol Å (mkdssp ``kCouplingConstant``)
COUPLING = -27.888
#: a hydrogen bond's energy is below this, kcal/mol (mkdssp ``kMaxHBondEnergy``)
HBOND_MAX = -0.5
#: the floor of the energy, kcal/mol (mkdssp ``kMinHBondEnergy``)
HBOND_MIN = -9.9
#: two atoms closer than this, Å, give the floor energy (mkdssp ``kMinimalDistance``)
MIN_DISTANCE = 0.5
#: residue pairs with Cα closer than this, Å, are tested (mkdssp ``kMinimalCADistance``)
CA_CUTOFF = 9.0
#: a longer C(i-1)-N(i) distance, Å, breaks the chain (mkdssp ``kMaxPeptideBondLength``)
PEPTIDE_MAX = 2.5
#: the drawing's shortest helix and strand, residues (stated design values; ``secondary.min_helix``/``min_strand``)
MIN_HELIX = 3
MIN_STRAND = 2

_WATERS = ("HOH", "WAT", "DOD")
_BACKBONE = ("N", "CA", "C", "O")
#: a nucleotide: a sugar-phosphate backbone atom of the PDB's nucleotide naming
_NUCLEIC = ("P", "C4'", "C1'")
_HELIX = "HGI"
_STRAND = "EB"
_BIG = 1 << 30


def _split(group: str) -> Tuple[str, str]:
    chain, res = (group.split(":", 2) + ["", ""])[:2]
    return chain, res


def _residues(structure: Structure):
    """The polymer residues in the structure's order: (group, chain, resName, kind, {label: atom index}), kind
    "protein" (N, CA, C and O) or "nucleic"."""
    order: List[str] = []
    atoms: Dict[str, Dict[str, int]] = {}
    for i, (label, group) in enumerate(zip(structure.labels, structure.groups)):
        if not group:
            continue
        if group not in atoms:
            atoms[group] = {}
            order.append(group)
        atoms[group].setdefault(str(label).strip(), i)
    out = []
    for g in order:
        chain, res = _split(g)
        names = atoms[g]
        if res.upper() in _WATERS:
            continue
        if all(n in names for n in _BACKBONE):
            out.append((g, chain, res, "protein", names))
        elif any(n in names for n in _NUCLEIC) and len(names) > 1:
            out.append((g, chain, res, "nucleic", names))
    return out


def _pairs(ca: np.ndarray, cut: float) -> np.ndarray:
    """Every pair (i, j), i < j, with |ca[i] - ca[j]| < cut, sorted by i then j: a cell list of cut-sized cells,
    each residue against the residues of its own and the 26 neighboring cells."""
    n = len(ca)
    if n < 2:
        return np.zeros((0, 2), dtype=np.int64)
    cell = np.floor((ca - ca.min(0)) / cut).astype(np.int64)
    dims = cell.max(0) + 1
    code = lambda c: (c[:, 0] * dims[1] + c[:, 1]) * dims[2] + c[:, 2]  # noqa: E731
    order = np.argsort(code(cell), kind="stable")
    keys = code(cell)[order]
    out = []
    for off in np.array([(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)]):
        there = cell + off
        inside = np.nonzero(((there >= 0) & (there < dims)).all(1))[0]
        k = code(there[inside])
        lo, hi = np.searchsorted(keys, k, "left"), np.searchsorted(keys, k, "right")
        count = hi - lo
        if not count.any():
            continue
        i = np.repeat(inside, count)
        step = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)
        j = order[np.repeat(lo, count) + step]
        keep = i < j
        i, j = i[keep], j[keep]
        d = ca[i] - ca[j]
        near = (d * d).sum(1) < cut * cut
        out.append(np.stack([i[near], j[near]], 1))
    p = np.concatenate(out) if out else np.zeros((0, 2), dtype=np.int64)
    return p[np.lexsort((p[:, 1], p[:, 0]))]


def _round(e: np.ndarray) -> np.ndarray:
    # C's round(): half away from zero, as mkdssp's std::round
    return np.sign(e) * np.floor(np.abs(e) * 1000.0 + 0.5) / 1000.0


def _energies(N, H, C, O, donor, acceptor) -> np.ndarray:
    def dist(a, b):
        return np.sqrt(((a - b) ** 2).sum(-1))
    d_ho, d_hc = dist(H[donor], O[acceptor]), dist(H[donor], C[acceptor])
    d_nc, d_no = dist(N[donor], C[acceptor]), dist(N[donor], O[acceptor])
    close = (d_ho < MIN_DISTANCE) | (d_hc < MIN_DISTANCE) | (d_nc < MIN_DISTANCE) | (d_no < MIN_DISTANCE)
    with np.errstate(divide="ignore", invalid="ignore"):
        e = COUPLING / d_ho - COUPLING / d_hc + COUPLING / d_nc - COUPLING / d_no
    e = np.where(close, HBOND_MIN, _round(np.nan_to_num(e)))
    return np.maximum(e, HBOND_MIN)


def _dssp(res, positions: np.ndarray) -> Tuple[str, np.ndarray]:
    """The eight-state DSSP letters of the protein residues ``res`` (" " for loop) and each one's chain segment."""
    n = len(res)
    if n == 0:
        return "", np.zeros(0, dtype=np.int64)
    at = lambda name: positions[[r[4][name] for r in res]]  # noqa: E731
    N, CA, C, O = at("N"), at("CA"), at("C"), at("O")
    chains = [r[1] for r in res]
    names = np.array(chains, dtype=object)
    broken = (names[1:] != names[:-1]) | (np.linalg.norm(C[:-1] - N[1:], axis=1) > PEPTIDE_MAX)
    seg = np.r_[0, np.cumsum(broken)].astype(np.int64)
    # the amide H: 1 Å from N along C=O of the residue before (within the chain segment); proline donates none
    H = N.copy()
    co = C[:-1] - O[:-1]
    norm = np.linalg.norm(co, axis=1)
    ok = (seg[1:] == seg[:-1]) & (norm > 0)
    H[1:][ok] += co[ok] / norm[ok, None]
    proline = np.array([r[2].upper() == "PRO" for r in res])

    pairs = _pairs(CA, CA_CUTOFF)
    i, j = pairs[:, 0], pairs[:, 1]
    # mkdssp's order: for each pair i < j, i donates to j, then (unless j == i + 1) j donates to i
    back = j != i + 1
    donor = np.concatenate([i, j[back]])
    acceptor = np.concatenate([j, i[back]])
    when = np.concatenate([np.arange(len(i)) * 2, np.nonzero(back)[0] * 2 + 1])
    e = _energies(N, H, C, O, donor, acceptor)
    good = (e < HBOND_MAX) & ~proline[donor]
    donor, acceptor, e, when = donor[good], acceptor[good], e[good], when[good]
    # a donor's two lowest energies (the earlier pair first among equal ones) are its hydrogen bonds
    pick = np.lexsort((when, e, donor))
    donor, acceptor = donor[pick], acceptor[pick]
    first = np.r_[True, donor[1:] != donor[:-1]]
    rank = np.arange(len(donor)) - np.maximum.accumulate(np.where(first, np.arange(len(donor)), 0))
    keep = rank < 2
    bonds = set(zip(donor[keep].tolist(), acceptor[keep].tolist()))

    def hb(d: int, a: int) -> bool:          # the N-H of d bonds to the C=O of a
        return 0 <= d < n and 0 <= a < n and (d, a) in bonds

    def unbroken(a: int, b: int) -> bool:
        return 0 <= a < n and 0 <= b < n and seg[a] == seg[b]

    ss = [" "] * n
    # --- bridges, ladders, strands
    bridges: List[Dict[str, Any]] = []
    # a bridge (i, j) extends the first ladder (in the order they were made) whose next pair it is
    nxt: Dict[Tuple[str, int, int], List[Dict[str, Any]]] = {}
    for a, b in pairs.tolist():
        p, q = a - 1, a + 1
        r, s = b - 1, b + 1
        if not (p >= 0 and q < n and unbroken(p, q) and r >= 0 and s < n and unbroken(r, s)):
            continue
        if (hb(q, b) and hb(b, p)) or (hb(s, a) and hb(a, r)):
            kind = "p"
        elif (hb(q, r) and hb(s, p)) or (hb(b, a) and hb(a, b)):
            kind = "a"
        else:
            continue
        waiting = nxt.get((kind, a, b))
        if waiting:
            br = waiting.pop(0)
            br["i"].append(a)
            if kind == "p":
                br["j"].append(b)
            else:
                br["j"].insert(0, b)
        else:
            br = {"type": kind, "i": [a], "j": [b], "chain": chains[a], "made": len(bridges)}
            bridges.append(br)
        nxt.setdefault((kind, a + 1, b + 1 if kind == "p" else b - 1), []).append(br)
        nxt[(kind, a + 1, b + 1 if kind == "p" else b - 1)].sort(key=lambda x: x["made"])
    bridges.sort(key=lambda x: (x["chain"], x["i"][0]))

    def gap(x: int, y: int) -> int:          # mkdssp's unsigned difference: a negative one is never small
        return x - y if x >= y else _BIG

    k = 0
    while k < len(bridges):
        m = k + 1
        while m < len(bridges):
            A, B = bridges[k], bridges[m]
            ibi, iei, jbi, jei = A["i"][0], A["i"][-1], A["j"][0], A["j"][-1]
            ibj, iej, jbj, jej = B["i"][0], B["i"][-1], B["j"][0], B["j"][-1]
            if (gap(ibj, iei) >= 6 or A["type"] != B["type"] or not unbroken(min(ibi, ibj), max(iei, iej))
                    or not unbroken(min(jbi, jbj), max(jei, jej)) or (iei >= ibj and ibi <= iej)):
                m += 1
                continue
            if A["type"] == "p":
                bulge = (gap(jbj, jei) < 6 and gap(ibj, iei) < 3) or gap(jbj, jei) < 3
            else:
                bulge = (gap(jbi, jej) < 6 and gap(ibj, iei) < 3) or gap(jbi, jej) < 3
            if bulge:
                A["i"] = A["i"] + B["i"]
                A["j"] = A["j"] + B["j"] if A["type"] == "p" else B["j"] + A["j"]
                del bridges[m]
            else:
                m += 1
        k += 1
    for br in bridges:
        state = "E" if len(br["i"]) > 1 else "B"
        for lo, hi in ((br["i"][0], br["i"][-1]), (br["j"][0], br["j"][-1])):
            for x in range(lo, hi + 1):
                if ss[x] != "E":
                    ss[x] = state
    # --- helices: n-turns at i (the N-H of i + n bonds to the C=O of i), two in a row start a helix
    start = {}
    for t in (3, 4, 5):
        start[t] = np.array([x + t < n and unbroken(x, x + t) and hb(x + t, x) for x in range(n)], dtype=bool)
    for x in range(1, n - 4):
        if start[4][x] and start[4][x - 1]:
            for y in range(x, x + 4):
                ss[y] = "H"
    for x in range(1, n - 3):
        if start[3][x] and start[3][x - 1] and all(ss[y] in (" ", "G") for y in range(x, x + 3)):
            for y in range(x, x + 3):
                ss[y] = "G"
    for x in range(1, n - 5):
        if start[5][x] and start[5][x - 1] and all(ss[y] in (" ", "I", "H") for y in range(x, x + 5)):
            for y in range(x, x + 5):
                ss[y] = "I"
    return "".join(ss), seg


def _three(letters: str, seg: Sequence[int], min_helix: int, min_strand: int) -> str:
    out = ["h" if c in _HELIX else "s" if c in _STRAND else "c" for c in letters]
    k = 0
    while k < len(out):
        m = k
        while m + 1 < len(out) and out[m + 1] == out[k] and seg[m + 1] == seg[k]:
            m += 1
        if (out[k] == "h" and m - k + 1 < min_helix) or (out[k] == "s" and m - k + 1 < min_strand):
            out[k:m + 1] = ["c"] * (m - k + 1)
        k = m + 1
    return "".join(out)


def assign(structure: Structure, *, min_helix: int = MIN_HELIX, min_strand: int = MIN_STRAND) -> Dict[str, Any]:
    """``{"chains": [{"chain", "residues": [group, ...], "ss": "cchhhh…"}], "method"}`` of a structure with
    ``labels`` and ``groups`` (BK110): its polymer residues per chain in the structure's order, one state each."""
    res = _residues(structure)
    positions = np.asarray(structure.positions, dtype=float).reshape(-1, 3)
    protein = [r for r in res if r[3] == "protein"]
    letters, seg = _dssp(protein, positions)
    states = dict(zip((r[0] for r in protein), _three(letters, seg, int(min_helix), int(min_strand))))
    chains: List[Dict[str, Any]] = []
    where: Dict[str, Dict[str, Any]] = {}
    for g, chain, _, _, _ in res:
        c = where.get(chain)
        if c is None:
            c = where[chain] = {"chain": chain, "residues": [], "ss": []}
            chains.append(c)
        c["residues"].append(g)
        c["ss"].append(states.get(g, "c"))
    for c in chains:
        c["ss"] = "".join(c["ss"])
    return {"chains": chains, "method": METHOD}


_ONE = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H",
        "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
        "TYR": "Y", "VAL": "V", "DA": "A", "DC": "C", "DG": "G", "DT": "T", "A": "A", "C": "C", "G": "G", "U": "U"}


def _pct(k: int, n: int) -> str:
    return f"{round(100.0 * k / n) if n else 0} %"


def _text(chains: Sequence[Mapping[str, Any]]) -> str:
    """The report's text: per chain its sequence and its states in blocks of ten, numbered by their first residue."""
    lines = ["h helix, s strand, c coil", ""]
    for c in chains:
        ss, groups = c["ss"], c["residues"]
        seq = "".join(_ONE.get(_split(g)[1].upper(), "X") for g in groups)
        lines.append(f"Chain {c['chain'] or '(none)'}: {len(ss)} residues, {_pct(ss.count('h'), len(ss))} helix, "
                     f"{_pct(ss.count('s'), len(ss))} strand")
        for k in range(0, len(ss), 50):
            nums = "".join(f"{(groups[x].split(':', 2) + [''])[2]:<11}" for x in range(k, min(k + 50, len(ss)), 10))
            blocks = lambda s: " ".join(s[x:x + 10] for x in range(k, min(k + 50, len(s)), 10))  # noqa: E731
            lines += [nums.rstrip(), blocks(seq), blocks(ss)]
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def secondary(source: Structure, values: Mapping[str, Any], *, ctx: Any = NOCTX, seed: Any = None) -> Built:
    """``bio.secondary``: the three-state secondary structure of each chain (a report; nothing is built)."""
    from . import bio
    problem = bio.input_problem(_KindLike, source)
    if problem is not None:
        raise RefusedError([problem])
    values = values or {}
    out = assign(source, min_helix=int(values.get("secondary.min_helix", MIN_HELIX)),
                 min_strand=int(values.get("secondary.min_strand", MIN_STRAND)))
    if not out["chains"]:
        raise RefusedError([Refusal(NO_POLYMER.format(kind=TITLE), axis="source", category="structure")])
    ss = "".join(c["ss"] for c in out["chains"])
    summary = f"{len(ss):,} residues: {_pct(ss.count('h'), len(ss))} helix, {_pct(ss.count('s'), len(ss))} strand"
    report = {"summary": summary, "chains": out["chains"], "method": out["method"], "format": "text",
              "text": _text(out["chains"])}
    return Built(structure=None, summary=summary, report=report)


class _KindLike:
    """What ``bio.input_problem`` reads of the kind (a bio kind that takes a source)."""
    group = "bio"
    accepts = (0, 3)
    title = TITLE


def secondary_estimate(source: Optional[Structure], values: Mapping[str, Any]) -> Estimate:
    """BK15, by construction: a report makes no atoms (so the GUI runs it inline, with no task)."""
    n = len(_residues(source)) if isinstance(source, Structure) and source.labels and source.groups else 0
    return Estimate(n_atoms=0, summary=f"{n:,} residues" if n else "")
