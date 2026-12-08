"""CRYSTAL's ``ATOMSPIN`` record: starting spins carried from another code's site moments (PX-B; MIXED §2.6).

CRYSTAL23 manual pp. 98-99 (``ATOMSPIN - Setting of atomic spin``): a record ``NA``, then ``NA`` pairs
``LA LS(LA)`` with ``LS`` 1 (alpha), 0 (irrelevant) or -1 (beta); the spins build the starting density from
atomic densities ("GUESSPAT must be SCF initial guess; it does not work with GUESSP"), and "if the spin pattern
does not correspond to the symmetry, the program prints information on the new symmetry, and then stops", so
the deck's symmetry must already keep the pattern (``handoff_in`` detects it with the moment's sign in the type).
"SPINLOCK forces a given nα − nβ electrons value: to obtain a correct atomic spin density to start SCF process,
the atomic spins must be set even for the ferromagnetic solution": the two records combine.

``LA`` numbers the atoms of the cell CRYSTAL generates: each atom of the deck's asymmetric unit followed by its
symmetry copies, in the deck's order (a CRYSTAL output lists "1 T", then its "F" copies, then the next "T";
``tests/data/hpcc_116/soc/CsPbI3_soc.out``), so the k-th deck atom's copies are one block of labels whose size
is its multiplicity in that cell. The order was checked once with a CRYSTAL23 ``TESTGEOM`` run of a NiO
antiferromagnet (``tests/data/handoff_structures/``). Only the atoms with spin 1 or -1 are listed, as the
manual's NiO example lists only the Ni atoms.

Standard library only.
"""
from typing import List, Sequence, Tuple

#: a deck that restarts from a density matrix cannot take ATOMSPIN: the reason
#: ``mace.workflow.guessp_chain.refusal`` gives for the same pair
GUESSP_REFUSED = "the deck sets ATOMSPIN, which does not work with GUESSP"

_SPINS = (1, 0, -1)


def labels(multiplicities: Sequence[int], signs: Sequence[int]) -> List[Tuple[int, int]]:
    """``(LA, LS)`` for every generated atom whose spin is 1 or -1: the k-th asymmetric atom (multiplicity
    ``multiplicities[k]`` in the generated cell, spin ``signs[k]``) owns labels ``1 + sum(multiplicities[:k])``
    onward, one per copy, all with its spin."""
    if len(multiplicities) != len(signs):
        raise ValueError("ATOMSPIN: %d multiplicities for %d spins" % (len(multiplicities), len(signs)))
    out: List[Tuple[int, int]] = []
    start = 1
    for mult, sign in zip(multiplicities, signs):
        if int(mult) < 1:
            raise ValueError("ATOMSPIN: a multiplicity must be at least 1, got %r" % (mult,))
        if sign not in _SPINS:
            raise ValueError("ATOMSPIN: a spin must be 1, 0 or -1, got %r" % (sign,))
        if sign:
            out.extend((start + i, int(sign)) for i in range(int(mult)))
        start += int(mult)
    return out


def atomspin_lines(pairs: Sequence[Tuple[int, int]]) -> List[str]:
    """The record as deck lines: ``["ATOMSPIN", "<NA>", "<LA> <LS> ..."]`` for the pairs with spin 1 or -1;
    ``[]`` when none has one."""
    kept = [(int(la), int(ls)) for la, ls in pairs if int(ls) in (1, -1)]
    for la, ls in pairs:
        if int(la) < 1 or int(ls) not in _SPINS:
            raise ValueError("ATOMSPIN: (%r, %r) is not an atom label >= 1 with spin 1, 0 or -1" % (la, ls))
    if not kept:
        return []
    return ["ATOMSPIN", str(len(kept)), " ".join("%d %d" % pair for pair in kept)]


def _lines(text: str) -> List[str]:
    return [line.split("#", 1)[0].strip().upper() for line in text.splitlines()]


def add_atomspin(deck_text: str, pairs: Sequence[Tuple[int, int]]) -> str:
    """``deck_text`` with the ATOMSPIN record in its SCF block, immediately before the deck's last ``END``;
    unchanged when no pair has spin 1 or -1. A deck that restarts with ``GUESSP`` is refused (``ValueError``,
    ``GUESSP_REFUSED``); one that already has ATOMSPIN is refused too (one record per deck). ``SPINLOCK`` stays
    (manual p. 99)."""
    record = atomspin_lines(pairs)
    if not record:
        return deck_text
    keys = _lines(deck_text)
    if "GUESSP" in keys:
        raise ValueError(GUESSP_REFUSED)
    if "ATOMSPIN" in keys:
        raise ValueError("the deck already has an ATOMSPIN record")
    lines = deck_text.splitlines(keepends=True)
    last_end = max((i for i, key in enumerate(keys) if key == "END"), default=None)
    if last_end is None:
        raise ValueError("the deck has no END record to close its SCF block")
    newline = "\r\n" if lines[last_end].endswith("\r\n") else "\n"
    return "".join(lines[:last_end] + [line + newline for line in record] + lines[last_end:])
