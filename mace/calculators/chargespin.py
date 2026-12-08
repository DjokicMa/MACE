"""The total charge and spin multiplicity an ML potential is told (OrbMol-v2,
UMA's omol head), from the structure's real settings, never a silent default.

In order:

1. an explicit value: ``mace calc --charge Q``, ``--multiplicity M`` (or
   ``--uhf N``, M = N + 1), the GUI's fields;
2. the file the structure came from: a .d12 deck (no CHARGED, CHEMOD or
   DOPING: neutral; SPINLOCK n: n unpaired electrons) or a CRYSTAL .out (the
   charge from N. OF ELECTRONS PER CELL and the atomic numbers when no
   effective core potential hides core electrons, or, when the deck beside
   it has DOPING, from the electron count of its last Mulliken analysis: the
   header counts the electrons before the doping; the spin from ALPHA-BETA
   ELECTRONS LOCKED TO, else the last TOTAL ATOMIC SPINS of a spin-polarized
   run);
3. otherwise charge 0 and the lowest multiplicity the electron count allows
   (1 for an even count, 2 for an odd one), said so in the result, with a
   warning for an odd-electron or open-shell system.

ATOMSPIN sets starting atomic spins, not the total, so it is never read as
the multiplicity. Every result records the charge and spin used and where
each came from.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional


def needs(model: Dict[str, Any], task: Optional[str] = None) -> bool:
    """Whether ``model`` (with its task head) takes a charge and spin."""
    cs = model.get("charge_spin") or []
    return "*" in cs or (task is not None and task in cs)


def default_task(model: Dict[str, Any], atoms) -> Optional[str]:
    """The task head for this structure's dimensionality (UMA: omat for a
    solid, a slab or a polymer, omol for a molecule)."""
    td = model.get("task_default")
    if not td:
        return None
    return td[str(int(sum(bool(x) for x in atoms.pbc)))]


def from_file(path) -> Optional[Dict[str, Any]]:
    """{charge, uhf, what, notes} read from the structure's file, or None
    (a CIF, an xyz, ...: no charge or spin in it). A .d12 deck and a CRYSTAL
    output are read by CRYSTAL's own reader, ``mace.codes.crystal.charge``."""
    if not path:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    suffix = p.suffix.lower()
    try:
        from mace.codes.crystal import charge
        if suffix == ".d12":
            return charge.deck(p)
        if suffix in (".out", ".o", ".log"):
            return charge.output(p)
    except Exception:
        return None
    return None


def resolve(atoms, *, charge: Optional[int] = None, uhf: Optional[int] = None,
            multiplicity: Optional[int] = None, file_info: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """{charge, spin (the multiplicity, 2S+1), uhf, charge_source, spin_source,
    warnings}; ValueError for a multiplicity the electron count cannot have."""
    warnings: List[str] = []
    fi = file_info or {}
    if charge is not None:
        q, qsrc = int(charge), "given"
    elif fi.get("charge") is not None:
        q, qsrc = int(fi["charge"]), f"from {fi.get('what', 'the file')}"
    else:
        q, qsrc = 0, "assumed (no charge given or found): 0"
        warnings += list(fi.get("notes") or [])
    nel = int(sum(int(z) for z in atoms.numbers)) - q
    if multiplicity is not None:
        mult, ssrc = int(multiplicity), "given"
    elif uhf is not None:
        mult, ssrc = int(uhf) + 1, "given (unpaired electrons + 1)"
    elif fi.get("uhf") is not None:
        mult, ssrc = int(fi["uhf"]) + 1, f"from {fi.get('what', 'the file')}"
    else:
        mult = 2 if nel % 2 else 1
        ssrc = f"assumed: the lowest multiplicity for {nel} electrons"
    if nel < 0:
        raise ValueError(f"a charge of {q} leaves {nel} electrons")
    if mult < 1 or (nel + mult - 1) % 2:
        raise ValueError(f"a spin multiplicity of {mult} is impossible with {nel} electrons "
                         f"(charge {q}): it must be {'even' if nel % 2 else 'odd'}")
    if nel % 2:
        warnings.append(f"an odd number of electrons ({nel}): an open shell (multiplicity {mult}); check the charge "
                        "and spin")
    elif mult > 1:
        warnings.append(f"an open-shell state (multiplicity {mult})")
    return {"charge": q, "spin": mult, "uhf": mult - 1, "charge_source": qsrc, "spin_source": ssrc,
            "electrons": nel, "warnings": warnings}
