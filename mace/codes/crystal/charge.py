"""The net charge and unpaired electrons a CRYSTAL file states: a .d12 deck (no CHARGED, CHEMOD or DOPING: neutral;
SPINLOCK n: n unpaired electrons) or a CRYSTAL output (the charge from N. OF ELECTRONS PER CELL and the atomic numbers
when no effective core potential hides core electrons, or, when the deck beside it has DOPING, from the electron count
of its last Mulliken analysis: the header counts the electrons before the doping; the spin from ALPHA-BETA ELECTRONS
LOCKED TO, else the last TOTAL ATOMIC SPINS of a spin-polarized run).

The one charge reader: ``CrystalBackend.final_structure`` (``mace.codes.crystal.read``) and
``mace.calculators.chargespin.from_file`` (the charge and spin an ML potential is told) both read through ``deck``
and ``output``. Each returns {charge, uhf, what, notes}; a value it cannot read is None, with a note saying why.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional

_ELECTRONS = re.compile(r"N\. OF ELECTRONS PER CELL\s+(\d+)")
_LOCKED = re.compile(r"ALPHA-BETA ELECTRONS LOCKED TO\s+(-?\d+)")
#: a Mulliken analysis's electron count; the one under ALPHA-BETA ELECTRONS is the spin density's, not a count
_MULLIKEN = re.compile(r"(ALPHA-BETA ELECTRONS\s*\n)?\s*MULLIKEN POPULATION ANALYSIS - NO\. OF ELECTRONS\s+(-?\d+\.\d+)")
_FLOAT = re.compile(r"^-?\d+\.\d+$")


def deck(path: Path) -> Dict[str, Any]:
    """{charge, uhf, what, notes} a .d12 deck states."""
    from mace.preopt import deckscan
    text = path.read_text(errors="replace")
    scan = deckscan.scan(text)
    out: Dict[str, Any] = {"charge": None, "uhf": None, "what": path.name, "notes": []}
    if scan["charge_records"]:
        out["notes"].append(f"the deck is charged ({'/'.join(scan['charge_records'])}) but states no net charge MACE "
                            "can read: give it (--charge)")
    else:
        out["charge"] = 0
    lines = [ln.strip() for ln in text.splitlines()]
    for i, ln in enumerate(lines):
        if ln.upper() == "SPINLOCK" and i + 1 < len(lines):
            tok = lines[i + 1].split()
            try:
                out["uhf"] = abs(int(tok[0]))
            except (IndexError, ValueError):
                pass
            break
    return out


def output(path: Path) -> Dict[str, Any]:
    """{charge, uhf, what, notes} a CRYSTAL output states (the deck beside it read only for DOPING)."""
    text = path.read_text(errors="replace")
    out: Dict[str, Any] = {"charge": None, "uhf": None, "what": path.name, "notes": []}
    m = _ELECTRONS.search(text)
    electrons: Optional[float] = float(m.group(1)) if m else None
    if electrons is not None and _doped(path):
        # CRYSTAL23 manual p. 103 (DOPING): the electrons are added after the first diagonalization of the SCF, so
        # N. OF ELECTRONS PER CELL is the count before them; the Mulliken analysis counts them
        electrons = _mulliken_electrons(text)
        if electrons is None:
            out["notes"].append("the deck adds electrons (DOPING) and the output has no Mulliken analysis (PPAN): the "
                                "charge is not read from the output")
    if electrons is not None:
        try:
            from mace.gui.structures import read_structure
            nums = [int(n) for n in read_structure(path, 0)["numbers"]]
        except Exception:  # boundary: an output whose atoms cannot be read gives no charge, said by no note, as before
            nums = []
        if nums and all(n < 100 for n in nums):
            charge = sum(nums) - electrons
            if abs(charge - round(charge)) < 1e-4:
                out["charge"] = int(round(charge))
            else:
                out["notes"].append(f"the net charge per cell is fractional ({charge:g}, DOPING): give the charge "
                                    "(--charge)")
        elif nums:
            out["notes"].append("effective core potentials hide core electrons: the charge is not read from the output")
    m = _LOCKED.search(text)
    if m:
        out["uhf"] = abs(int(m.group(1)))
    else:
        spins = _last_total_spins(text)
        if spins is not None:
            out["uhf"] = abs(int(round(spins)))
    return out


def _doped(path: Path) -> bool:
    """Whether the deck beside a CRYSTAL output (same name, .d12) has a DOPING record (``deckscan``)."""
    deck = path.with_suffix(".d12")
    if not deck.is_file():
        return False
    from mace.preopt import deckscan
    return "DOPING" in deckscan.scan(deck.read_text(errors="replace"))["charge_records"]


def _mulliken_electrons(text: str) -> Optional[float]:
    """The electron count of the last Mulliken analysis (ALPHA+BETA, or the only one of a closed-shell run), or
    None."""
    counts = [float(m.group(2)) for m in _MULLIKEN.finditer(text) if not m.group(1)]
    return counts[-1] if counts else None


def _last_total_spins(text: str) -> Optional[float]:
    """The sum of the last TOTAL ATOMIC SPINS table (Mulliken), or None."""
    lines = text.splitlines()
    idx = [i for i, ln in enumerate(lines) if ln.strip().startswith("TOTAL ATOMIC SPINS")]
    if not idx:
        return None
    vals: List[float] = []
    for ln in lines[idx[-1] + 1:]:
        tok = ln.split()
        if not tok or not all(_FLOAT.match(t) for t in tok):
            break
        vals += [float(t) for t in tok]
    return sum(vals) if vals else None
