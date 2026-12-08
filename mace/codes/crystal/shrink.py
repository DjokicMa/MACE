"""The one SHRINK parser of a CRYSTAL deck (P4 task 2; ``CrystalRead.kmesh_of`` reads through it).

``shrink_record`` gives the one or two lines after the deck's ``SHRINK`` keyword, split
(``mace.orbitals.kchoice._shrink_record`` is this function); ``mesh_factors`` turns that record into the
three Monkhorst-Pack factors and the Gilat net ``ISP``.

The factors as CRYSTAL prints them in an output: an SCF run prints
``SHRINK. FACT.(MONKH.)   12 12  1  NUMBER OF K POINTS IN THE IBZ     19`` (``MONKH``) and, on the next
line, ``SHRINKING FACTOR(GILAT NET)   24  NUMBER OF K POINTS(GILAT NET)     61`` (``GILAT``); a properties
run prints ``SHRINK FACTORS(MONK.)        12 12 12 SHRINK FACTOR(GILAT)             24`` (``MONK``).

Standard library only, and this module imports nothing from ``mace``, so the ``Crystal_d12``/
``Crystal_d3`` scripts can load it by file path where ``mace`` cannot be imported, under the module
name ``_mace_crystal_shrink`` (as ``mace/codes/crystal/dimensionality.py`` is loaded).
"""
import re
from typing import List, Optional, Tuple

__all__ = ["MONKH", "GILAT", "MONK", "shrink_record", "mesh_factors"]

MONKH = re.compile(r"SHRINK\.\s*FACT\.\(MONKH\.\)\s*(\d+)\s+(\d+)\s+(\d+)")
GILAT = re.compile(r"SHRINKING FACTOR\(GILAT NET\)\s*(\d+)")
MONK = re.compile(r"SHRINK FACTORS\(MONK\.\)\s+(\d+)\s+(\d+)\s+(\d+)")


def shrink_record(d12_text: str) -> Optional[List[List[str]]]:
    """The one or two lines after a .d12's SHRINK record, split."""
    lines = d12_text.splitlines()
    for i, line in enumerate(lines[1:], 1):
        if line.strip().upper() == "SHRINK" and i + 1 < len(lines):
            return [lines[j].split() for j in range(i + 1, min(i + 3, len(lines)))]
    return None


def mesh_factors(rec) -> Optional[Tuple[Tuple[int, int, int], Optional[int]]]:
    """``((n1, n2, n3), isp)`` of a SHRINK record: ``IS ISP`` gives IS on each axis; ``0 ISP`` followed by
    ``IS1 IS2 IS3`` gives the three factors. ``isp`` is the first line's second number (None when the
    line has one). None for an empty or short record, or a word that is not an integer."""
    if not rec or not rec[0]:
        return None
    try:
        first = [int(x) for x in rec[0][:2]]
        if first[0] == 0:
            if len(rec) < 2 or len(rec[1]) < 3:
                return None
            factors = [int(x) for x in rec[1][:3]]
        else:
            factors = [first[0]] * 3
    except ValueError:
        return None
    isp = first[1] if len(first) >= 2 else None
    return (factors[0], factors[1], factors[2]), isp
