"""Layer-group numbers in MACE's numbering, CRYSTAL's (REV-W15 finding 2).

The database key ``layer_group_number`` holds the number CRYSTAL prints (its manual's Appendix A.2,
``Crystal_d12/d12_constants.LAYER_GROUP_ROWS``; CRYSTAL23 names group 16 "C 2/M 1 1" and 18
"P 21/B 1 1", measured on HPCC), and ``core.kmesh.scf_density`` reads a ``SymmetryHint.layer_group``
in that numbering (its centered-rectangular set 10, 13, 16, 22, 26, 35, 36, 47, 48). spglib numbers
layer groups in the International Tables (Vol. E) order instead, where c2/m11 is 18. The two orders
differ for 17 of the 48 rectangular groups (8-48); the oblique (1-7), square (49-64) and hexagonal
(65-80) groups carry the same numbers.

:func:`crystal_number` maps spglib's layer group, by its Hermann-Mauguin symbol (the dataset's
``international``, the International Tables setting), to CRYSTAL's number. The table was derived, and
is checked for all 80 groups, by building a structure in each CRYSTAL group's own setting and reading
it back with spglib (tests/test_core_layer_groups.py). Standard library only (CODES L1).
"""
from __future__ import annotations

from typing import Dict, Optional

#: International Tables (Vol. E) layer-group symbols as spglib prints them, in that order (1-80)
ITE_SYMBOLS = (
    "p1", "p-1", "p112", "p11m", "p11a", "p112/m", "p112/a",
    "p211", "p2_111", "c211", "pm11", "pb11", "cm11", "p2/m11", "p2_1/m11", "p2/b11", "p2_1/b11", "c2/m11",
    "p222", "p2_122", "p2_12_12", "c222", "pmm2", "pma2", "pba2", "cmm2", "pm2m", "pm2_1b", "pb2_1m", "pb2b",
    "pm2a", "pm2_1n", "pb2_1a", "pb2n", "cm2m", "cm2e", "pmmm", "pmaa", "pban", "pmam", "pmma", "pman",
    "pbaa", "pbam", "pbma", "pmmn", "cmmm", "cmme",
    "p4", "p-4", "p4/m", "p4/n", "p422", "p42_12", "p4mm", "p4bm", "p-42m", "p-42_1m", "p-4m2", "p-4b2",
    "p4/mmm", "p4/nbm", "p4/mbm", "p4/nmm",
    "p3", "p-3", "p312", "p321", "p3m1", "p31m", "p-31m", "p-3m1", "p6", "p-6", "p6/m", "p622", "p6mm",
    "p-6m2", "p-62m", "p6/mmm",
)

#: International Tables number -> CRYSTAL's number, where they differ (every other number is the same)
_ITE_TO_CRYSTAL_DIFF = {16: 17, 17: 18, 18: 16, 28: 29, 29: 28, 30: 32, 31: 30, 32: 31, 38: 42, 39: 46,
                        40: 38, 41: 39, 42: 43, 43: 45, 44: 41, 45: 44, 46: 40}
ITE_TO_CRYSTAL: Dict[int, int] = {n: _ITE_TO_CRYSTAL_DIFF.get(n, n) for n in range(1, 81)}
CRYSTAL_TO_ITE: Dict[int, int] = {c: n for n, c in ITE_TO_CRYSTAL.items()}

# older names of the two e-glide groups (International Tables before 2002: a or b glide)
_ALIASES = {"cm2a": "cm2e", "cm2b": "cm2e", "cmma": "cmme", "cmmb": "cmme"}
_BY_SYMBOL = {s: i + 1 for i, s in enumerate(ITE_SYMBOLS)}


def _norm(symbol: str) -> str:
    s = "".join(str(symbol).split()).lower()
    return _ALIASES.get(s, s)


def crystal_number(international: Optional[str] = None, number: Optional[int] = None) -> Optional[int]:
    """CRYSTAL's layer-group number of spglib's layer group: by its Hermann-Mauguin symbol
    ``international`` (spaces and case ignored); without a symbol (or an unknown one), by its
    International Tables ``number`` (1-80). A symbol and a number that name different groups, or
    neither known: None (store nothing rather than a wrong number)."""
    by_symbol = _BY_SYMBOL.get(_norm(international)) if international else None
    try:
        by_number = int(number) if number is not None and not isinstance(number, bool) else None
    except (TypeError, ValueError):
        by_number = None
    if by_number is not None and not 1 <= by_number <= 80:
        by_number = None
    if by_symbol is not None and by_number is not None and by_symbol != by_number:
        return None
    ite = by_symbol if by_symbol is not None else by_number
    return None if ite is None else ITE_TO_CRYSTAL[ite]
