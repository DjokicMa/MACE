"""Semiempirical method descriptors: a pinned table.

The calculators' method lists sit in modules that import numpy (``mace/calculators/dftb.py``), so this view is
pinned and ``tests/test_core_methods.py`` fails when it drifts from ``mace.calculators.registry``.
Module-level imports: stdlib and ``mace.core`` only.
"""
from typing import Dict, Optional, Tuple

from mace.core.methods import MethodDescriptor

SOURCE = "calculators.registry"

# backend -> ((method id, descriptor name, default), ...), in each backend's own ``methods()`` order
# (xtb.py:44-46, dftb.py:160-164). DFTB+'s gfn2 and gfn1 are the same methods as xtb's: one descriptor each.
BACKEND_METHODS: Dict[str, Tuple[Tuple[str, str, bool], ...]] = {
    "xtb": (("gfn2", "GFN2-xTB", True), ("gfn1", "GFN1-xTB", False)),
    "dftb": (("skf", "SCC-DFTB", True), ("gfn2", "GFN2-xTB", False), ("gfn1", "GFN1-xTB", False)),
}

NAMES = ("GFN2-xTB", "GFN1-xTB", "SCC-DFTB")


def descriptors() -> Tuple[MethodDescriptor, ...]:
    return tuple(MethodDescriptor("semiempirical", n, source=SOURCE) for n in NAMES)


def descriptor(name) -> Optional[MethodDescriptor]:
    if isinstance(name, str):
        for n in NAMES:
            if n.lower() == name.strip().lower():
                return MethodDescriptor("semiempirical", n, source=SOURCE)
    return None
