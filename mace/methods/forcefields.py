"""Force-field method descriptors: a pinned table (see ``semiempirical.py`` for why).

``mace/calculators/uff.py:439-442``, ``xtb.py:47`` (GFN-FF) and ``eqeq.py:199``. EQeq is class ``forcefield`` (the
charge model has no class of its own in ``METHOD_CLASSES``; CODES 3: "forcefield incl. EQeq charges").
Module-level imports: stdlib and ``mace.core`` only.
"""
from typing import Dict, Optional, Tuple

from mace.core.methods import MethodDescriptor

SOURCE = "calculators.registry"

# backend -> ((method id, descriptor name, default), ...). xtb lists only its force field here: its
# semiempirical methods are in ``semiempirical.BACKEND_METHODS`` and come first in the backend's own order.
BACKEND_METHODS: Dict[str, Tuple[Tuple[str, str, bool], ...]] = {
    "uff": (("uff4mof", "UFF4MOF", True), ("uff", "UFF", False)),
    "eqeq": (("eqeq", "EQeq", True),),
    "xtb": (("gfnff", "GFN-FF", False),),
}

NAMES = ("UFF4MOF", "UFF", "EQeq", "GFN-FF")


def descriptors() -> Tuple[MethodDescriptor, ...]:
    return tuple(MethodDescriptor("forcefield", n, source=SOURCE) for n in NAMES)


def descriptor(name) -> Optional[MethodDescriptor]:
    if isinstance(name, str):
        for n in NAMES:
            if n.lower() == name.strip().lower():
                return MethodDescriptor("forcefield", n, source=SOURCE)
    return None
