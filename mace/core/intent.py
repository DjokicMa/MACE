"""The code-neutral intent of a calculation (CORE contract §9.1).

``Intent`` holds the settings the core reads for handoffs, ``offer()`` and defaults: the method
(with its dispersion and corrections), spin treatment, charge and unpaired electrons, the k-mesh and
the MD settings. Code-native SCF settings never enter. Spin-polarized (``"collinear"``) is the
default.

Stdlib and ``mace.core`` only.
"""
import dataclasses
from typing import TYPE_CHECKING, Any, Dict, Mapping, Optional, Tuple

from mace.core.dynamics import MDIntent
from mace.core.kmesh import KMesh
from mace.core.methods import MethodDescriptor

if TYPE_CHECKING:  # annotations only
    from mace.core.structure import Structure

__all__ = ["SPIN_MODES", "Intent", "effective_charge"]

SPIN_MODES = ("closed", "collinear", "2c")     # 2c = two-component (spin-orbit); CodeCapabilities.spin_modes uses these


@dataclasses.dataclass(frozen=True)
class Intent:
    """What a calculation asks for, independent of the code. Hashable (unless ``md`` holds a ``BiasSpec``)."""
    method: Optional[MethodDescriptor] = None   # carries dispersion and corrections
    spin_mode: str = "collinear"                # spin-polarized by default
    charge: Optional[int] = None                # None = the structure's charge
    n_unpaired: Optional[int] = None            # None = the structure's value (or unknown)
    kmesh: Optional[KMesh] = None
    md: Optional[MDIntent] = None               # the MD settings of a time-evolving kind

    def __post_init__(self):
        if self.method is not None and not isinstance(self.method, MethodDescriptor):
            raise ValueError("Intent: method must be None or a MethodDescriptor")
        if self.spin_mode not in SPIN_MODES:
            raise ValueError("Intent: spin_mode %r is not one of %s" % (self.spin_mode, ", ".join(SPIN_MODES)))
        if self.charge is not None and type(self.charge) is not int:
            raise ValueError("Intent: charge must be None or an int")
        if self.n_unpaired is not None and (type(self.n_unpaired) is not int or self.n_unpaired < 0):
            raise ValueError("Intent: n_unpaired must be None or an int >= 0")
        if self.kmesh is not None and not isinstance(self.kmesh, KMesh):
            raise ValueError("Intent: kmesh must be None or a KMesh")
        if self.md is not None and not isinstance(self.md, MDIntent):
            raise ValueError("Intent: md must be None or an MDIntent")

    @property
    def spin_polarized(self) -> bool:
        return self.spin_mode != "closed"

    def to_dict(self) -> Dict[str, Any]:
        return {"method": None if self.method is None else self.method.to_dict(), "spin_mode": self.spin_mode,
                "charge": self.charge, "n_unpaired": self.n_unpaired,
                "kmesh": None if self.kmesh is None else self.kmesh.to_dict(),
                "md": None if self.md is None else self.md.to_dict()}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Intent":
        method, kmesh, md = d.get("method"), d.get("kmesh"), d.get("md")
        charge, n_unpaired = d.get("charge"), d.get("n_unpaired")
        return cls(method=None if method is None else MethodDescriptor.from_dict(method),
                   spin_mode=d.get("spin_mode", "collinear"),
                   charge=None if charge is None else int(charge),
                   n_unpaired=None if n_unpaired is None else int(n_unpaired),
                   kmesh=None if kmesh is None else KMesh.from_dict(kmesh),
                   md=None if md is None else MDIntent.from_dict(md))


def effective_charge(intent: Optional[Intent], structure: Optional["Structure"]) -> Tuple[int, Optional[int]]:
    """``(charge, n_unpaired)``: each the intent's value when set, else the structure's (the material's
    values), else ``0`` / ``None``."""
    charge = intent.charge if intent is not None else None
    if charge is None:
        charge = structure.charge if structure is not None else 0
    n_unpaired = intent.n_unpaired if intent is not None else None
    if n_unpaired is None and structure is not None:
        n_unpaired = structure.n_unpaired
    return charge, n_unpaired
