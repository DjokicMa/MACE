"""The reference rung of each MLIP model and the tier of a method (CORE 8.2 ME2).

``REFERENCE_RUNG`` is a curated table keyed by the registry model id: tiers are never read by parsing the
``reference`` text. A model trained on mixed datasets takes the lowest rung of its datasets. Module-level
imports: stdlib and ``mace.core`` only.
"""
from typing import Dict, Optional

from mace.core.methods import TIERS, MethodDescriptor, tier

# model id -> a rung ("LDA", "GGA", "meta-GGA", "hybrid") or "forcefield" (a model trained on force-field data).
# PBE/PBE+U datasets (MPtrj, sAlex, OMat24, MatterSim's own data) are GGA; OMol25, OPoly26 and SPICE (omega-B97M)
# are hybrid. Each row quotes the registry's training_data text.
REFERENCE_RUNG: Dict[str, str] = {
    # MPtrj (Materials Project trajectories, ...); sAlex (subset of Alexandria, ...)
    "acesuit-mace-mpa-0-medium": "GGA",
    # MPtrj (Materials Project trajectories, ...)
    "chgnet-0.3.0": "GGA",
    "acesuit-mace-mp-0b3-medium": "GGA",
    # MPtrj; sAlex
    "orb-v3-conservative-inf-mpa": "GGA",
    # OMat24 (Open Materials 2024 dataset, CC BY 4.0)
    "orb-v3-conservative-inf-omat": "GGA",
    # MatterSim's own PBE/PBE+U data across elements, temperatures and pressures
    "mattersim-v1.0.0-1m": "GGA",
    "mattersim-v1.0.0-5m": "GGA",
    # OMol25 (omega-B97M-V/def2-TZVPD); OPoly26 (omega-B97M-V/def2-TZVPD polymers)
    "orbmol-v2": "hybrid",
    # OMat24, OMol25, OC20, ODAC23, OMC25: the lowest rung of the mix is OMat24's PBE
    "meta-uma-s-1p1": "GGA",
    "meta-uma-s-1p2": "GGA",
    # SPICE-derived organic molecules and clusters at the omega-B97M-D3(BJ)/def2-TZVPPD level
    "acesuit-mace-off24-medium": "hybrid",
    "acesuit-mace-off23-medium": "hybrid",
}


def reference_tier(model_id) -> Optional[int]:
    """The tier of the method a model was trained on, ``None`` for a model not in the table."""
    rung = REFERENCE_RUNG.get(model_id) if isinstance(model_id, str) else None
    if rung is None:
        return None
    return TIERS["forcefield" if rung == "forcefield" else "dft:" + rung]


def tier_of(descriptor: MethodDescriptor) -> int:
    """``core.methods.tier`` with this table as the MLIP reference (ME2)."""
    return tier(descriptor, reference_tier=reference_tier)
