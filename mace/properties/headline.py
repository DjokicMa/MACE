"""The one rule for the energy MACE reports as a run's final energy (ruling A1, 2026-10-30).

The final energy is the total with the corrections the method has (D3 dispersion, gCP, SRB) when the
run has that value (``total_energy_corrected_au``), else the plain total (``total_energy_au``). The
plain value is then shown beside it, labeled "without D3/gCP/SRB", so it is always clear which of the
two carries the corrections. The stored keys keep their meaning; this module only chooses and labels.

Every place that reports a run's final energy uses these functions: the run card
(``mace.gui.runinfo.meta_job``), ``facts()`` (``mace.codes.crystal.read``), the parity pins and the
plots. Standard library only.
"""
import math
from typing import Any, List, Mapping, Optional, Tuple

CORRECTED = "total_energy_corrected"
PLAIN = "total_energy"
PLAIN_LABEL = "without D3/gCP/SRB"
# The correction terms in the order a label names them, each with the stored keys that hold it
# (the extractor's names: D3 is stored as d3_dispersion_energy_*).
TERMS = (("D3", ("d3_dispersion_energy_au", "d3_dispersion_energy_ev")),
         ("gCP", ("gcp_energy_au", "gcp_energy_ev")),
         ("SRB", ("srb_energy_au", "srb_energy_ev")))


def _number(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def final_energy(props: Mapping[str, Any]) -> Tuple[Optional[float], str]:
    """``(Hartree, source key)``: the corrected total when ``props`` holds a finite one, else the
    plain total, else ``(None, "")``."""
    for key in (CORRECTED, PLAIN):
        value = _number(props.get(key + "_au"))
        if value is not None:
            return value, key
    return None, ""


def plain_energy(props: Mapping[str, Any]) -> Optional[float]:
    """The plain total (Hartree) when the final energy is the corrected one, else None (nothing to
    show beside it)."""
    if final_energy(props)[1] != CORRECTED:
        return None
    return _number(props.get(PLAIN + "_au"))


def terms(props: Mapping[str, Any]) -> List[str]:
    """The names of the correction terms ``props`` holds a finite value for, in label order."""
    return [name for name, keys in TERMS if any(_number(props.get(k)) is not None for k in keys)]


def final_label(props: Mapping[str, Any]) -> str:
    """The label of the final energy: "Final energy (D3/gCP included)" naming the terms the run has
    when the final energy is the corrected one ("Final energy (corrections included)" when the run
    has the corrected total but no term of its own, as a FREQ restarted from a wavefunction), else
    "Final energy"."""
    if final_energy(props)[1] != CORRECTED:
        return "Final energy"
    names = terms(props)
    return "Final energy (%s included)" % ("/".join(names) if names else "corrections")
