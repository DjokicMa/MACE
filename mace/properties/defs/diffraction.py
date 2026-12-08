"""X-ray structure factors of an XFAC run (CRYSTAL23 manual pp. 357-358): F(000), the strongest
reflection and where its peak is.

The factors are the extractor's ``structure_factors`` (the .out's table, read by
``mace.codes.crystal.properties.xfac.read_xfac``: the reader ``mace analyze pxrd`` and the PXRD tab draw from).
"""
from __future__ import annotations

import json
import math
from typing import Any, Dict

from mace.constants import BOHR_TO_ANGSTROM
from mace.properties.registry import Output, Skip, derived

BOHR_A = BOHR_TO_ANGSTROM          # mace/constants.py (CODATA 2018 bohr radius, Angstrom)
CU_KA1_A = 1.540598              # Cu K-alpha1, Angstrom (mace.analysis.pxrd.SOURCES, Hoelzer et al. 1997)


def two_theta_deg(k_bohr, wavelength_a: float = CU_KA1_A):
    """2-theta (degrees) of a reflection of reciprocal vector ``k_bohr`` (2 pi / d, bohr^-1, as CRYSTAL prints PX
    PY PZ): d = 2 pi / |k|, Bragg's law lambda = 2 d sin(theta); None beyond the wavelength's reach."""
    k = math.sqrt(sum(x * x for x in k_bohr)) / BOHR_A          # 2 pi / d in 1/Angstrom
    if k == 0:
        return None
    s = wavelength_a * k / (4 * math.pi)
    return math.degrees(2 * math.asin(s)) if s < 1 else None


@derived("diffraction", calc_types=("XFAC",), category="crystallographic", group="X-ray structure factors",
         requires=("structure_factors",), version="1",
         description="F(000) and the strongest reflection of an XFAC run, and where its powder peak is",
         source="the XFAC run's structure factors (structure_factors: the .out's table); 2θ by Bragg's law at "
                "Cu Kα1",
         outputs=(
             Output("xfac_f000", "electrons", label="F(000)", precision=6,
                    description="the structure factor of (0 0 0): the electrons of the cell (the indices' cell)"),
             Output("xfac_strongest_hkl", "category", "text", label="Strongest reflection",
                    description="the reflection other than (0 0 0) with the largest |F|, as CRYSTAL indexes it"),
             Output("xfac_strongest_f", "electrons", label="|F| of the strongest reflection", precision=5,
                    description="its structure factor's modulus"),
             Output("xfac_strongest_two_theta", "degrees", label="2θ of the strongest reflection", precision=5,
                    description="its peak at Cu Kα1 (1.540598 Å)")))
def _diffraction(ctx) -> Dict[str, Any]:
    summary = ctx.value("structure_factors")
    if isinstance(summary, str):
        try:
            summary = json.loads(summary)
        except ValueError:
            summary = None
    rows = (summary or {}).get("reflections") if isinstance(summary, dict) else None
    if not rows:
        raise Skip("the run's structure factors were not read")
    out: Dict[str, Any] = {}
    if summary.get("f000") is not None:
        out["xfac_f000"] = summary["f000"]
    others = [r for r in rows if list(r["hkl"]) != [0, 0, 0]]
    if others:
        top = max(others, key=lambda r: r["F"])
        out["xfac_strongest_hkl"] = " ".join(str(x) for x in top["hkl"])
        out["xfac_strongest_f"] = top["F"]
        tt = two_theta_deg(top["k_bohr"])
        if tt is not None:
            out["xfac_strongest_two_theta"] = tt
    return out
