"""Spontaneous polarization of a SPOLBP run (CRYSTAL23 manual sec. 14.18, pp. 361-362): the vector, its
modulus and the quantum of polarization, in C/m² as CRYSTAL prints them.

The values are the extractor's ``spontaneous_polarization`` (the third run's .out, read by
``mace.codes.crystal.properties.spolbp.read_spolbp``). Each component is defined only up to a whole number of
its quantum (comment 7, p. 361): the note says when a component is beyond half its quantum, where a quantum
may have to be taken off.
"""
from __future__ import annotations

import json
from typing import Any, Dict

from mace.properties.registry import Output, Skip, derived

AXES = ("x", "y", "z")
HALF_QUANTUM_NOTE = ("{axes}: beyond half the quantum of polarization; the component is defined only up to a whole "
                     "number of quanta (CRYSTAL23 manual p. 361, comment 7): a run at an intermediate structure "
                     "(for example λ = 0.25) tells which")


@derived("polarization", calc_types=("SPOLBP",), category="polarization", group="Spontaneous polarization",
         requires=("spontaneous_polarization",), version="1",
         description="The spontaneous polarization of a SPOLBP run (Berry phase): the vector along x, y, z, its "
                     "modulus and the quantum of polarization",
         source="the SPOLBP run's .out, \"POLARIZATION, P, PROJECTED ALONG THE CARTESIAN AXES (C/m**2)\": P and "
                "QUANTUM as printed",
         outputs=(
             *(Output(f"polarization_{a}_c_m2", "C/m²", label=f"P<sub>{a}</sub>", precision=6,
                      description=f"the polarization along {a} (the structure's minus the reference's)")
               for a in AXES),
             Output("polarization_modulus_c_m2", "C/m²", label="|P|", precision=6,
                    description="the modulus of the polarization vector"),
             *(Output(f"polarization_quantum_{a}_c_m2", "C/m²", label=f"Quantum of P<sub>{a}</sub>", precision=6,
                      description=f"the quantum of polarization along {a}, e R / V")
               for a in AXES),
             Output("polarization_note", "category", "text", label="Polarization note",
                    description="a component beyond half its quantum of polarization; for a slab, a chain or a "
                                "molecule, the volume CRYSTAL divides by")))
def _polarization(ctx) -> Dict[str, Any]:
    from mace.codes.crystal.properties.spolbp import periodic_axes
    summary = ctx.value("spontaneous_polarization")
    if isinstance(summary, str):
        try:
            summary = json.loads(summary)
        except ValueError:
            summary = None
    if not isinstance(summary, dict) or not summary.get("polarization_c_m2"):
        raise Skip("the run's polarization was not read")
    pol, quantum = summary["polarization_c_m2"], list(summary.get("quantum_c_m2") or [])
    cell = summary.get("cell") or {}
    dim = periodic_axes(cell)
    # a non-periodic axis has no quantum (e R / V with R the formal 500 Å): a chain's y and z (asterisks), a slab's
    # z (printed, 2808.412676 for hBN), a molecule's three; the summary keeps what CRYSTAL printed
    quantum = [q if k < dim else None for k, q in enumerate(quantum)]
    out: Dict[str, Any] = {f"polarization_{a}_c_m2": v for a, v in zip(AXES, pol)}
    out["polarization_modulus_c_m2"] = sum(v * v for v in pol) ** 0.5
    out.update({f"polarization_quantum_{a}_c_m2": q for a, q in zip(AXES, quantum) if q is not None})
    notes = []
    if dim < 3:
        notes.append(_low_dim_note(dim, pol, cell.get("volume")))
    beyond = [a for a, v, q in zip(AXES, pol, quantum) if q and abs(v) > 0.5 * abs(q)]
    if beyond:
        notes.append(HALF_QUANTUM_NOTE.format(axes=", ".join(f"P{a}" for a in beyond)))
    if notes:
        out["polarization_note"] = "; ".join(notes)
    return out


def _low_dim_note(dim: int, pol, volume) -> str:
    """CRYSTAL's volume for a slab, a chain or a molecule (its printed V: the area × 1 bohr, the length × 1 bohr²,
    1 bohr³; CRY-PROP-b's measurement on HPCC, the manual states none), and a molecule's P × V as the dipole
    change in e·bohr."""
    from mace.properties.units import E_BOHR2_C_M2
    from mace.constants import BOHR_TO_ANGSTROM
    v = f" (V = {volume:.5f} Å³ as printed)" if volume else ""
    if dim == 2:
        return f"a slab: CRYSTAL divides by the cell's area × 1 bohr{v}; z is not periodic, so it has no quantum"
    if dim == 1:
        return f"a chain: CRYSTAL divides by the cell's length × 1 bohr²{v}; y and z are not periodic, so they have no quantum"
    v_bohr3 = volume / BOHR_TO_ANGSTROM ** 3 if volume else 1.0
    d = [x / E_BOHR2_C_M2 * v_bohr3 for x in pol]
    return (f"a molecule: CRYSTAL divides by 1 bohr³{v}, so P × V is the dipole change, "
            f"({', '.join(f'{x:.6f}' for x in d)}) e·bohr, |Δμ| = {sum(x * x for x in d) ** 0.5:.6f} e·bohr; "
            f"no axis is periodic, so it has no quantum")
