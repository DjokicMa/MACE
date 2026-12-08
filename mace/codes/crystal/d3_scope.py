"""The D3 properties CRYSTAL computes for periodic systems only, opt2d3's refusal for a molecule, and the
properties a two-component (SOC) wavefunction supports.

Standard library only: CRYSTAL's capability record (``mace.codes.crystal.capabilities.tables``) reads
these without importing the D3 generator (``CRYSTALOptToD3``, which loads numpy, scipy and seekpath);
``CRYSTALOptToD3`` re-exports the three names."""
from typing import Optional

# What properties can do with a two-component (2c-SCF) wavefunction. The
# CRYSTAL23 manual, sec. 6.4 (p. 183), lists the properties keywords the 2c
# implementation supports: NEWK, BAND, ECHG, ECH3, PPAN, PROPS2COMP, ANBD,
# BWIDTH, DOSS and TOPO (and auxiliary ones), and p. 166 says "Any feature not
# explicitly mentionned in this chapter is not supported" in 2c. BOLTZTRA
# (TRANSPORT) and POT3/POTC (POTENTIAL) are not in the list.
TWO_COMPONENT_D3_TYPES = {"BAND", "DOSS", "CHARGE", "ECH3", "ECHG"}

# COOP/COHP (bonding populations) for a molecule: measured on HPCC, CRYSTAL23 stops the run after NEWK with
# "DOSS CALCULATION REQUEST FOR MOLECULE - FORBIDDEN".
COOP_MOLECULE_REASON = (
    "CRYSTAL computes the bonding populations as it computes the density of states (CRYSTAL23 manual, COOP/COHP, "
    "p. 321: \"As with the calculation of the density of states\"; DOSS, p. 320: \"do not run for molecules\") "
    "and stops a molecule's run with \"DOSS CALCULATION REQUEST FOR MOLECULE - FORBIDDEN\"")

# Properties CRYSTAL computes for periodic systems only. CRYSTAL23 manual: BAND "does not run
# for molecules!! (0D)" (p.309), DOSS "do not run for molecules!" (p.320); BOLTZTRA's transport
# coefficients come from the band structure; COOP/COHP are computed as DOSS is (p.321). ECH3/POT3 (CHARGE,
# POTENTIAL) work for molecules.
PERIODIC_ONLY = {
    "BAND": "a molecule has no band structure (CRYSTAL23 manual, BAND: \"does not run for molecules\")",
    "DOSS": "CRYSTAL computes no density of states for a molecule (CRYSTAL23 manual, DOSS: \"do not run for molecules\")",
    "TRANSPORT": "BOLTZTRA's transport coefficients come from the band structure, which a molecule does not have",
    "COOP": COOP_MOLECULE_REASON,
    # measured on HPCC: from a molecule XFAC gives F(000) alone, the electron count
    "XFAC": "the structure factors are those of a crystalline system over its reciprocal lattice vectors "
            "(CRYSTAL23 manual, XFAC, p. 357), and from a molecule CRYSTAL computes F(000) alone",
}


def molecule_refusal(calc_type: str, dimensionality: int) -> Optional[str]:
    """Why ``calc_type`` cannot be set up from a molecule (dimensionality 0), or None."""
    reason = PERIODIC_ONLY.get(calc_type)
    if dimensionality != 0 or reason is None:
        return None
    return (f"{calc_type} requires a periodic structure, and this output is a molecule (MOLECULE): "
            f"{reason}. No D3 file was written; CHARGE and POTENTIAL work for molecules.")
