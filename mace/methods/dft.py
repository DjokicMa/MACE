"""DFT and Hartree-Fock method descriptors: a read-only view of ``Crystal_d12/d12_constants.py``.

One ``MethodDescriptor`` per name of ``FUNCTIONAL_CATEGORIES`` (spelling kept, matched case-insensitively), and
the few QE-only functionals (``QE_ONLY``), which ``descriptor()`` finds but ``descriptors()`` does not list.
Nothing here changes a source table; ``d12_constants`` is imported on first use (it imports only stdlib).
Module-level imports: stdlib and ``mace.core`` only (no ``mace.methods`` sibling).
"""
import functools
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

from mace.core.methods import MethodDescriptor

SOURCE = "d12_constants"

# Rung by category key (CORE 8.3): LDA, GGA, HYBRID -> "hybrid"; MGGA is split below (ORCH decision 5:
# a meta-GGA hybrid is rung "hybrid", there is no sub-rung); 3C -> the rung of its base; HF -> class "hf".
_RUNG_BY_CATEGORY = {"LDA": "LDA", "GGA": "GGA", "HYBRID": "hybrid"}

# The five local meta-GGAs (rung "meta-GGA"), each with its descriptions entry.
MGGA_LOCAL = (
    "SCAN",     # Strongly Constrained and Appropriately Normed
    "r2SCAN",   # Regularized SCAN with improved numerical stability
    "M06L",     # Local meta-GGA for main-group thermochemistry
    "revM06L",  # Revised M06L with improved performance
    "MN15L",    # Minnesota 2015 local functional
)

# The 16 hybrid meta-GGAs (rung "hybrid"), each with the "% HF" its descriptions entry quotes.
MGGA_HYBRID = (
    "SCAN0",    # SCAN hybrid (25% HF)
    "r2SCANh",  # r2SCAN hybrid (10% HF)
    "r2SCAN0",  # r2SCAN hybrid (25% HF)
    "r2SCAN50",  # r2SCAN hybrid (50% HF)
    "M05",      # Minnesota 2005 hybrid (28% HF)
    "M052X",    # M05 with doubled HF exchange (56% HF)
    "M06",      # Minnesota 2006 hybrid (27% HF)
    "M062X",    # M06 with doubled HF exchange (54% HF)
    "M06HF",    # Full HF exchange meta-GGA (100% HF)
    "revM06",   # Revised M06 (40.41% HF)
    "MN15",     # Minnesota 2015 hybrid (44% HF)
    "B1B95",    # One-parameter hybrid with Becke95 correlation (28% HF)
    "mPW1B95",  # Modified PW91 with B95 correlation (31% HF)
    "mPW1B1K",  # Modified PW91 with B95 correlation (44% HF)
    "PW6B95",   # 6-parameter functional (28% HF)
    "PWB6K",    # 6-parameter functional for kinetics (46% HF)
)

# The damping of a "-D3" keyword. CRYSTAL23 manual sec. 5.1 (p. 150): "By default, the D3 correction includes a
# damped (BJ damping) atom-atom pairwise term". P2-E's CRYSTAL caps.dispersion must use this same name.
D3_DEFAULT = "D3BJ"

# The 3c composites: name -> (base functional, dispersion, other corrections). Manual sec. 5.3-5.4 (pp. 158-164):
#   PBEH3C    5.3.2 (pp. 159-160): PBEh/def2-mSVP + D3 + gCP; "D3 ... rational Becke-Johnson damping" (p. 160)
#   HSE3C     5.3.3 (pp. 160-161): HSE/def2-mSVP + D3 + gCP, screened-exchange variant of PBEh-3c; BJ (p. 161)
#   B973C     5.3.4 (p. 161): B97/mTZVP + D3 + SRB, "the semi-empirical gCP scheme is not needed"; BJ (p. 161)
#   HF3C      5.3.1 (p. 158): HF/MINIX + D3 + gCP + SRB; the D3 is sec. 5.1's default (p. 150): BJ damping, no
#             three-body term. CRYSTAL23 prints "DFT-D V3(BJ)", s8 0.8777, a1 0.4171, a2 2.9149 and no E6(ABC)
#             (MgO, VER-W10 verw10_a_mgo_HF3C.out:574-580)
#   HFSOL3C   5.4.1 (p. 162): HF/SOLMINIX + D3 + gCP + SRB; the same sec. 5.1 D3(BJ), two-body ("DFT-D V3(BJ)",
#             s8 0.2370, no E6(ABC); verw10_a_mgo_HFSOL3C.out:555-559)
#   PBESOL03C 5.4.2 (p. 163): PBEsol0/sol-def2-mSVP + D3 + gCP; BJ
#   HSESOL3C  5.4.3 (pp. 163-164): HSEsol/sol-def2-mSVP + D3 + gCP; BJ (p. 164)
# The five DFT composites' D3 also "includes per default the three-body Axilrod-Teller-Muto term" (pp. 160, 161,
# 163, 164; CRYSTAL prints it as E6(ABC)), so their name is "D3BJ-3B": BJ damping plus the three-body term
# (audit M1; mace.core.methods.dispersion_family gives "D3" for both names). HF3C and HFSOL3C keep "D3BJ".
COMPOSITES_3C: Dict[str, Tuple[str, str, Tuple[str, ...]]] = {
    "PBEH3C": ("PBE0", "D3BJ-3B", ("gCP",)),
    "HSE3C": ("HSE06", "D3BJ-3B", ("gCP",)),
    "B973C": ("B97", "D3BJ-3B", ("SRB",)),
    "PBESOL03C": ("PBESOL0", "D3BJ-3B", ("gCP",)),
    "HSESOL3C": ("HSEsol", "D3BJ-3B", ("gCP",)),
    "HF3C": ("RHF", "D3BJ", ("gCP", "SRB")),
    "HFSOL3C": ("RHF", "D3BJ", ("gCP", "SRB")),
}

# The functionals MACE runs in Quantum ESPRESSO: MACE name (canonical, as FUNCTIONAL_CATEGORIES spells it) ->
# pw.x input_dft (XClib/qe_dft_list.f90@qe-7.4.1: 'PBE' :96, 'PBESOL' :116). QE's capability record and option
# catalog read the keys as written (no descriptor() call at record time, QE.md Q18); PQ-B writes input_dft only
# when it differs from the pseudopotential family's functional (QE.md D14). Every other row ran in pw.x 7.4.1 in
# PQ-H0 (QE.md Q8 "Every row needs a PQ-H0 run before it is offered"): the spelling of PQ_H0_REPORT.md §8's table
# (:255-267) and the fixture of that run; the libxc names stay gated by capabilities.LIBXC_FUNCTIONALS (QC3).
QE_INPUT_DFT: Dict[str, str] = {
    "PBE": "PBE",
    "PBESOL": "PBESOL",
    "HSE06": "HSE",              # PQ_H0_REPORT.md:236 (F6a, §7; F7 §6), F06a_diamond_hse06_k4.pwi:16 'HSE'
    "PBE0": "PBE0",              # PQ_H0_REPORT.md:265 (native), PQ-H0 raw F16_pbe0.pwi "input_dft = 'PBE0'"
    "B3LYP": "B3LYP",            # PQ_H0_REPORT.md:266 (native), F16_b3lyp_d3.pwo:28 "Exchange-correlation= B3LYP"
    # libxc HJS-PBEsol, ID 430 (libxc has no entry named HSEsol; QC1 provenance "HSEsol (libxc HJS-PBEsol, ID 430)"):
    "HSEsol": "XC-000I-000I-430L-000I-000I-000I",   # PQ_H0_REPORT.md:257, F16b_hsesol_libxc.pwi:16
    "PBESOL0": "XC-000I-000I-274L-000I-000I-000I",  # PQ_H0_REPORT.md:259 (libxc PBE_SOL0, ID 274), F16b's set
    "BLYP": "BLYP",              # PQ_H0_REPORT.md:261 (BLYP, native, D3 offered)
    "PWGGA": "PW91",             # PQ_H0_REPORT.md:262 (QE's PW91), F16_pw91_d3.pwo:28 "Exchange-correlation= PW91"
    "SCAN": "SCAN",              # PQ_H0_REPORT.md:267, F15_si_scan.pwo:28 "Exchange-correlation= SCAN"
    "r2SCAN": "R2SCAN",          # PQ_H0_REPORT.md:263 (libxc wrapper 497/498)
    "SCAN0": "SCAN0",            # PQ_H0_REPORT.md:264 (libxc 264/267, EXX 0.25)
    # PQ-B2c's dev-node probes (one Si SCF each, PASS; their session.log, cited per line below), promoted
    # by FIX-W17 (REV-W17 carried item 1). CRYSTAL's SOGGA keyword writes SOGGAXC = SOGGA exchange + PBE
    # correlation, QE's SOGGA is sla+pw+sox+pbc (qe_dft_list.f90:160):
    "SOGGA": "SOGGA",            # session.log:135 (Exchange-correlation= SOGGA ( 1 4 17 4 0 0 0), ! -16.53986107 Ry)
    # libxc GGA_X_WC 118 + GGA_C_PW91 134 = MACE's deck EXCHANGE WCGGA / CORRELAT PWGGA (QE's own WC uses PBE c):
    "WCGGA": "XC-000I-000I-118L-134L-000I-000I",    # session.log:139 (! -16.72113748 Ry)
    # libxc LDA_X 1 + LDA_C_VWN 7 (VWN5; CRYSTAL23 manual "VWN ... Also known as VWN5"):
    "SVWN": "XC-001L-007L-000I-000I-000I-000I",     # session.log:142 (! -16.70880743 Ry)
    # QE-only (no CRYSTAL keyword; their descriptors are QE_ONLY below), the nonlocal vdW-DF family:
    "vdW-DF": "VDW-DF",          # session.log:150 (funct.f90:409; ! -16.85625190 Ry)
    "vdW-DF2": "VDW-DF2",        # session.log:151 (funct.f90:413; ! -16.89194191 Ry)
    "vdW-DF-cx": "VDW-DF-CX",    # session.log:152 (funct.f90:449; ! -16.73835002 Ry)
    "optB88-vdW": "VDW-DF-OBK8",  # session.log:153 (funct.f90:437 "vdW-DF + optB88"; ! -16.82590637 Ry)
    "rVV10": "RVV10",            # session.log:154 (funct.f90:485; ! -16.75511355 Ry)
}

# The functionals MACE runs only in QE (no CRYSTAL keyword): the nonlocal vdW-DF family, rung GGA (a GGA plus a
# nonlocal correlation kernel; PQ-B2c §1.3). ``descriptor()`` finds them after FUNCTIONAL_CATEGORIES; they are not
# in ``descriptors()`` (CRYSTAL's tables and every CRYSTAL listing read that), and a CRYSTAL child drops them
# through the handoff ladder (PQ-B2c §1.6).
QE_ONLY_SOURCE = "qe_dft_list"
QE_ONLY: Dict[str, MethodDescriptor] = {
    n.upper(): MethodDescriptor("dft", n, rung="GGA", source=QE_ONLY_SOURCE)
    for n in ("vdW-DF", "vdW-DF2", "vdW-DF-cx", "optB88-vdW", "rVV10")}


@functools.lru_cache(maxsize=None)
def _d12():
    """``mace.codes.crystal.d12.d12_constants``, loaded as ``mace/workflow/spec.py`` ``_d12_constants()`` loads it."""
    from mace.codes.crystal.d12 import d12_constants
    return d12_constants


def _rung_of(category: str, name: str) -> Optional[str]:
    if category == "MGGA":
        if name in MGGA_LOCAL:
            return "meta-GGA"
        if name in MGGA_HYBRID:
            return "hybrid"
        raise ValueError("%s is in FUNCTIONAL_CATEGORIES['MGGA'] but in neither MGGA_LOCAL nor MGGA_HYBRID" % name)
    return _RUNG_BY_CATEGORY[category]


@functools.lru_cache(maxsize=None)
def _table() -> Dict[str, MethodDescriptor]:
    """Upper-case name -> descriptor, in ``FUNCTIONAL_CATEGORIES`` order."""
    d12 = _d12()
    out: Dict[str, MethodDescriptor] = {}
    for key, info in d12.FUNCTIONAL_CATEGORIES.items():
        for name in info["functionals"]:
            if key == "HF" and name not in COMPOSITES_3C:
                d = MethodDescriptor("hf", name, source=SOURCE)
            elif name in COMPOSITES_3C:
                base, dispersion, corrections = COMPOSITES_3C[name]
                basis = d12.required_basis_for(name)
                if key == "HF":
                    d = MethodDescriptor("hf", name, composite="3c", basis=basis, dispersion=dispersion,
                                         corrections=corrections, source=SOURCE)
                else:
                    d = MethodDescriptor("dft", name, rung=out[base.upper()].rung, composite="3c", basis=basis,
                                         dispersion=dispersion, corrections=corrections, source=SOURCE)
            else:
                d = MethodDescriptor("dft", name, rung=_rung_of(key, name), source=SOURCE)
            if name.upper() in out:
                raise ValueError("%s is in FUNCTIONAL_CATEGORIES twice" % name)
            out[name.upper()] = d
    missing = sorted(set(COMPOSITES_3C) - {d.name for d in out.values()})
    if missing:
        raise ValueError("COMPOSITES_3C names %s, which FUNCTIONAL_CATEGORIES lacks" % ", ".join(missing))
    return out


def descriptors() -> Tuple[MethodDescriptor, ...]:
    return tuple(_table().values())


def _split_d3(name: str) -> Tuple[str, bool]:
    raw = str(name).strip()
    if raw.upper().endswith("-D3"):
        return raw[:-3], True
    return raw, False


# CRYSTAL23's own "-D3" functionals: upper-case keyword -> (name, the functional whose rung it has, dispersion).
# wB97X-D3 is not wB97X plus D3(BJ): CRYSTAL23 runs DFT / wB97X-D3 / ENDDFT with "RANGE SEPARATION - OMEGA: 0.250"
# (plain wB97X: 0.300) and its D3 module prints DFT-D V3, s6 1.0000 s8 1.0000 rs6 1.2810 rs18 1.0940: zero damping,
# the published wB97X-D3 (simple-dftd3 [parameter.wb97x] d3.zero, doi 10.1021/ct300715s); VER-W10 sec. B, N2 with
# POB-TZVP-REV2. Any DFTD3 block on plain wB97X aborts, so "D3 on wB97X" stays refused (_functional_d3_ok's
# D3_FUNCTIONALS, the TUI, CRYSTAL's capability record, NewCifToD12).
NAMED_D3 = {"WB97X-D3": ("wB97X-D3", "wB97X", "D3ZERO")}


def descriptor(name) -> Optional[MethodDescriptor]:
    """The descriptor of a functional, case-insensitive; ``HSE06-D3`` gives ``HSE06`` with ``dispersion="D3BJ"``
    where MACE's own ``_functional_d3_ok`` holds, and ``wB97X-D3`` is its own functional (``NAMED_D3``); a QE-only
    name (``QE_ONLY``, never with ``-D3``) after the CRYSTAL tables. ``None`` for anything else; never raises."""
    if not isinstance(name, str) or not name.strip():
        return None
    named = NAMED_D3.get(name.strip().upper())
    if named is not None:
        own, like, dispersion = named
        return MethodDescriptor("dft", own, rung=_table()[like.upper()].rung, dispersion=dispersion, source=SOURCE)
    base, d3 = _split_d3(name)
    d = _table().get(base.upper())
    if d is None:
        return None if d3 else QE_ONLY.get(base.upper())
    if not d3:
        return d
    if d.composite is not None or not _d12()._functional_d3_ok(d.name):
        return None
    return MethodDescriptor(d.method_class, d.name, rung=d.rung, basis=d.basis, dispersion=D3_DEFAULT,
                            corrections=d.corrections, source=d.source)


def canonical_name(name) -> Optional[str]:
    """The ``FUNCTIONAL_CATEGORIES`` spelling (a valid ``-D3`` suffix is kept as ``-D3``; a ``NAMED_D3`` functional
    keeps its own name), else ``None``."""
    d = descriptor(name)
    if d is None:
        return None
    return d.name + ("-D3" if d.dispersion == D3_DEFAULT and d.composite is None else "")


def base_functional(name) -> Optional[str]:
    """The base functional of a 3c composite (``HSESOL3C`` -> ``HSEsol``), else ``None``."""
    d = descriptor(name)
    if d is None or d.composite is None:
        return None
    return COMPOSITES_3C[d.name][0]
