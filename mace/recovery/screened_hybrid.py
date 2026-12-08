"""The HSE-type screened-hybrid crash on odd-electron open-shell systems.

Measured on HPCC (CRYSTAL/23-intel-2023a, 2026-10-01/02): HSEsol-3c, HSE06
and HSEsol (HJS screened exchange) crash on any odd-electron open-shell
system, charged or not, as a molecule (0D) and in a 3D box alike: "DIIS TEST:
NaN" at SCF cycle 1-3, then every rank dies with a segfault, a malloc assert
or SIGKILL ("KILLED BY SIGNAL: 11 / 6 / 9"). The same decks with PBE0 or
PBEsol0 converged. Those signal lines read as an out-of-memory crash, but a
memory bump cannot help, and MACE never changes the functional itself - so
the run is reported as this error and left for the user to decide.

The same crash on an even electron count, measured on HPCC (CRYSTAL/23,
2026-12-03): a ferromagnetic CrI3 layer (198 electrons, a net spin of 6) at
HSEsol-3c printed "DIIS TEST: NaN" at SCF cycle 5, then one rank segfaulted
and the others were killed by signal 9, with or without SPINLOCK. The same
deck converged at PBEsol0-3c, and the antiferromagnetic start (net spin 0)
converged at HSEsol-3c. high_spin_crash reports such a run as its own error.
"""
import re
from typing import Optional

ERROR_TYPE = "screened_hybrid_odd_error"

_ELECTRONS = re.compile(r"N\. OF ELECTRONS PER CELL\s+(\d+)")
_FUNCTIONAL = re.compile(r"\(EXCHANGE\)\[CORRELATION\] FUNCTIONAL:\((HSE[^ )]*)", re.IGNORECASE)
_HJS = re.compile(r"\*\*\*\* RDDFTP \*\*\*\* (HSE\S*)-HJS ACTIVE", re.IGNORECASE)
_NAN = re.compile(r"DIIS TEST:\s+NaN", re.IGNORECASE)
_KILLED = re.compile(r"KILLED BY SIGNAL|Segmentation fault|malloc", re.IGNORECASE)


def odd_electron_crash(content: str) -> Optional[str]:
    """Why this .out is the screened-hybrid odd-electron crash, or None.

    All of: an HSE-type functional, an unrestricted open-shell SCF, an odd
    electron count, and an SCF that blew up (DIIS NaN) or ranks killed by a
    signal - and no finished run.
    """
    if "TOTAL CPU TIME" in content or "OPT END" in content:
        return None
    if "UNRESTRICTED OPEN SHELL" not in content:
        return None
    m = _ELECTRONS.search(content)
    if not m or int(m.group(1)) % 2 == 0:
        return None
    f = _HJS.search(content) or _FUNCTIONAL.search(content)
    if not f:
        return None
    if not (_NAN.search(content) or _KILLED.search(content)):
        return None
    functional = f.group(1)
    return (f"{functional} (HSE-type screened hybrid) on an odd-electron ({m.group(1)}) open-shell "
            "system: the SCF blew up (DIIS NaN) and the ranks crashed. On CRYSTAL23 HSEsol-3c, HSE06 "
            "and HSEsol crashed this way on every odd-electron open-shell system measured, 0D and "
            "3D, while PBE0 and PBEsol0 converged. More memory does not help, so MACE does not "
            "resubmit it and keeps the functional as asked; choosing PBE0 or PBEsol0 is up to you")


SPIN_ERROR_TYPE = "screened_hybrid_spin_error"

_SPIN = re.compile(r"SUMMED SPIN DENSITY\s+(-?\d+\.\d+)")


def high_spin_crash(content: str) -> Optional[str]:
    """Why this .out is the screened-hybrid crash of a high-spin, even-electron state, or None.

    All of: no finished run, an unrestricted open-shell SCF, an even electron
    count (an odd one is odd_electron_crash's), an HSE-type functional, a DIIS
    NaN line with a killed, segfaulted or malloc-failed rank after it, and a
    summed spin density of magnitude 1 or more in the last SCF cycle before
    the NaN line.
    """
    if "TOTAL CPU TIME" in content or "OPT END" in content:
        return None
    if "UNRESTRICTED OPEN SHELL" not in content:
        return None
    m = _ELECTRONS.search(content)
    if not m or int(m.group(1)) % 2 == 1:
        return None
    f = _HJS.search(content) or _FUNCTIONAL.search(content)
    if not f:
        return None
    nan = _NAN.search(content)
    if not nan or not _KILLED.search(content, nan.end()):
        return None
    spins = _SPIN.findall(content, 0, nan.start())
    if not spins:
        return None
    spin = float(spins[-1])
    if abs(spin) < 1.0:
        return None
    if spin > 0 and abs(spin - round(spin)) < 1e-6:
        state = f"{spin:g} more alpha than beta electrons"
    else:
        state = f"a net spin of {spin:g}"
    return (f"{f.group(1)} (HSE-type screened hybrid) on an open-shell state with {state} ({m.group(1)} "
            "electrons): the SCF blew up (DIIS NaN) and the ranks crashed. On CRYSTAL23 a ferromagnetic "
            "CrI3 layer crashed this way at HSEsol-3c, with or without a spin lock, while the same deck "
            "converged at PBEsol0-3c. More memory does not help, so MACE does not resubmit it and keeps "
            "the functional as asked; choosing a global hybrid such as PBE0 or PBEsol0 is up to you")
