"""Read what a defect analysis needs from CRYSTAL23 outputs and POTC.DAT files.

Private to mace.defects. The Mulliken parsing here duplicates what the
charged-systems work reads; the two are to be unified later.

Facts this module relies on (measured on CRYSTAL23):

* DOPING prints no message, and the header "N. OF ELECTRONS PER CELL" still
  shows the count BEFORE doping. The real count is the Mulliken
  "NO. OF ELECTRONS" line (ALPHA+BETA block, printed with PPAN). The header
  alone is never taken as the count: the spheropole offset uses header + DOPING.
* The dielectric tensors of CPHF ('DIELECTRIC TENSOR', principal axes) and of
  FREQCALC INTENS INTCPHF (the vibrational static contribution as well).
* POTC.DAT (``POTC / 0 0 0``): point index, x y z in bohr, V0, field
  components; atomic units, 6 significant figures. The planar average
  (``POTC / 2 41 0``) is an XMGR text file with ``#`` and ``@`` lines.

The '== SCF ENDED ... E(AU)' value leaves out the D3 dispersion and gCP terms
that -D3 and 3c methods print after the SCF ("D3 DISPERSION ENERGY (AU)",
"GCP ENERGY (AU)"), and the short-range basis term of HF-3c and HFsol-3c
("SRB ENERGY (AU)"). A vacancy or interstitial cell has one atom fewer or more
than the pristine cell, so those terms do not cancel in a formation energy:
the energy used is SCF + D3 + gCP + SRB. In all 340 dispersion outputs of the
test corpus this sum equals CRYSTAL's own 'TOTAL ENERGY + DISP (+ GCP) (AU)'
line to 1e-8 Ha, and the terms always follow the last SCF; for HF-3c the line
is 'TOTAL ENERGY + HF-3c(v) (AU)'. B97-3c prints no SRB line: its SRB term is
inside the gCP line.

A relaxed cell (a geometry optimization) gives the energy of its "OPT END" line,
which holds these terms already. One that did not converge, or was cut, gives
none.
"""

import re
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

# CYCLES is *** past 999 cycles (ruling A9: the count is unknown, flagged as an overflow)
_SCF_END = re.compile(r"== SCF ENDED - (.*?)\s+E\(AU\)\s+(\S+)\s+CYCLES\s+(\d+|\*+)")
_MULL = re.compile(r"MULLIKEN POPULATION ANALYSIS - NO\. OF ELECTRONS\s+(\S+)")
_ATOM_ROW = re.compile(r"^\s*(\d+)\s+([A-Za-z]{1,2})\s+(\d+)\s+(-?\d+\.\d+)")
_CONT_ROW = re.compile(r"^\s+-?\d+\.\d+(\s+-?\d+\.\d+)*\s*$")
_D3 = re.compile(r"D3 DISPERSION ENERGY \(AU\)\s+(\S+)")
_GCP = re.compile(r"GCP ENERGY \(AU\)\s+(\S+)")
_SRB = re.compile(r"SRB ENERGY \(AU\)\s+(\S+)")
_OPT_POINT = re.compile(r"OPTIMIZATION - POINT\s+(\d+)")
_OPT_END = re.compile(r"OPT END - (\w+)[^\n]*?E\(AU\):\s*(\S+)")
_POINT_ENERGY = re.compile(r"TOTAL ENERGY\((?:DFT|HF)\)\(AU\)")
_SMEAR_E0 = re.compile(r"\(E\(T\)\+F\(T\)\)/2\s+\(E0\)\s+(\S+)")
_TOP = re.compile(r"TOP OF VALENCE BANDS -\s+BAND\s+(\d+);\s+K\s+(\d+);\s+EIG\s+(\S+)")
_BOTTOM = re.compile(r"BOTTOM OF VIRTUAL BANDS -\s+BAND\s+(\d+);\s+K\s+(\d+);\s+EIG\s+(\S+)")


def scf_energy(text: str) -> Tuple[Optional[float], str]:
    """(E in Ha, "") for an SCF converged on energy, else (None, reason). With SMEAR it is E0, which the final
    energy of an optimization ("OPT END") is too; the "SCF ENDED" line holds E."""
    found = None
    for found in _SCF_END.finditer(text):
        pass
    if found is None:
        if "TOO MANY CYCLES" in text:
            return None, "SCF not converged (TOO MANY CYCLES)"
        return None, "no '== SCF ENDED' line (still running, or failed)"
    status = found.group(1)
    if "TOO MANY CYCLES" in status or "CONVERGENCE ON ENERGY" not in status:
        return None, f"SCF ended without convergence ({status.strip()})"
    e0 = _SMEAR_E0.search(text, found.end())
    return float((e0 or found).group(1 if e0 else 2)), ""


def optimization(text: str) -> Optional[Tuple[Optional[float], str]]:
    """(the "OPT END" energy in Ha, "") of a geometry optimization that converged, (None, reason) of one that did not
    or was cut, None for any other output. That energy is the final geometry's, with every correction term. An output
    whose last SCF follows the "OPT END" line (another run in the same file) is not read as an optimization."""
    points = list(_OPT_POINT.finditer(text))
    done = [m.group(1) for m in points if _POINT_ENERGY.search(text, m.end())]
    if not done:
        return None
    end = None
    for end in _OPT_END.finditer(text):
        pass
    if end is None or end.start() < points[-1].start():
        return None, f"unfinished: no OPT END line after point {done[-1]}"
    if _SCF_END.search(text, end.end()):
        return None
    if end.group(1) != "CONVERGED":
        return None, f"geometry optimization not converged (OPT END - {end.group(1)})"
    return float(end.group(2)), ""


def _after_last_scf(pattern, text: str) -> Optional[float]:
    """The last value ``pattern`` finds after the last '== SCF ENDED' line; None when it finds none.
    An optimization prints that line for its first point only (a restarted one for none) and the correction
    terms again for its final geometry, whose energy ``total_energy`` gives."""
    found = None
    for found in _SCF_END.finditer(text):
        pass
    if found is None and optimization(text) is None:
        return None
    values = pattern.findall(text, found.end() if found else 0)
    return float(values[-1]) if values else None


def dispersion_terms(text: str) -> Tuple[Optional[float], Optional[float]]:
    """(D3, gCP) in Ha printed after the last '== SCF ENDED' line; None where absent."""
    return _after_last_scf(_D3, text), _after_last_scf(_GCP, text)


def srb_term(text: str) -> Optional[float]:
    """The short-range basis term in Ha printed after the last '== SCF ENDED' line (HF-3c, HFsol-3c); None where
    absent."""
    return _after_last_scf(_SRB, text)


def total_energy(text: str) -> Tuple[Optional[float], str, Optional[float], Optional[float]]:
    """(SCF + D3 + gCP + SRB in Ha, reason, D3, gCP); the energy is None with a reason when unusable.
    ``srb_term`` gives the SRB part alone. A geometry optimization gives its "OPT END" energy, which holds them."""
    opt = optimization(text)
    e, reason = scf_energy(text)
    if opt is not None and (e is not None or not _SCF_END.search(text)):
        e, reason = opt
    if e is None:
        return None, reason, None, None
    d3, gcp = dispersion_terms(text)
    if opt is not None:
        return e, "", d3, gcp
    srb = srb_term(text)
    if d3 is None and gcp is None and srb is None and any(p.search(text) for p in (_D3, _GCP, _SRB)):
        return None, ("D3/gCP terms are printed for an earlier SCF but not after the last one: "
                      "the final total energy is unknown"), None, None
    return e + (d3 or 0.0) + (gcp or 0.0) + (srb or 0.0), "", d3, gcp


def scf_cycles(text: str) -> Optional[int]:
    """Number of SCF cycles on the last '== SCF ENDED' line; None when CRYSTAL
    printed ``CYCLES ***`` (more than 999: see ``scf_cycles_overflow``)."""
    found = None
    for found in _SCF_END.finditer(text):
        pass
    return int(found.group(3)) if found and found.group(3).isdigit() else None


def scf_cycles_overflow(text: str) -> bool:
    """True when the last '== SCF ENDED' line prints ``CYCLES ***``."""
    found = None
    for found in _SCF_END.finditer(text):
        pass
    return bool(found) and found.group(3).startswith("*")


def header_electrons(text: str) -> Optional[int]:
    """'N. OF ELECTRONS PER CELL' - the count BEFORE DOPING (measured on CRYSTAL23)."""
    m = None
    for m in re.finditer(r"N\. OF ELECTRONS PER CELL\s+(\d+)", text):
        pass
    return int(m.group(1)) if m else None


@dataclass
class Mulliken:
    total: float
    atoms: List[Tuple[int, str, int, float]]   # (label, symbol, Z, population)

    def charge(self, label: int) -> Optional[float]:
        """Net charge Z - population (ghost XX rows: -population)."""
        for lab, _, z, pop in self.atoms:
            if lab == label:
                return z - pop
        return None

    def population(self, label: int) -> Optional[float]:
        for lab, _, _, pop in self.atoms:
            if lab == label:
                return pop
        return None


def _mulliken_block(lines: List[str], start: int) -> Optional[Mulliken]:
    m = _MULL.search(lines[start])
    if not m:
        return None
    atoms = []
    started = False
    for line in lines[start + 1:]:
        a = _ATOM_ROW.match(line)
        if a:
            started = True
            atoms.append((int(a.group(1)), a.group(2).upper(), int(a.group(3)), float(a.group(4))))
            continue
        if not line.strip() or (started and _CONT_ROW.match(line)) or "ATOM" in line and not started:
            continue
        if started:
            break
    return Mulliken(float(m.group(1)), atoms)


def _blocks(text: str, title: str) -> List[Mulliken]:
    lines = text.splitlines()
    out = []
    for i, line in enumerate(lines):
        if title in line and i + 1 < len(lines) and _MULL.search(lines[i + 1]):
            blk = _mulliken_block(lines, i + 1)
            if blk:
                out.append(blk)
    return out


def mulliken(text: str) -> Optional[Mulliken]:
    """The last ALPHA+BETA Mulliken block (ghost XX rows included)."""
    blocks = _blocks(text, "ALPHA+BETA ELECTRONS")
    return blocks[-1] if blocks else None


def mulliken_spin(text: str) -> Optional[Mulliken]:
    """The last ALPHA-BETA Mulliken block; its total is the cell's net spin."""
    blocks = _blocks(text, "ALPHA-BETA ELECTRONS")
    return blocks[-1] if blocks else None


def electron_count(text: str) -> Optional[float]:
    """Electrons in the cell from the Mulliken 'NO. OF ELECTRONS' line (after DOPING)."""
    m = mulliken(text)
    return m.total if m else None


@dataclass
class BandEdges:
    vbm: Optional[float] = None          # Ha
    cbm: Optional[float] = None
    vbm_band: Optional[int] = None
    vbm_k: Optional[int] = None
    cbm_band: Optional[int] = None
    cbm_k: Optional[int] = None

    @property
    def gap(self) -> Optional[float]:
        if self.vbm is None or self.cbm is None:
            return None
        return self.cbm - self.vbm


def band_edges(text: str) -> BandEdges:
    """Top of the valence bands and bottom of the virtual bands of the last SCF cycle printed.

    Several TOP lines can appear in one cycle (alpha and beta for spin
    outputs, or different k points); the highest VBM and the lowest CBM are
    taken, with their band and k index.
    """
    lines = text.splitlines()
    last = None
    for i, line in enumerate(lines):
        if _TOP.search(line):
            last = i
    if last is None:
        return BandEdges()
    start = last
    while start > 0 and "TTTTTTTTTT" not in lines[start - 1]:
        start -= 1
    end = last
    while end + 1 < len(lines) and "TTTTTTTTTT" not in lines[end + 1]:
        end += 1
    edges = BandEdges()
    for line in lines[start:end + 1]:
        t = _TOP.search(line)
        if t:
            e = float(t.group(3))
            if edges.vbm is None or e > edges.vbm:
                edges.vbm, edges.vbm_band, edges.vbm_k = e, int(t.group(1)), int(t.group(2))
        b = _BOTTOM.search(line)
        if b:
            e = float(b.group(3))
            if edges.cbm is None or e < edges.cbm:
                edges.cbm, edges.cbm_band, edges.cbm_k = e, int(b.group(1)), int(b.group(2))
    return edges


def efermi(text: str) -> Optional[float]:
    """The last 'EFERMI(AU)' value (conducting / fractionally occupied states)."""
    m = None
    for m in re.finditer(r"EFERMI\(AU\)\s+(\S+)", text):
        pass
    return float(m.group(1)) if m else None


def spheropole(text: str) -> Optional[float]:
    """The last '::: EXT EL-SPHEROPOLE' energy term (Ha)."""
    m = None
    for m in re.finditer(r"::: EXT EL-SPHEROPOLE\s+(\S+)", text):
        pass
    return float(m.group(1)) if m else None


_DIELECTRIC = re.compile(r"DIELECTRIC TENSOR\s*\n\s*TENSOR IN PRINCIPAL AXES SYSTEM\s*\n"
                         r"\s*AA\s+(\S+)\s+BB\s+(\S+)\s+CC\s+(\S+)")
_VIB_SUM = re.compile(r"SUM TENSOR OF THE VIBRATIONAL CONTRIBUTIONS TO THE STATIC DIELECTRIC\s+TENSOR\s*\n"
                      r"((?:\s*-?\d+\.\d+\s+-?\d+\.\d+\s+-?\d+\.\d+\s*\n){3})")


@dataclass
class Dielectric:
    """Dielectric data of a CPHF or FREQCALC INTCPHF output."""
    electronic: Optional[Tuple[float, float, float]] = None   # principal values of eps_inf
    vibrational: Optional[List[List[float]]] = None            # ionic contribution (3x3)

    @property
    def eps_inf(self) -> Optional[float]:
        """Isotropic average of the electronic (clamped-ion) tensor."""
        return sum(self.electronic) / 3.0 if self.electronic else None

    @property
    def eps_0(self) -> Optional[float]:
        """eps_inf plus the isotropic average of the vibrational contributions."""
        if self.eps_inf is None or self.vibrational is None:
            return None
        return self.eps_inf + sum(self.vibrational[i][i] for i in range(3)) / 3.0

    @property
    def anisotropy(self) -> Optional[float]:
        """(max - min) / mean of the electronic principal values."""
        if not self.electronic:
            return None
        return (max(self.electronic) - min(self.electronic)) / self.eps_inf


def dielectric(text: str) -> Dielectric:
    """The last 'DIELECTRIC TENSOR' (principal axes) printed by CPHF, and the
    'SUM TENSOR OF THE VIBRATIONAL CONTRIBUTIONS TO THE STATIC DIELECTRIC TENSOR'
    printed by FREQCALC with INTENS + INTCPHF (both checked on CRYSTAL23 MgO
    outputs: 2.865 and 6.477)."""
    d = Dielectric()
    m = None
    for m in _DIELECTRIC.finditer(text):
        pass
    if m:
        d.electronic = tuple(float(x) for x in m.groups())
    v = None
    for v in _VIB_SUM.finditer(text):
        pass
    if v:
        d.vibrational = [[float(x) for x in row.split()] for row in v.group(1).strip().splitlines()]
    return d


@dataclass
class OutputSummary:
    name: str
    energy: Optional[float] = None       # SCF + D3 + gCP + SRB (Ha): what formation energies use
    reason: str = ""
    cycles: Optional[int] = None
    cycles_overflow: bool = False        # CYCLES *** (more than 999): cycles unknown
    electrons: Optional[float] = None
    header_electrons: Optional[int] = None
    spin: Optional[float] = None
    edges: BandEdges = field(default_factory=BandEdges)
    efermi: Optional[float] = None
    spheropole: Optional[float] = None
    mulliken: Optional[Mulliken] = None
    mulliken_spin: Optional[Mulliken] = None
    scf_energy: Optional[float] = None   # the '== SCF ENDED' E(AU) alone
    d3: Optional[float] = None
    gcp: Optional[float] = None
    srb: Optional[float] = None
    optimized: bool = False              # a geometry optimization: the energy is its final geometry's

    @property
    def energy_terms(self) -> str:
        """Which terms ``energy`` holds: 'SCF', 'SCF + D3', 'SCF + D3 + gCP' or 'SCF + D3 + gCP + SRB'."""
        return " + ".join(["SCF"] + [name for name, term in (("D3", self.d3), ("gCP", self.gcp), ("SRB", self.srb))
                                     if term is not None])


def summarize(name: str, text: str) -> OutputSummary:
    e, reason, d3, gcp = total_energy(text)
    srb = srb_term(text) if e is not None else None
    optimized = optimization(text) is not None
    plain = e - sum(x or 0.0 for x in (d3, gcp, srb)) if optimized and e is not None else scf_energy(text)[0]
    mul = mulliken(text)
    spin = mulliken_spin(text)
    return OutputSummary(name=name, energy=e, reason=reason, cycles=scf_cycles(text),
                         cycles_overflow=scf_cycles_overflow(text),
                         electrons=mul.total if mul else None,
                         header_electrons=header_electrons(text),
                         spin=spin.total if spin else None, edges=band_edges(text),
                         efermi=efermi(text), spheropole=spheropole(text),
                         mulliken=mul, mulliken_spin=spin, scf_energy=plain,
                         d3=d3, gcp=gcp, srb=srb, optimized=optimized)


# ---------------------------------------------------------------------------
# POTC.DAT
# ---------------------------------------------------------------------------

def read_potc_atoms(text: str) -> List[Tuple[int, Tuple[float, float, float], float]]:
    """POTC / 0 0 0: [(point, (x, y, z) bohr, V0 au)]."""
    out = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            idx = int(parts[0])
            xyz = (float(parts[1]), float(parts[2]), float(parts[3]))
            v = float(parts[4])
        except ValueError:
            continue
        out.append((idx, xyz, v))
    return out


def read_potc_planar(text: str) -> List[Tuple[float, float]]:
    """POTC / 2 41 0: [(z bohr, V au)] from the XMGR text, '#' and '@' lines skipped."""
    out = []
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#") or s.startswith("@"):
            continue
        parts = s.split()
        try:
            out.append((float(parts[0]), float(parts[1])))
        except (ValueError, IndexError):
            continue
    return out
