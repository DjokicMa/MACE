"""A trustworthy Fermi level for a run's band data.

CRYSTAL stores the Fermi energy in the wavefunction (fort.9). An SCF that
ends with its spins still locked (SPINLOCK n m with m larger than the
cycles it took, MACE's spin-polarized default for a closed-shell system)
never computes one ("SPIN LOCKING: NO ENERGY GAP COMPUTED"): the
wavefunction keeps the placeholder -1.0 Hartree, every properties run
prints it ("N. OF SCF CYCLES ... FERMI ENERGY -0.100E+01"), and a BAND run
without NEWK writes its BAND.DAT / fort.25 energies as E - (-1.0) with
"EFERMI -1.00000" (the example suite's diamond: a "direct 249 eV gap", the
band plot 27 eV off). A DOSS run recomputes E_F (its NEWK) and is right.

:func:`band_fermi` gives the Fermi level of a BAND.DAT or a BAND fort.25:
the file's own, or, when that is the placeholder, the top of the occupied
manifold of its bands. The occupied bands per spin are the run's electron
count (the Mulliken count, else the header's, as the BAND gap's
band_occupied_count reads it) split by its alpha - beta difference (the
summed spin density the properties run prints, the value SPINLOCK locked):
E_F is the highest of the occupied bands, and the run is refused (no number)
when an occupied band reaches above a virtual one (a metal: its Fermi level
needs CRYSTAL's, from a run whose spins are not locked, or NEWK). Every
reader of band energies (the extractor and its derived properties, the
effective masses, the GUI's band plot and mace plotting, the fort.25
conversion) takes the shift from here.

:func:`output_fermi` is the one reader of the Fermi energy a CRYSTAL output prints (the stored
fermi_energy_au, the GUI's E_F, ``CrystalRead.fermi``): the most precise value printed for the final
geometry, by the ordered table ``FERMI_ROWS``; a properties run whose header prints it to three digits
takes its parent SCF's (:func:`parent_scf_fermi`, note ``PARENT_NOTE``). A molecule's value is its HOMO (``Fermi.kind``,
:func:`fermi_label`). :func:`workflow_fermi` picks a workflow's trustworthy value: a BAND or DOSS
output's first, then an SP's, then an OPT's.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

#: what a wavefunction holds when its SCF computed no Fermi level (Hartree)
PLACEHOLDER_AU = -1.0

_SPIN_DENSITY = re.compile(r"SUMMED SPIN DENSITY\s+(-?\d+\.\d+)")
_LOCKED = re.compile(r"ALPHA-BETA ELECTRONS LOCKED TO\s+(-?\d+)")
_BAND_RANGE = re.compile(r"FROM BAND\s*(\d+)\s*TO BAND\s*(\d+)")
_DAT_EF = re.compile(r"^#\s*EFERMI\s*\(HARTREE\)\s*(-?\d+\.?\d*(?:[Ee][+-]?\d+)?)", re.M)


def is_placeholder(ef_au) -> bool:
    """CRYSTAL's "no Fermi level" value (-1.0 Hartree, printed -0.100E+01 or -1.00000)."""
    try:
        return ef_au is not None and abs(float(ef_au) - PLACEHOLDER_AU) < 5e-6
    except (TypeError, ValueError):
        return False


@dataclass(frozen=True)
class Fermi:
    """The Fermi level of a band file: ``value_au`` (None when it cannot be known), the
    file's own ``file_au``, whether it was derived from the bands, and why (``note``)."""
    value_au: Optional[float]
    file_au: Optional[float]
    derived: bool = False
    note: str = ""
    #: "homo" for a molecule (0D: the value is its highest occupied level), else "fermi" (output_fermi)
    kind: str = "fermi"

    @property
    def shift_au(self) -> float:
        """What to add to the file's E - E_F(file) to get E - E_F (0 when nothing is corrected)."""
        if self.value_au is None or self.file_au is None:
            return 0.0
        return float(self.file_au) - float(self.value_au)

    @property
    def known(self) -> bool:
        return self.value_au is not None


def scf_parent_of_band_output(output_file: Path) -> Optional[Path]:
    """The SCF .out a BAND .out was run from, when it sits beside it as <stem>.out."""
    stem = output_file.stem
    for suffix in ("_band", "_BAND", ".band", ".BAND"):
        if stem.endswith(suffix) and len(stem) > len(suffix):
            candidate = output_file.with_name(stem[:-len(suffix)] + ".out")
            if candidate.exists() and candidate != output_file:
                return candidate
    return None


def spin_occupations(content: str, output_file: Optional[Path] = None) -> Optional[Tuple[int, int]]:
    """(alpha, beta) electrons of the run whose output ``content`` is: its count as the BAND gap's
    band_occupied_count reads it (Mulliken, the SCF parent's, else the header), split by the
    alpha - beta difference (SPINLOCK's locked value, else the summed spin density the properties
    header prints, else 0). None when they are not whole numbers."""
    from mace.utils.ion_fragments import mulliken_electron_count
    count = mulliken_electron_count(content)
    if count is None and output_file is not None:
        parent = scf_parent_of_band_output(Path(output_file))
        if parent is not None:
            try:
                count = mulliken_electron_count(parent.read_text(errors="ignore"))
            except OSError:
                count = None
    if count is None:
        header = re.findall(r"N\.?\s*OF ELECTRONS PER CELL\s*(\d+)", content)
        if not header:
            return None
        count = float(header[-1])
    locked = _LOCKED.findall(content)
    spins = _SPIN_DENSITY.findall(content)
    diff = float(locked[-1]) if locked else float(spins[-1]) if spins else 0.0
    n, d = round(count), round(diff)
    if abs(count - n) > 1e-3 or abs(diff - d) > 1e-3 or (n + d) % 2:
        return None
    return (n + d) // 2, (n - d) // 2


def derive(blocks: Sequence[np.ndarray], occupations: Tuple[int, int], first_band: int = 1) \
        -> Tuple[Optional[float], str]:
    """(E_F, why) from band energies (``blocks``: one (k, bands) array per spin, any common
    reference; E_F is returned in it): the top of the occupied manifold, the occupied bands per
    spin from ``occupations`` (alpha, beta) less the bands below ``first_band``. None and why
    when it cannot be known (too few bands, or an occupied band above a virtual one: a metal)."""
    if not blocks:
        return None, "no band energies"
    nocc = list(occupations) if len(blocks) == 2 else [occupations[0]]
    if len(blocks) == 1 and occupations[0] != occupations[1]:
        return None, "a spin-polarized occupation on one spin channel"
    tops, bottoms = [], []
    for blk, n_s in zip(blocks, nocc):
        n = int(n_s) - (int(first_band or 1) - 1)
        if n < 1:
            if n_s:
                return None, f"the file starts at band {first_band}, above the occupied bands"
            continue
        if n > blk.shape[1]:
            return None, f"the file holds {blk.shape[1]} bands from band {first_band}, fewer than the occupied {n_s}"
        tops.append(float(blk[:, :n].max()))
        if n < blk.shape[1]:
            bottoms.append(float(blk[:, n:].min()))
    if not tops:
        return None, "no occupied band in the file"
    vbm = max(tops)
    if bottoms and min(bottoms) < vbm:
        return None, ("an occupied band reaches above a virtual one (a metal): its Fermi level is not the top "
                      "of the occupied bands")
    return vbm, ""


def _sibling_out(path: Path) -> Optional[Path]:
    """The BAND run's .out beside its BAND.DAT / fort.25 (<stem>.out)."""
    name = path.name
    for suffix in (".BAND.DAT", ".band.band.dat", "_band.dat", ".fort.25", ".f25"):
        if name.lower().endswith(suffix.lower()):
            cand = path.with_name(name[: -len(suffix)] + ".out")
            if cand.is_file():
                return cand
    cand = path.with_suffix(".out")
    return cand if cand.is_file() else None


def resolve(file_au: Optional[float], blocks: Sequence[np.ndarray], output_file: Optional[Path],
            content: Optional[str] = None) -> Fermi:
    """The Fermi level of band energies ``blocks`` written relative to ``file_au`` (E - file_au, in
    Hartree): ``file_au`` unless it is CRYSTAL's placeholder, else derived (see :func:`derive`)
    from the run's .out (``output_file`` / ``content``: its electron count, spin and band range)."""
    if not is_placeholder(file_au):
        return Fermi(file_au, file_au)
    if content is None and output_file is not None:
        try:
            content = Path(output_file).read_text(errors="replace")
        except OSError:
            content = None
    if not content:
        return Fermi(None, file_au, note="CRYSTAL wrote no Fermi level (-1.0, SPINLOCK) and the run's .out is "
                                         "not beside the band file: E_F is not known")
    occ = spin_occupations(content, output_file)
    if occ is None:
        return Fermi(None, file_au, note="CRYSTAL wrote no Fermi level (-1.0, SPINLOCK) and the electron count "
                                         "per spin is not known: E_F is not known")
    rng = _BAND_RANGE.search(content)
    first = int(rng.group(1)) if rng else 1
    top, why = derive(blocks, occ, first)
    if top is None:
        return Fermi(None, file_au, note=f"CRYSTAL wrote no Fermi level (-1.0, SPINLOCK) and {why}")
    value = float(file_au) + top
    return Fermi(value, file_au, derived=True,
                 note=f"E_F derived: CRYSTAL wrote none (-1.0: the SCF ended with its spins locked, SPINLOCK); "
                      f"the top of the occupied bands ({occ[0]} alpha, {occ[1]} beta electrons), "
                      f"{value:.6f} Ha")


# ------------------------------------------------------------------ a BAND.DAT
def read_band_dat(path) -> Tuple[Optional[float], List[np.ndarray]]:
    """(the file's EFERMI in Hartree, [one (k, bands) array of E - EFERMI per spin]) of a BAND.DAT."""
    from mace.utils.dat_text import read_text
    text = read_text(path)
    head = re.search(r"NKPT\s+(\d+)\s+NBND\s+(\d+)(?:\s+NSPIN\s+(\d+))?", text)
    ef = _DAT_EF.search(text)
    if not head:
        return (float(ef.group(1)) if ef else None), []
    nk, nb, ns = int(head.group(1)), int(head.group(2)), int(head.group(3) or 1)
    nums = []
    for line in text.splitlines():
        if line and line[0] not in "#@" and line.strip():
            nums.extend(line.split())
    want = nk * ns * (nb + 1)
    if len(nums) < want:
        return (float(ef.group(1)) if ef else None), []
    arr = np.asarray(nums[:want], float).reshape(nk * ns, nb + 1)[:, 1:]
    return (float(ef.group(1)) if ef else None), [arr[s * nk:(s + 1) * nk] for s in range(ns)]


@lru_cache(maxsize=16)
def _band_fermi(path: str, size: int, mtime_ns: int) -> Fermi:
    p = Path(path)
    if p.name.lower().endswith((".f25", "fort.25")):
        from mace.plotting import f25
        bl = [b for b in f25.read_blocks(p, ("BAND",), fermi=False) if b.kind == "BAND"]
        if not bl:
            return Fermi(None, None)
        bl, nspin, _ = f25.select_run(bl, -1, "electronic")
        nseg = len(bl) // max(nspin, 1)
        file_au = bl[0].ef
        if not is_placeholder(file_au):
            return Fermi(file_au, file_au)
        blocks = [np.vstack([np.asarray(b.values, float).reshape(b.ncol, b.nrow) - b.ef
                             for b in bl[s * nseg:(s + 1) * nseg]]) for s in range(nspin)]
    else:
        file_au, blocks = read_band_dat(p)
        if not is_placeholder(file_au):
            return Fermi(file_au, file_au)
    return resolve(file_au, blocks, _sibling_out(p))


def band_fermi(path) -> Fermi:
    """The Fermi level of a BAND.DAT or a BAND fort.25 (see the module docstring); cached per file."""
    p = Path(path)
    try:
        st = os.stat(p)
    except OSError:
        return Fermi(None, None)
    return _band_fermi(os.path.abspath(p), st.st_size, st.st_mtime_ns)


# ------------------------------------------------------------------ a run's Fermi energy
def run_fermi(output_file, printed_au) -> Fermi:
    """The Fermi energy of a run whose .out prints ``printed_au``: that value, unless it is CRYSTAL's
    placeholder; then its band file's derived one (a BAND run), the DOSS.DAT's (a DOSS run: its NEWK
    computes one), else none (the note says why)."""
    if not is_placeholder(printed_au):
        return Fermi(printed_au, printed_au)
    out = Path(output_file)
    stem = out.with_suffix("")
    for cand in (Path(f"{stem}.BAND.DAT"), out.with_name("BAND.DAT"), Path(f"{stem}.f25")):
        if cand.is_file():
            try:
                fl = band_fermi(cand)
            except Exception:           # an unreadable band file: the next one, else no value
                continue
            if fl.value_au is not None or fl.note:
                return fl
    for cand in (Path(f"{stem}.DOSS.DAT"), out.with_name("DOSS.DAT")):
        if cand.is_file():
            from mace.utils.dat_text import read_text
            try:
                found = _DAT_EF.findall(read_text(cand))
            except OSError:
                found = []
            if found and not is_placeholder(found[-1]):
                value = float(found[-1])
                return Fermi(value, printed_au, derived=True,
                             note=f"E_F from {cand.name} (the DOSS run computes it): the .out prints the "
                                  f"wavefunction's -1.0, an SCF that ended with its spins locked (SPINLOCK)")
    return Fermi(None, printed_au, note="CRYSTAL wrote no Fermi level (-1.0: the SCF ended with its spins locked, "
                                        "SPINLOCK) and the run has no band data to derive it from")


# ------------------------------------------------------------------ an SCF parent's Fermi energy
_TITLE = re.compile(r"^ (\S[^\n]*?)\s*\n CRYSTAL - (?:SCF|PROPERTIES) - TYPE OF CALCULATION", re.M)
#: how far from an SCF output its properties runs are looked for: its folder, and the folders beside
#: it and one level in (the example suite's <entry>/SP and <entry>/BAND, a workflow's step_NNN_SP/<m>
#: and step_NNN_DOSS/<m>)
_SIBLING_KINDS = (".DOSS.DAT", ".BAND.DAT")


def _title(text: str) -> Optional[str]:
    m = _TITLE.search(text or "")
    return m.group(1).strip() if m else None


def _base(stem: str) -> str:
    """The name opt2d3 gives an SCF output's decks (x_sp, x_opt -> x)."""
    for suffix in ("_sp", "_SP", "_opt", "_OPT", "_scf", "_SCF"):
        if stem.endswith(suffix) and len(stem) > len(suffix):
            return stem[:-len(suffix)]
    return stem


def sibling_property_runs(scf_out) -> List[Path]:
    """BAND.DAT / DOSS.DAT files of properties runs of this SCF: named after it (opt2d3's names) and
    run from a wavefunction with its title, in its folder or in the folders around it."""
    scf_out = Path(scf_out)
    try:
        title = _title(scf_out.read_text(errors="replace"))
    except OSError:
        return []
    if not title:
        return []
    names = {scf_out.stem, _base(scf_out.stem)}
    dirs = [scf_out.parent]
    up = scf_out.parent.parent
    try:
        for d in sorted(up.iterdir())[:200]:
            if d.is_dir() and d != scf_out.parent:
                dirs.append(d)
                dirs += [x for x in sorted(d.iterdir())[:200] if x.is_dir()]
    except OSError:
        pass
    found = []
    for d in dirs:
        for kind in _SIBLING_KINDS:
            for f in sorted(d.glob(f"*{kind}")):
                stem = f.name[: -len(kind)]
                if not any(stem.startswith(n + "_") or stem == n for n in names):
                    continue
                out = f.with_name(stem + ".out")
                try:
                    if out.is_file() and _title(out.read_text(errors="replace")) == title:
                        found.append(f)
                except OSError:
                    continue
    # a DOSS run first: its NEWK computes E_F; then a BAND run's derived one
    return sorted(set(found), key=lambda p: (not p.name.endswith(".DOSS.DAT"), str(p)))


def scf_fermi(scf_out, printed_au: Optional[float]) -> Fermi:
    """The Fermi energy (Hartree) of an SCF output for a properties deck's E_F-relative ranges (a DOSS
    window, TRANSPORT's chemical potentials): the one it prints unless that is missing or CRYSTAL's
    placeholder (an SCF that ended with its spins locked, SPINLOCK); then a properties run of the same
    SCF (a DOSS.DAT's E_F, else a BAND.DAT's, derived as band_fermi does); else none (the note says why)."""
    if printed_au is not None and not is_placeholder(printed_au):
        return Fermi(float(printed_au), float(printed_au))
    for f in sibling_property_runs(scf_out):
        if f.name.endswith(".DOSS.DAT"):
            from mace.utils.dat_text import read_text
            try:
                hits = _DAT_EF.findall(read_text(f))
            except OSError:
                continue
            if hits and not is_placeholder(hits[-1]):
                v = float(hits[-1])
                return Fermi(v, printed_au, derived=True, note=f"E_F from {f.name}, a DOSS run of this SCF")
        else:
            try:
                fl = band_fermi(f)
            except Exception:
                continue
            if fl.value_au is not None:
                return Fermi(fl.value_au, printed_au, derived=True,
                             note=f"E_F from {f.name}, a BAND run of this SCF ({fl.note or 'its own'})")
    try:
        locked = "SPIN LOCKING" in Path(scf_out).read_text(errors="replace")
    except OSError:
        locked = False
    why = ("the SCF ended with its spins locked (SPINLOCK), so CRYSTAL computed no Fermi level"
           if is_placeholder(printed_au) or locked else "")
    return Fermi(None, printed_au,
                 note=f"no trustworthy Fermi energy: {why or 'the output prints none'}, and no BAND or DOSS run of "
                      f"this SCF is beside it to take one from (run BAND or DOSS first)")


# ------------------------------------------------------------------ an SCF's band extents
def sibling_band_extents(scf_out) -> Optional[Tuple[Path, int, List[Tuple[float, float]]]]:
    """(the BAND.DAT, its first band, each band's (lowest, highest) energy in Hartree, absolute, over both
    spins) of a BAND run of this SCF beside it (sibling_property_runs), else None. A DOSS deck's energy
    window is moved into the gaps between them (Crystal_d3/d3_config.doss_snap_window)."""
    for f in sibling_property_runs(scf_out):
        if not f.name.endswith(".BAND.DAT"):
            continue
        try:
            file_au, blocks = read_band_dat(f)
        except Exception:               # an unreadable band file: the next one
            continue
        if file_au is None or not blocks:
            continue
        first = 1
        out = _sibling_out(f)
        if out is not None:
            try:
                rng = _BAND_RANGE.search(out.read_text(errors="replace"))
            except OSError:
                rng = None
            if rng:
                first = int(rng.group(1))
        lo = np.min([b.min(axis=0) for b in blocks], axis=0) + float(file_au)
        hi = np.max([b.max(axis=0) for b in blocks], axis=0) + float(file_au)
        return f, first, [(float(a), float(b)) for a, b in zip(lo, hi)]
    return None


# ------------------------------------------------------------------ an output's final geometry
OPT_POINT = re.compile(r'OPTIMIZATION - POINT\s+\d+')
GAP_LINE = re.compile(r'(INDIRECT|DIRECT) ENERGY BAND GAP:\s*([\d.]+)\s*eV')
SPIN_MARK = re.compile(r'^\s*(ALPHA|BETA)\s+ELECTRONS\s*$')
EDGE_LINE = re.compile(r'(TOP|BOTTOM) OF (VALENCE|VIRTUAL) BANDS\s*-\s*BAND\s+(\d+);\s*K\s+(\d+);'
                       r'\s*EIG\s+(\S+)\s*AU')


def after_last_opt_point(content: str) -> str:
    """The output from the last geometry-optimization point on (all of it
    when there is none).

    CRYSTAL prints an OPT's SCF in full (gap blocks, EFERMI lines, the
    ``+++ ENERGIES IN A.U. +++`` components) only at the first point of
    a run; later points print only the energy, and the summary after OPT
    END describes the final geometry. What comes before the last point
    is an earlier geometry's, never the final one's."""
    last = None
    for last in OPT_POINT.finditer(content):
        pass
    return content[last.start():] if last else content


def final_scf_blocks(content: str) -> Dict[Any, Dict[str, Any]]:
    """The band-gap records of the last SCF in the output, with each record's band edges.

    ``{channel: {'kind', 'value', 'tops', 'bottoms'}}`` for channel ``None``
    (closed shell), ``"ALPHA"`` and ``"BETA"``; kind is ``"direct"``,
    ``"indirect"`` or ``"conducting"`` (value 0.0). ``tops`` and
    ``bottoms`` are ``(eig_au, k)`` of the block's ``TOP OF VALENCE
    BANDS`` and ``BOTTOM OF VIRTUAL BANDS`` lines (CRYSTAL prints more
    than one when the direct gap is at another k than the indirect one,
    and a BOTTOM line can follow the gap line). In a multi-point OPT the
    blocks are point 1's, so there are none for the final geometry."""
    content = after_last_opt_point(content)
    final: Dict[Any, Dict[str, Any]] = {}
    chan = None
    edges: Dict[str, list] = {'tops': [], 'bottoms': []}
    collecting = False    # inside a channel's block, where edge lines go
    for line in content.splitlines():
        m = SPIN_MARK.match(line)
        if m:
            chan = m.group(1)
            edges, collecting = {'tops': [], 'bottoms': []}, True
            continue
        if 'INSULATING STATE' in line:
            edges, collecting = {'tops': [], 'bottoms': []}, True
            continue
        m = EDGE_LINE.search(line)
        if m:
            if collecting:
                key = 'tops' if m.group(1) == 'TOP' else 'bottoms'
                edges[key].append((float(m.group(5)), int(m.group(4))))
            continue
        if 'CONDUCTING STATE' in line:
            rec = ('conducting', 0.0)
        else:
            m = GAP_LINE.search(line)
            if not m:
                if line.strip():
                    collecting = False
                continue
            rec = (m.group(1).lower(), float(m.group(2)))
        # BOTTOM lines after the gap line still belong to this record
        block = {'kind': rec[0], 'value': rec[1], **edges}
        # a cycle's records: ALPHA then BETA, or one for both channels
        # (closed shell, or a spin run whose Fermi level is common)
        if chan == 'BETA':
            final['BETA'] = block
        else:
            final = {chan: block}
        chan = None
    return final


# ------------------------------------------------------------------ the one reader of an output's Fermi energy
_NUM = r"(-?\d*\.\d+(?:[Ee][+-]?\d+)?)"
_EFERMI_AU = re.compile(r"EFERMI\(AU\)\s+" + _NUM)
_ENERGY_RANGE = re.compile(r"ENERGY RANGE \(A\.U\.\)[^\n]*?EFERMI\s+" + _NUM)
_PRINTED = (re.compile(r"FERMI ENERGY\s*[=:]\s*" + _NUM), re.compile(r"FERMI LEVEL\s*[=:]\s*" + _NUM),
            re.compile(r"CHEMICAL POTENTIAL\s*[=:]\s*" + _NUM),
            re.compile(r"FERMI ENERGY\s+" + _NUM))


def _last(rx, text: str) -> Optional[float]:
    hits = rx.findall(text)
    return float(hits[-1]) if hits else None


def _row_efermi_au(final_part: str, text: str) -> Optional[float]:
    hits = list(_EFERMI_AU.finditer(final_part))
    if not hits or final_part.rfind("INSULATING STATE") > hits[-1].start():
        # an SCF whose early cycles were conducting and whose last cycle is an insulator (21 corpus SP and
        # FREQ outputs): that EFERMI is an unconverged cycle's; the final edge block (the next row) holds it
        return None
    return float(hits[-1].group(1))


def _row_vbm(final_part: str, text: str) -> Optional[float]:
    blocks = final_scf_blocks(text)
    if not any(b['kind'] in ('direct', 'indirect') for b in blocks.values()):
        return None
    tops = [t for b in blocks.values() for t in b['tops']]
    return max(tops)[0] if tops else None


def _row_energy_range(final_part: str, text: str) -> Optional[float]:
    return _last(_ENERGY_RANGE, final_part)


def _row_printed(final_part: str, text: str) -> Optional[float]:
    for rx in _PRINTED:
        v = _last(rx, final_part)
        if v is not None:
            return v
    return None


#: output_fermi's rows, most precise first: (what the row reads, how). The first that the output's final
#: part (after the last OPT point) prints wins.
FERMI_ROWS = (
    # a conductor's "(POSSIBLY) CONDUCTING STATE - EFERMI(AU) -1.4951593E-01": full precision, the last hit,
    # unless an INSULATING STATE block follows it (the SCF ended an insulator)
    ("EFERMI(AU)", _row_efermi_au),
    # an insulator's last edge block: the largest TOP OF VALENCE BANDS over every spin channel, never the
    # last such line (CRYSTAL prints the top at the CBM's k point after the VBM); CRYSTAL's own properties
    # FERMI ENERGY of a non-conductor is this value, to 3 digits
    ("the valence-band maximum of the final SCF", _row_vbm),
    # a properties run's "ENERGY RANGE (A.U.) ... EFERMI -0.29666" (BAND: 5 decimals)
    ("the ENERGY RANGE line's EFERMI", _row_energy_range),
    # FERMI ENERGY / FERMI LEVEL / CHEMICAL POTENTIAL = or :, and a properties run's "FERMI ENERGY -0.297E+00"
    ("FERMI ENERGY", _row_printed),
)


def output_fermi(output_file, text: Optional[str] = None, band_file=None) -> Fermi:
    """The Fermi energy (Hartree, absolute) of a CRYSTAL output: the first of ``FERMI_ROWS`` its final
    part prints. CRYSTAL's -1.0 placeholder (a spin-locked SCF) goes through :func:`run_fermi` (the run's
    band data). When the output prints none (or there is no output), a fort.25 ``band_file`` gives its
    header's. ``kind`` is "homo" for a molecule. Never raises on an unreadable file (no value)."""
    out = Path(output_file) if output_file is not None else None
    if text is None and out is not None:
        try:
            text = out.read_text(errors="replace")
        except OSError:
            text = None
    text = text or ""
    final_part = after_last_opt_point(text)
    printed, row = None, None
    for name, read in FERMI_ROWS:
        printed = read(final_part, text)
        if printed is not None:
            row = name
            break
    if printed is None and band_file is not None:
        try:
            from mace.plotting import f25
            blocks = f25.read_blocks(Path(band_file), ("BAND", "DOSS"))
            if blocks:
                printed, row = float(blocks[-1].ef), f"the header of {Path(band_file).name}"
        except Exception:               # boundary: an unreadable fort.25 gives no value (the GUI's rule)
            printed = None
    if printed is None:
        fl = Fermi(None, None, note="the output prints no Fermi energy")
    elif is_placeholder(printed):
        fl = (run_fermi(out, printed) if out is not None else
              Fermi(None, printed, note="CRYSTAL wrote no Fermi level (-1.0: the SCF ended with its spins locked, "
                                        "SPINLOCK) and the run's .out is not beside the band file"))
    else:
        fl = Fermi(printed, printed, note=f"E_F from {row}")
        if row == "FERMI ENERGY" and out is not None and _PRINTED_3.findall(final_part):
            parent = parent_scf_fermi(out, text, printed)
            if parent is not None:
                fl = Fermi(parent, printed, derived=True, note=PARENT_NOTE)
    from mace.codes.crystal import dimensionality
    if text and dimensionality.from_text(text)[0] == 0:
        fl = replace(fl, kind="homo")
    return fl


# ------------------------------------------------------------------ a properties run's parent SCF
#: a properties run's header: "N. OF SCF CYCLES 7  FERMI ENERGY -0.240E+00" (three digits) and the
#: wavefunction's "TOTAL ENERGY -7.9410403022667E+01" (the SCF's final energy, 14 digits)
_PRINTED_3 = re.compile(r"FERMI ENERGY\s+-?0\.\d{3}E[+-]\d\d\b")
_HEADER_ENERGY = re.compile(r"^ TOTAL ENERGY\s+(-?\d\.\d{10,}E[+-]\d\d)\s", re.M)
_SCF_ENERGY = re.compile(r"-?\d\.\d{13}E[+-]\d\d")
_SCF_RUN = "CRYSTAL - SCF - TYPE OF CALCULATION"
#: fermi_energy_note of a properties run that takes its parent SCF's E_F
PARENT_NOTE = "E_F from the parent SCF"


def _scf_candidates(out: Path) -> List[Path]:
    """The .out files that may be the SCF a properties run ``out`` was run from: named as opt2d3 names a
    properties deck of it (<base>_<kind>, base = the SCF's name less _sp/_opt/_scf), in the run's folder,
    the folders beside it and one level in (sibling_property_runs' places, the other way round)."""
    dirs = [out.parent]
    try:
        for d in sorted(out.parent.parent.iterdir())[:200]:
            if d.is_dir() and d != out.parent:
                dirs.append(d)
                dirs += [x for x in sorted(d.iterdir())[:200] if x.is_dir()]
    except OSError:
        pass
    found = []
    for d in dirs:
        try:
            names = sorted(d.glob("*.out"))[:500]
        except OSError:
            continue
        for f in names:
            if f != out and any(out.stem.startswith(n + "_") for n in {f.stem, _base(f.stem)}):
                found.append(f)
    return found


@lru_cache(maxsize=64)
def _parent_scf_fermi(path: str, size: int, mtime_ns: int, printed: float) -> Optional[float]:
    out = Path(path)
    try:
        text = out.read_text(errors="replace")
    except OSError:
        return None
    title = _title(text)
    m = _HEADER_ENERGY.search(text)
    if not title or not m:
        return None
    energy = float(m.group(1))
    values = set()
    for f in _scf_candidates(out):
        try:
            t = f.read_text(errors="replace")
        except OSError:
            continue
        if _SCF_RUN not in t or _title(t) != title:
            continue
        final = after_last_opt_point(t)
        if not any(abs(float(e) - energy) <= 1e-12 * abs(energy) for e in _SCF_ENERGY.findall(final)):
            continue                    # another wavefunction of the same title
        fl = output_fermi(f, text=t)
        if fl.known and not is_placeholder(fl.value_au) and abs(fl.value_au - printed) <= 5e-4 + 1e-12:
            values.add(round(float(fl.value_au), 12))
    return values.pop() if len(values) == 1 else None


def parent_scf_fermi(output_file, text: str, printed: float) -> Optional[float]:
    """The Fermi energy (Hartree) of the SCF a properties run ``output_file`` (``text``) was run from, when its
    header prints E_F to three digits (``printed``): the SCF .out beside it (:func:`_scf_candidates`) with the
    run's title whose final part prints the header's 14-digit wavefunction energy, read by
    :func:`output_fermi`, and within the header's rounding of ``printed``. None when there is none, or when
    two such outputs disagree."""
    p = Path(output_file)
    try:
        st = os.stat(p)
    except OSError:
        return None
    return _parent_scf_fermi(os.path.abspath(p), st.st_size, st.st_mtime_ns, float(printed))


def fermi_label(dimensionality) -> str:
    """"HOMO" for a molecule (``0``, "0D" or the database's "MOLECULE", ``materials.dimensionality``),
    else "E_F": the name of the value output_fermi reads, on every axis, legend, readout and table."""
    from mace.core.dimensionality import DIM_LABELS, NEUTRAL_LABELS
    if isinstance(dimensionality, str):
        d = dimensionality.strip().upper()
        return "HOMO" if d in (DIM_LABELS[0], NEUTRAL_LABELS[0], "0") else "E_F"
    try:
        return "HOMO" if dimensionality is not None and int(dimensionality) == 0 else "E_F"
    except (TypeError, ValueError):
        return "E_F"


# ------------------------------------------------------------------ a workflow's Fermi energy (B17)
@dataclass(frozen=True)
class WorkflowFermi:
    """A workflow's trustworthy Fermi energy: ``fermi`` (``fermi.value_au`` Hartree; ``fermi.known``
    decides), the output it came from (``source``) and that output's tier (0 BAND/DOSS, 1 SP, 2 OPT);
    ``source`` and ``tier`` are None when no output has one."""
    fermi: Fermi
    source: Optional[Path]
    tier: Optional[int]


#: workflow_fermi's answer when no output has a trustworthy value
NO_WORKFLOW_FERMI = "no trustworthy Fermi energy in the workflow's BAND/DOSS, SP or OPT outputs"


def _tier(text: str) -> Optional[int]:
    """0 for a BAND or DOSS output, 1 an SCF single point, 2 an optimization, None for anything else (FREQ,
    CPHF, ELASTIC/EOS/QHA, and the other properties runs), by the shared detector."""
    from mace.codes.crystal import detect
    if detect.is_band_output(text) or detect.is_doss_output(text):
        return 0
    if (detect.mechanics_output_type(text) is not None or detect.is_frequency_output(text)
            or detect.is_cphf_output(text)):
        return None
    if detect.is_optimization_output(text):
        return 2
    if "CRYSTAL - SCF - TYPE OF CALCULATION" not in text:
        return None                     # a properties run (TRANSPORT, ECH3/POT3, ORBITALS, ...)
    return 1


def workflow_fermi(run: Optional[Union[str, os.PathLike]],
                   parents: Sequence[Union[str, os.PathLike]]) -> WorkflowFermi:
    """The Fermi energy a workflow step from ``run`` (the SP or OPT .out whose wavefunction it uses; may be
    None) takes: of ``parents`` (the workflow's earlier outputs of the material, nearest first), ``run`` and
    the outputs of :func:`sibling_property_runs` (the .out beside each BAND.DAT/DOSS.DAT), the first whose
    :func:`output_fermi` is known, BAND/DOSS before SP before OPT (stable within a tier). A value derived
    from band data is trustworthy; a placeholder without band data is not. Unreadable files are skipped."""
    seen, cands = set(), []

    def add(p) -> None:
        if p is None:
            return
        p = Path(p)
        key = os.path.abspath(p)
        if key not in seen:
            seen.add(key)
            cands.append(p)

    for p in parents or ():
        add(p)
    add(run)
    if run is not None:
        try:
            for f in sibling_property_runs(run):
                for kind in _SIBLING_KINDS:
                    if f.name.endswith(kind):
                        add(f.with_name(f.name[: -len(kind)] + ".out"))
        except OSError:
            pass
    tiered = []
    for i, p in enumerate(cands):
        try:
            text = p.read_text(errors="replace")
        except OSError:
            continue
        tier = _tier(text)
        if tier is not None:
            tiered.append((tier, i, p, text))
    for tier, _, p, text in sorted(tiered, key=lambda t: (t[0], t[1])):
        try:
            fl = output_fermi(p, text=text)
        except Exception:               # boundary: an output the reader cannot read is skipped (B17: never raises)
            continue
        if fl.known:
            return WorkflowFermi(fl, p, tier)
    return WorkflowFermi(Fermi(None, None, note=NO_WORKFLOW_FERMI), None, None)


# ------------------------------------------------------------------ Quantum ESPRESSO's printed Fermi lines
# pw.x prints its Fermi level in eV. The QE reader (``mace.codes.qe.read.fermi``, for a run that left no XML)
# takes these lines from here, so every Fermi-line pattern MACE reads stays in this one module.
_QE_FERMI_LINES = (
    (re.compile(r"the Fermi energy is\s+(-?\d+\.\d+)\s+ev"), "fermi"),        # F03_diamond_pbe_scf.pwo:257
    (re.compile(r"the spin up/dw Fermi energies are\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+ev"), "two"),
)


def qe_fermi_lines(text: str) -> List[Tuple[int, str, Tuple[str, ...]]]:
    """Every Fermi line of a pw.x stdout as ``(position, kind, values)``: kind "fermi" (one value, eV) or
    "two" (the spin-up and spin-down values of a fixed total magnetization, eV)."""
    return [(m.start(), kind, m.groups()) for rx, kind in _QE_FERMI_LINES for m in rx.finditer(text)]
