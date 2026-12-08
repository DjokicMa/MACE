"""Bonding populations of a COOP/COHP run (CRYSTAL23 manual sec. 14.7): the integrals of each
interaction's curve up to the Fermi level, from the one reader of the run's fort.25
(``mace.plotting.f25.read_coop``), which the GUI's plot and ``mace plotting --coop`` draw.

* ICOOP to E_F: the integrated crystal orbital overlap population, both spins (no unit: the
  Mulliken overlap population of the two centers, summed over the cell's images);
* ICOHP to E_F: the integrated crystal orbital Hamiltonian population, both spins, in eV (negative
  for a bonding interaction);
* the first antibonding onset below E_F: the lowest energy of the occupied range where the
  interaction turns antibonding (COOP < 0, else -COHP < 0), in eV from E_F, when there is one.

With E_F in a gap, ICOOP and ICOHP to E_F are CRYSTAL's own sums over the occupied bands of its
"BAND INTEGRATED DOSS PER PROJECTION AND TOTAL" tables in the run's .out (``band_sums``); the curve's
integral (the trapezoid rule on the file's grid of the Legendre-expanded curve, the last step cut at
E_F by linear interpolation: ``icoop_curve``, ``icohp_curve_ev``) is kept beside them and is the only
value for a metal. No temperature enters (the 298.15 K rule does not apply).
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Sequence

from mace.properties.registry import Output, Skip, derived

# an antibonding onset is a negative value larger than this share of the interaction's largest |value|
ONSET_SHARE = 1e-3


def integral_to_fermi(energy_ev: Sequence[float], values: Sequence[float]) -> float:
    """The trapezoid integral of ``values`` over ``energy_ev`` (E - E_F, increasing) up to 0, the
    last step cut at 0 by linear interpolation."""
    total = 0.0
    for i in range(1, len(energy_ev)):
        e0, e1 = energy_ev[i - 1], energy_ev[i]
        if e0 >= 0.0:
            break
        v0, v1 = values[i - 1], values[i]
        if e1 > 0.0:
            v_at = v0 + (v1 - v0) * (0.0 - e0) / (e1 - e0)
            total += 0.5 * (v0 + v_at) * (0.0 - e0)
            break
        total += 0.5 * (v0 + v1) * (e1 - e0)
    return total


def _summed(q: Dict[str, Any], k: int) -> List[float]:
    a = q["alpha"][k]
    b = q.get("beta")
    return [x + y for x, y in zip(a, b[k])] if b else list(a)


def antibonding_onset(energy_ev: Sequence[float], bonding: Sequence[float]) -> Optional[float]:
    """The lowest energy below E_F where ``bonding`` (COOP, or -COHP) is negative, beyond ONSET_SHARE of
    its largest |value| below E_F; None when the occupied range is bonding or nonbonding throughout."""
    occupied = [(e, v) for e, v in zip(energy_ev, bonding) if e <= 0.0]
    if not occupied:
        return None
    scale = max(abs(v) for _, v in occupied) or 0.0
    for e, v in occupied:
        if v < -ONSET_SHARE * scale:
            return e
    return None


def interaction_integrals(data: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Per interaction of ``read_coop``'s data: {"label", "icoop_curve", "icohp_curve_ev",
    "antibonding_onset_ev"}, the curve's integrals to E_F (a quantity the run did not compute is left out)."""
    energy = data["energy_ev"]
    quantities = data["quantities"]
    n = len(data.get("labels") or [])
    out = []
    for k in range(n):
        row: Dict[str, Any] = {"label": data["labels"][k]}
        bonding = None
        if "COOP" in quantities:
            coop = _summed(quantities["COOP"], k)
            row["icoop_curve"] = integral_to_fermi(energy, coop)
            bonding = coop
        if "COHP" in quantities:
            cohp = _summed(quantities["COHP"], k)
            row["icohp_curve_ev"] = integral_to_fermi(energy, cohp)
            if bonding is None:
                bonding = [-v for v in cohp]
        onset = antibonding_onset(energy, bonding) if bonding is not None else None
        if onset is not None:
            row["antibonding_onset_ev"] = onset
        out.append(row)
    return out


# a COOP/COHP keyword's part of the .out ends with its timing line; per spin (ALPHA, then BETA) it prints each
# band's integral (each projection's column and the total's T, the band's weight), then the DOS on the energy
# grid (hartree): ENERGY, two columns per projection and two for the total, the total's DOS the first of them
_KIND_END = re.compile(r"^ T{10,} (COOP|COHP) +TELAPSE", re.M)
_BAND_TABLE = re.compile(r"^ BAND +INTEGRATED DOSS PER PROJECTION AND TOTAL *$", re.M)
_DOS_TABLE = re.compile(r"^ \*\*\* +DENSITY OF STATES AND INTEGRATED DENSITY OF STATES *$", re.M)
_NUMBER = re.compile(r"-?\d+\.\d+")
# NEWK's statement per spin (ALPHA, then BETA; once for a closed shell): INSULATING STATE with the top of the
# valence bands (the last occupied band), or CONDUCTING STATE
_STATE = re.compile(r"^ (INSULATING|CONDUCTING) STATE *\n((?: TOP OF VALENCE BANDS - +BAND +\d+;.*\n)*)", re.M)
_TOP_BAND = re.compile(r"BAND +(\d+);")
_ELECTRONS = re.compile(r"^ N\. OF ELECTRONS PER CELL +(\d+)", re.M)
_SPIN = re.compile(r"SUMMED SPIN DENSITY +(-?\d+\.\d+)")
# where NEWK states nothing (SPINLOCK: "NO ENERGY GAP COMPUTED"), E_F is in a gap when the total DOS there is below
# this share of its largest value
GAP_DOS_SHARE = 1e-3


def _table(text: str, header: re.Pattern, banded: bool) -> List[List[float]]:
    """The rows of the first table under ``header`` (its column-title line skipped), until a row of another width:
    a band row is its band index and its values, a grid row its numbers."""
    m = header.search(text)
    if m is None:
        return []
    out: List[List[float]] = []
    for line in text[m.end():].splitlines()[2:]:
        if banded:
            b = re.match(r"\s*(\d+)(?=[ -])(.*)$", line)
            nums = [float(b.group(1))] + [float(x) for x in _NUMBER.findall(b.group(2))] if b else []
        else:
            nums = [float(x) for x in _NUMBER.findall(line)]
        if len(nums) < 3 or (out and len(nums) != len(out[0])):
            break
        out.append(nums)
    return out


def _occupied(content: str, spins: int) -> Optional[List[Optional[int]]]:
    """The last occupied band of each spin: NEWK's INSULATING STATE (its top of the valence bands); None when it
    states a CONDUCTING STATE. Without a statement, from the electrons per cell and the summed spin density, each
    marked unchecked (None in the list's second form) by returning negative band numbers."""
    states = _STATE.findall(content)
    if any(s == "CONDUCTING" for s, _ in states):
        return None
    if states and len(states) == spins:
        tops = [max((int(b) for b in _TOP_BAND.findall(lines)), default=0) for _, lines in states]
        return tops if all(tops) else None
    n = _ELECTRONS.search(content)
    if n is None:
        return None
    total = int(n.group(1))
    if spins == 1:
        return [-(total // 2)] if total % 2 == 0 else None
    s = _SPIN.search(content)
    moment = float(s.group(1)) if s else 0.0
    if abs(moment - round(moment)) > 1e-3 or (total + round(moment)) % 2:
        return None
    return [-((total + round(moment)) // 2), -((total - round(moment)) // 2)]


def _spin_sums(part: str, top: int, fermi_ha: float) -> Optional[List[float]]:
    """One spin's band sums per projection over the bands up to ``top`` (the last occupied band; negative: not
    stated by CRYSTAL, then the total DOS at E_F must be zero to GAP_DOS_SHARE), or None."""
    bands = _table(part, _BAND_TABLE, True)
    if not bands:
        return None
    if top < 0:
        top = -top
        grid = _table(part, _DOS_TABLE, False)
        if len(grid) < 2 or len(grid[0]) != 2 * len(bands[0]) - 1 or not grid[0][0] <= fermi_ha <= grid[-1][0]:
            return None
        k = next(i for i in range(1, len(grid)) if grid[i][0] >= fermi_ha)
        (e0, d0), (e1, d1) = (grid[k - 1][0], grid[k - 1][-2]), (grid[k][0], grid[k][-2])
        dos = d0 + (d1 - d0) * (fermi_ha - e0) / (e1 - e0) if e1 > e0 else d1
        if abs(dos) > GAP_DOS_SHARE * max(abs(g[-2]) for g in grid):
            return None
    if not bands[0][0] <= top + 1 <= bands[-1][0] + 1:       # the window holds the last occupied band
        return None
    return [sum(b[1 + j] for b in bands if b[0] <= top) for j in range(len(bands[0]) - 2)]


def band_sums(content: Optional[str], fermi_ev: float) -> Dict[str, List[float]]:
    """CRYSTAL's band sums to E_F of each interaction over the occupied bands, both spins: {"COOP": [...], "COHP":
    [... in eV]}, for a run with E_F in a gap (NEWK's INSULATING STATE for every spin, or, where it states none,
    zero total DOS at E_F); empty for a metal or an output without the tables."""
    from mace.constants import HARTREE_TO_EV
    if not content:
        return {}
    fermi_ha = fermi_ev / HARTREE_TO_EV
    out: Dict[str, List[float]] = {}
    start = 0
    for end in _KIND_END.finditer(content):
        kind, part, start = end.group(1), content[start:end.start()], end.end()
        cuts = [m.start() for m in _BAND_TABLE.finditer(part)]      # one table pair per spin
        tops = _occupied(content, len(cuts)) if cuts else None
        if not tops or len(tops) != len(cuts):
            continue
        sums = [_spin_sums(part[a:b], top, fermi_ha) for a, b, top in zip(cuts, cuts[1:] + [len(part)], tops)]
        if any(x is None for x in sums) or len({len(x) for x in sums}) != 1:
            continue
        total = [sum(col) for col in zip(*sums)]
        out[kind] = [v * HARTREE_TO_EV for v in total] if kind == "COHP" else total
    return out


@derived("bond_integrals", calc_types=("COOP",), category="population_analysis", group="Bonding populations",
         requires=("bonding_populations",), version="2",
         source="the run's .out, \"BAND INTEGRATED DOSS PER PROJECTION AND TOTAL\" (band_sums), with E_F in a "
                "gap; else the run's fort.25 (<job>.f25) via mace.plotting.f25.read_coop, integrated to E_F "
                "(interaction_integrals)",
         outputs=(Output("icoop_max", "dimensionless", label="Largest ICOOP", precision=4,
                         description="the largest integrated COOP to E<sub>F</sub> among the run's interactions, "
                                     "both spins (the overlap population of the two centers): CRYSTAL's sum over "
                                     "the occupied bands with E<sub>F</sub> in a gap, else the curve's integral"),
                  Output("icoop_max_interaction", "category", "text", label="Interaction with the largest ICOOP",
                         description="the interaction icoop_max belongs to, as the deck names it (C1-C2)"),
                  Output("icohp_min_ev", "eV", label="Most negative ICOHP", precision=4,
                         description="the most negative integrated COHP to E<sub>F</sub> among the run's "
                                     "interactions, both spins (the strongest bond): CRYSTAL's sum over the "
                                     "occupied bands with E<sub>F</sub> in a gap, else the curve's integral"),
                  Output("icohp_min_interaction", "category", "text", label="Interaction with the most negative ICOHP",
                         description="the interaction icohp_min_ev belongs to"),
                  Output("bond_integrals", "JSON", "json", blob=True, label="Bond integrals",
                         description="per interaction: its name, ICOOP and ICOHP (eV) to E<sub>F</sub> (CRYSTAL's "
                                     "band sums with E<sub>F</sub> in a gap, else the curve's integrals; integral: "
                                     "bands or curve), the curve's integrals (icoop_curve, icohp_curve_ev) and the "
                                     "first antibonding onset below E<sub>F</sub> (eV), where there is one")))
def _bond_integrals(ctx):
    """Each interaction's integrals of a COOP/COHP run, and the strongest among them."""
    summary = ctx.value("bonding_populations")
    if isinstance(summary, str):
        try:
            summary = json.loads(summary)
        except ValueError:
            summary = None
    rows = (summary or {}).get("interactions") if isinstance(summary, dict) else None
    if not rows:
        raise Skip("the run's COOP/COHP curves were not read (no <job>.f25 beside the output)")
    fermi = summary.get("fermi_energy_ev")
    sums = band_sums(ctx.content, fermi) if fermi is not None else {}
    rows = [_with_band_sums(r, k, sums) for k, r in enumerate(rows)]
    vals: Dict[str, Any] = {"bond_integrals": rows}
    coop = [r for r in rows if r.get("icoop") is not None]
    if coop:
        top = max(coop, key=lambda r: r["icoop"])
        vals["icoop_max"], vals["icoop_max_interaction"] = top["icoop"], top["label"]
    cohp = [r for r in rows if r.get("icohp_ev") is not None]
    if cohp:
        low = min(cohp, key=lambda r: r["icohp_ev"])
        vals["icohp_min_ev"], vals["icohp_min_interaction"] = low["icohp_ev"], low["label"]
    return vals


def _with_band_sums(row: Dict[str, Any], k: int, sums: Dict[str, List[float]]) -> Dict[str, Any]:
    """An interaction's row with ICOOP and ICOHP to E_F: the band sums where CRYSTAL's tables give them, else the
    curve's integrals (``integral`` says which)."""
    out = dict(row)
    bands = False
    for key, curve, kind in (("icoop", "icoop_curve", "COOP"), ("icohp_ev", "icohp_curve_ev", "COHP")):
        if row.get(curve) is None:
            continue
        got = sums.get(kind)
        if got is not None and k < len(got):
            out[key], bands = got[k], True
        else:
            out[key] = row[curve]
    out["integral"] = "bands" if bands else "curve"
    return out
