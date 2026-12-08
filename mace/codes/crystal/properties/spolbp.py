"""Spontaneous polarization by the Berry phase (SPOLBP; CRYSTAL23 manual sec. 14.18, pp. 361-362): the
pair checks opt2d3 makes before it writes the three decks, and the reader of the third run's output.

The protocol: NEWK + POLARI on the reference structure (lambda = 0, unit 27 kept), the same on the structure
asked about (lambda = 1), then SPOLBP with the two unit-27 files as units 28 and 29. What CRYSTAL23 does
(measured on HPCC, 2026-11-18, diamond and KNbO3): POLARI writes unit 27 under Pproperties; the
third run needs a fort.9 too ("Wavefunction file can not be found" without one; either structure's gives the
same output) and prints, already in C/m**2::

          POLARIZATION, P, PROJECTED ALONG THE CARTESIAN AXES (C/m**2)
                               X          Y          Z
                       P   0.000000   0.000000   0.358931

                 QUANTUM   0.986581   0.986581   1.002872

after the cell ("a=  3.99700    ALPHA=  90.00000", ..., "V=   64.91052") and the two structures' fractional
coordinates side by side (system A, lambda = 0, to the left). The quantum of a component is e R / V, R the
lattice length along it (``mace.properties.units.polarization_quantum_c_m2``); a component is defined only
up to a whole number of quanta (comment 7, p. 361).
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional

_NUM = r"(-?\d+\.\d+)"
_P = re.compile(r"^ *P(?= )(.*)$", re.M)
_Q = re.compile(r"^ *QUANTUM(.*)$", re.M)
_HEAD = re.compile(r"POLARIZATION, P, PROJECTED ALONG THE CARTESIAN AXES \(C/m\*\*2\)")
_CELL = re.compile(r"\b([abc])=\s*(-?\d+\.\d+)\s+(ALPHA|BETA |GAMMA)=\s*(-?\d+\.\d+)")
_VOL = re.compile(r"^\s*V=\s*(-?\d+\.\d+)\s*$", re.M)
_ATOM = re.compile(r"^\s*(\d+)\s+([A-Z][A-Z]?)\s+" + r"\s+".join([_NUM] * 6) + r"\s*$", re.M)

# the manual's comments (p. 361) the pair checks cite
PAGE = "CRYSTAL23 manual, spontaneous polarization, p. 361"
def no_reference(how: str = "give it with --reference FILE") -> str:
    """The refusal of a SPOLBP deck without its reference, ending with how the route takes it (the CLI's flag by
    default; GUI Setup names its Reference structure row: GUI_HOW)."""
    return ("SPOLBP needs a reference structure's SCF output (λ = 0: the same cell with the atoms in their "
            "reference positions, for a ferroelectric the centrosymmetric ones), run with the same settings; " + how)


NO_REFERENCE = no_reference()
GUI_HOW = "choose it in the Reference structure row"


class SpolbpError(ValueError):
    """The output holds no spontaneous polarization MACE can read."""


def periodic_axes(cell: Dict[str, float]) -> int:
    """The periodic directions of a SPOLBP run's cell (its a, b, c): CRYSTAL sets a non-periodic lattice vector
    formally to 500 Å and puts a slab in the xy plane, a chain along x, so the periodic Cartesian axes are the
    first ones (mace.codes.crystal.dimensionality.from_lengths; 3 when the lengths say nothing)."""
    from mace.codes.crystal.dimensionality import from_lengths
    lengths = [cell.get(k) for k in ("a", "b", "c")]
    if None in lengths:
        return 3
    dim = from_lengths(lengths)
    return 3 if dim is None else dim


def read_spolbp(path: Optional[Path] = None, text: Optional[str] = None) -> Dict[str, Any]:
    """The polarization of a SPOLBP run: ``polarization`` and ``quantum`` (C/m**2, x y z, as printed), the
    modulus, the cell (a, b, c, alpha, beta, gamma in Angstrom and degrees, V in Angstrom**3) and the two
    structures' fractional coordinates (``atoms_a``: system A, the reference; ``atoms_b``: the structure)."""
    if text is None:
        text = Path(path).read_text(errors="replace")
    head = _HEAD.search(text)
    if head is None:
        raise SpolbpError("no \"POLARIZATION, P, PROJECTED ALONG THE CARTESIAN AXES (C/m**2)\" block: not a "
                          "finished SPOLBP run")
    rest = text[head.end():]
    p, q = _P.search(rest), _Q.search(rest)
    pol, quantum = _fields(p), _fields(q)
    if pol is None or quantum is None or None in pol:
        raise SpolbpError("the polarization block has no P and QUANTUM lines")
    start = text.rfind("SPONTANEOUS POLARIZATION", 0, head.start())
    block = text[start if start >= 0 else 0:head.start()]
    cell: Dict[str, float] = {}
    for m in _CELL.finditer(block):
        cell[m.group(1)] = float(m.group(2))
        cell[{"ALPHA": "alpha", "BETA ": "beta", "GAMMA": "gamma"}[m.group(3)]] = float(m.group(4))
    v = _VOL.search(block)
    if v:
        cell["volume"] = float(v.group(1))
    atoms_a, atoms_b = [], []
    for m in _ATOM.finditer(block):
        g = m.groups()
        atoms_a.append({"label": g[1], "frac": [float(x) for x in g[2:5]]})
        atoms_b.append({"label": g[1], "frac": [float(x) for x in g[5:8]]})
    return {"polarization": pol, "quantum": quantum, "modulus": sum(x * x for x in pol) ** 0.5, "cell": cell,
            "atoms_a": atoms_a, "atoms_b": atoms_b,
            # comment 7: a component beyond half its quantum may need a whole number of quanta taken off
            "beyond_half_quantum": [qq is not None and qq != 0 and abs(x) > 0.5 * abs(qq) for x, qq in zip(pol, quantum)]}


def _fields(m) -> Optional[List[Optional[float]]]:
    """The three values of a P or QUANTUM line: Fortran fields 11 characters wide, which can run together (a slab's
    third quantum, 2808.412676) or be asterisks (a polymer's quanta along its non-periodic axes): None there."""
    if m is None:
        return None
    body = m.group(1).rstrip()
    body = body[len(body) - 33:] if len(body) >= 33 else body.rjust(33)
    out: List[Optional[float]] = []
    for k in range(3):
        f = body[11 * k:11 * k + 11].strip()
        try:
            out.append(float(f))
        except ValueError:
            out.append(None)
    return out


# ------------------------------------------------------------------ the pair checks (p. 361)
_LAT = re.compile(r"LATTICE PARAMETERS \(ANGSTROMS AND DEGREES\) - BOHR")
_TOL = re.compile(r"\((T[1-5])\) 10\*\*\s*(-?\d+)")
_POLE = re.compile(r"POLE ORDER IN MONO ZONE\s+(\d+)")
_ELEC = re.compile(r"N\. OF ELECTRONS PER CELL\s+(\d+)")
_DIM = re.compile(r"DIMENSIONALITY OF THE SYSTEM\s+(\d)")
_SHRINK = re.compile(r"SHRINK\. FACT\.\(MONKH\.\)\s+(\d+)\s+(\d+)\s+(\d+).*?\n.*?GILAT NET\)\s+(\d+)")
_METHOD = ("TYPE OF CALCULATION", "HAMILTONIAN", "FUNCTIONAL:", "PERCENTAGE OF FOCK EXCHANGE", "OMEGA (",
           "SPIN POLARIZED", "DFT-D", "GCP")


def scf_facts(text: str) -> Dict[str, Any]:
    """What the pair checks compare, read from an SCF output: the cell the wave function was computed for, the
    electrons per cell, the dimensionality, TOLINTEG's five tolerances and the pole order, the method's lines,
    the basis set (per element: its shells and exponents, as the basis table prints them) and the k mesh."""
    facts: Dict[str, Any] = {}
    m = None
    for m in _LAT.finditer(text):
        pass
    if m is not None:
        rows = text[m.end():].splitlines()[2:4]
        names = rows[0].split() if rows else []
        vals = rows[1].split() if len(rows) > 1 else []
        try:
            facts["cell"] = {n.lower(): float(v) for n, v in zip(names, vals)}
        except ValueError:
            pass
    e = _ELEC.search(text)
    if e:
        facts["electrons"] = int(e.group(1))
    d = _DIM.search(text)
    if d:
        facts["dimensionality"] = int(d.group(1))
    tol = dict(_TOL.findall(text[:text.find("TYPE OF CALCULATION")] if "TYPE OF CALCULATION" in text else text))
    if tol:
        facts["tolinteg"] = " ".join(tol.get(f"T{i}", "?").lstrip("-") for i in range(1, 6))
    pole = _POLE.search(text)
    if pole:
        facts["pole_order"] = int(pole.group(1))
    i = text.find("TYPE OF CALCULATION")
    if i >= 0:
        j = text.find("CYCLE", i)
        facts["method"] = [" ".join(ln.split()) for ln in text[i:j if j > 0 else i + 3000].splitlines()
                           if any(k in ln for k in _METHOD)]
    facts["basis"] = _basis(text)
    s = _SHRINK.search(text)
    if s:
        facts["shrink"] = [int(x) for x in s.groups()]
    return facts


def _basis(text: str) -> Dict[str, List[str]]:
    """element -> its shell and exponent lines of the "LOCAL ATOMIC FUNCTIONS BASIS SET" table (the first atom
    of each element; the atom line's coordinates left out, as they change with the structure)."""
    i = text.find("LOCAL ATOMIC FUNCTIONS BASIS SET")
    j = text.find("FINISHED BASIS SET HANDLING", i)
    if i < 0:
        return {}
    out: Dict[str, List[str]] = {}
    current: Optional[str] = None
    for ln in text[i:j if j > 0 else None].splitlines()[4:]:
        atom = re.match(r"^\s*\d+\s+([A-Z][A-Za-z]?)\s+-?\d+\.\d+\s+-?\d+\.\d+\s+-?\d+\.\d+\s*$", ln)
        if atom:
            current = atom.group(1).upper()
            if current in out:
                current = None          # a second atom of the element: the same functions
            else:
                out[current] = []
            continue
        if current and ln.strip() and not ln.lstrip().startswith(("*", "WARNING", "INFORMATION")):
            out[current].append(re.sub(r"^\s*\d+(?:-\s*\d+)?\s+", "", ln).strip())
    return out


def _cell_text(cell: Dict[str, float]) -> str:
    return " ".join(f"{k} {v:g}" for k, v in cell.items())


def pair_problems(structure: Path, reference: Path) -> List[str]:
    """Why the two SCF outputs cannot be a SPOLBP pair (an empty list: they can), each with its reason and the
    two values (the structure's first): the manual's comments 1-4 (p. 361) and both wavefunctions present."""
    a = scf_facts(Path(structure).read_text(errors="replace"))
    b = scf_facts(Path(reference).read_text(errors="replace"))
    problems: List[str] = []
    if a.get("dimensionality") != b.get("dimensionality"):
        problems.append(f"the two structures' dimensionalities differ ({a.get('dimensionality')} / "
                        f"{b.get('dimensionality')})")
    ca, cb = a.get("cell") or {}, b.get("cell") or {}
    if a.get("dimensionality") == 0 and b.get("dimensionality") == 0:
        pass                                    # a molecule prints no lattice parameters
    elif not ca or not cb:
        problems.append("the lattice parameters of the wave function were not found in "
                        f"{Path(structure).name if not ca else Path(reference).name}")
    elif set(ca) != set(cb) or any(abs(ca[k] - cb[k]) > (1e-4 if k in "abc" else 1e-3) for k in ca):
        problems.append(f"the cells differ ({_cell_text(ca)} / {_cell_text(cb)}): the cell parameters must be the "
                        f"same, only the atomic positions differ ({PAGE}, comment 2)")
    for facts, path in ((a, structure), (b, reference)):
        n = facts.get("electrons")
        if n is None:
            problems.append(f"{Path(path).name} prints no N. OF ELECTRONS PER CELL")
        elif n % 2:
            problems.append(f"{Path(path).name} has an odd number of electrons per cell ({n}): the unit cell must "
                            f"contain an even number ({PAGE}, comment 1)")
    if a.get("electrons") is not None and b.get("electrons") is not None and a["electrons"] != b["electrons"]:
        problems.append(f"the electrons per cell differ ({a['electrons']} / {b['electrons']})")
    for key, what in (("tolinteg", "TOLINTEG"), ("pole_order", "the pole order (POLEORDR)")):
        if a.get(key) != b.get(key):
            problems.append(f"{what} differs ({a.get(key)} / {b.get(key)}): the computational parameters must be "
                            f"the same for both runs ({PAGE}, comment 3)")
    if a.get("method") != b.get("method"):
        diff = [x for x in a.get("method", []) if x not in b.get("method", [])] or a.get("method", [])[:1]
        other = [x for x in b.get("method", []) if x not in a.get("method", [])] or b.get("method", [])[:1]
        problems.append(f"the methods differ ({'; '.join(diff)} / {'; '.join(other)}): the computational "
                        f"parameters must be the same for both runs ({PAGE}, comment 3)")
    if a.get("basis") != b.get("basis"):
        els = sorted(set(a.get("basis", {})) | set(b.get("basis", {})))
        bad = [el for el in els if a.get("basis", {}).get(el) != b.get("basis", {}).get(el)]
        problems.append(f"the basis sets differ (for {', '.join(bad) or 'the atoms'}): the computational parameters "
                        f"must be the same for both runs ({PAGE}, comment 3)")
    return problems


def wavefunction_of(output: Path) -> Optional[Path]:
    """The fort.9 of an SCF output: <stem>.f9 (or .f98, fort.9) beside it."""
    output = Path(output)
    for name in (f"{output.stem}.f9", f"{output.stem}.f98"):
        cand = output.parent / name
        if cand.is_file() and cand.stat().st_size > 0:
            return cand
    return None


def newk_records(structure_mesh: List[str], reference_mesh: List[str], dimensionality: int,
                 setting: Any = "auto") -> List[str]:
    """NEWK's records for both POLARI decks (the same for both, comment 4: IS at least 4, IFE 0): ``IS ISP``
    from the setting ([IS, ISP]) or the parents' SCF mesh (the larger of the two), IS raised to 4; then
    ``IFE NPR`` = ``0 0``. A molecule's NEWK has only ``IFE NPR`` (manual p. 346)."""
    if dimensionality == 0:
        return ["0 0"]
    if setting != "auto":
        is_, isp = (int(x) for x in setting)
        return [f"{max(4, is_)} {max(isp, max(4, is_))}", "0 0"]
    meshes = [m for m in (structure_mesh, reference_mesh) if m]

    def first_is(mesh):
        try:
            return int(mesh[0].split()[0])
        except (IndexError, ValueError):
            return 0
    mesh = max(meshes, key=first_is) if meshes else ["4 8"]
    head = mesh[0].split()
    if len(head) >= 2 and head[0] != "0":
        is_, isp = int(head[0]), int(head[1])
        return [f"{max(4, is_)} {max(isp, max(4, is_))}", "0 0"]
    # IS 0: the mesh per direction on the next record, each periodic one raised to 4
    lines = list(mesh)
    if len(lines) > 1:
        per = [int(x) for x in lines[1].split()]
        per = [max(4, x) if k < dimensionality else x for k, x in enumerate(per)]
        lines[1] = " ".join(str(x) for x in per)
    return lines + ["0 0"]


# ------------------------------------------------------------------ the chain: three ordinary jobs
# opt2d3 writes <stem>.d3 (SPOLBP) with <stem>_ref.d3 and <stem>_pol.d3 (POLARI) beside it; the job script keeps
# a POLARI run's unit 27 as <job>.f27 and stages <job>.f28 and <job>.f29 for a deck that has them
# (mace/submission/submit_prop.sh), so before the third job runs its two units are the first two jobs' .f27.
PARTS = (("ref", ".f28", "the reference structure's"), ("pol", ".f29", "the structure's"))


def is_spolbp_deck(path: Path) -> bool:
    """True for SPOLBP's third deck (a SPOLBP record), not its two POLARI decks."""
    try:
        text = Path(path).read_text(errors="replace")
    except OSError:
        return False
    return any(line.strip().upper() == "SPOLBP" for line in text.splitlines())


def part_decks(main: Path) -> Dict[str, Path]:
    """The two POLARI decks of SPOLBP's third deck ``main``: {"ref": <stem>_ref.d3, "pol": <stem>_pol.d3}."""
    main = Path(main)
    return {part: main.with_name(f"{main.stem}_{part}.d3") for part, _, _ in PARTS}


def stage_units(main: Path) -> Optional[str]:
    """Before SPOLBP's third deck runs: copy <stem>_ref.f27 to <stem>.f28 and <stem>_pol.f27 to <stem>.f29 (a
    .f27 replaces an older .f28/.f29; a .f28/.f29 already there stays when there is no .f27). None when both
    units are in place, else which run is missing (said with the deck to run)."""
    main = Path(main)
    missing = []
    for part, suffix, whose in PARTS:
        src = main.with_name(f"{main.stem}_{part}.f27")
        dst = main.with_suffix(suffix)
        if src.is_file() and src.stat().st_size > 0:
            if not dst.is_file() or src.stat().st_mtime > dst.stat().st_mtime or src.stat().st_size != dst.stat().st_size:
                import shutil
                shutil.copy2(src, dst)
        elif not (dst.is_file() and dst.stat().st_size > 0):
            missing.append(f"{src.name} ({whose} POLARI run, {main.stem}_{part}.d3)")
    if missing:
        return (f"{main.name} reads units 28 and 29, the unit 27 of its two POLARI runs, and "
                f"{' and '.join(missing)} {'is' if len(missing) == 1 else 'are'} not there: run "
                f"{' and '.join(m.split(', ')[1].rstrip(')') for m in missing)} first")
    return None
